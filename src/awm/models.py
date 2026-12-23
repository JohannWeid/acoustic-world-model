"""Learned dereverberation (milestone 2.2): a small convolutional recurrent network (CRN, after
Tan and Wang 2018) that estimates a magnitude mask on the STFT of the reverberant signal. The phase of
the input is kept. The network is causal: the GRU runs forward in time and the convolutions only look
at the current and past frames, so the only look-ahead is the STFT window (32 ms).

The network sees only the lowest `n_bins` STFT bins; the mask is 0 above them. In steps 2.1 and 2.2
the speech is limited to the solver band (about 1.1 kHz), so 49 bins (up to 1.5 kHz) cover it.

Needs PyTorch: pip install -e ".[ml]".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

N_FFT = 512  # 32 ms at 16 kHz
HOP = 128  # 8 ms


def stft(x: torch.Tensor) -> torch.Tensor:
    """(batch, samples) -> complex (batch, N_FFT // 2 + 1, frames)."""
    window = torch.hann_window(N_FFT, device=x.device, dtype=x.dtype)
    return torch.stft(x, N_FFT, HOP, window=window, return_complex=True)


def istft(spec: torch.Tensor, length: int) -> torch.Tensor:
    window = torch.hann_window(N_FFT, device=spec.device, dtype=spec.real.dtype)
    return torch.istft(spec, N_FFT, HOP, window=window, length=length)


def n_bins_below(f_max: float, fs: int = 16000) -> int:
    return int(np.ceil(f_max * N_FFT / fs)) + 1


def si_sdr_loss(estimate: torch.Tensor, reference: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative SI-SDR in dB, averaged over the batch. Same definition as `audio.si_sdr`."""
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    reference = reference - reference.mean(dim=-1, keepdim=True)
    alpha = (estimate * reference).sum(-1, keepdim=True) / ((reference**2).sum(-1, keepdim=True) + eps)
    target = alpha * reference
    noise = estimate - target
    ratio = ((target**2).sum(-1) + eps) / ((noise**2).sum(-1) + eps)
    return -(10 * torch.log10(ratio)).mean()


@dataclass(frozen=True)
class CrnConfig:
    n_bins: int = 49
    channels: tuple[int, ...] = (16, 32, 64)
    hidden: int = 224
    gru_layers: int = 2


class CausalConv(nn.Module):
    """Conv2d over (time, frequency), padded so that frame t sees frames t-2..t only."""

    def __init__(self, c_in: int, c_out: int, stride_f: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=(3, 3), stride=(1, stride_f), padding=(0, 1))
        self.norm = nn.BatchNorm2d(c_out)

    def forward(self, x):
        return F.elu(self.norm(self.conv(F.pad(x, (0, 0, 2, 0)))))


class MaskCRN(nn.Module):
    def __init__(self, config: CrnConfig = CrnConfig()):
        super().__init__()
        self.config = config
        ch = config.channels
        self.input_norm = nn.BatchNorm1d(config.n_bins)  # per-frequency statistics
        self.encoder = nn.ModuleList(
            CausalConv(c_in, c_out, stride_f=1 if i == 0 else 2)
            for i, (c_in, c_out) in enumerate(zip((1,) + ch[:-1], ch))
        )
        f = config.n_bins
        for _ in ch[1:]:
            f = (f - 1) // 2 + 1
        self.bottleneck_bins = f
        width = ch[-1] * f
        self.to_rnn = nn.Linear(width, config.hidden)
        self.rnn = nn.GRU(config.hidden, config.hidden, num_layers=config.gru_layers, batch_first=True)
        self.from_rnn = nn.Linear(config.hidden, width)
        # decoder: upsample to the skip connection's size, concatenate, convolve
        outs = tuple(reversed(ch[:-1])) + (ch[0],)
        ins = tuple(2 * c for c in reversed(ch))
        self.decoder = nn.ModuleList(CausalConv(c_in, c_out) for c_in, c_out in zip(ins, outs))
        self.to_mask = nn.Conv2d(ch[0], 1, kernel_size=1)

    def forward(self, magnitude: torch.Tensor) -> torch.Tensor:
        """(batch, bins, frames) magnitude of the full STFT -> mask of the same shape, in [0, 1]."""
        nb = self.config.n_bins
        feat = torch.log(magnitude[:, :nb] ** 2 + 1e-10)
        x = self.input_norm(feat).transpose(1, 2).unsqueeze(1)  # (batch, 1, frames, bins)
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
        b, c, t, f = x.shape
        h, _ = self.rnn(self.to_rnn(x.permute(0, 2, 1, 3).reshape(b, t, c * f)))
        x = self.from_rnn(h).reshape(b, t, c, f).permute(0, 2, 1, 3)
        for layer, skip in zip(self.decoder, reversed(skips)):
            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = layer(torch.cat([x, skip], dim=1))
        mask = torch.sigmoid(self.to_mask(x)).squeeze(1).transpose(1, 2)  # (batch, nb, frames)
        return F.pad(mask, (0, 0, 0, magnitude.shape[1] - nb))

    def enhance(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, samples) reverberant -> (batch, samples) estimate of the early-reflection signal."""
        spec = stft(x)
        return istft(self.forward(spec.abs()) * spec, x.shape[-1])


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_model(model: MaskCRN, path, **extra) -> None:
    torch.save({"config": asdict(model.config), "state_dict": model.state_dict(), **extra}, path)


def load_model(path, device: str = "cpu") -> MaskCRN:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    cfg["channels"] = tuple(cfg["channels"])
    model = MaskCRN(CrnConfig(**cfg)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


@torch.no_grad()
def mask_numpy(model: MaskCRN, x: np.ndarray, device: str = "cpu") -> np.ndarray:
    """The mask (bins, frames) behind `enhance_numpy`, for filters that use the network's estimate."""
    model.eval()
    spec = stft(torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)[None])
    return model(spec.abs())[0].cpu().numpy()


@torch.no_grad()
def enhance_numpy(model: MaskCRN, x: np.ndarray, device: str = "cpu") -> np.ndarray:
    model.eval()
    y = model.enhance(torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)[None])
    return y[0].cpu().numpy().astype(np.float64)
