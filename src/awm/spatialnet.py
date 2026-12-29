"""Online SpatialNet (Quan and Li 2024, https://arxiv.org/abs/2403.07675) with one microphone, the other network of milestone 2.17.

The network itself is the authors' code, not changed and not in this repository (`scripts/fetch_spatialnet.py`, MIT licence). Here is only what lies around it: the STFT, one microphone (real and imaginary
part in, real and imaginary part out), saving and loading. Variant and sizes are those of the paper (8 layers, 96 channels, retention with four heads) and, where the paper does not name them, of the authors'
configuration file. The paper works at 8 kHz with a window of 32 ms and a step of 16 ms; at 16 kHz the same times are 512 and 256 samples, and 257 bins instead of 129, which makes it 1.8 M parameters instead of 1.4 M.

Everything runs forward in time, so the only look-ahead is the window, 32 ms, as for `awm.models.MaskCRN` (measured in tests/test_stronger.py with `awm.published.lookahead`).

Needs PyTorch: pip install -e ".[ml]".
"""
from __future__ import annotations

import functools
import importlib
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

CODE = Path("data/spatialnet")
N_FFT, HOP = 512, 256
PAPER = dict(num_layers=8, dim_hidden=96, dim_ffn=192, num_heads=4, dim_squeeze=8, encoder_kernel_size=5, kernel_size=(5, 3), conv_groups=(8, 8),
             norms=("LN", "LN", "GN", "LN", "LN", "LN"), full_share=0, attention="ret(2)", decay=(4, 5, 9, 10), rope=False)


def authors_class(code: Path = CODE):
    """The class `OnlineSpatialNet` of the downloaded files. They import each other as `models.arch...`, so their folder has to be on the path."""
    code = Path(code).resolve()
    if not (code / "models/arch/OnlineSpatialNet.py").exists():
        raise FileNotFoundError(f"no code of online SpatialNet in {code}: run scripts/fetch_spatialnet.py")
    if str(code) not in sys.path:
        sys.path.append(str(code))
    module = importlib.import_module("models.arch.OnlineSpatialNet")
    if module.Mamba is None:  # without the package mamba_ssm, which only another variant needs, their check `isinstance(..., Mamba)` fails
        module.Mamba = type("Mamba", (), {})
    return module.OnlineSpatialNet


class SpatialNet(nn.Module):
    """(batch, samples) reverberant -> (batch, samples), like `MaskCRN.enhance`.

    precision: a type for the network's layers on the GPU, such as torch.bfloat16 (the STFT stays in float32). None: float32 throughout.
    compiled: every layer through torch.compile, as the authors advise. More speed after a slow start, same result up to rounding.
    lean: keep only the input of every layer and compute the rest again on the way back. Less memory, more time, same result."""

    def __init__(self, code: Path = CODE, precision: torch.dtype | None = None, compiled: bool = False, lean: bool = False, **sizes):
        super().__init__()
        self.sizes, self.precision = PAPER | sizes, precision
        # lists, because the authors' code tests the type of `decay`
        self.net = authors_class(code)(dim_input=2, dim_output=2, num_freqs=N_FFT // 2 + 1, **{k: list(v) if isinstance(v, tuple) else v for k, v in self.sizes.items()})
        for layer in self.net.layers:
            if compiled:
                layer.forward = torch.compile(layer.forward)
            if lean:
                layer.forward = functools.partial(checkpoint, layer.forward, use_reentrant=False)

    def enhance(self, x: torch.Tensor) -> torch.Tensor:
        window = torch.hann_window(N_FFT, device=x.device, dtype=x.dtype)
        spec = torch.stft(x, N_FFT, HOP, window=window, return_complex=True)  # (batch, bins, frames)
        with torch.autocast(x.device.type, dtype=self.precision, enabled=self.precision is not None):
            out = self.net(torch.view_as_real(spec))
        return torch.istft(torch.view_as_complex(out.to(x.dtype).contiguous()), N_FFT, HOP, window=window, length=x.shape[-1])

    forward = enhance


def save_spatialnet(model: SpatialNet, path, **extra) -> None:
    torch.save({"sizes": model.sizes, "state_dict": model.state_dict(), **extra}, path)


def load_spatialnet(path, device: str = "cpu", code: Path = CODE) -> SpatialNet:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = SpatialNet(code, **ckpt["sizes"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
