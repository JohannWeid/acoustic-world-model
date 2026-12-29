"""Training on long recordings (milestone 2.7): does a network learn to use the past if training shows it one?

Both ways to train see the same recordings, several pieces of `piece` samples of running speech of one speaker in one
room, and the same loss, the SI-SDR of every piece. They differ in one thing:

- long: the network runs through the whole recording and can use everything it has heard,
- control (`forget`): its state is reset at every piece, as in the training of step 2.3.

Generating long recordings on the CPU would hold up a GPU, so the workers only read speech and the
convolution runs on the training device (`Reverberator`).

Needs PyTorch: pip install -e ".[ml]".
"""
from __future__ import annotations

import copy
import os
import time
from pathlib import Path

import numpy as np
import torch

from .audio import align_rir, si_sdr_windows
from .models import MaskCRN, si_sdr_loss
from .speech import ReverbSpeechDataset


class DryRecordings:
    """Map-style dataset of `ReverbSpeechDataset.dry` items: (clean speech, index of the RIR)."""

    def __init__(self, data: ReverbSpeechDataset, seconds: float):
        self.data, self.context = data, seconds - data.crop / data.fs

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int):
        return self.data.dry(i, self.context)


class Reverberator:
    """Batches of `DryRecordings` -> (reverberant, target), what `ReverbSpeechDataset.recording` gives for the same items
    up to float32 rounding."""

    def __init__(self, data: ReverbSpeechDataset, device="cpu"):
        rirs, self.lead = data.rirs, data.rirs.rirs.shape[1]
        aligned = np.zeros(rirs.rirs.shape, dtype=np.float32)
        for i, h in enumerate(rirs.rirs):
            h = align_rir(h, rirs.direct_sound(i))
            aligned[i, : len(h)] = h
        self.rirs = torch.tensor(aligned, device=device)
        self.early = max(1, int(data.early_ms * 1e-3 * data.fs))
        self.crop, self.level = data.crop, data.level

    def __call__(self, dry: torch.Tensor, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # A circular convolution as long as the speech wraps only into the first `lead` samples, which are cut off.
        n = dry.shape[-1]
        h = self.rirs[index.to(self.rirs.device)]
        spec = torch.fft.rfft(dry.to(h.device), n)
        x = torch.fft.irfft(spec * torch.fft.rfft(h, n), n)[:, self.lead :]
        y = torch.fft.irfft(spec * torch.fft.rfft(h[:, : self.early], n), n)[:, self.lead :]
        g = self.level / (x[:, -self.crop :].square().mean(-1, keepdim=True).sqrt() + 1e-12)
        return g * x, g * y


def enhance(model: MaskCRN, x: torch.Tensor, piece: int, forget: bool) -> torch.Tensor:
    """(batch, samples) -> (batch, samples), in one go or with a fresh state for every piece."""
    if not forget:
        return model.enhance(x)
    return model.enhance(x.reshape(-1, piece)).reshape(x.shape)


def piece_loss(estimate: torch.Tensor, target: torch.Tensor, piece: int) -> torch.Tensor:
    """Negative SI-SDR of every piece, averaged."""
    return si_sdr_loss(estimate.reshape(-1, piece), target.reshape(-1, piece))


@torch.no_grad()
def validate(model: MaskCRN, x: torch.Tensor, y: torch.Tensor, piece: int, batch: int = 4) -> list[float]:
    """SI-SDR gain over the input per piece, averaged over the recordings. The network always runs through the whole
    recording, however it was trained: that is how it is used."""
    model.eval()
    device = next(model.parameters()).device
    est = torch.cat([model.enhance(x[i : i + batch].to(device)).cpu() for i in range(0, len(x), batch)]).double().numpy()
    model.train()
    gains = [si_sdr_windows(e, r, piece) - si_sdr_windows(n, r, piece)
             for e, n, r in zip(est, x.double().numpy(), y.double().numpy())]
    return np.nanmean(gains, axis=0).tolist()


def cosine(step: int, steps: int, lr: float) -> float:
    return float(0.5 * lr * (1 + np.cos(np.pi * step / steps)))


def _save(state: dict, path: Path) -> None:
    """Never leaves half a file behind, whenever the session ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save(state, partial)
    os.replace(partial, path)


def train(
    model: MaskCRN,
    recordings: DryRecordings,
    reverb: Reverberator,
    val: tuple[torch.Tensor, torch.Tensor],
    epochs: range,
    per_epoch: int,
    forget: bool,
    state_file: Path,
    optimizer_state: dict | None = None,
    batch: int = 4,
    lr: float = 1e-3,
    decay: bool = True,
    workers: int = 0,
    report=print,
    clip: float = 5.0,
    fall: range | None = None,
    val_batch: int | None = None,
) -> dict:
    """Train on the recordings epochs.start * per_epoch ... epochs.stop * per_epoch, one block per epoch.

    decay: the learning rate falls from `lr` to 0 along a cosine over these epochs, or over the epochs `fall` of which these are a part; otherwise it stays.
    state_file: written after every epoch. If it exists, training goes on from there. On a CPU the result is the same as without
        the interruption (tests/test_long_training.py); a GPU adds its own rounding from run to run.
    Returns the last state: "model" and "optimizer" after the last epoch, "best_model" by validation, "history"."""
    device, piece = next(model.parameters()).device, reverb.crop
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if optimizer_state is not None:
        opt.load_state_dict(copy.deepcopy(optimizer_state))  # or two branches from one start would share the moments
    state = {"epoch": epochs.start, "history": [], "best": -np.inf}
    if state_file.exists():
        state = torch.load(state_file, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        report(f"goes on after epoch {state['epoch']}")
    if state["epoch"] >= epochs.stop:
        return state

    first = state["epoch"] * per_epoch
    loader = torch.utils.data.DataLoader(
        recordings, batch_size=batch, sampler=range(first, epochs.stop * per_epoch), num_workers=workers, drop_last=True)
    per_epoch_steps = per_epoch // batch
    if per_epoch % batch:
        raise ValueError("an epoch must be a whole number of batches")
    fall = epochs if fall is None else fall
    before, fall_steps = (epochs.start - fall.start) * per_epoch_steps, len(fall) * per_epoch_steps
    model.train()
    losses, t0 = [], time.time()
    for step, (dry, index) in enumerate(loader, start=(state["epoch"] - epochs.start) * per_epoch_steps):
        for group in opt.param_groups:
            group["lr"] = cosine(before + step, fall_steps, lr) if decay else lr
        x, y = reverb(dry, index)
        loss = piece_loss(enhance(model, x, piece, forget), y, piece)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        losses.append(loss.detach())
        if (step + 1) % per_epoch_steps:
            continue
        train_score = -float(torch.stack(losses).mean())  # waits for the GPU, so the time below is right
        if not np.isfinite(train_score):  # before anything is saved
            raise FloatingPointError(f"the loss broke down in epoch {epochs.start + (step + 1) // per_epoch_steps}")
        gains = validate(model, *val, piece, val_batch or batch)
        score, seconds = float(np.mean(gains)), time.time() - t0
        epoch = epochs.start + (step + 1) // per_epoch_steps
        state["history"].append({"epoch": epoch, "train_si_sdr": train_score, "val_gain": score,
                                 "val_gain_per_piece": gains, "lr": opt.param_groups[0]["lr"], "seconds": seconds})
        better = score > state["best"]
        if better:
            state["best"], state["best_epoch"] = score, epoch
            state["best_model"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        state |= {"epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict()}
        _save(state, state_file)
        report(f"epoch {epoch}: train {train_score:.2f} dB, validation gain {score:+.2f} dB (first piece {gains[0]:+.2f}, "
               f"last {gains[-1]:+.2f}), {seconds:.0f} s" + (", best so far" if better else ""))
        losses, t0 = [], time.time()
    return state
