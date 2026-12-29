"""Causal speech enhancement networks that other people trained and published (step 2.16), run frame by frame with ONNX Runtime.

- DPDFNet-8, Rika et al. 2025 (arXiv 2512.16420), https://github.com/ceva-ip/DPDFNet, Apache 2.0
- UL-UNAS, Rong et al. 2025 (arXiv 2503.00340), https://github.com/Xiaobin-Rong/ul-unas, MIT
- GTCRN, Rong et al. 2024 (ICASSP), https://github.com/Xiaobin-Rong/gtcrn, MIT

Only the weight files are theirs (scripts/fetch_published.py). The short-time Fourier transform around them follows the authors' inference code: their window, frames centred with
reflected edges, one frame of the spectrum in and one out, next to a state that goes from frame to frame.

A network is a function (frame, state) -> (frame, state) with frames of shape (bins, 2), real and imaginary part. So everything here is tested without the weight files.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FS = 16000


@dataclass(frozen=True)
class Spec:
    """What the authors' code does around the network."""

    file: str  # weight file
    n_fft: int
    window: np.ndarray
    late: int = 0  # samples by which the output comes later than the input; the authors cut them off
    example: tuple[str, str] | None = None  # (input, output) recordings of the authors

    @property
    def hop(self) -> int:
        return self.n_fft // 2


def hann(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)  # periodic, as torch.hann_window


def vorbis(n: int) -> np.ndarray:
    return np.sin(0.5 * np.pi * np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2)


SPECS = {
    "DPDFNet-8": Spec("dpdfnet8.onnx", 320, vorbis(320), late=2 * 320),
    "UL-UNAS": Spec("ulunas_stream_simple.onnx", 512, hann(512), example=("ulunas_noisy.wav", "ulunas_enhanced.wav")),
    "GTCRN": Spec("gtcrn_simple.onnx", 512, np.sqrt(hann(512)), example=("gtcrn_noisy.wav", "gtcrn_enhanced.wav")),
}


def stft(x: np.ndarray, spec: Spec) -> np.ndarray:
    """(samples,) -> complex (frames, bins)"""
    x = np.pad(x, spec.n_fft // 2, mode="reflect")
    return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, spec.n_fft)[:: spec.hop] * spec.window, axis=1)


def istft(frames: np.ndarray, spec: Spec) -> np.ndarray:
    parts = np.fft.irfft(frames, n=spec.n_fft, axis=1) * spec.window
    y, norm = (np.zeros(spec.hop * (len(parts) + 1)) for _ in range(2))
    for t, part in enumerate(parts):
        here = slice(t * spec.hop, t * spec.hop + spec.n_fft)
        y[here] += part
        norm[here] += spec.window**2
    edge = spec.n_fft // 2
    return (y / np.maximum(norm, 1e-11))[edge:-edge]


class Published:
    """A streaming network with the transform around it. `step(frame, state)` returns the output frame and the next state."""

    def __init__(self, step, start, spec: Spec, level: float = 1.0, shift: int = 0):
        self.step, self.start, self.spec = step, start, spec
        self.level = level  # factor to the level of the target, chosen on the validation rooms
        self.shift = shift  # samples by which the output is still late after the authors' own cut, found there too

    def frames(self, spectrum: np.ndarray, state=None):
        """Complex (frames, bins) -> the same shape, and the state after the last frame."""
        state, out = self.start if state is None else state, []
        for frame in spectrum:
            y, state = self.step(np.stack([frame.real, frame.imag], axis=-1).astype(np.float32), state)
            out.append(y[:, 0] + 1j * y[:, 1])
        return np.array(out), state

    def enhance(self, x: np.ndarray) -> np.ndarray:
        """(samples,) -> (samples,), level and delay corrected."""
        x = np.asarray(x, dtype=np.float64)
        cut = self.spec.late + self.shift
        spectrum = stft(np.pad(x, (0, max(cut, 0) + self.spec.n_fft)), self.spec)
        y = istft(self.frames(spectrum)[0], self.spec)
        y = y[cut:] if cut >= 0 else np.pad(y, (-cut, 0))
        return self.level * y[: len(x)]


def load(name: str, folder: str | Path = "data/published", **corrections) -> Published:
    """A network of `SPECS` on one thread of the CPU."""
    import onnxruntime as ort

    spec, options = SPECS[name], ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(Path(folder) / spec.file), sess_options=options, providers=["CPUExecutionProvider"])
    first, *caches = session.get_inputs()

    def step(frame, state):
        y, *state = session.run(None, {first.name: frame.reshape(first.shape), **{c.name: s for c, s in zip(caches, state)}})
        return y.reshape(frame.shape), state

    start = [np.zeros(c.shape, dtype=np.float32) for c in caches]
    meta = session.get_modelmeta().custom_metadata_map
    if "erb_norm_init" in meta:  # DPDFNet starts its running norms from stored values
        norms = np.concatenate([np.array(meta[k].split(","), dtype=np.float32) for k in ("erb_norm_init", "spec_norm_init")])
        start[0].reshape(-1)[: len(norms)] = norms
    return Published(step, start, spec, **corrections)


def lookahead(enhance, x: np.ndarray, hop: int) -> int:
    """How many samples the output waits for: the input is changed from one sample on, and the output is searched for the first difference. A window of n samples
    alone gives n (its own first sample needs its last one). The largest value over some places within one hop, the last one among them, where a frame just begins to see the change."""
    before, middle, found = enhance(x), len(x) // 2 // hop * hop, []
    for start in (middle + k for k in (0, hop // 4, hop // 2, 3 * hop // 4, hop - 8, hop - 4, hop - 2, hop - 1)):
        changed = x.copy()
        changed[start:] += np.sqrt(np.mean(x**2)) * np.where(np.arange(len(x) - start) % 2, 1.0, -1.0)
        differs = np.flatnonzero(enhance(changed) != before)
        found.append(start - differs[0] + 1 if len(differs) else 0)
    return int(max(found))


def delay(estimate: np.ndarray, target: np.ndarray, most: int = 1600) -> int:
    """Samples by which the estimate comes after the target: the highest peak of the cross-correlation within +- `most`."""
    n = 2 * max(len(estimate), len(target))
    c = np.fft.irfft(np.fft.rfft(estimate, n) * np.conj(np.fft.rfft(target, n)), n)
    lags = np.r_[0 : most + 1, -most:0]
    return int(lags[np.argmax(c[lags])])

