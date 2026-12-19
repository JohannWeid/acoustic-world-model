"""Audio helpers: reverberating speech, the dereverberation target, band limiting, SI-SDR."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt


def band_limit(x: np.ndarray, fs: int, f_hi: float) -> np.ndarray:
    """Zero-phase low-pass. The solver only models frequencies up to `Room.valid_bandwidth`."""
    sos = butter(8, f_hi, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def align_rir(h: np.ndarray) -> np.ndarray:
    """Cut the travel time: the direct path (largest peak in the first part) moves to index 0,
    so that reverberated and clean signals line up in time."""
    head = max(1, len(h) // 4)
    start = int(np.argmax(np.abs(h[:head])))
    return h[start:]


def reverberate(clean: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Clean signal filtered through the (aligned) RIR, same length as the input."""
    return fftconvolve(clean, align_rir(rir))[: len(clean)]


def early_target(clean: np.ndarray, rir: np.ndarray, fs: int, early_ms: float = 50.0) -> np.ndarray:
    """What a dereverberation model should output: the clean signal through the direct path
    and the early reflections only (first `early_ms` after the direct sound)."""
    h = align_rir(rir)
    h_early = h[: max(1, int(early_ms * 1e-3 * fs))]
    return fftconvolve(clean, h_early)[: len(clean)]


def si_sdr(estimate: np.ndarray, reference: np.ndarray, eps: float = 1e-12) -> float:
    """Scale-invariant signal-to-distortion ratio in dB (higher is better)."""
    estimate = estimate - estimate.mean()
    reference = reference - reference.mean()
    alpha = np.dot(estimate, reference) / (np.dot(reference, reference) + eps)
    target = alpha * reference
    noise = estimate - target
    return float(10 * np.log10((np.dot(target, target) + eps) / (np.dot(noise, noise) + eps)))
