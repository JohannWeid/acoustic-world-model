"""Audio helpers: reverberating speech, the dereverberation target, band limiting, SI-SDR."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt


def band_limit(x: np.ndarray, fs: int, f_hi: float) -> np.ndarray:
    """Zero-phase low-pass. The solver only models frequencies up to `Room.valid_bandwidth`."""
    sos = butter(8, f_hi, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def direct_index(h: np.ndarray, arrival: int | None = None, search: int = 5) -> int:
    """Index of the direct sound in a RIR.

    arrival: the sample at which the direct sound arrives by the geometry (rounded down), known for
        simulated RIRs. The result is then the largest |h| in the `search` samples after it: the low-pass
        filter and the 2D wave equation put the solver's peak 0.2 to 3.4 samples after the geometric
        arrival at 16 kHz.
    Without `arrival` (measured RIRs, whose geometry is unknown) it is the largest peak in the first
    quarter. In the simulated 2D rooms that rule takes a later reflection for the direct sound in about a
    quarter of the RIRs: reflections from walls that reflect fully arrive together and add up."""
    h = np.abs(np.asarray(h))
    if arrival is None:
        return int(np.argmax(h[: max(1, len(h) // 4)]))
    return int(arrival) + int(np.argmax(h[int(arrival) : int(arrival) + search + 1]))


def align_rir(h: np.ndarray, start: int | None = None) -> np.ndarray:
    """Cut the travel time: the direct sound (index `start`, default `direct_index(h)`) moves to index 0,
    so that reverberated and clean signals line up in time."""
    return h[direct_index(h) if start is None else start :]


def reverberate(clean: np.ndarray, rir: np.ndarray, start: int | None = None) -> np.ndarray:
    """Clean signal filtered through the (aligned) RIR, same length as the input."""
    return fftconvolve(clean, align_rir(rir, start))[: len(clean)]


def early_target(clean: np.ndarray, rir: np.ndarray, fs: int, early_ms: float = 50.0, start: int | None = None) -> np.ndarray:
    """What a dereverberation model should output: the clean signal through the direct path
    and the early reflections only (first `early_ms` after the direct sound at index `start`)."""
    h = align_rir(rir, start)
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


def si_sdr_windows(estimate: np.ndarray, reference: np.ndarray, window: int, quiet_db: float = 20.0) -> np.ndarray:
    """SI-SDR in consecutive windows of `window` samples. NaN where the reference is more than `quiet_db` below
    its mean power over the whole signal (pauses): the ratio means nothing there."""
    n = len(reference) // window
    e, r = (s[: n * window].reshape(n, window) for s in (estimate, reference))
    speech = np.mean(r**2, axis=1) > 10 ** (-quiet_db / 10) * np.mean(r**2)
    return np.array([si_sdr(a, b) if keep else np.nan for a, b, keep in zip(e, r, speech)])
