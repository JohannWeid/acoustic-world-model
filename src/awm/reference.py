"""The target of dereverberation in real recordings, where only the direct sound is known (step 2.12).

Everywhere else in this project the target is the direct sound with the first 50 ms after it, made from the impulse response. In a real recording there is no
impulse response. If the direct sound at the microphone is known, a filter from it to the recording can be fitted, band by band, and followed over
time; its first frames are the early part of the room. `scripts/check_reference.py` compares the result with the true target where that is known.

Also here: two checks of a recording that need no method, `delays` and `quietest`.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from awm.crn_numpy import HOP, istft, stft

__all__ = ["delays", "early_target", "high_pass", "quietest"]


def high_pass(x: np.ndarray, fs: int, cut: float = 100.0) -> np.ndarray:
    """Butterworth of 4th order against the rumble of rooms."""
    return sosfilt(butter(4, cut, "highpass", fs=fs, output="sos"), x)


def _both_sides(s: np.ndarray, forget: float) -> np.ndarray:
    """sum_u forget^|t-u| s[u] along the first axis."""
    return lfilter([1], [1, -forget], s, axis=0) + lfilter([1], [1, -forget], s[::-1], axis=0)[::-1] - s


def early_target(x: np.ndarray, direct: np.ndarray, fs: int = 16000, taps: int = 24, keep: int = 7, memory: float = 0.15,
                 regularisation: float = 1e-3, step: int = 8) -> np.ndarray:
    """What the first `keep` frames (0 to 48 ms) of the room make of the direct sound.

    In every band, with X and D the STFTs of recording and direct sound, the filter g at frame t minimises
        sum_u exp(-|t - u| / memory) |X[u] - sum_l g[l] D[u - l]|^2 + r |g|^2,
    l = 0 to `taps` - 1, r = `regularisation` times the mean diagonal of the normal equations. It is solved every `step` frames and faded linearly in between."""
    X, D = stft(x).T, stft(direct).T
    frames, bins = X.shape
    forget, at = np.exp(-HOP / fs / memory), np.arange(0, frames, step)
    late = lambda k: np.pad(D, ((k, 0), (0, 0)))[: len(D)]  # D[t - k]
    # The normal equations need sum_u w conj(D[u - l]) D[u - m]. That is the sum for lags 0 and m - l, taken l frames earlier, up to the frames
    # after the end that the shifted sum contains (`over`). So one recursion for each lag is enough instead of one for each pair.
    start = np.zeros((taps, bins))
    lags = np.stack([_both_sides(np.vstack([start, D.conj() * late(k)]), forget) for k in range(taps)])
    right = np.stack([_both_sides(late(k).conj() * X, forget)[at] for k in range(taps)], axis=-1)  # (time, band, l)
    left = np.zeros((len(at), bins, taps, taps), dtype=complex)
    for l in range(taps):
        for m in range(l, taps):
            u = np.arange(frames, frames + l)
            over = np.sum(D[u - l].conj() * D[u - m] * forget ** (u - frames)[:, None], axis=0)
            value = lags[m - l, at + taps - l] - over * forget ** (frames - at)[:, None]
            left[:, :, l, m], left[:, :, m, l] = value, value.conj()
    size = np.trace(left, axis1=2, axis2=3).real / taps
    left += (regularisation * size + 1e-20)[..., None, None] * np.eye(taps)
    g = np.linalg.solve(left, right[..., None])[..., 0]
    now, E = np.arange(frames), np.zeros_like(X)
    k = np.minimum(np.searchsorted(at, now, "right") - 1, len(at) - 1)
    after = np.minimum(k + 1, len(at) - 1)
    share = np.where(after > k, (now - at[k]) / step, 0.0)[:, None]
    for l in range(keep):
        E += ((1 - share) * g[k, :, l] + share * g[after, :, l]) * late(l)
    return istft(E.T, len(x))


def delays(x: np.ndarray, direct: np.ndarray, fs: int, reach: float = 0.02, band: tuple[float, float] = (200.0, 6000.0)) -> np.ndarray:
    """How much later than in `direct` its sound comes in the recording, in s, for every second with speech: the highest peak of the generalised
    cross-correlation (PHAT) within `reach` s. 0 if the direct sound is where it should be."""
    n, m, out = len(x) // fs, int(reach * fs), []
    a, b = x[: n * fs].reshape(n, fs), direct[: n * fs].reshape(n, fs)
    f = np.fft.rfftfreq(2 * fs, 1 / fs)
    for p, q in zip(a, b):
        if np.mean(q**2) < 1e-2 * np.mean(b**2):
            continue
        cross = np.fft.rfft(p, 2 * fs) * np.conj(np.fft.rfft(q, 2 * fs))
        size = np.abs(cross)
        cross = np.where((f >= band[0]) & (f <= band[1]), cross / (size + 1e-12 * size.max() + 1e-30), 0)
        c = np.fft.irfft(cross)
        out.append((np.argmax(np.r_[c[-m:], c[: m + 1]]) - m) / fs)
    return np.array(out)


def quietest(x: np.ndarray, fs: int, share: float = 2.0, frame: float = 0.05) -> float:
    """Level in dB, against the mean power, that only `share` % of the frames fall below: how quiet it gets when nobody speaks."""
    n = int(frame * fs)
    p = np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1)
    return float(10 * np.log10(np.percentile(p, share) / p.mean() + 1e-30))
