"""Classical dereverberation baselines for milestone 2.

- `wpe`: weighted prediction error (Nakatani et al. 2010), single channel, the `nara_wpe`
  implementation (Drude et al. 2018). Blind: it needs no room parameters.
- `late_reverb_subtraction`: spectral subtraction of the late reverberation (Lebart et al. 2001).
  It models the late part as an exponentially decaying copy of the past power spectrum and needs
  the RT60. Here it gets the true RT60 of the simulated room (an oracle), which flatters it.

Both should remove only what comes later than the `early_ms` kept in the target (`audio.early_target`).
For WPE that is the `delay` in frames: with 128-sample hops at 16 kHz, delay 6 = 48 ms. The library's
default of 3 frames (24 ms) also removes reflections the target keeps, which costs about 1.3 dB SI-SDR
on the validation rooms (docs/2-dereverberation.md).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft


def _fit_length(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def wpe(
    x: np.ndarray,
    n_fft: int = 512,
    hop: int = 128,
    taps: int = 40,
    delay: int = 6,
    iterations: int = 3,
) -> np.ndarray:
    """Single-channel WPE. `delay` frames are kept (early part), `taps` frames after them are
    predicted from the past and subtracted. Defaults: chosen on the validation rooms."""
    from nara_wpe.utils import istft as wpe_istft
    from nara_wpe.utils import stft as wpe_stft
    from nara_wpe.wpe import wpe as nara_wpe

    x = np.asarray(x, dtype=np.float64)
    Y = wpe_stft(x, size=n_fft, shift=hop)  # (frames, bins)
    Z = nara_wpe(Y.T[:, None, :], taps=taps, delay=delay, iterations=iterations)  # (bins, 1, frames)
    z = wpe_istft(Z[:, 0, :].T, size=n_fft, shift=hop)
    return _fit_length(z, len(x))


def late_reverb_subtraction(
    x: np.ndarray,
    fs: int,
    rt60: float,
    early_ms: float = 50.0,
    n_fft: int = 512,
    hop: int = 128,
    smoothing: float = 0.5,
    floor_db: float = -15.0,
) -> np.ndarray:
    """Lebart et al. (2001): late PSD(t) = exp(-2 delta T) * PSD(t - T), delta = 3 ln 10 / RT60,
    T = `early_ms` rounded to whole hops. Power spectral subtraction with a gain floor,
    the phase of the input is kept."""
    x = np.asarray(x, dtype=np.float64)
    _, _, X = stft(x, fs, nperseg=n_fft, noverlap=n_fft - hop)
    power = np.abs(X) ** 2
    psd = np.empty_like(power)  # recursive smoothing over time
    psd[:, 0] = power[:, 0]
    for t in range(1, power.shape[1]):
        psd[:, t] = smoothing * psd[:, t - 1] + (1 - smoothing) * power[:, t]

    shift = max(1, int(round(early_ms * 1e-3 * fs / hop)))
    delta = 3.0 * np.log(10.0) / rt60
    late = np.zeros_like(psd)
    late[:, shift:] = np.exp(-2.0 * delta * shift * hop / fs) * psd[:, :-shift]
    gain = np.sqrt(np.maximum(1.0 - late / (psd + 1e-20), 10 ** (floor_db / 10)))
    _, y = istft(gain * X, fs, nperseg=n_fft, noverlap=n_fft - hop)
    return _fit_length(y, len(x))
