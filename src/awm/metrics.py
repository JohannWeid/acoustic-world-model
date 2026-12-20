from __future__ import annotations

import numpy as np


def schroeder_rt60(h: np.ndarray, fs: int, lo_db: float = -5.0, hi_db: float = -25.0) -> float:
    """Decay time from a room impulse response: backward-integrated energy decay curve,
    line fit between `lo_db` and `hi_db`, extrapolated to -60 dB."""
    edc = np.cumsum(h[::-1] ** 2)[::-1]
    edc_db = 10 * np.log10(edc / edc[0] + 1e-30)
    idx = np.where((edc_db <= lo_db) & (edc_db >= hi_db))[0]
    if len(idx) < 10:
        return float("nan")
    slope, _ = np.polyfit(idx / fs, edc_db[idx], 1)
    return -60.0 / slope


def stoi(clean: np.ndarray, estimate: np.ndarray, fs: int, f_max: float | None = None) -> float:
    """Short-time objective intelligibility (Taal et al. 2011), computed as in `pystoi`.

    Standard STOI averages 15 one-third octave bands from 150 Hz to about 4.3 kHz. With `f_max`,
    only the bands whose upper edge is at or below `f_max` count. On speech limited to the solver
    band (about 1.1 kHz at 16 kHz) the upper bands hold only filter leakage and rounding noise, so
    `f_max` = `Room.valid_bandwidth` keeps the 9 bands below 1.07 kHz. That variant is not standard
    STOI; its values cannot be compared with published STOI numbers.
    """
    import importlib

    import pystoi

    if f_max is None:
        return float(pystoi.stoi(clean, estimate, fs))
    st = importlib.import_module("pystoi.stoi")  # the module (pystoi.stoi is the function)
    utils = importlib.import_module("pystoi.utils")

    x, y = np.asarray(clean, dtype=float), np.asarray(estimate, dtype=float)
    if fs != st.FS:
        x, y = utils.resample_oct(x, st.FS, fs), utils.resample_oct(y, st.FS, fs)
    x, y = utils.remove_silent_frames(x, y, st.DYN_RANGE, st.N_FRAME, st.N_FRAME // 2)
    x_spec = utils.stft(x, st.N_FRAME, st.NFFT, overlap=2).T
    y_spec = utils.stft(y, st.N_FRAME, st.NFFT, overlap=2).T
    if x_spec.shape[-1] < st.N:
        return float("nan")
    obm, cf = utils.thirdoct(st.FS, st.NFFT, st.NUMBAND, st.MINFREQ)
    obm = obm[cf * 2 ** (1 / 6) <= f_max]
    if len(obm) == 0:
        raise ValueError(f"no STOI band lies below {f_max} Hz")
    x_tob = np.sqrt(obm @ np.abs(x_spec) ** 2)
    y_tob = np.sqrt(obm @ np.abs(y_spec) ** 2)
    xs = np.array([x_tob[:, m - st.N : m] for m in range(st.N, x_tob.shape[1] + 1)])
    ys = np.array([y_tob[:, m - st.N : m] for m in range(st.N, x_tob.shape[1] + 1)])
    # Normalise, clip at BETA dB signal-to-distortion, correlate (Taal et al. 2011, eq. 3-6)
    ys = ys * np.linalg.norm(xs, axis=2, keepdims=True) / (np.linalg.norm(ys, axis=2, keepdims=True) + utils.EPS)
    ys = np.minimum(ys, xs * (1 + 10 ** (-st.BETA / 20)))
    ys = ys - ys.mean(axis=2, keepdims=True)
    xs = xs - xs.mean(axis=2, keepdims=True)
    ys /= np.linalg.norm(ys, axis=2, keepdims=True) + utils.EPS
    xs /= np.linalg.norm(xs, axis=2, keepdims=True) + utils.EPS
    return float(np.sum(xs * ys) / (xs.shape[0] * xs.shape[1]))
