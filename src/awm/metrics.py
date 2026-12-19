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
