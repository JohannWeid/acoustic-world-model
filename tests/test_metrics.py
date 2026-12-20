import numpy as np
import pystoi
from scipy.signal import butter, sosfiltfilt

from awm.audio import band_limit
from awm.metrics import stoi
from synthetic import F_HI, FS, syllables


def test_stoi_with_all_bands_equals_pystoi():
    x = syllables()
    y = x + 0.3 * np.random.default_rng(1).standard_normal(len(x))
    assert abs(stoi(x, y, FS, f_max=1e9) - pystoi.stoi(x, y, FS)) < 1e-9
    assert abs(stoi(x, y, FS) - pystoi.stoi(x, y, FS)) < 1e-12


def test_identical_signals_score_one():
    x = band_limit(syllables(), FS, F_HI)
    assert stoi(x, x, FS, f_max=F_HI) > 0.999


def test_band_limited_stoi_ignores_what_lies_above_the_band():
    # Noise above 2 kHz damages the standard score but not the score below the solver band.
    x = band_limit(syllables(), FS, F_HI)
    sos = butter(8, 2000, btype="high", fs=FS, output="sos")
    hiss = sosfiltfilt(sos, np.random.default_rng(2).standard_normal(len(x)))
    y = x + 2 * np.std(x) * hiss / np.std(hiss)
    assert stoi(x, y, FS, f_max=F_HI) > 0.99
    assert stoi(x, y, FS) < 0.9


def test_more_noise_gives_lower_band_limited_stoi():
    x = band_limit(syllables(), FS, F_HI)
    noise = band_limit(np.random.default_rng(3).standard_normal(len(x)), FS, F_HI)
    scores = [stoi(x, x + a * np.std(x) * noise / np.std(noise), FS, f_max=F_HI) for a in (0.1, 0.5, 2.0)]
    assert scores[0] > scores[1] > scores[2]
