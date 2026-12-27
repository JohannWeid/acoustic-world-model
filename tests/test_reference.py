"""The target estimated from the direct sound, and the checks before scoring (step 2.12)."""
import numpy as np
import pytest
from scipy.signal import fftconvolve

from awm.audio import si_sdr
from awm.reference import _both_sides, delays, early_target, high_pass, quietest
from synthetic import FS, decaying_rir, syllables


def test_the_early_part_of_a_known_room_is_found():
    d, h = syllables(seconds=8), decaying_rir(rt60=0.5, seed=1)
    at = int(np.argmax(np.abs(h)))
    h = np.r_[h[at:], np.zeros(at)] / h[at]
    early = h * (np.arange(len(h)) < 0.05 * FS)
    x, y = (fftconvolve(d, q)[: len(d)] for q in (h, early))
    e = early_target(x, d)
    middle = slice(FS, 7 * FS)
    assert si_sdr(e[middle], y[middle]) > si_sdr(x[middle], y[middle]) + 8
    assert si_sdr(e[middle], y[middle]) > si_sdr(d[middle], y[middle]) + 8


def test_normal_equations_are_those_of_weighted_least_squares():
    """The shifted sums against a direct solution: with all taps kept, a room of one frame's gain changes gives that gain back."""
    rng = np.random.default_rng(3)
    d = rng.standard_normal(2 * FS)
    assert si_sdr(early_target(-0.7 * d, d, regularisation=1e-9), d) > 60
    late = np.r_[np.zeros(3 * 128), d[: -3 * 128]]  # three frames later
    assert si_sdr(early_target(d + 0.5 * late, d, regularisation=1e-9, taps=8, keep=8)[2000:-2000], (d + 0.5 * late)[2000:-2000]) > 25


def test_two_sided_window():
    s = np.zeros((9, 1))
    s[4] = 1
    assert np.allclose(_both_sides(s, 0.5)[:, 0], 0.5 ** np.abs(np.arange(9) - 4))


@pytest.mark.parametrize("late", [0, 80, -33])
def test_delay_of_the_direct_sound(late):
    d, h = syllables(seconds=6), decaying_rir(rt60=0.4, seed=2, f_hi=None)
    at = int(np.argmax(np.abs(h)))
    x = fftconvolve(d, h)[at : at + len(d)]
    assert np.median(delays(x, np.roll(d, -late), FS)) == pytest.approx(late / FS, abs=1 / FS)


def test_quietest_frames_and_high_pass():
    speech = syllables(seconds=6) * (np.arange(6 * FS) % (2 * FS) < 1.5 * FS)
    noise = np.random.default_rng(0).standard_normal(len(speech))
    noise *= np.sqrt(np.mean(speech**2)) / noise.std() * 10 ** (-20 / 20)
    assert quietest(speech + noise, FS) == pytest.approx(-20, abs=1)
    t = np.arange(2 * FS) / FS
    level = lambda f: 20 * np.log10(np.std(high_pass(np.sin(2 * np.pi * f * t), FS)[FS:]) * np.sqrt(2))
    assert level(25) < -45 and level(100) == pytest.approx(-3, abs=0.1) and level(300) == pytest.approx(0, abs=0.1)
