"""The walking speaker (step 2.10) against things that are known: a source that moves in the solver, fixed positions, diffuse fields, Doppler."""
import numpy as np
import pytest
from scipy.special import j0

from awm.audio import band_limit, si_sdr
from awm.fdtd import Room, damping_map, step
from awm.metrics import band_rt60
from awm.walking import WalkingRoom, along_path, delayed, plane_waves, sample_path
from synthetic import FS, syllables

ROOM = Room(width=3.4, height=3.1, fs=FS, rt60=0.3)
MIC = (0.8, 0.9)
PATH = np.array([[2.7, 0.8], [1.5, 2.4]])  # 2 m


@pytest.fixture(scope="module")
def walking():
    return WalkingRoom(ROOM, MIC, PATH, np.random.default_rng(0), duration=0.5)


def test_paths_keep_their_distances_and_length():
    rng = np.random.default_rng(1)
    for _ in range(50):
        a, b = sample_path(rng, ROOM, MIC)
        assert np.hypot(*(b - a)) == pytest.approx(2.0)
        points = a + np.linspace(0, 1, 101)[:, None] * (b - a)
        assert np.all(points >= 0.5) and np.all(points <= np.array([ROOM.width, ROOM.height]) - 0.5)
        assert np.min(np.hypot(*(points - MIC).T)) >= 0.5


def test_walking_back_and_forth():
    t = np.linspace(-3, 20, 5000)
    u = along_path(t, 0.7, 1.4, True, 2.0)
    assert u.min() >= 0 and u.max() <= 2.0
    assert np.median(np.abs(np.gradient(u, t))) == pytest.approx(0.7)
    assert np.interp(0, t, u) == pytest.approx(1.4, abs=1e-3)
    assert along_path(np.array([0.1]), 0.7, 1.4, True, 2.0) == pytest.approx(1.47)
    assert along_path(np.array([0.1]), 0.7, 1.4, False, 2.0) == pytest.approx(1.33)
    assert np.all(along_path(t, 0.0, 1.4, False, 2.0) == pytest.approx(1.4))


def test_a_walk_is_a_source_that_moves_in_the_solver(walking):
    """Below the crossover: put the speech into the grid where the walker is (shared between the four cells around), at 1 m/s."""
    x = band_limit(syllables(0.6), FS, 900.0)
    n, dx = len(x), ROOM.dx
    place = along_path(np.arange(n) / FS, 1.0, 0.3, True, 2.0)
    where = (PATH[0] + (PATH[1] - PATH[0]) * (place / 2.0)[:, None]) / dx
    corner = np.floor(where).astype(int)
    fx, fy = (where - corner).T
    s, lam2, p, p_prev = damping_map(ROOM), ROOM.lam**2, np.zeros(ROOM.shape), np.zeros(ROOM.shape)
    heard, mic = np.zeros(n), ROOM.to_cell(*MIC)
    for t in range(n):
        p_next = step(p, p_prev, s, lam2, None, ROOM.wall)
        col, row = corner[t]
        for i, a in ((0, 1 - fy[t]), (1, fy[t])):
            for j, b in ((0, 1 - fx[t]), (1, fx[t])):
                p_next[row + i, col + j] += a * b * x[t]
        p_prev, p = p, p_next
        heard[t] = p[mic]
    got = band_limit(walking.talk(x, [place])[0][0], FS, 900.0)
    cut = slice(0, n - 200)
    assert si_sdr(got[cut], band_limit(heard, FS, 900.0)[cut]) > 30
    fixed = band_limit(walking.talk(x, [np.full(n, 0.3)])[0][0], FS, 900.0)
    assert si_sdr(fixed[cut], band_limit(heard, FS, 900.0)[cut]) < 15  # walking 0.6 m does make a difference


def test_standing_still_is_one_impulse_response(walking):
    n, place = FS, 0.77
    click = np.zeros(n)
    click[100] = 1.0
    x = syllables(1.0)
    (h, h_early), = walking.talk(click, [np.full(n, place)])
    (y, target), = walking.talk(x, [np.full(n, place)])
    for heard, rir in ((y, h), (target, h_early)):
        want = np.convolve(x, rir)[100 : 100 + n]
        assert si_sdr(heard[2000:-2000], want[2000:-2000]) > 35
    direct = 100 + np.interp(place, walking.nodes, walking.arrival)
    assert abs(np.argmax(np.abs(h)) - direct) <= 1.5
    assert np.allclose(h[: walking.early], h_early[: walking.early], atol=0.02 * np.abs(h).max())
    assert np.sum(h_early[walking.early + 300 :] ** 2) < 1e-4 * np.sum(h**2)


def test_the_synthetic_part_continues_the_solver(walking):
    """Decay time and level just above the crossover against just below it, averaged over places on the path."""
    from scipy.signal import butter, sosfiltfilt

    n = int(0.6 * FS)
    click = np.zeros(n)
    click[100] = 1.0  # not at 0, where half of it would be cut off
    hs = [np.roll(h, -100) for h, _ in walking.talk(click, [np.full(n, u) for u in np.linspace(0, 2, 9)])]
    late = slice(int(0.03 * FS), int(0.2 * FS))
    level = {}
    for name, band in (("below", (600, 900)), ("above", (1500, 2250))):
        sos = butter(4, band, btype="band", fs=FS, output="sos")
        level[name] = np.mean([np.sum(sosfiltfilt(sos, h)[late] ** 2) for h in hs]) / (band[1] - band[0])
    assert abs(10 * np.log10(level["above"] / level["below"])) < 2.5
    sos = butter(4, (1500, 7000), btype="band", fs=FS, output="sos")
    e = np.mean([sosfiltfilt(sos, h) ** 2 for h in hs], axis=0)
    slope = np.polyfit(np.arange(800, 3200) / FS, 10 * np.log10(e[800:3200] + 1e-30), 1)[0]
    assert -60 / slope == pytest.approx(ROOM.rt60, rel=0.15)


def test_noise_is_correlated_like_a_diffuse_field():
    rng, n = np.random.default_rng(3), 4000
    f = np.linspace(1500, 6500, 500)
    for r in (0.01, 0.02, 0.04, 0.3):
        got = []
        for _ in range(12):
            tails, directions = plane_waves(rng.standard_normal(n), rng)
            turn = rng.uniform(0, 2 * np.pi)
            shift = directions @ (r * np.array([np.cos(turn), np.sin(turn)])) / 343.0 * FS
            here = tails.sum(axis=0)
            there = sum(delayed(h, np.full(n, s)) for h, s in zip(tails, shift))
            keep = lambda x: band_limit(x, FS, 6500.0) - band_limit(x, FS, 1500.0)
            got.append(np.corrcoef(keep(here)[100:-100], keep(there)[100:-100])[0, 1])
        assert np.mean(got) == pytest.approx(np.mean(j0(2 * np.pi * f * r / 343.0)), abs=0.06)


@pytest.mark.parametrize("speed", [1.0, -1.0])
def test_a_tone_from_a_speaker_coming_closer_is_higher(speed):
    t = np.arange(2 * FS) / FS
    x = np.sin(2 * np.pi * 3000.0 * t)
    y = delayed(x, (5.0 - speed * t) / 343.0 * FS)[4000:-4000]
    spectrum = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1 << 20))
    assert np.argmax(spectrum) * FS / (1 << 20) == pytest.approx(3000.0 / (1 - speed / 343.0), abs=0.3)
