"""Rigid walls and obstacles in the solver (milestone 3.0): discrete energy is conserved without
damping, a rigid wall reflects like a mirror source of the same sign, a soft wall like one of the
opposite sign, and an obstacle shadows what lies behind it."""
from functools import lru_cache

import numpy as np
import pytest

from awm.fdtd import Room, box_mask, damping_value, energy, simulate, step


def bump(room, x, y, width=0.15):
    """Smooth initial pressure: a Gaussian bump at (x, y) metres, starting at rest."""
    ny, nx = room.shape
    yy, xx = np.mgrid[0:ny, 0:nx] * room.dx
    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * width**2))


def run_energy(room, obstacles, n_steps):
    air = None if obstacles is None else (~obstacles).astype(float)
    p = bump(room, 1.2, 1.0)
    if air is not None:
        p = p * air
    p_prev = p.copy()
    s, lam2 = damping_value(room), room.lam**2
    e = []
    for _ in range(n_steps):
        p_next = step(p, p_prev, s, lam2, air, room.wall)
        e.append(energy(p_next, p, lam2, air, room.wall))
        p_prev, p = p, p_next
    return np.array(e)


OBSTACLES = [(2.0, 0.5, 2.3, 2.5), (0.6, 2.2, 1.6, 2.4)]


@pytest.mark.parametrize("wall", ["rigid", "soft"])
def test_energy_is_conserved_without_damping(wall):
    room = Room(width=3.0, height=3.0, rt60=None, wall=wall)
    e = run_energy(room, box_mask(room, OBSTACLES), 3000)
    assert e.min() > 0
    assert np.max(np.abs(e / e[0] - 1)) < 1e-9


def test_energy_falls_with_damping():
    room = Room(width=3.0, height=3.0, rt60=0.3, wall="rigid")
    e = run_energy(room, box_mask(room, OBSTACLES), 2000)
    assert np.all(np.diff(e) <= 1e-12 * e[0])
    expected = np.exp(-2 * damping_value(room) * 2000)  # energy goes as amplitude squared
    assert e[-1] / e[0] == pytest.approx(expected, rel=0.25)


def test_empty_mask_changes_nothing():
    room = Room(width=2.0, height=1.5, rt60=0.4)
    a = simulate(room, (0.5, 0.5), [(1.5, 1.0)], 800)
    b = simulate(room, (0.5, 0.5), [(1.5, 1.0)], 800, obstacles=np.zeros(room.shape, bool))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * np.abs(a).max())


@lru_cache(maxsize=1)
def reference_at_3m():
    """Free-field pulse 3 m from the source, before any wall reflection arrives."""
    room = Room(width=8.0, height=8.0, rt60=None, wall="rigid")
    return simulate(room, (4.0, 4.0), [(7.0, 4.0)], 300)[0]


def best_lag(trace, ref, max_lag=3):
    """Correlation of the trace with the reference pulse at the lag (in samples) where it is largest
    in magnitude, and that lag."""
    k = int(np.argmax(np.abs(ref)))
    r = ref[k - 40 : k + 40]
    corr = {
        lag: np.dot(trace[k - 40 + lag : k + 40 + lag], r)
        / (np.linalg.norm(trace[k - 40 + lag : k + 40 + lag]) * np.linalg.norm(r))
        for lag in range(-max_lag, max_lag + 1)
    }
    lag = max(corr, key=lambda m: abs(corr[m]))
    return corr[lag], lag


@pytest.mark.parametrize(
    "wall, obstacle, sign",
    [
        ("rigid", True, 1.0),  # reflection from a rigid obstacle: same sign as the incident pulse
        ("rigid", False, 1.0),  # from a rigid outer wall
        ("soft", False, -1.0),  # from a soft (p = 0) outer wall: sign flipped
    ],
)
def test_reflection_is_a_mirror_source(wall, obstacle, sign):
    """Source and receiver 1 m apart on a line normal to a wall, receiver 1 m from it: the reflection
    travels 3 m and must look like the free-field pulse at 3 m, times +1 (rigid) or -1 (soft).
    A rigid boundary acts half a cell beyond the last air cell (the mirror lies between the air cell
    and the solid one), so its reflection travels one cell further: dx / (c dt) = sqrt(2) samples."""
    room = Room(width=6.0, height=6.0, rt60=None, wall=wall)
    if obstacle:  # a thick wall whose face is at x = 4 m; source at 2 m, receiver at 3 m
        mask = box_mask(room, [(4.0 + room.dx, 1.0, 4.5, 5.0)])  # first solid cell one cell beyond 4 m
        src, rcv = (2.0, 3.0), (3.0, 3.0)
    else:  # the outer wall at x = 0
        mask = None
        src, rcv = (1.0, 3.0), (2.0, 3.0)
    trace = simulate(room, src, [rcv], 300, obstacles=mask)[0]
    ref = reference_at_3m()
    corr, lag = best_lag(trace, ref)
    assert sign * corr > 0.99
    assert abs(lag - (np.sqrt(2) if wall == "rigid" else 0.0)) <= 1.0
    k = int(np.argmax(np.abs(ref)))
    assert np.abs(trace[k - 40 : k + 40]).max() / np.abs(ref).max() == pytest.approx(1.0, abs=0.1)


def test_obstacle_casts_a_shadow():
    room = Room(width=6.0, height=6.0, rt60=None, wall="rigid")
    mask = box_mask(room, [(2.8, 1.5, 3.2, 4.5)])  # 3 m long, between source and receiver
    open_ = simulate(room, (1.5, 3.0), [(4.5, 3.0)], 250)[0]
    shadow = simulate(room, (1.5, 3.0), [(4.5, 3.0)], 250, obstacles=mask)[0]
    assert np.abs(shadow).max() < 0.5 * np.abs(open_).max()
    first = lambda x: int(np.argmax(np.abs(x) > 0.2 * np.abs(open_).max()))  # noqa: E731
    assert first(shadow) > first(open_) or np.abs(shadow).max() < 0.2 * np.abs(open_).max()


def test_source_inside_an_obstacle_is_refused():
    room = Room(width=2.0, height=2.0)
    with pytest.raises(ValueError):
        simulate(room, (1.0, 1.0), [(0.5, 0.5)], 10, obstacles=box_mask(room, [(0.9, 0.9, 1.1, 1.1)]))
