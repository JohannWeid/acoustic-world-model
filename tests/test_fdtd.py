import numpy as np
import pytest

from awm.fdtd import Room, room_impulse_response, simulate
from awm.metrics import schroeder_rt60


def first_peak_time(trace, fs):
    return np.argmax(np.abs(trace)) / fs


def test_cfl_is_at_stability_limit():
    room = Room()
    assert room.lam <= 1 / np.sqrt(2) + 1e-12


def test_arrival_time_difference_matches_speed_of_sound():
    # Two receivers on a line from the source, before any wall reflection arrives.
    room = Room(width=8.0, height=8.0, rt60=0.3)
    src = (4.0, 4.0)
    r1, r2 = (5.0, 4.0), (6.0, 4.0)  # 1 m and 2 m away
    out = simulate(room, src, [r1, r2], n_steps=int(0.02 * room.fs))
    dt = first_peak_time(out[1], room.fs) - first_peak_time(out[0], room.fs)
    expected = 1.0 / room.c
    # The grid is coarse (cell ~3 cm), so allow about 2 samples of error.
    assert abs(dt - expected) < 2.5 / room.fs


def test_shorter_rt60_makes_the_room_decay_faster():
    long_, short = Room(rt60=0.8), Room(rt60=0.2)
    n = int(0.3 * long_.fs)
    _, e_long = simulate(long_, (2, 2), [(3, 2)], n, return_energy=True)
    _, e_short = simulate(short, (2, 2), [(3, 2)], n, return_energy=True)
    assert e_short[-1] < 0.5 * e_long[-1]


@pytest.mark.parametrize("target", [0.2, 0.5, 0.9])
def test_measured_rt60_matches_the_target(target):
    room = Room(rt60=target)
    h = room_impulse_response(room, (1.2, 1.5), (3.7, 2.6), duration=1.5)
    assert abs(schroeder_rt60(h, room.fs) - target) < 0.1 * target


def test_rigid_room_does_not_blow_up():
    room = Room(rt60=None)
    _, e = simulate(room, (2, 2), [(3, 2)], int(0.3 * room.fs), return_energy=True)
    assert np.all(np.isfinite(e))
    assert e[-1] < 10 * e.max()


def test_reciprocity():
    # Swapping source and microphone gives the same impulse response.
    room = Room(rt60=0.5)
    a, b = (1.2, 1.5), (3.7, 2.6)
    h_ab = room_impulse_response(room, a, b, duration=0.1)
    h_ba = room_impulse_response(room, b, a, duration=0.1)
    # The grid snaps positions to cells, so compare the normalised correlation.
    corr = np.dot(h_ab, h_ba) / (np.linalg.norm(h_ab) * np.linalg.norm(h_ba))
    assert corr > 0.99
