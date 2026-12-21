import numpy as np
from scipy.signal import butter, sosfiltfilt

from awm.fdtd import Room, impulse_responses
from awm.rooms import RoomSpec, refine, room_rirs, sample_room_spec


def test_samples_respect_margins_and_ranges():
    rng = np.random.default_rng(0)
    for _ in range(50):
        spec = sample_room_spec(rng, n_mics=3)
        r = spec.room
        assert 0.2 <= r.rt60 <= 1.0
        for x, y in (spec.source, *spec.mics):
            assert 0.5 <= x <= r.width - 0.5 and 0.5 <= y <= r.height - 0.5
        for m in spec.mics:
            assert np.hypot(m[0] - spec.source[0], m[1] - spec.source[1]) >= 0.5


def test_sampling_is_reproducible():
    a = sample_room_spec(np.random.default_rng(5))
    b = sample_room_spec(np.random.default_rng(5))
    assert a == b


def test_one_simulation_gives_all_microphones():
    room = Room(rt60=0.3)
    h = impulse_responses(room, (1.0, 1.0), [(2.0, 1.0), (3.0, 2.0)], duration=0.2)
    assert h.shape == (2, int(0.2 * room.fs))
    assert np.all(np.isfinite(h))
    # the nearer microphone hears the direct sound earlier
    assert np.argmax(np.abs(h[0])) < np.argmax(np.abs(h[1]))


def test_valid_bandwidth_is_about_ten_points_per_wavelength():
    room = Room(fs=16000)
    ppw = room.c / (room.valid_bandwidth * room.dx)
    assert abs(ppw - 10) < 1e-6


def test_refined_grid_has_the_same_geometry_and_converges():
    """Solver on a 3 times finer grid (milestone 5.4): every coarse cell is a fine cell, and the RIRs agree
    in level and shape well below the coarse grid's valid bandwidth, less so near it."""
    spec = RoomSpec(Room(width=1.63, height=1.24, rt60=0.3), source=(0.41, 0.52), mics=((1.17, 0.81), (0.9, 0.35)))
    fine = refine(spec, 3)
    assert fine.room.shape == tuple(3 * (n - 1) + 1 for n in spec.room.shape)
    for a, b in zip((spec.source, *spec.mics), (fine.source, *fine.mics)):
        assert fine.room.to_cell(*b) == tuple(3 * k for k in spec.room.to_cell(*a))
    np.testing.assert_allclose(3 * spec.room.valid_bandwidth, fine.room.valid_bandwidth)

    coarse_h, fine_h = room_rirs(spec, 0.06), room_rirs(spec, 0.06, oversample=3)
    assert coarse_h.shape == fine_h.shape == (2, 960)

    def error(lo, hi):
        sos = butter(4, [lo, hi], btype="band", fs=16000, output="sos")
        a, b = sosfiltfilt(sos, coarse_h), sosfiltfilt(sos, fine_h)
        return np.linalg.norm(a - b) / np.linalg.norm(b)

    assert error(150, 400) < 0.1  # also checks the level: the unit impulse is weaker on the finer grid
    assert error(150, 400) < 0.5 * error(800, 1100)
