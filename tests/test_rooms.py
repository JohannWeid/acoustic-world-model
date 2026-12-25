import numpy as np
from scipy.signal import butter, sosfiltfilt

from awm.fdtd import Room, impulse_responses
from awm.rooms import RoomSpec, arrival_times, refine, room_rirs, sample_room_spec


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


def test_solver_is_reciprocal():
    # Step 2.8 reads one source and several microphones as one microphone and several positions of the speaker.
    spec = sample_room_spec(np.random.default_rng(3), n_mics=2)
    from_source = impulse_responses(spec.room, spec.source, spec.mics, duration=0.15)
    for h, mic in zip(from_source, spec.mics):
        back = impulse_responses(spec.room, mic, [spec.source], duration=0.15)[0]
        assert np.allclose(back, h, rtol=0, atol=1e-10 * np.abs(h).max())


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


def test_arrival_time_is_where_the_simulated_direct_sound_peaks():
    """The low-passed 2D direct sound peaks 0 to 5 samples after the geometric arrival time (1.3 to 3.4
    over all 800 simulated RIRs); `audio.direct_index` searches that window."""
    spec = RoomSpec(Room(width=3.0, height=2.5, rt60=0.4), source=(0.8, 0.8), mics=((2.0, 1.2), (2.4, 1.9)))
    h = room_rirs(spec, 0.05)
    for t, x in zip(arrival_times(spec), h):
        near = slice(int(t * 16000) - 16, int(t * 16000) + 17)  # +-1 ms; the first reflection is 3 ms later
        peak = near.start + int(np.argmax(np.abs(x[near])))
        assert 0 <= peak - t * 16000 <= 5
    np.testing.assert_allclose(arrival_times(refine(spec, 3)), arrival_times(spec))
