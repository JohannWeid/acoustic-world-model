import numpy as np

from awm.fdtd import Room, impulse_responses
from awm.rooms import sample_room_spec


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
