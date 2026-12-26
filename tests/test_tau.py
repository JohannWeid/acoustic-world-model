"""Measured responses along paths (step 2.11): decay time of short responses, the check for noise, speech faded between points, the split archive."""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from awm.audio import si_sdr
from awm.fdtd import Room, impulse_responses
from awm.metrics import band_rt60
from awm.tau import MeasuredPath, along, decay_time, diffuse_correlation, direct_sound, load_path, neighbour_correlation, save_paths, stretches
from awm.walking import WalkingRoom, along_path, talk_between
from synthetic import FS, decaying_rir, syllables

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fetch_tau_srir import SplitZip  # noqa: E402
from prepare_tau_rirs import geometry  # noqa: E402

CUT = int(0.3 * FS)


@pytest.mark.parametrize("rt60", [0.2, 0.5, 0.9])
def test_decay_time_of_a_pure_decay_that_breaks_off(rt60):
    h = 10.0 ** (-3.0 * np.arange(CUT) / FS / rt60)
    assert decay_time(h, FS, band=None) == pytest.approx(rt60, rel=1e-3)
    if rt60 == 0.9:  # silence after the end hides that something is missing: 10 % too short
        assert decay_time(np.pad(h, (0, 2 * CUT)), FS, band=None) < 0.92 * rt60


def test_decay_time_of_simulated_responses_cut_to_300_ms():
    room = Room(width=3.4, height=3.1, fs=FS, rt60=0.7)
    hs = impulse_responses(room, (0.8, 0.9), [(2.7, 0.8), (1.5, 2.4), (2.6, 2.5)], duration=1.2)
    whole, cut = ([decay_time(h[:n], FS) for h in hs] for n in (None, CUT))
    assert np.median(cut) == pytest.approx(np.median(whole), rel=0.05)
    assert np.median(cut) == pytest.approx(np.median([band_rt60(h, FS) for h in hs]), rel=0.2)


def test_decay_time_is_unknown_if_the_response_hardly_decays():
    assert np.isnan(decay_time(np.ones(CUT), FS, band=None))
    assert np.isnan(decay_time(decaying_rir(8.0, seconds=0.3, f_hi=None), FS))


def diffuse(points, n=CUT, waves=200, seed=0):
    """Responses at `points` on a line, in m: noise that arrives as plane waves from all directions of space."""
    rng, f = np.random.default_rng(seed), np.fft.rfftfreq(n, 1 / FS)
    along = rng.uniform(-1, 1, waves)  # the cosine of the angle to the line is uniform in three dimensions
    spectra = np.fft.rfft(rng.standard_normal((waves, n)), axis=1)
    return np.stack([np.fft.irfft(np.sum(spectra * np.exp(-2j * np.pi * f * (x * along / 343.0)[:, None]), axis=0), n) for x in points])


def test_neighbours_in_a_diffuse_field_and_with_noise():
    for step in (0.03, 0.1, 0.2):
        h = diffuse(np.arange(25) * step)
        want = diffuse_correlation(step)
        assert np.mean(neighbour_correlation(h, FS, np.zeros(25, dtype=int))) == pytest.approx(want, abs=0.05)
        noise = np.random.default_rng(1).standard_normal(h.shape) * np.std(h)  # as loud as the response itself: half the correlation
        assert np.mean(neighbour_correlation(h + noise, FS, np.zeros(25, dtype=int))) == pytest.approx(want / 2, abs=0.08)
    assert diffuse_correlation(0.0) == pytest.approx(1.0)
    assert diffuse_correlation(np.array([0.03, 0.1])).shape == (2,)


def test_speech_faded_between_points_is_close_to_the_continuous_walk():
    room = Room(width=3.4, height=3.1, fs=FS, rt60=0.3)
    walking = WalkingRoom(room, (0.8, 0.9), np.array([[2.7, 0.8], [1.5, 2.4]]), np.random.default_rng(0), duration=0.4)
    x = syllables(1.0)
    x = np.convolve(x, np.ones(16) / 16, mode="same")  # mostly below 1 kHz, like the energy of speech
    n, click = len(x), np.zeros(int(0.4 * FS) + 100)
    click[100] = 1.0
    nodes = np.linspace(0, 2, 41)
    h = np.stack([y[100:] for y, _ in walking.talk(click, [np.full(len(click), u) for u in nodes])])
    early = np.round(np.interp(nodes, walking.nodes, walking.arrival) + 0.05 * FS).astype(int)
    walk = along_path(np.arange(n) / FS, 1.0, 0.3, True, 2.0)
    (moving, target), (standing, _) = talk_between(x, [walk, np.full(n, nodes[7])], nodes, h, early)
    assert len(moving) == len(target) == n
    (want, want_target), = walking.talk(x, [walk])
    cut = slice(500, n - 500)
    assert si_sdr(moving[cut], want[cut]) > 15
    assert si_sdr(target[cut], want_target[cut]) > 15
    assert si_sdr(standing[cut], np.convolve(x, h[7])[:n][cut]) > 60


def made_up_path(places, distance, closed, n=32):
    places = np.asarray(places, dtype=float)
    rirs = np.random.default_rng(0).standard_normal((len(places), n)).astype(np.float32)
    return MeasuredPath("room", "path", places, np.broadcast_to(np.asarray(distance, dtype=float), places.shape).copy(), rirs, np.full(len(places), 5), closed, FS)


def test_stretches_keep_the_rules():
    circle = made_up_path(np.arange(360) * np.radians(1.4), 1.4, True)
    found = stretches(circle)
    assert len(found) == 360  # one from every point, also across the end
    for nodes in found:
        u = along(circle, nodes)
        assert u[0] == 0 and np.all(np.diff(u) == pytest.approx(np.radians(1.4)))
        assert u[-2] < 2.0 <= u[-1]
    assert not stretches(made_up_path(np.arange(360) * np.radians(6.0), 6.0, True))  # 10.5 cm between the points
    assert not stretches(made_up_path(np.arange(100) * 0.05, 0.4, False))  # too close to the microphone
    places = np.concatenate([np.arange(0, 3, 0.05), np.arange(3.15, 4.5, 0.05)])  # a gap of 20 cm at 3 m
    found = stretches(made_up_path(places, 2.0, False))
    assert len(found) == 20 and max(places[nodes[-1]] for nodes in found) < 3.0
    distance = np.where(places < 0.5, 0.3, 2.0)
    assert min(places[nodes[0]] for nodes in stretches(made_up_path(places, distance, False))) == pytest.approx(0.5)


def test_places_follow_from_the_published_geometry():
    class Info:
        trajectoryType, distances = "circular", np.array([1.4, 2.8])

    places, distance, azimuth, closed = geometry(Info, 1, 360)
    assert closed and places[90] == pytest.approx(2.8 * np.pi / 2) and azimuth[90] == pytest.approx(90) and np.all(distance == 2.8)
    Info.trajectoryType, Info.distances = "linear", np.array([[[-3.6], [2.7], [1.2]], [[-3.6], [-2.7], [1.2]]])  # (ends, xyz, paths)
    places, distance, azimuth, closed = geometry(Info, 0, 75)
    assert not closed and places[0] == 0 and places[-1] == pytest.approx(5.4) and np.all(np.diff(places) > 0)
    assert np.allclose(np.diff(azimuth), azimuth[1] - azimuth[0]) and azimuth[37] == pytest.approx(180)
    assert distance[37] == pytest.approx(np.hypot(3.6, 1.2)) and distance[0] == pytest.approx(np.sqrt(3.6**2 + 2.7**2 + 1.2**2))


def test_direct_sound_is_not_a_stronger_reflection():
    distance = np.sqrt(2.0**2 + np.linspace(-2, 2, 41) ** 2)
    want = np.round(distance / 343.0 * FS).astype(int) - 60  # up to a constant
    h = np.zeros((41, 600))
    h[np.arange(41), want] = -1.0
    h[[3, 20], want[[3, 20]] + 170] = 1.5
    got, off = direct_sound(h, distance, FS)
    assert np.array_equal(got, want)
    assert np.flatnonzero(np.abs(off) > 16).tolist() == [3, 20]


def test_paths_are_stored_and_read_one_by_one(tmp_path):
    paths = [made_up_path(np.arange(5) * 0.1, 1.0, False), made_up_path(np.arange(7) * 0.1, 2.0, True)]
    save_paths(tmp_path / "x.npz", paths, usable=np.array([True, False]))
    back = load_path(tmp_path / "x.npz", 1)
    assert back.closed and back.fs == FS and back.room == "room"
    assert np.array_equal(back.rirs, paths[1].rirs) and np.array_equal(back.places, paths[1].places)


def split_zip(files: dict, sizes: list[int]) -> list[bytes]:
    """A split zip archive with the given files, cut into parts of these sizes (the last takes the rest), made by hand from the format description."""
    data, table, borders = b"PK\x07\x08", b"", np.cumsum(sizes)

    def place(offset):
        part = int(np.searchsorted(borders, offset, side="right"))
        return part, offset - (int(borders[part - 1]) if part else 0)

    for name, (raw, method) in files.items():
        deflate = zlib.compressobj(9, zlib.DEFLATED, -15)
        packed = deflate.compress(raw) + deflate.flush() if method == 8 else raw
        part, offset = place(len(data))
        common = struct.pack("<3H2H3L2H", 20, 0, method, 0, 0, zlib.crc32(raw), len(packed), len(raw), len(name), 5)
        data += b"PK\x03\x04" + common + name.encode() + b"extra" + packed
        table += b"PK\x01\x02" + struct.pack("<H", 20) + common + struct.pack("<3H2L", 0, part, 0, 0, offset) + name.encode() + b"extra"
    part, offset = place(len(data))
    data += table + b"PK\x05\x06" + struct.pack("<4H2LH", len(sizes), part, len(files), len(files), len(table), offset, 0)
    edges = [0, *borders, len(data)]
    return [data[a:b] for a, b in zip(edges[:-1], edges[1:])]


def test_unpacking_a_split_archive(tmp_path):
    rng = np.random.default_rng(0)
    files = {"db/": (b"", 0), "db/a.mat": (rng.bytes(5000), 8), "db/b.mat": (b"b" * 100000 + rng.bytes(3000), 8), "db/c.mat": (rng.bytes(700), 0)}
    parts = []
    for k, block in enumerate(split_zip(files, [2000, 2500, 3100])):
        parts.append(tmp_path / f"part{k}")
        parts[-1].write_bytes(block)
    with SplitZip(parts) as archive:
        entries = archive.entries()
        assert set(entries) == set(files)
        assert len({e[4] for e in entries.values()}) > 1  # they start in different parts
        for name in list(files)[1:]:
            archive.extract(entries[name], tmp_path / "out")
            assert (tmp_path / "out").read_bytes() == files[name][0]
        method, crc, *rest = entries["db/a.mat"]
        with pytest.raises(ValueError, match="CRC"):
            archive.extract((method, crc ^ 1, *rest), tmp_path / "broken")
        assert not (tmp_path / "broken").exists()
