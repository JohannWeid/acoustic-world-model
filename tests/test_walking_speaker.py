"""The scoring of steps 2.10 and 2.11 (scripts/walking_speaker.py): the rooms, the recordings on measured paths, and the rules of the decisions."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import walking_speaker as ws  # noqa: E402
from awm.audio import si_sdr  # noqa: E402
from awm.rooms import sample_room_spec  # noqa: E402
from awm.tau import MeasuredPath, along, save_paths  # noqa: E402
from synthetic import FS, syllables  # noqa: E402


def test_rooms_are_those_of_generate_rirs():
    rng = np.random.default_rng(3)
    order = rng.permutation(20)
    specs = [sample_room_spec(rng, n_mics=4) for _ in range(20)]
    for split, part in (("val", order[16:18]), ("test", order[18:])):
        got = ws.rooms_of(3, 20, split)
        assert [i for i, _ in got] == sorted(part)
        assert all(spec == specs[i] for i, spec in got)


def made_up(network, wpe, dnn, n_rooms=8, spread=0.05):
    """Gains that are these numbers at each speed, up to a little noise. Four networks, two items per room."""
    rng, rooms = np.random.default_rng(0), np.repeat(np.arange(n_rooms), 2)
    noisy = lambda v: v + spread * rng.standard_normal((len(rooms), ws.SECONDS))
    gains = {}
    for k in range(len(ws.SPEEDS)):
        gains["input", k, 0] = noisy(5.0)
        gains[ws.WPE, k, 0], gains[ws.STANDING_WPE, k, 0] = noisy(wpe[k]), noisy(wpe[0])
        for m in range(4):
            gains[ws.NETWORK, k, m], gains[ws.DNN_WPE, k, m] = noisy(network[k]), noisy(dnn[k])
    return gains, rooms


def test_the_network_has_to_beat_both_filters_at_every_higher_speed():
    s = ws.summarise(*made_up([2, 2, 2, 2], [3, 1.5, 1.0, 0.5], [3, 1.6, 2.5, 1.0]))
    assert s["network minus"][ws.WPE][3]["late"][0] == pytest.approx(1.5, abs=0.05)
    assert s["network minus"][ws.WPE][0]["rooms above 0"] == 0
    v = ws.verdict(s)
    assert v["at walking pace the network is the better choice"]
    assert v["from which speed on"] == 1.0  # ahead at 0.1 m/s too, but not at 0.3
    assert v["a filter is ahead at"] == [0.0, 0.3]
    assert not v["walking harms the network"]


def test_small_and_uncertain_differences_do_not_count():
    v = ws.verdict(ws.summarise(*made_up([2, 2, 2, 1.7], [3, 3, 3, 1.55], [3, 3, 3, 1.0])))
    assert not v["at walking pace the network is the better choice"]  # 0.15 dB
    assert v["from which speed on"] is None
    assert v["walking harms the network"]
    v = ws.verdict(ws.summarise(*made_up([2, 2, 2, 2], [3, 3, 3, 1.5], [3, 3, 3, 1.5], spread=12.0)))
    assert not v["at walking pace the network is the better choice"]


def test_the_questions_for_measured_rooms():
    answers = lambda *a, **k: ws.verdict_measured(ws.summarise(*made_up(*a, **k)))
    v = answers([2, 2, 2, 2], [3, 1.5, 1.0, 1.0], [3, 1.6, 2.5, 1.9])
    assert v["network ahead at 1.0 m/s"] == {ws.WPE: "confirmed", ws.DNN_WPE: "open", "both": "open"}  # 0.1 dB is too little
    assert v["network ahead at 0.3 m/s"] == {ws.WPE: "confirmed", ws.DNN_WPE: "contradicted", "both": "contradicted"}
    assert v["walking harms the filters"] == {ws.WPE: "confirmed", ws.DNN_WPE: "confirmed"}
    assert v["walking does not harm the network by 0.2 dB"] == "confirmed"
    v = answers([2, 2, 2, 1.5], [1, 1, 1, 1.4], [1, 1, 1, 0.5])
    assert v["walking harms the filters"] == {ws.WPE: "contradicted", ws.DNN_WPE: "confirmed"}
    assert v["walking does not harm the network by 0.2 dB"] == "contradicted"
    v = answers([2, 2, 2, 1.6], [3, 3, 3, 1.5], [3, 3, 3, 1.5], spread=3.0)  # the noise hides both
    assert v["network ahead at 1.0 m/s"]["both"] == "open" and v["walking does not harm the network by 0.2 dB"] == "open"


def test_few_rooms_get_the_wider_interval_of_the_t_distribution():
    gains, rooms = made_up([2] * 4, [1] * 4, [1] * 4, n_rooms=5, spread=1.0)
    d = ws.summarise(gains, rooms)["network minus"][ws.WPE][3]
    assert len(d["per room"]) == 5 and np.mean(d["per room"]) == pytest.approx(d["late"][0])
    assert d["late"][1] == pytest.approx(2.776 * np.std(d["per room"], ddof=1) / np.sqrt(5), rel=1e-3)
    assert "per room" not in ws.summarise(*made_up([2] * 4, [1] * 4, [1] * 4, n_rooms=20))["network minus"][ws.WPE][3]


def test_recordings_on_measured_paths(tmp_path):
    """Two rooms with one circle each. Every response is an impulse whose size tells the place, so the recording tells where the speaker was."""
    n, paths = 300, []
    for room in "ab":
        h = np.zeros((360, n), dtype=np.float32)
        h[:, 20], h[:, 20 + 200] = 1.0, 1.0 + np.arange(360) / 100  # the direct sound and one early reflection
        paths.append(MeasuredPath(room, "circle", np.arange(360) * np.radians(2.0), np.full(360, 2.0), h, np.full(360, 20), True, FS))
    save_paths(tmp_path / "x.npz", paths, usable=np.array([True, True]), rooms_kept=np.array(["b"]))
    assert ws.measured_rooms(tmp_path / "x.npz") == {"b": [1]}

    walkers = ws.MeasuredWalkers.__new__(ws.MeasuredWalkers)  # without the speech corpus
    walkers.file, walkers.seed, walkers.rooms = tmp_path / "x.npz", 4, {"b": [1]}
    clean = syllables(ws.SECONDS + 5.0)

    class Speech:
        crop, level = 4 * FS, 0.05

        def _speech(self, i, seconds):
            return (clean[: int(round((seconds + 4.0) * FS))],)

    walkers.speech = Speech()
    path, nodes, start, _ = walkers.way(0)
    assert path.room == "b" and len(nodes) == int(np.ceil(2.0 / np.radians(2.0))) + 1
    recordings = walkers(0)
    assert len(recordings) == len(ws.SPEEDS) and all(len(v) == ws.SECONDS * FS for pair in recordings for v in pair)
    u = along(path, nodes)
    standing = path.rirs[nodes[np.argmin(np.abs(u - start))]]
    speech = clean[: ws.SECONDS * FS + n]
    assert si_sdr(recordings[0][0], np.convolve(speech, standing)[n : n + ws.SECONDS * FS]) > 60
    assert si_sdr(recordings[0][1], recordings[0][0]) > 60  # both parts of the response lie in the first 50 ms
    assert si_sdr(recordings[3][0], recordings[0][0]) < 40
