"""The scoring of step 2.10 (scripts/walking_speaker.py): the rooms, and the rules of the decision."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import walking_speaker as ws  # noqa: E402
from awm.rooms import sample_room_spec  # noqa: E402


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
