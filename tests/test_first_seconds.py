"""The grid, the choice by two criteria and the rules of step 2.15 (scripts/first_seconds.py) on made-up scores."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import first_seconds as fs  # noqa: E402

ROOMS = np.repeat(np.arange(8), 3)


def test_the_grid_is_the_one_of_the_plan():
    for kind, kalman, constant, varying in ((fs.START, 4 * 4 * 3, 3 * 4 * 3, 0), (fs.CHANGE, 4 * 4, 4 * 4, 4)):
        options = fs.grid(kind)
        for weight in fs.WEIGHTS:
            assert [sum(o[:2] == (weight, idea) for o in options) for idea in (fs.KALMAN, fs.CONSTANT, fs.VARYING)] == [kalman, constant, varying]
        assert len({str(o) for o in options}) == len(options)
        assert all(("floor" in s) == (w == "network") for w, _, s in options)
        assert all(s["after"] for _, idea, s in options if idea == fs.CONSTANT)  # the Kalman filter always puts out a frame after its update


def test_one_step_beyond_the_grid_for_each_parameter_at_an_end():
    inside = {"taps": 20, "regularisation": 100.0, "drift_db": -55.0}
    assert fs.beyond(fs.START, "input", inside) == []
    corner = fs.beyond(fs.START, "input", {"taps": 5, "regularisation": 300.0, "drift_db": -45.0})
    assert corner == [{"taps": 3, "regularisation": 300.0, "drift_db": -45.0}, {"taps": 5, "regularisation": 300.0, "drift_db": -35.0}, {"taps": 5, "regularisation": 900.0, "drift_db": -45.0}]
    assert fs.beyond(fs.CHANGE, "network", {"taps": 40, "regularisation": 1000.0, "alpha": 0.98}) == [
        {"taps": 60, "regularisation": 1000.0, "alpha": 0.98}, {"taps": 40, "regularisation": 1000.0, "alpha": 0.97}]  # one value of the regularisation has no ends


def test_the_two_goals_choose_different_filters():
    early, late = np.array([3.0, 3.0] + [0.0] * 8), np.array([0.0, 0.0] + [2.0] * 8)
    score = lambda curve: fs.goals(np.tile(curve, (len(ROOMS), 1)), ROOMS, fs.START)
    rows = [{"weight": "input", "idea": idea, "settings": {}, **score(c)} for idea, c in ((fs.KALMAN, early), (fs.CONSTANT, late))]
    assert fs.best(rows, "input", fs.EARLY)["idea"] == fs.KALMAN and fs.best(rows, "input", fs.WHOLE)["idea"] == fs.CONSTANT
    assert rows[0][fs.EARLY] == pytest.approx(3.0) and rows[1][fs.WHOLE] == pytest.approx(1.6)
    after = fs.goals(np.tile(np.r_[np.zeros(10), early], (len(ROOMS), 1)), ROOMS, fs.CHANGE)  # counted from the change of position
    assert after[fs.EARLY] == pytest.approx(3.0) and after[fs.WHOLE] == pytest.approx(0.3)


def test_a_setting_shared_by_two_filters_is_scored_once():
    chosen = {n: {"weight": n.split("'")[0], "idea": fs.KALMAN, "settings": {"taps": 10}} for n in fs.NAMES.values()}
    chosen[fs.GUIDED]["settings"] = {"taps": 40}
    jobs, same = fs.jobs_of({"chosen": chosen}, fs.CHANGE)
    assert len(jobs) == 2 * 3 and same[fs.NAMES["input", fs.EARLY]] == fs.NAMES["input", fs.WHOLE]
    assert same[fs.GUIDED] == fs.GUIDED and {m for _, m, _, _ in jobs} == {fs.tc.TRACKING_WPE, fs.tc.TRACKING_DNN_WPE}
    assert len(fs.jobs_of({"chosen": chosen}, fs.START)[0]) == 3


def found(kind, first=1.0, second=0.0, early=0.0, seed=0):
    """Scores in which the network is `first` and `second` dB ahead in these seconds. The filters set for the first seconds take `early` dB of that."""
    n, k, rng = 10 if kind == fs.START else 20, fs.FIRST[kind], np.random.default_rng(seed)
    noise = lambda networks: 0.05 * rng.standard_normal((len(ROOMS), networks, n))
    out = {fs.NETWORK: 2.0 + noise(4)}
    for (weight, goal), name in fs.NAMES.items():
        for emptied in ("", ", emptied")[: 1 if kind == fs.START else 2]:
            g = 2.0 + noise(1 if weight == "input" else 4)
            g[:, :, k] -= first - early * (goal == fs.EARLY)
            g[:, :, k + 1] -= second
            out[name + emptied] = g
    return out


def answers(**lead):
    return fs.verdict({s: fs.summarise(found(kind, **lead), ROOMS, kind, "restarted") for s, (kind, *_) in fs.SETS.items()})


def test_the_first_second_must_hold_against_all_four_filters():
    q1, second = "1. the first second of a recording stays with the network", "1. the second one"
    clear = answers(first=1.0)
    assert clear[q1]["over all four filters"] == "confirmed" and clear[second]["over all four filters"] != "confirmed"
    assert clear["2. the first second after a change of position stays with the network"]["over all four filters"] == "confirmed"
    caught = answers(first=1.0, early=0.9)  # only the filters set for these seconds catch up
    assert caught[q1]["over all four filters"] == "open" and caught[q1]["over those set for the whole recording"] == "confirmed"
    assert answers(first=-1.0)[q1]["over all four filters"] == "contradicted"
    assert answers(first=0.6, second=0.6)["2. the seconds 1 and 2 after it (rule of 2.8)"]["over all four filters"] == "confirmed"


def test_going_back_to_the_network_counts_ten_seconds():
    worth = "3. going back to the network is worth building"
    assert answers(first=2.0, second=2.0)[worth] == {"move": "confirmed", "ace": "confirmed", "both": "confirmed"}  # 0.4 dB over ten seconds
    assert answers(first=0.5, second=0.5)[worth]["both"] == "open"  # 0.1 dB
    s = fs.summarise(found(fs.CHANGE, first=2.0, second=2.0), ROOMS, fs.CHANGE, "kept")
    assert s["back to the network"]["kept"][0] == pytest.approx(0.4, abs=0.02) and s["back to the network"]["restart alone"][0] == pytest.approx(0.0, abs=0.02)
    assert s["network minus"][fs.GUIDED]["1 and 2"][0] == pytest.approx(2.0, abs=0.05) and s["network minus"][fs.GUIDED]["rooms above 0"]["1"] == [8, 8]
