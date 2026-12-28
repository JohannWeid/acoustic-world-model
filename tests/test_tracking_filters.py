"""The grid, comparisons and rules of step 2.14 (scripts/tracking_filters.py) on made-up scores."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tracking_filters as tf  # noqa: E402

ROOMS = np.repeat(np.arange(8), 3)


def rows(best_drift, best_taps):
    """Scores of the Kalman grid with one best setting for every weight and speed."""
    return [{"weight": w, "idea": idea, "speed": tf.ws.SPEEDS[k], "settings": s, "late": [float(s["drift_db"] == best_drift) + float(s["taps"] == best_taps), 0.1]}
            for w, idea, k, s in tf.grid() if idea == tf.KALMAN]


def test_the_grid_is_the_one_of_the_plan():
    options = tf.grid()
    count = lambda idea: sum(o[:3] == (tf.OWN, idea, 2) for o in options)
    assert (count(tf.KALMAN), count(tf.VARYING), count(tf.PUBLISHED)) == (12, 8, 1)
    assert len(options) == 2 * 4 * 21
    assert len({str(o) for o in options}) == len(options)
    assert all(("floor" in s) == (w == tf.NET) for w, _, _, s in options)  # each weight with the settings of the filter it had before


def test_the_grid_is_extended_only_where_the_best_lies_at_an_end():
    assert tf.extension(rows(-55.0, 20)) == []
    drift = tf.extension(rows(-75.0, 20))
    assert len(drift) == 2 * 4 * 3 and {s["drift_db"] for *_, s in drift} == {-85.0}
    taps = tf.extension(rows(-55.0, 10))
    assert len(taps) == 2 * 4 * 4 and {s["taps"] for *_, s in taps} == {5}
    corner = tf.extension(rows(-45.0, 40))
    assert len(corner) == 2 * 4 * (3 + 4 + 1) and (-35.0, 60) in {(s["drift_db"], s["taps"]) for *_, s in corner}


def gains(level, networks=4, seed=0, spread=0.05):
    """(recordings, networks, seconds) with this mean, and pauses in one second."""
    g = level + spread * np.random.default_rng(seed).standard_normal((len(ROOMS), networks, 20))
    g[0, :, 15] = np.nan
    return g


def found(new_wpe=1.0, new_dnn=1.0):
    return {g: (ROOMS, {tf.NETWORK: gains(2.0), tf.tc.WPE: gains(1.0, 1, 1), tf.tc.DNN_WPE: gains(1.3, 4, 2), tf.OWN: gains(new_wpe, 1, 3), tf.NET: gains(new_dnn, 4, 4)})
            for g in [f"RealMAN, {g}" for g in tf.rr.SPEED] + [f"TAU-SRIR, {v:g} m/s" for v in tf.ws.SPEEDS]}


def test_the_main_result_needs_a_lead_over_both_filters():
    first = lambda **new: tf.verdict(tf.summarise(found(**new)))
    ahead = first(new_wpe=1.4, new_dnn=1.6)
    assert ahead["1. network ahead of both new filters, RealMAN, brisk"]["both"] == "confirmed"
    assert ahead["the main result holds against filters made for moving speakers"] is True
    assert ahead["3. following the speaker helps, RealMAN, brisk"] == {tf.OWN: "confirmed", tf.NET: "confirmed"}
    close = first(new_wpe=1.4, new_dnn=1.9)  # clearly above 0, but less than 0.2 dB
    assert close["1. network ahead of both new filters, RealMAN, brisk"] == {tf.OWN: "confirmed", tf.NET: "open", "both": "open"}
    assert close["the main result holds against filters made for moving speakers"] is False
    behind = first(new_wpe=0.8, new_dnn=2.5)
    assert behind["1. network ahead of both new filters, RealMAN, brisk"]["both"] == "contradicted"
    assert behind["3. following the speaker helps, RealMAN, brisk"][tf.OWN] == "contradicted"


def test_a_comparison_pairs_networks_and_rooms():
    a, b = gains(2.0), gains(1.5, 1, seed=5)
    a[:, 2] += 0.4
    c = tf.compare(a, b, ROOMS)
    assert c["late"][0] == pytest.approx(0.6, abs=0.03) and c["rooms above 0"] == c["rooms"] == 8
    np.testing.assert_allclose(c["per network"], [0.5, 0.5, 0.9, 0.5], atol=0.03)
    assert np.mean(c["per network"]) == pytest.approx(c["late"][0], abs=1e-3)


def test_the_best_of_twelve_is_taken_second_by_second():
    recordings = [{"room": int(r), "group": g} for g in ("slow", "brisk") for r in ROOMS]
    steady, turns = np.full(20, 1.0), np.where(np.arange(20) % 2, 3.0, -3.0)
    pause = lambda v: [None if k == 12 else float(q) for k, q in enumerate(v)]
    score = {tf.NETWORK: [pause(steady + 0.5)], "a": [pause(steady)], "b": [pause(turns)]}
    s = tf.summarise_best({"filters": ["a", "b"], "recordings": recordings, "scores": [{"": score}] * len(recordings)})["brisk"]
    odd = [k for k in range(10, 20) if k != 12 and k % 2]
    expected = (3.0 * len(odd) + 1.0 * (9 - len(odd))) / 9
    assert s["best of twelve"][0] == pytest.approx(expected) and s["network minus best of twelve"]["late"][0] == pytest.approx(1.5 - expected)
    assert s["best in"]["b"] == pytest.approx(len(odd) / 9) and s["best single filter"][0] == "a"


def test_other_networks_are_noticed():
    tf.same(gains(2.0), gains(2.0) + 1e-4)
    with pytest.raises(SystemExit):
        tf.same(gains(2.0), gains(2.1))
