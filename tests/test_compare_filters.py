"""The rules and comparisons of step 2.13 (scripts/time_course.py, scripts/compare_filters.py) on made-up scores."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_filters as cf  # noqa: E402
import time_course as tc  # noqa: E402

ROOMS = np.repeat(np.arange(24), 2)


def gains(level, seconds=10, spread=0.1, seed=0):
    """Gains with this mean in every second (a number, or one for each second)."""
    return level + spread * np.random.default_rng(seed).standard_normal((len(ROOMS), seconds))


def result(wpe, dnn, network=2.0):
    """A result file of scripts/time_course.py with two networks."""
    items = [{"method": tc.WPE, "model": 0, "gain": gains(wpe, seed=1).tolist()}]
    for m in range(2):
        items += [{"method": tc.NETWORK, "model": m, "gain": gains(network, seed=2 + m).tolist()}, {"method": tc.DNN_WPE, "model": m, "gain": gains(dnn, seed=4 + m).tolist()}]
    return {"rooms": ROOMS.tolist(), "items": items}


def test_the_network_is_ahead_at_the_start_only_if_it_beats_both_filters():
    second = np.arange(10)
    both = tc.leads({tc.NETWORK: gains(2.0), tc.WPE: gains(np.where(second < 1, 1.0, 2.5), seed=1), tc.DNN_WPE: gains(np.where(second < 1, 1.5, 1.0), seed=2)}, ROOMS)
    assert both["network ahead"] == {"first second": True, "second second": False}
    small = tc.leads({tc.NETWORK: gains(2.0, spread=0.01), tc.WPE: gains(1.0, seed=1), tc.DNN_WPE: gains(1.85, spread=0.01, seed=2)}, ROOMS)
    assert small["network ahead"]["first second"] is False  # clearly above 0, but less than 0.2 dB


def test_the_comparison_finds_the_change_of_the_filters():
    old, new = result(wpe=1.0, dnn=1.5), result(wpe=1.4, dnn=1.6)
    off, rows = cf.compare(old, new)
    assert off == 0
    for second in rows.values():
        assert second[tc.WPE]["change"][0] == pytest.approx(0.4) and second[tc.DNN_WPE]["change"][0] == pytest.approx(0.1)
        assert second[tc.WPE]["change"][1] < 1e-9  # the same noise in both files, so the paired difference has none
        assert second[tc.WPE]["lead of the network now"][0] == pytest.approx(second[tc.WPE]["lead of the network before"][0] - 0.4)
    assert rows["second 1"]["network"][0] == pytest.approx(2.0, abs=0.05)


def test_the_comparison_notices_other_networks_and_other_recordings():
    old = result(1.0, 1.5)
    assert cf.compare(old, result(1.4, 1.6, network=2.3))[0] == pytest.approx(0.3)
    with pytest.raises(SystemExit):
        cf.compare(old, {**old, "rooms": ROOMS[::-1].tolist()})
