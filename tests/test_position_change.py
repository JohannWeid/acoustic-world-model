"""The scoring of step 2.8 (scripts/position_change.py): what is emptied at the change, and the rules of the decision."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import position_change as pc  # noqa: E402
from awm.audio import reverberate, si_sdr  # noqa: E402
from awm.crn_numpy import stft  # noqa: E402
from awm.dereverb import dnn_wpe, online_wpe  # noqa: E402
from synthetic import FS, decaying_rir, syllables  # noqa: E402

SETTINGS = {"taps": 10, "alpha": 0.999, "power_frames": 3, "regularisation": 100.0}


def frame_mask(x):
    """A mask that looks at one frame only, so it does not depend on where the signal starts."""
    m = np.abs(stft(x))
    return m / (m + 1.0)


def test_a_restarted_filter_knows_nothing_from_before_the_change():
    c = pc.CHANGE * FS
    h = decaying_rir(0.5, f_hi=None)
    x = 0.05 * reverberate(syllables(pc.CHANGE + 2.0), h)
    other = x.copy()
    other[:c] = 0.05 * reverberate(syllables(pc.CHANGE, seed=1), h)
    a, b = (pc.restarted(pc.WPE, v, None, SETTINGS, FS) for v in (x, other))
    assert np.isnan(a[:c]).all() and np.array_equal(a[c:], b[c:])
    assert np.array_equal(a[c:], online_wpe(x[c:], **SETTINGS))
    # the mask is cut where the signal is: the same as a filter that starts there with a mask of its own
    helped = pc.restarted(pc.DNN_WPE, x, frame_mask(x), SETTINGS, FS)
    assert si_sdr(helped[c + FS // 10 :], dnn_wpe(x[c:], frame_mask(x[c:]), **SETTINGS)[FS // 10 :]) > 40
    shifted = np.roll(frame_mask(x), 40, axis=1)
    assert si_sdr(pc.restarted(pc.DNN_WPE, x, shifted, SETTINGS, FS)[c + FS // 10 :], helped[c + FS // 10 :]) < 30


def made_up_gains(network, wpe, wpe_restarted, helped, n_rooms=6, spread=0.05):
    """Gains with known means in the first two seconds after the change, the same offset per room for all methods."""
    rooms = np.repeat(np.arange(n_rooms), 2)
    noise = np.random.default_rng(0)

    def gain(first_two, later=3.0):
        g = np.full((len(rooms), pc.SECONDS), later) + spread * noise.standard_normal((len(rooms), pc.SECONDS))
        g[:, pc.FIRST_TWO] += first_two - later
        return g

    gains = {(pc.NETWORK, pc.MOVED, m): gain(network, 1.0) for m in range(4)}
    gains |= {(pc.NETWORK, pc.STAYED, m): gain(1.0, 1.0) for m in range(4)}
    for name in (pc.WPE, pc.OLD_WPE):
        gains |= {(name, pc.MOVED, 0): gain(wpe), (name, pc.STAYED, 0): gain(3.0), (name, pc.RESTARTED, 0): gain(wpe_restarted)}
    gains |= {(pc.DNN_WPE, pc.MOVED, m): gain(helped) for m in range(4)}
    gains |= {(pc.DNN_WPE, pc.RESTARTED, m): gain(helped - 1.0) for m in range(4)}
    for (_, way, _), g in gains.items():
        if way == pc.RESTARTED:
            g[:, : pc.CHANGE] = np.nan  # not computed
    return gains, rooms


def test_differences_have_the_right_sign_and_size():
    s = pc.summarise(*made_up_gains(network=1.0, wpe=-1.0, wpe_restarted=0.0, helped=-0.5))
    first = {k: v["first two after"][0] for k, v in s["paired"].items()}
    assert first["network minus online WPE"] == pytest.approx(2.0, abs=0.1)
    assert first["online WPE: state kept minus restarted"] == pytest.approx(-1.0, abs=0.1)
    assert first["online WPE: moved minus stayed"] == pytest.approx(-4.0, abs=0.1)
    assert s["back_to_the_network"][0] == pytest.approx(1.5 * 2 / 10, abs=0.05)  # 1.5 dB in two of ten seconds
    assert pc.verdict(s) == {"the network leads again": True, "a wrong state against an empty one": "worse",
                             "going back to the network is worth building": True}


def test_rules_need_the_margin_and_the_interval():
    s = pc.summarise(*made_up_gains(network=0.1, wpe=0.0, wpe_restarted=0.1, helped=0.0))
    assert pc.verdict(s) == {"the network leads again": False, "a wrong state against an empty one": "no difference",
                             "going back to the network is worth building": False}
    s = pc.summarise(*made_up_gains(network=0.0, wpe=1.0, wpe_restarted=0.0, helped=1.0))
    assert pc.verdict(s)["a wrong state against an empty one"] == "better"
    wide = {"paired": {"network minus online WPE": {"first two after": [0.5, 0.6]},
                       "online WPE: state kept minus restarted": {"first two after": [-0.5, 0.6]}}, "back_to_the_network": [0.3, 0.4]}
    assert pc.verdict(wide) == {"the network leads again": False, "a wrong state against an empty one": "no difference",
                                "going back to the network is worth building": False}


def test_the_network_is_used_for_two_seconds_only():
    network, helped = np.ones((3, pc.SECONDS)), np.zeros((3, pc.SECONDS))
    assert np.flatnonzero(pc.network_first(network, helped, pc.CHANGE)[0]).tolist() == [10, 11]


def test_few_rooms_get_the_interval_of_the_t_distribution():
    """Checked by drawing: with six rooms the interval must contain the true mean in 95 % of the cases, which 1.96 standard errors do not."""
    x = np.random.default_rng(0).standard_normal((6, 20000))
    covered = {student: np.mean(np.abs(m) <= h) for student in (False, True) for m, h in [pc.tc.interval(x, student)]}
    assert covered[True] == pytest.approx(0.95, abs=0.01)
    assert covered[False] < 0.90
    assert pc.few(np.repeat(np.arange(6), 5)) and not pc.few(np.arange(40))
