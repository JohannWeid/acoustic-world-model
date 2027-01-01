"""Step 2.18 (scripts/moving_speakers.py): the way of the recordings to the GPU and back, the grids, and the rules on made-up scores. The authors' code of SpatialNet is not needed."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import moving_speakers as ms  # noqa: E402
from awm.audio import si_sdr  # noqa: E402
from synthetic import FS, decaying_rir, syllables  # noqa: E402

tc, ws = ms.tc, ms.ws


def recordings(n=5, seconds=2.0):
    return [10.0**-k * syllables(seconds, seed=k).astype(np.float32) for k in range(n)]


def test_packing_gives_every_recording_back_in_its_place(tmp_path):
    xs = recordings()
    assert ms.write(tmp_path / "sets/val_walk", ((x, x) for x in xs)) == 5
    for i, x in enumerate(xs):
        assert si_sdr(ms.sn.output(tmp_path / "sets/val_walk", i), x) > 70
    with pytest.raises(ValueError):
        ms.write(tmp_path / "other", ((x, x) for x in (xs[0], xs[1][:-1])))


def test_a_wrong_recording_is_noticed(tmp_path):
    xs = recordings(3)
    ms.write(tmp_path / "a", ((x, x) for x in xs))
    stored = np.array([ms.sn.output(tmp_path / "a", i)[:: ms.STEP] for i in range(3)])  # after 16 bits, as the GPU sees them
    assert [[ms.belongs(stored[i], x) for x in xs] for i in range(3)] == np.eye(3, dtype=bool).tolist()
    assert not ms.belongs(stored[0], np.roll(xs[0], 1)) and not ms.belongs(stored[0], 1.01 * xs[0])


@pytest.fixture
def small(monkeypatch, tmp_path):
    """Two items of two "speeds" each: reverberant speech, and a network that halves its input."""
    pytest.importorskip("torch")
    from awm import spatialnet

    loaded = []

    class Halves:
        def enhance(self, x):
            assert x.ndim == 2 and x.shape[0] <= 2
            return 0.5 * x

    def load(path, device):
        loaded.append(path.name)
        return Halves()

    def item(name, i, targets=True):
        out = []
        for k in range(2):
            y = syllables(2.0, seed=2 * i + k)
            x = fftconvolve(y, decaying_rir(0.4, delay=0, seed=k, f_hi=None))[: len(y)]
            out.append((2 * i + k, k, x, {"": y} if targets else {}))
        return out

    monkeypatch.setattr(spatialnet, "load_spatialnet", load)
    monkeypatch.setattr(ms, "recordings", item)
    for name in ms.SETS:
        ms.write(tmp_path / "inputs" / name, ((x, x) for i in range(2) for _, _, x, _ in item(name, i)))
    return SimpleNamespace(keep=tmp_path, item=item, loaded=loaded)


def test_every_training_hears_every_test_set_once(small):
    args = SimpleNamespace(keep=small.keep, inputs=None, seeds=[1, 2], sets=list(ms.SETS), device="cpu")
    ms.enhance(args)
    assert small.loaded == [ms.network_file(1), ms.network_file(2)]
    names = sorted(p.stem for p in (small.keep / "estimates").glob("*.npz"))
    assert names == sorted([f"{s}_spatialnet_seed1" for s in ms.SETS] + ["realman_spatialnet_seed2", "tau_spatialnet_seed2"])  # validation: the first training only
    ms.enhance(args)
    assert len(small.loaded) == 2  # nothing left to do, so no network is loaded
    for i in range(2):
        for place, _, x, _ in small.item("tau", i):
            assert si_sdr(ms.sn.output(ms.stem_of(small.keep, "tau", 2), place), x) > 70


def test_scores_of_an_item(small, monkeypatch):
    ms.enhance(SimpleNamespace(keep=small.keep, inputs=None, seeds=[1, 2], sets=["tau"], device="cpu"))
    job = lambda taps: [("a filter", tc.DNN_WPE, {**tc.SETTINGS[tc.DNN_WPE], **ms.constant(0.99, taps)})]
    monkeypatch.setattr(ms.rr, "_state", (("tau", small.keep, [1, 2]), [], [2.0, 2.0], {0: job(5), 1: []}))
    first, second = ms._score(1)
    assert set(first[""]) == {"input", ms.SPATIALNET, "a filter"} and set(second[""]) == {"input", ms.SPATIALNET}  # each speed has its own filters
    for scores in (first, second):
        gain = np.array(scores[""][ms.SPATIALNET], dtype=float)
        assert gain.shape == (2, 2) and np.nanmax(np.abs(gain)) < 0.01  # the input, only quieter
    assert np.shape(first[""]["a filter"]) == (2, 2) and np.nanmax(np.abs(np.array(first[""]["a filter"], dtype=float))) > 0.05
    ms.write(ms.stem_of(small.keep, "tau", 2), ((x, x) for x in recordings(4)))  # outputs for other recordings
    with pytest.raises(ValueError, match="another recording"):
        ms._score(1)


def rows(taps, alpha=0.99, drift=-55.0):
    """Scores of the grid with one best setting for every speed."""
    value = lambda s: float(s["taps"] == taps) + float(s.get("alpha") == alpha) + float(s.get("drift_db") == drift)
    return [{"method": m, "speed": ws.SPEEDS[k], "settings": s, "late": [value(s), 0.1]} for m, k, s in ms.grid()]


def test_the_grids_are_those_of_the_earlier_steps():
    options = ms.grid()
    assert len(options) == 4 * (18 + 12) and len({json.dumps(o) for o in options}) == len(options)
    old = json.loads((ms.RESULTS / "walking_2_13_settings.json").read_text(encoding="utf-8"))["scores"]
    same = lambda s: json.dumps(s, sort_keys=True)
    assert {same(s) for m, _, s in options if m == tc.DNN_WPE} == {same(r["settings"]) for r in old if r["method"] == tc.DNN_WPE and r["settings"].get("after")}
    assert {same(s) for m, _, s in options if m == tc.TRACKING_DNN_WPE} == {same(s) for w, idea, _, s in ms.tf.grid() if (w, idea) == (ms.tf.NET, ms.tf.KALMAN)}


def test_both_grids_are_extended_once_where_the_best_lies_at_an_end():
    assert ms.extension(rows(20)) == []
    count = lambda found: tuple(sum(m == method for m, *_ in found) for method in ms.IDEAS)
    more = ms.extension(rows(40))
    assert count(more) == (4 * 6, 4 * 4) and {s["taps"] for *_, s in more} == {60}
    assert count(ms.extension(rows(20, drift=-75.0))) == (0, 4 * 3)
    corner = ms.extension(rows(10, drift=-45.0))
    assert count(corner) == (4 * 6, 4 * (3 + 4 + 1)) and (-35.0, 5) in {(s.get("drift_db"), s["taps"]) for *_, s in corner}


def test_the_sharpness_of_the_guide_is_set_last_for_the_best_settings():
    options = ms.sharper(rows(20))
    assert len(options) == 2 * 4 * 3 and all(s["taps"] == 20 for *_, s in options)
    assert {s["exponent"] for *_, s in options} == set(ms.EXPONENTS) - {1.0}


def test_an_exponent_of_one_changes_nothing_and_a_larger_one_deepens_the_gaps():
    y = syllables(2.0, seed=4)
    x = fftconvolve(y, decaying_rir(0.5, delay=0, f_hi=None))[: len(y)]
    mask, settings = ms.sn.as_mask(y, x), {**tc.SETTINGS[tc.DNN_WPE], **ms.constant(0.99, 5)}
    plain = tc.FILTERS[tc.DNN_WPE](x, mask.astype(np.float32), **settings)
    assert np.array_equal(ms.guided(tc.DNN_WPE, x, mask, **settings), plain)
    squared = tc.FILTERS[tc.DNN_WPE](x, (mask * mask).astype(np.float32), **settings)
    np.testing.assert_allclose(ms.guided(tc.DNN_WPE, x, mask, exponent=2.0, **settings), squared, rtol=1e-4, atol=1e-6)
    assert np.abs(squared - plain).max() > 1e-4


ROOMS = np.repeat(np.arange(8), 3)


def made_up(lead, ours=2.0, seed=0, **special):
    """{group: (rooms, gains, input)}: all filters gain 2 dB, SpatialNet `lead` more, except where `special` names a group and a filter."""
    rng, out = np.random.default_rng(seed), {}
    for q, group in ms.GROUPS.items():
        noise = lambda n: 0.05 * rng.standard_normal((len(ROOMS), n, 20))
        gains = {ms.SPATIALNET: 2 + lead.get(q, 1.0) + noise(4), ms.OURS: ours + noise(4)}
        for f in ms.FILTERS:
            gains[f] = 2 + special.get(str(q), {}).get(f, 0.0) + noise(1 if f in tc.BLIND else 4)
        gains[ms.SPATIALNET][0, :, 15] = np.nan  # a pause
        out[group] = ROOMS, gains, 6 + noise(1)[:, 0]
    return out


def answers(found):
    v = list(ms.verdict(ms.summarise(found), ms.cost_of_movement(found)).values())
    return [q if isinstance(q, str) else q["all"] for q in v]


def test_the_four_questions():
    assert answers(made_up({})) == ["confirmed", "confirmed", "confirmed", "open"]
    assert answers(made_up({"brisk": 0.1})) == ["open", "confirmed", "confirmed", "open"]  # below 0.2 dB
    assert answers(made_up({}, brisk={tc.TRACKING_WPE: 1.5})) == ["contradicted", "confirmed", "confirmed", "open"]  # one of the six is enough
    assert answers(made_up({0.3: -0.5, "slow": 0.1})) == ["confirmed", "contradicted", "open", "open"]
    assert answers(made_up({1.0: 0.5, 0.0: 1.5}))[3] == "confirmed"  # SpatialNet loses 1 dB, ours nothing
    assert answers(made_up({1.0: 1.5, 0.0: 0.5}))[3] == "contradicted"


def test_what_a_filter_loses_by_the_finished_output_is_taken_off_the_lead():
    found = made_up({"brisk": 0.4}, seed=2)
    summary, movement = ms.summarise(found), ms.cost_of_movement(found)
    loss = {g: {m: {"1.0": [0.3, 0.1], "2.0": [-0.1, 0.1]} for m in ms.IDEAS} for g in ms.GROUPS.values()}
    first = lambda settings: ms.verdict(summary, movement, ms.still_lost({"loss": loss}, settings))["1. a network can lead while the speaker moves briskly"]
    assert ms.verdict(summary, movement)["1. a network can lead while the speaker moves briskly"]["all"] == "confirmed"
    blurred = first({m: [{}] * 4 for m in ms.IDEAS})  # 0.4 - 0.3 dB are less than 0.2
    assert blurred["all"] == "open" and {f for f, a in blurred[ms.GROUPS["brisk"]].items() if a == "open"} == {*ms.IDEAS.values(), "all"}
    assert first({m: [{"exponent": 2.0}] * 4 for m in ms.IDEAS})["all"] == "confirmed"  # a gain is not credited
    one = ms.still_lost({"loss": loss}, {m: [{}, {}, {"exponent": 2.0}, {}] for m in ms.IDEAS})  # the setting of 0.3 m/s is that of the brisk group
    assert set(one[ms.GROUPS["brisk"]].values()) == set(one[ms.GROUPS[0.3]].values()) == {0.0} and set(one[ms.GROUPS["slow"]].values()) == {0.3}


def test_standing_still_decides_nothing():
    assert answers(made_up({"standing": -2.0})) == answers(made_up({}))


def test_trainings_are_paired_only_within_one_network():
    found = made_up({}, seed=1)[ms.GROUPS["brisk"]]
    rooms, gains, _ = found
    own, theirs = ms.IDEAS[tc.DNN_WPE], tc.DNN_WPE
    for n in (own, theirs, ms.SPATIALNET):
        gains[n][:, 2] += 1.0  # the third training of each
    np.testing.assert_allclose(ms.minus(gains, ms.SPATIALNET, own, rooms)["per network"], 1.0, atol=0.05)
    np.testing.assert_allclose(ms.minus(gains, ms.SPATIALNET, theirs, rooms)["per network"], [0.75, 0.75, 1.75, 0.75], atol=0.05)
    np.testing.assert_allclose(ms.minus(gains, ms.OURS, theirs, rooms)["per network"], [0, 0, -1, 0], atol=0.05)


def test_scores_are_matched_by_recording_and_other_inputs_are_noticed(monkeypatch):
    """The new file lists the real recordings in another order than the old ones, and a changed input stops everything."""
    line = lambda v: [float(v)] * 20
    recs = [{"room": f"r{k % 4}", "group": g, "sentences": [f"{g}{k}"]} for g in ms.rr.SPEED for k in range(8)]
    level = {json.dumps(r): k for k, r in enumerate(recs)}
    now = [{"": {"input": [line(level[json.dumps(r)])], ms.SPATIALNET: [line(100 + level[json.dumps(r)])] * 4, **{n: [line(1)] * 4 for n in ms.IDEAS.values()}}} for r in recs[::-1]]
    before = [{"": {"input": [line(k)], ms.OURS: [line(200 + k)] * 4, tc.WPE: [line(1)], tc.DNN_WPE: [line(1)] * 4}} for k in range(len(recs))]
    tracking = [{"": {ms.OURS: [line(200 + k)] * 4, tc.TRACKING_WPE: [line(1)], tc.TRACKING_DNN_WPE: [line(1)] * 4}} for k in range(len(recs))]
    rooms, speeds = [0, 0, 1, 1, 2, 2], range(4)
    item = lambda name, k, v, m=0: {"name": name, "speed": k, "model": m, "gain": [line(v + i) for i in range(6)]}
    old_tau = {"rooms": rooms, "items": [item("input", k, 10 * k) for k in speeds] + [item(n, k, 1, m) for n in (ms.OURS, tc.DNN_WPE) for k in speeds for m in range(4)] + [item(tc.WPE, k, 1) for k in speeds]}
    new_tau = {"rooms": rooms, "items": [item(n, k, 1, m) for n in (ms.OURS, tc.TRACKING_DNN_WPE) for k in speeds for m in range(4)] + [item(tc.TRACKING_WPE, k, 1) for k in speeds]}
    tau = {"scores": [{"": {"input": [line(10 * k + i)], ms.SPATIALNET: [line(100 * k + i)] * 4, **{n: [line(1)] * 4 for n in ms.IDEAS.values()}}} for i in range(6) for k in speeds]}
    real, old = {"recordings": recs[::-1], "scores": now}, [{"recordings": recs, "scores": tracking}, {"recordings": recs, "scores": before}, new_tau, old_tau]
    found = ms.combine(real, tau, old)
    for g in ms.rr.SPEED:
        gains = found[f"RealMAN, {g}"][1]
        np.testing.assert_allclose(gains[ms.SPATIALNET][:, 0, 0] - 100, gains[ms.OURS][:, 0, 0] - 200)
    np.testing.assert_allclose(found["TAU-SRIR, 0.3 m/s"][1][ms.SPATIALNET][:, 3, 7], 200 + np.arange(6))
    tau["scores"][5][""]["input"] = [line(0.5)]
    with pytest.raises(SystemExit, match="do not score"):
        ms.combine(real, tau, old)


def test_spatialnet_takes_the_place_of_our_network_against_the_best_of_twelve():
    recs = [{"room": int(r), "group": g, "sentences": [f"{g}{k}"]} for g in ("slow", "brisk") for k, r in enumerate(ROOMS)]
    line = lambda v: [float(v)] * 20
    best_of = {"filters": ["a", "b"], "recordings": recs, "scores": [{"": {ms.OURS: [line(9)], "a": [line(1)], "b": [line(2)]}}] * len(recs)}
    real = {"recordings": recs[::-1], "scores": [{"": {ms.SPATIALNET: [line(2.5), line(7), line(7), line(7)]}}] * len(recs)}
    q = ms.against_the_best(real, best_of)["brisk"]
    assert q["difference"]["late"][0] == pytest.approx(0.5) and q["online SpatialNet, first training"][0] == pytest.approx(2.5)
