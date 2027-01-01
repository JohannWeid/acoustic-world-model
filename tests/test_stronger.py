"""Step 2.17. The authors' code is not in the repository, so a stand-in takes its place; only the last two tests need the real one (scripts/fetch_spatialnet.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_training_rooms as rooms_check  # noqa: E402
import stronger_network as sn  # noqa: E402
import train_stronger as ts  # noqa: E402
from awm import spatialnet  # noqa: E402
from awm.audio import si_sdr  # noqa: E402
from awm.long_training import DryRecordings, Reverberator, piece_loss, train  # noqa: E402
from awm.published import lookahead  # noqa: E402
from awm.speech import ReverbSpeechDataset  # noqa: E402
from synthetic import FS, decaying_rir, rir_set, syllables  # noqa: E402

CODE = Path(__file__).resolve().parents[1] / "data/spatialnet"
real = pytest.mark.skipif(not (CODE / "models/arch/OnlineSpatialNet.py").exists(), reason="needs the authors' code, scripts/fetch_spatialnet.py")


class Layer(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.gain


class StandIn(torch.nn.Module):
    """Takes and gives what the authors' class does, (batch, bins, frames, 2), and passes the input through."""

    def __init__(self, dim_input, dim_output, num_freqs, num_layers, decay, norms, **sizes):
        super().__init__()
        assert dim_input == dim_output == 2 and isinstance(decay, list) and isinstance(norms, list)
        self.bins, self.layers = num_freqs, torch.nn.ModuleList(Layer(2) for _ in range(num_layers))

    def forward(self, x):
        assert x.ndim == 4 and x.shape[1] == self.bins and x.shape[3] == 2
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.fixture
def stand_in(monkeypatch):
    monkeypatch.setattr(spatialnet, "authors_class", lambda code: StandIn)


def test_a_network_that_changes_nothing_gives_back_the_input(stand_in, tmp_path):
    x = torch.tensor(np.stack([syllables(1.3, seed=k) for k in range(2)]), dtype=torch.float32)
    net = spatialnet.SpatialNet()
    assert (net.enhance(x) - x).abs().max() < 1e-6 * x.abs().max() * 10
    with torch.no_grad():
        net.net.layers[0].gain.mul_(0.5)
    spatialnet.save_spatialnet(net, tmp_path / "net.pt", epoch=3)
    again = spatialnet.load_spatialnet(tmp_path / "net.pt")
    assert torch.equal(again.enhance(x), net.enhance(x)) and (again.enhance(x) - 0.5 * x).abs().max() < 1e-5 * x.abs().max()


def test_keeping_less_for_the_way_back_changes_no_gradient(stand_in):
    x, gradients = torch.tensor(syllables(1.0)[None], dtype=torch.float32), []
    for lean in (False, True):
        net = spatialnet.SpatialNet(lean=lean)
        piece_loss(net.enhance(x) + 0.1 * x.flip(-1), x, FS // 2).backward()
        gradients.append(torch.stack([p.grad for p in net.parameters()]))
    assert torch.equal(*gradients) and gradients[0].abs().max() > 0


def test_the_hours_follow_the_speed_within_the_limits_of_the_plan():
    assert ts.hours_of(12.0) == 60 and ts.hours_of(3.5) == 33 and ts.hours_of(500.0) == 330
    assert ts.hours_of(33 / 10.5) is None and ts.hours_of(3.3) == 33
    assert abs(ts.together(short=10.0, long=10.0) - 10) < 1e-12 and abs(ts.together(short=20.0, long=5.0) - 1 / (0.75 / 20 + 0.25 / 5)) < 1e-12


@pytest.mark.parametrize("hours", [33, 60, 101, 330])
def test_every_epoch_has_the_same_audio_in_whole_steps_for_both_networks(hours):
    n = {phase: ts.per_epoch(hours, phase) for phase in ts.SECONDS}
    for name, audio in ts.AUDIO_PER_STEP.items():
        for phase, seconds in ts.SECONDS.items():
            assert audio % seconds == 0 and n[phase] % (audio / seconds) == 0, (name, phase)
    total = (30 * n["short"] * ts.PIECE + 10 * n["long"] * ts.LONG) / 3600
    assert 0.96 * hours < total <= hours and abs(n["short"] * ts.PIECE - n["long"] * ts.LONG) <= 80


def test_bfloat16_has_to_be_clearly_faster():
    way = lambda precision, speed: {"precision": precision, "speed": speed}
    assert ts.fastest([way("float32", 10), way("float32", 12), way("bfloat16", 15)])["speed"] == 12
    assert ts.fastest([way("float32", 10), way("bfloat16", 13), way("bfloat16", 11)])["speed"] == 13
    assert ts.fastest([way("bfloat16", 5)])["speed"] == 5


def data(n_items, phase, seconds=0.5):
    rirs = rir_set(decaying_rir(0.3, delay=40, f_hi=None), decaying_rir(0.8, delay=90, seed=1, f_hi=None))
    ds = ReverbSpeechDataset([syllables(1.6, seed=k) for k in range(4)], rirs, n_items=n_items, crop_s=seconds, f_hi=None, seed=3)
    ds.set_epoch(1 + list(ts.SECONDS).index(phase))
    return ds


class Scale(torch.nn.Module):  # a network with one number to learn
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))

    def enhance(self, x):
        return x + self.weight * torch.roll(x, 1, -1)


def test_the_learning_rate_falls_once_over_both_phases(tmp_path):
    x, y = (torch.tensor(v[None]) for v in data(1, "short").recording(0, 1.5))
    model, state, rates = Scale(), None, []
    for phase, epochs, seconds, batch in (("short", range(3), 0.5, 4), ("long", range(3, 4), 2.0, 2)):
        ds = data(16, phase)
        state = train(model, DryRecordings(ds, seconds), Reverberator(ds), (x, y), epochs, 4, False, tmp_path / phase, state and state["optimizer"], batch, 1e-3, fall=range(4), report=lambda line: None)
        rates += [h["lr"] for h in state["history"]]
    # the rate of the last step of every epoch: one step in each short epoch, two in the long one
    expected = [0.5e-3 * (1 + np.cos(np.pi * done)) for done in (0, 1 / 4, 2 / 4, 7 / 8)]
    assert np.allclose(rates, expected, rtol=1e-9)


def test_a_loss_that_breaks_down_stops_the_training_before_it_is_saved(tmp_path):
    ds, model = data(8, "short"), Scale()
    model.weight.data.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        train(model, DryRecordings(ds, 0.5), Reverberator(ds), tuple(torch.tensor(v[None]) for v in ds[0]), range(1), 4, False, tmp_path / "state", report=lambda line: None)
    assert not (tmp_path / "state").exists()


def test_a_training_that_broke_down_starts_once_more_and_remembers_it(tmp_path):
    tried = []

    def once(lr, states, breaks=True):
        tried.append((lr, states.name))
        if breaks and lr > 5e-4:
            raise FloatingPointError("the loss broke down in epoch 3")
        return "network", "state"

    assert ts.with_a_second_try(once, 9e-4, tmp_path / "ours") == ("network", "state", 9e-4 / 3)
    ts.with_a_second_try(once, 9e-4, tmp_path / "ours")  # as after an interruption: straight to the second try
    assert tried == [(9e-4, "ours"), (9e-4 / 3, "ours_second_try"), (9e-4 / 3, "ours_second_try")]
    assert ts.with_a_second_try(lambda *a: once(*a, breaks=False), 9e-4, tmp_path / "other")[-1] == 9e-4


def test_both_phases_and_both_networks_draw_as_planned():
    speech, rirs = [syllables(1.6, seed=k) for k in range(20)], rir_set(decaying_rir(0.3, delay=40, f_hi=None), decaying_rir(0.8, delay=90, seed=1, f_hi=None))
    draws = lambda seed, phase: [tuple(ts.recordings_of(speech, rirs, seed, phase, 30).draw(i).values()) for i in range(30)]
    assert draws(1, "short") == draws(1, "short")  # what a network sees does not depend on the network
    assert draws(1, "short") != draws(1, "long") and draws(1, "short") != draws(2, "short")


def test_16_bits_are_enough_for_the_stored_outputs(tmp_path):
    y = np.stack([syllables(1.0, seed=k) * 10.0**k for k in range(3)])
    sn.save_outputs(tmp_path / "outputs", y, inputs=y[:, ::1600])
    assert min(si_sdr(sn.output(tmp_path / "outputs", i), y[i]) for i in range(3)) > 70
    assert np.array_equal(np.load(tmp_path / "outputs.npz")["inputs"], y[:, ::1600])


def test_a_guide_from_the_output_of_a_mask_is_that_mask_in_the_same_frames():
    from awm.crn_numpy import apply_mask, stft

    x = np.random.default_rng(0).standard_normal(FS).astype(np.float32)
    mask = np.ones(stft(x).shape, dtype=np.float32)
    mask[:, 60:] = 0.25
    guide = sn.as_mask(apply_mask(mask, x), x)
    n = min(guide.shape[1], mask.shape[1])
    level = np.median(guide, axis=0)[:n]
    assert np.allclose(level[5:57], 1, atol=0.02) and np.allclose(level[63 : n - 5], 0.25, atol=0.02)
    assert 0.3 < level[59] < 1 and 0.25 < level[60] < 0.95  # the change lies between frame 59 and 60, not one frame off


def test_who_goes_on_to_the_test_sets():
    new, ours = sn.NETWORKS["spatialnet"], sn.NETWORKS["ours"]
    go = lambda a, b, old: sn.decide({new: a, ours: b, sn.OLD: old})
    assert go(3.3, 2.75, 2.65) == {new: True, ours: False}
    assert go(3.3, 2.9, 2.65) == {new: False, ours: True}  # ahead of the old ones, but not of ours after the same training
    assert go(3.1, 2.4, 2.65) == {new: False, ours: False}  # longer training made ours worse: the old ones count


def test_the_four_questions():
    def answers(lead, one_filter=None):
        when = {str(k + 1): (lead[k] if k < len(lead) else 0.0, 0.1) for k in range(10)} | {"3 to 10": (lead[2] if len(lead) > 2 else 0.0, 0.1)}
        minus = {s: {f: dict(when) for f in "abcde"} for s in ("new", "mit", "move", "ace")}
        for (s, f, second), value in (one_filter or {}).items():
            minus[s][f][second] = value
        return list(sn.verdict(minus).values())

    assert answers([1.0, 0.8, 0.0, 1.0]) == ["confirmed", "confirmed", "confirmed", 2, "open"]
    assert answers([1.0, 0.1]) == ["confirmed", "confirmed", "open", 1, "open"]  # below 0.2 dB
    assert answers([1.0, 0.8, 0.5], {("mit", "c", "1"): (0.3, 0.4)}) == ["open", "confirmed", "open", 0, "confirmed"]
    assert answers([1.0, 0.8, 0.5], {("mit", "c", "2"): (-0.3, 0.1)}) == ["confirmed", "confirmed", "contradicted", 1, "confirmed"]
    assert answers([1.0], {("ace", "a", "1"): (-0.3, 0.1)})[1] == "contradicted"


def test_what_guided_filters_lose_by_the_finished_output_is_taken_off_the_lead():
    minus = {s: {f: {w: (0.5, 0.2) for w in sn.SPANS} for f in (*sn.BLIND, *sn.GUIDED.values())} for s in ("new", "mit", "move", "ace")}
    loss = {s: {f: {**dict.fromkeys(sn.SPANS, [0.0, 0.1]), "1": [0.4 if s == "ace" else -0.3, 0.1]} for f in sn.GUIDED.values()} for s in minus}
    less = sn.without_loss(minus, loss)
    guided, blind = sn.GUIDED[sn.fs.WHOLE], sn.BLIND[0]
    assert less["ace"][guided]["1"] == (pytest.approx(0.1), 0.2) and less["ace"][blind] == minus["ace"][blind]
    assert less["new"][guided]["1"] == (0.5, 0.2)  # a gain is not credited
    question = "2. the first second after a change of position belongs to it"
    assert sn.verdict(minus)[question] == "confirmed" and sn.verdict(less)[question] == "open"


def test_three_guided_filters_and_a_shared_setting_is_scored_once():
    chosen = {n: {"idea": sn.fs.KALMAN, "settings": {"taps": taps}} for n, taps in zip(sn.GUIDED.values(), (40, 10, 10))}
    jobs, same = sn.jobs_of(chosen)
    assert len(jobs) == 2 and same[sn.GUIDED[sn.ALONE]] == sn.GUIDED[sn.fs.EARLY] and {m for _, m, _ in jobs} == {sn.tc.TRACKING_DNN_WPE}


def test_from_the_scores_to_the_four_answers():
    """Made-up scores in 20 rooms: SpatialNet leads for three seconds after the start and for one after a change, and loses later."""
    rng, rooms, summary = np.random.default_rng(0), np.repeat(np.arange(20), 2), {}
    lead = {sn.fs.START: [1, 1, 1, 0, 0, 0, -1, -1, -1, -1], sn.fs.CHANGE: [0] * 10 + [1] + [0] * 9}
    for name, (kind, *_) in sn.fs.SETS.items():
        noise = lambda: 0.05 * rng.standard_normal((len(rooms), len(lead[kind])))
        gains = {n: 2 + noise() for n in (*sn.BLIND, *sn.GUIDED.values())} | {sn.NETWORKS["spatialnet"]: 2 + noise() + lead[kind]}
        summary[name] = sn.summarise(gains, rooms, kind)["online SpatialNet minus"]
    assert all(len(s) == 5 for s in summary.values())
    assert list(sn.verdict(summary).values()) == ["confirmed", "confirmed", "confirmed", 3, "contradicted"]


def test_gains_by_how_reverberant_the_input_is():
    """Made-up scores: SpatialNet is 1 dB better where the input is reverberant and 2 dB worse where it is nearly dry; a group from two rooms is left out."""
    rng, rooms = np.random.default_rng(0), np.repeat(np.arange(30), 4)
    before = np.tile([0.0, 7.0, 20.0, 20.0], 30)
    before[(before == 7) & (rooms > 1)] = 0.0
    ours = 1 + 0.05 * rng.standard_normal((120, 20))
    better = ours + np.where(before > 15, -2.0, 1.0)[:, None]
    rows = sn.by_input({sn.NETWORKS["spatialnet"]: better, sn.OLD: ours}, rooms, before, 10)
    assert [(r["from"], r["to"], r["recordings"], r["rooms"]) for r in rows] == [(None, 5.0, 58, 30), (15.0, None, 60, 30)]
    np.testing.assert_allclose([r["online SpatialNet minus our network"][0] for r in rows], [1, -2], atol=1e-9)


def test_training_rooms_are_compared_as_means_over_rooms():
    """Three recordings of one room weigh as much as one of another."""
    s = rooms_check.summary([[1, 5, 1, 1, 1], [1, 5, 1, 1, 1], [1, 5, 1, 1, 1], [2, 9, 3, 2, 1]])
    assert s["rooms"] == 2 and s["input"][0] == 7 and [s[n][0] for n in rooms_check.NETWORKS] == [2, 1.5, 1]
    assert s["online SpatialNet"][1] == pytest.approx(12.706 * 2 / 2**0.5 / 2**0.5, rel=1e-3)  # t distribution, one degree of freedom
    # SpatialNet is ahead by 2 dB in its training rooms (room 1 counts once, not three times) and by 1 dB elsewhere, ours by 0.5 dB in both
    training, validation = [[1, 5, 4, 1.5, 1]] * 3 + [[2, 5, 2, 1.5, 1]], [[1, 5, 2, 1.5, 1], [2, 5, 3, 2.5, 2]]
    r = rooms_check.remembered({"training rooms": training, "validation rooms": validation})
    assert [round(m, 9) for m, _ in r.values()] == [1, 0] and r["online SpatialNet"][1] == pytest.approx(1.96) and r["our network after the same training"][1] == 0


SMALL = dict(num_layers=2, dim_hidden=16, dim_ffn=32, dim_squeeze=4)


@real
def test_spatialnet_waits_for_32_ms_and_no_more():
    torch.manual_seed(0)
    net = spatialnet.SpatialNet(CODE, **SMALL).eval()

    @torch.no_grad()
    def enhance(x):
        return net.enhance(torch.tensor(x[None], dtype=torch.float32))[0].numpy()

    assert spatialnet.HOP < lookahead(enhance, 0.05 * np.random.default_rng(0).standard_normal(FS), spatialnet.HOP) <= spatialnet.N_FFT


@real
def test_spatialnet_learns_a_few_recordings():
    torch.manual_seed(0)
    x, y = (torch.tensor(np.stack(v)) for v in zip(*(data(2, "short")[i] for i in range(2))))
    net = spatialnet.SpatialNet(CODE, **SMALL)
    opt, losses = torch.optim.Adam(net.parameters(), lr=3e-3), []
    for _ in range(60):
        loss = piece_loss(net.enhance(x), y, x.shape[-1])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        losses.append(-loss.item())
    before = -piece_loss(x, y, x.shape[-1]).item()
    assert losses[-1] > before + 2, (before, losses[::10])
