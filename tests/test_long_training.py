import numpy as np
import pytest

torch = pytest.importorskip("torch")

from awm.audio import si_sdr  # noqa: E402
from awm.long_training import DryRecordings, Reverberator, enhance, piece_loss, train, validate  # noqa: E402
from awm.models import CrnConfig, MaskCRN  # noqa: E402
from awm.speech import ReverbSpeechDataset  # noqa: E402
from synthetic import FS, decaying_rir, noise_speech, rir_set, syllables  # noqa: E402

SMALL = CrnConfig(n_bins=33, channels=(2, 2), hidden=8, gru_layers=1)


def data(n_items=8, crop_s=1.0, signals=None):
    rirs = rir_set(decaying_rir(0.3, delay=40, f_hi=None), decaying_rir(0.8, delay=90, seed=1, f_hi=None))
    signals = [syllables(1.6, seed=k) for k in range(4)] if signals is None else signals
    return ReverbSpeechDataset(signals, rirs, n_items=n_items, crop_s=crop_s, f_hi=None, seed=3)


def small_model(seed=0):
    torch.manual_seed(seed)
    return MaskCRN(SMALL)


@pytest.mark.parametrize("seconds", [1.0, 4.0])
def test_batches_equal_the_recordings_made_on_the_cpu(seconds):
    # 4 s from utterances of 1.6 s: some items begin in the speaker's first utterance, others wrap around
    ds = data(signals=noise_speech(3, seconds=1.6))
    recordings, reverb = DryRecordings(ds, seconds), Reverberator(ds)
    dry, index = torch.utils.data.default_collate([recordings[i] for i in range(8)])
    assert len(set(index.tolist())) == 2  # both RIRs, whose direct sounds arrive at different times
    x, y = reverb(dry, index)
    assert x.shape == y.shape == (8, int(seconds * FS))
    for i in range(8):
        x_cpu, y_cpu = ds.recording(i, seconds - 1.0)
        assert np.abs(x[i].numpy() - x_cpu).max() < 1e-5 * np.abs(x_cpu).max()
        assert np.abs(y[i].numpy() - y_cpu).max() < 1e-5 * np.abs(y_cpu).max()


def test_only_the_long_way_can_use_earlier_pieces():
    # float64: an untrained network forgets fast, and in float32 the rest soon disappears in the rounding
    model, piece = small_model().double().eval(), FS
    a = torch.tensor(np.stack([syllables(3.0, seed=k) for k in range(2)]))
    b = a.clone()
    b[:, :piece] = 3 * a[:, :piece].flip(-1)  # another first piece, the other two unchanged
    with torch.no_grad():
        change = {forget: (enhance(model, a, piece, forget) - enhance(model, b, piece, forget)).abs() for forget in (True, False)}
    assert change[True][:, piece:].max() == 0
    # not only through the STFT frames across the border, which end after 32 ms: still there 0.1 s later
    assert change[False][:, piece + FS // 10 :].max() > 1e-10
    assert change[True][:, :piece].max() > 0


def test_loss_scores_every_piece_on_its_own():
    rng = np.random.default_rng(0)
    y = rng.standard_normal((2, 3 * FS))
    est = y + rng.standard_normal(y.shape) * np.repeat([0.1, 0.3, 1.0], FS)
    est[:, FS : 2 * FS] *= 5  # the level of a piece does not matter
    expected = np.mean([si_sdr(e[k * FS : (k + 1) * FS], r[k * FS : (k + 1) * FS]) for e, r in zip(est, y) for k in range(3)])
    assert abs(-piece_loss(torch.tensor(est), torch.tensor(y), FS).item() - expected) < 1e-6


def test_validation_gives_the_gain_per_piece():
    class Halves(torch.nn.Module):  # takes away half of the disturbance, in the second piece only
        def __init__(self, noise):
            super().__init__()
            self.noise, self.dummy = noise, torch.nn.Parameter(torch.zeros(1))

        def enhance(self, x):
            return x - 0.5 * self.noise

    y = torch.randn(1, 2 * FS)
    noise = 0.1 * torch.randn(1, 2 * FS)
    x = y + noise
    noise[:, :FS] = 0
    assert np.allclose(validate(Halves(noise), x, y, FS), [0, 6.02], atol=0.05)


def test_the_long_way_learns_a_task_that_needs_memory():
    """Noise in two bands; wanted is the band that was heard alone in the first piece. Without memory the later pieces cannot be
    solved: both bands are equally loud, 0 dB. If training on real recordings shows no use of the past, the training code is not why."""
    piece, rng = 4096, np.random.default_rng(0)
    f = np.fft.rfftfreq(3 * piece, 1 / FS)
    bands = np.stack([(f > 100) & (f < 250), (f > 350) & (f < 500)])

    def batch(n):
        s = np.fft.irfft(np.fft.rfft(rng.standard_normal((n, 2, 3 * piece))) * bands)
        s *= 0.05 / s.std(axis=-1, keepdims=True)
        wanted, k = rng.integers(2, size=n), np.arange(n)
        other = s[k, 1 - wanted]
        other[:, :piece] = 0
        return tuple(torch.tensor(v, dtype=torch.float32) for v in (s[k, wanted] + other, s[k, wanted]))

    torch.manual_seed(0)
    model = MaskCRN(CrnConfig(n_bins=20, channels=(4,), hidden=16, gru_layers=1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    scores = []
    while len(scores) < 300 and (not scores or np.mean(scores[-5:]) < 10):  # 60 to 100 steps
        x, y = batch(8)
        estimate = enhance(model, x, piece, forget=False)
        opt.zero_grad()
        piece_loss(estimate, y, piece).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        scores.append(-piece_loss(estimate[:, 2 * piece :], y[:, 2 * piece :], piece).item())
    assert abs(scores[0]) < 1 and np.mean(scores[-5:]) > 10


def run(folder, forget, stops, start=None):
    """Train in as many sessions as `stops` has entries, each with a new model as after a lost connection."""
    ds = data(n_items=100)
    recordings, reverb = DryRecordings(ds, 2.0), Reverberator(ds)
    val = tuple(torch.tensor(np.stack(s)) for s in zip(*(ds.recording(i, 1.0) for i in range(90, 92))))
    for stop in stops:
        def report(line):
            if f"epoch {stop}:" in line:
                raise KeyboardInterrupt

        model = small_model(seed=0 if start is None else 7)
        if start is not None:
            model.load_state_dict(start["model"])
        try:
            state = train(model, recordings, reverb, val, range(2, 5), 4, forget, folder / "state.pt",
                          optimizer_state=start and start["optimizer"], batch=2, report=report)
        except KeyboardInterrupt:
            pass
    return state


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_an_interrupted_training_ends_with_the_same_network(tmp_path):
    whole = run(tmp_path / "a", False, [None])
    parts = run(tmp_path / "b", False, [3, 4, None])
    assert whole["epoch"] == parts["epoch"] == 5
    assert same(whole["model"], parts["model"]) and same(whole["best_model"], parts["best_model"])
    assert [h["train_si_sdr"] for h in whole["history"]] == [h["train_si_sdr"] for h in parts["history"]]
    assert not same(whole["model"], small_model().state_dict())


def test_two_branches_from_one_start_do_not_touch_each_other(tmp_path):
    start = run(tmp_path / "start", True, [None])
    alone = run(tmp_path / "a", False, [None], start)
    run(tmp_path / "b", True, [None], start)
    after = run(tmp_path / "c", False, [None], start)
    assert same(alone["model"], after["model"])
    assert not same(alone["model"], start["model"])
