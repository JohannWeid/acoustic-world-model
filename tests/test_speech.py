from pathlib import Path

import numpy as np
import pytest

from awm.audio import band_limit, early_target, si_sdr
from awm.fdtd import Room, impulse_responses
from awm.speech import (
    ReverbSpeechDataset,
    RirSet,
    Utterance,
    list_librispeech,
    load_rirs,
    split_by_speaker,
)
from synthetic import F_HI, FS, decaying_rir, noise_speech, rir_set


def test_items_have_crop_length_and_float32():
    ds = ReverbSpeechDataset(noise_speech(), rir_set(decaying_rir(0.5)), n_items=4, crop_s=3.0)
    x, y = ds[0]
    assert x.shape == y.shape == (3 * FS,)
    assert x.dtype == y.dtype == np.float32
    assert np.isclose(np.sqrt(np.mean(x.astype(float) ** 2)), ds.level, rtol=1e-4)


def test_context_is_the_speech_before_the_crop():
    # Without reverberation the last samples are the item itself, and the context is the end of what the
    # speaker said before: the start of the utterance and then the utterance before it in the list.
    h = np.zeros(FS // 2)
    h[40] = 1.0
    speech = noise_speech()
    ds = ReverbSpeechDataset(speech, rir_set(h), n_items=4, crop_s=3.0, f_hi=None)
    for i in range(4):
        x, y = ds[i]
        longer, target, n = ds.with_context(i, 6.0)
        assert n == 6 * FS and len(longer) == n + ds.crop
        assert np.allclose(longer[n:], x, atol=1e-6) and np.allclose(target, y, atol=1e-6)
        d = ds.draw(i)
        k = d["utterance"]
        said = np.concatenate([speech[(k - 2) % 3], speech[(k - 1) % 3], speech[k]])
        s = 2 * len(speech[0]) + ds.crop_start(d, len(speech[k]))
        assert si_sdr(longer[:n].astype(float), said[s - n : s]) > 60


def test_context_only_adds_the_tail_of_earlier_speech_to_the_crop():
    ds = ReverbSpeechDataset(noise_speech(), rir_set(decaying_rir(0.5)), n_items=4, crop_s=3.0)
    for i in range(4):
        x, _ = ds[i]
        longer, _, n = ds.with_context(i, 6.0)
        # 60 dB of decay after 0.5 s: from 1 s on, only the common gain may differ
        assert si_sdr(longer[n + FS :].astype(float), x[FS:].astype(float)) > 40


def test_recording_ends_with_the_item_and_has_a_target_throughout():
    h = np.zeros(FS // 2)
    h[40], h[40 + FS // 5] = 1.0, 0.5  # an echo after 200 ms, later than the 50 ms the target keeps
    ds = ReverbSpeechDataset(noise_speech(), rir_set(h), n_items=3, crop_s=3.0, f_hi=None)
    for i in range(3):
        x, y = ds.recording(i, 6.0)
        longer, target, n = ds.with_context(i, 6.0)
        assert len(x) == len(y) == 9 * FS
        assert np.array_equal(x, longer) and np.array_equal(y[n:], target)
        echo = np.concatenate([np.zeros(FS // 5), 0.5 * y[: -FS // 5]])
        assert np.allclose(x[FS // 5 :], (y + echo)[FS // 5 :], atol=1e-5)


def test_delay_only_rir_returns_the_band_limited_clean_crop():
    h = np.zeros(FS // 2)
    h[40] = 1.0  # pure travel time, removed by the alignment
    ds = ReverbSpeechDataset(noise_speech(), rir_set(h), n_items=3)
    for i in range(3):
        x, y = ds[i]
        d = ds.draw(i)
        clean = band_limit(noise_speech()[d["utterance"]], FS, F_HI)
        s = ds.crop_start(d, len(clean))
        ref = clean[s : s + ds.crop]
        assert np.allclose(x, y, atol=1e-6)
        assert si_sdr(x.astype(float), ref) > 60


def test_target_is_the_early_part_of_the_same_draw():
    ds = ReverbSpeechDataset(noise_speech(), rir_set(decaying_rir(0.6)), n_items=2, early_ms=50)
    x, y = ds[1]
    d = ds.draw(1)
    clean = ds.clean(d["utterance"])
    s = ds.crop_start(d, len(clean))
    expected = early_target(clean, ds.rirs.rirs[d["rir"]], FS, 50)[s : s + ds.crop]
    assert si_sdr(y.astype(float), expected) > 60


def test_draws_are_fixed_within_an_epoch_and_change_between_epochs():
    speech = noise_speech(n_signals=5)
    rirs = rir_set(*(decaying_rir(0.5, seed=k) for k in range(5)))
    a = ReverbSpeechDataset(speech, rirs, n_items=8, seed=3)
    b = ReverbSpeechDataset(speech, rirs, n_items=8, seed=3)
    assert all(np.array_equal(a[i][0], b[i][0]) for i in range(3))
    first = [a.draw(i) for i in range(8)]
    a.set_epoch(1)
    assert [a.draw(i) for i in range(8)] != first
    with pytest.raises(IndexError):
        a.draw(8)


def test_output_carries_nothing_above_the_solver_band():
    ds = ReverbSpeechDataset(noise_speech(), rir_set(decaying_rir(0.5)), n_items=2)
    x, y = ds[0]
    for sig in (x, y):
        power = np.abs(np.fft.rfft(sig.astype(float))) ** 2
        f = np.fft.rfftfreq(len(sig), 1 / FS)
        assert power[f > 1.5 * F_HI].sum() < 1e-4 * power.sum()


def test_longer_rt60_lowers_si_sdr_of_the_reverberant_input():
    def mean_si_sdr(rt60):
        rirs = rir_set(*(decaying_rir(rt60, seed=k) for k in range(3)), rt60=rt60)
        ds = ReverbSpeechDataset(noise_speech(), rirs, n_items=6)
        return np.mean([si_sdr(*(s.astype(float) for s in ds[i])) for i in range(6)])

    short, long_ = mean_si_sdr(0.2), mean_si_sdr(0.9)
    assert short > long_ + 3.0


def test_short_utterance_is_zero_padded():
    ds = ReverbSpeechDataset(noise_speech(seconds=1.0), rir_set(decaying_rir(0.4)), n_items=1)
    x, y = ds[0]
    assert x.shape == (ds.crop,)
    # after the speech and its reverberation have ended, both signals are silent
    assert np.abs(x[2 * FS :]).max() < 1e-6 and np.abs(y[2 * FS :]).max() < 1e-6


def test_speaker_split_is_disjoint_and_complete():
    utts = [Utterance(f"spk{k % 20}", Path(f"{k}.flac")) for k in range(200)]
    parts = split_by_speaker(utts, seed=1)
    speakers = {name: {u.speaker for u in us} for name, us in parts.items()}
    assert len(speakers["train"]) == 16 and len(speakers["val"]) == 2 and len(speakers["test"]) == 2
    assert not (speakers["train"] & speakers["test"]) and not (speakers["val"] & speakers["test"])
    assert sum(len(us) for us in parts.values()) == len(utts)
    assert split_by_speaker(utts, seed=1) == parts


def test_reads_librispeech_layout(tmp_path):
    sf = pytest.importorskip("soundfile")
    rng = np.random.default_rng(0)
    for spk in ("19", "84"):
        folder = tmp_path / spk / "121"
        folder.mkdir(parents=True)
        for k in range(2):
            sf.write(folder / f"{spk}-121-000{k}.flac", 0.1 * rng.standard_normal(FS * 4), FS)
    utts = list_librispeech(tmp_path)
    assert [u.speaker for u in utts] == ["19", "19", "84", "84"]
    ds = ReverbSpeechDataset(utts, rir_set(decaying_rir(0.5)), n_items=2)
    x, y = ds[0]
    assert x.shape == (ds.crop,) and np.all(np.isfinite(x))


def test_load_rirs_keeps_rooms_apart(tmp_path):
    n_rooms, n_mics, n = 10, 3, 100
    rirs = np.arange(n_rooms * n_mics * n, dtype=np.float32).reshape(n_rooms, n_mics, n)
    meta = np.zeros((n_rooms, 4))
    meta[:, 2] = np.linspace(0.2, 1.0, n_rooms)
    split = np.array(["train"] * 8 + ["val", "test"], dtype="<U5")
    arrival = np.full((n_rooms, n_mics), 10.5 / FS)
    np.savez(tmp_path / "r.npz", rirs=rirs, meta=meta, split=split, fs=FS, arrival=arrival)
    train, test = load_rirs(tmp_path / "r.npz", "train"), load_rirs(tmp_path / "r.npz", "test")
    assert train.rirs.shape == (8 * n_mics, n) and test.rirs.shape == (n_mics, n)
    assert not set(train.room) & set(test.room)
    assert np.array_equal(test.rirs[1], rirs[9, 1])
    assert np.allclose(test.rt60, 1.0)
    assert np.all(test.direct == 15)  # rising values: the last of the 6 samples searched from sample 10
    np.savez(tmp_path / "old.npz", rirs=rirs, meta=meta, split=split, fs=FS)
    with pytest.raises(ValueError, match="arrival"):
        load_rirs(tmp_path / "old.npz", "test")


def test_dataset_aligns_on_the_stored_direct_sound():
    """The target keeps what follows the direct sound in `RirSet.direct`, not the largest peak."""
    h = np.zeros(FS // 2)
    h[40], h[40 + int(0.03 * FS)] = 0.5, 1.0  # a louder reflection 30 ms after the direct sound
    rirs = RirSet(rirs=h[None], rt60=np.full(1, 0.5), room=np.zeros(1, int), fs=FS, direct=np.array([40]))
    ds = ReverbSpeechDataset(noise_speech(), rirs, n_items=2, early_ms=50)
    x, y = ds[0]
    d = ds.draw(0)
    clean = ds.clean(d["utterance"])
    s = ds.crop_start(d, len(clean))
    assert np.allclose(x, y, atol=1e-6)  # the reflection is inside the 50 ms kept in the target
    assert si_sdr(y.astype(float), early_target(clean, h, FS, 50, start=40)[s : s + ds.crop]) > 60
    assert si_sdr(y.astype(float), early_target(clean, h, FS, 50)[s : s + ds.crop]) < 10


def test_simulated_rir_end_to_end():
    room = Room(width=3.0, height=2.5, rt60=0.4)
    h = impulse_responses(room, (0.8, 0.8), [(2.0, 1.2), (2.4, 1.9)], duration=0.4)
    rirs = RirSet(rirs=h, rt60=np.full(2, 0.4), room=np.zeros(2, int), fs=FS)
    ds = ReverbSpeechDataset(noise_speech(), rirs, n_items=4, crop_s=2.0)
    for i in range(4):
        x, y = (s.astype(float) for s in ds[i])
        assert np.all(np.isfinite(x))
        # reverberation is a real distortion, but the target is still recognisable in the input
        assert 0.0 < si_sdr(x, y) < 25.0


def positions_in_one_room(*rirs, position=None):
    s = rir_set(*rirs)
    return RirSet(rirs=s.rirs, rt60=s.rt60, room=np.zeros(len(rirs), dtype=int), fs=FS,
                  position=None if position is None else np.array(position, dtype=float))


def test_moving_to_the_same_position_changes_nothing():
    ds = ReverbSpeechDataset(noise_speech(), positions_in_one_room(decaying_rir(0.5), decaying_rir(0.5, seed=1)), n_items=3, f_hi=None)
    for i in range(3):
        moved, stayed = ds.moved(i, 5.0, change=4.0, first=ds.draw(i)["rir"]), ds.recording(i, 5.0)
        assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(moved, stayed))


def test_a_change_of_position_is_forgotten_once_the_reverberation_has_died_away():
    a, b = np.zeros(FS // 2), np.zeros(FS // 2)
    a[40], a[40 + 4000], b[70], b[70 + 1000] = 1.0, 0.5, 0.7, -0.4  # echoes after 250 ms (late) and 62.5 ms
    speech = noise_speech()
    ds = ReverbSpeechDataset(speech, positions_in_one_room(a, b), n_items=6, f_hi=None)
    change, fade = 4 * FS, FS // 100
    for i in range(6):
        d = ds.draw(i)
        first = ds.first_position(i)
        assert first == 1 - d["rir"]
        (x, y), (xs, ys) = ds.moved(i, 5.0, change=4.0), ds.recording(i, 5.0)
        assert len(x) == len(y) == 5 * FS + ds.crop
        # before the change: the other position, up to the common gain
        before = ds.moved(i, 5.0, change=8.0, first=first)
        assert np.allclose(x[:change], before[0][:change], atol=1e-6)
        assert si_sdr(y[:change].astype(float), ys[:change].astype(float)) > 60  # both targets hold only the direct sound
        assert np.isclose(np.std(y[:change]) / np.std(ys[:change]), 0.7 if first else 1 / 0.7, rtol=1e-3)
        # after it the old echo of the first position is heard instead of that of the second: once the longer of the two
        # has died away, nothing tells the recordings apart
        echo = 4000
        assert np.abs(x - xs)[change + fade : change + echo].max() > 0.01
        assert np.allclose(x[change + echo + fade :], xs[change + echo + fade :], atol=1e-6)
        assert np.allclose(y[change + fade :], ys[change + fade :], atol=1e-6)


def test_first_position_is_in_the_same_room_and_far_enough():
    h = [decaying_rir(0.3, seed=k) for k in range(5)]
    s = rir_set(*h)
    rirs = RirSet(rirs=s.rirs, rt60=s.rt60, room=np.array([4, 4, 4, 7, 7]), fs=FS,
                  position=np.array([[1.0, 1.0], [1.3, 1.0], [1.0, 1.6], [1.0, 1.0], [3.0, 1.0]]))
    assert rirs.other_positions(0, 0.5).tolist() == [2]
    assert rirs.other_positions(2, 0.5).tolist() == [0, 1]
    ds = ReverbSpeechDataset(noise_speech(), rirs, n_items=40)
    chosen = {(ds.draw(i)["rir"], ds.first_position(i)) for i in range(40)}
    assert chosen == {(0, 2), (1, 2), (2, 0), (2, 1), (3, 4), (4, 3)}
    near = RirSet(rirs=s.rirs[:2], rt60=s.rt60[:2], room=np.zeros(2, dtype=int), fs=FS, position=np.array([[1.0, 1.0], [1.3, 1.0]]))
    with pytest.raises(ValueError, match="second position"):
        ReverbSpeechDataset(noise_speech(), near, n_items=1).first_position(0)
