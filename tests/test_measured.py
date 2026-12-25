"""Measured RIRs: resampling keeps the decay, the direct sound lands at a fixed index, the RT60 filter
and the AIR file selection do what the docstring says."""
import numpy as np
import pytest
from scipy.io import savemat

from awm.measured import MeasuredRir, ace_rirs, air_rirs, load_measured, measured_rirset, mit_rirs, prepare_rir, save_measured
from awm.metrics import band_rt60
from awm.speech import ReverbSpeechDataset

from synthetic import FS, noise_speech


def rir_at(fs, rt60, seconds=1.5, delay_s=0.02, seed=0):
    """Direct impulse after `delay_s`, then exponentially decaying full-band noise, at rate `fs`."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    h = 0.05 * rng.standard_normal(len(t)) * 10 ** (-3 * t / rt60)
    d = int(delay_s * fs)
    h[: d + int(0.003 * fs)] = 0.0
    h[d] = 1.0
    return h


@pytest.mark.parametrize("fs_in", [48000, 32000])
@pytest.mark.parametrize("rt60", [0.3, 0.8])
def test_prepare_keeps_decay_and_places_direct(fs_in, rt60):
    original = rir_at(fs_in, rt60)
    h = prepare_rir(original, fs_in, fs=FS, n=19200, pre=40)
    assert h.shape == (19200,)
    assert int(np.argmax(np.abs(h))) == 40
    # Resampling and cutting leave the measured decay unchanged; the measurement itself scatters
    # around the nominal value because one noise draw in a narrow band is a short sample.
    assert band_rt60(h, FS) == pytest.approx(band_rt60(original, fs_in), rel=0.01)
    assert band_rt60(h, FS) == pytest.approx(rt60, rel=0.2)


def test_prepare_pads_short_rirs_with_zeros():
    h = prepare_rir(rir_at(32000, 0.2, seconds=0.3), 32000, fs=FS, n=19200, pre=40)
    assert h.shape == (19200,)
    assert np.all(h[int(0.31 * FS):] == 0.0)


def test_rt60_filter_keeps_only_the_training_range():
    rirs = [MeasuredRir(f"r{rt}", f"p{rt}", rir_at(48000, rt), 48000) for rt in (0.1, 0.4, 0.9, 1.6)]
    rirset, names, places, table = measured_rirset(rirs, fs=FS, rt60_range=(0.2, 1.0))
    assert names == ["r0.4", "r0.9"]
    assert [t["kept"] for t in table] == [False, True, True, False]
    assert [places[k] for k in rirset.room] == ["p0.4", "p0.9"]
    assert rirset.rt60 == pytest.approx([0.4, 0.9], rel=0.2)


def test_air_selection(tmp_path):
    """Right channel, no dummy head where measured, frontal azimuth where several were measured."""
    def write(stem, fs=48000):
        info = {"fs": np.array([[fs]], dtype=np.uint16)}
        savemat(tmp_path / f"{stem}.mat", {"h_air": rir_at(fs, 0.4, seconds=0.2)[None, :], "air_info": info})

    for ch in (0, 1):
        for head in (0, 1):
            write(f"air_binaural_office_{ch}_{head}_1")
        for az in (0, 90, 180):
            write(f"air_binaural_stairway_{ch}_1_2_{az}")
        write(f"air_binaural_aula_carolina_{ch}_1_3_90_3")
        write(f"air_binaural_aula_carolina_{ch}_1_3_45_3")
    got = sorted((r.name, r.place, r.fs) for r in air_rirs(tmp_path))
    assert got == [
        ("air_binaural_aula_carolina_0_1_3_90_3", "aula_carolina", 48000),
        ("air_binaural_office_0_0_1", "office", 48000),
        ("air_binaural_stairway_0_1_2_90", "stairway", 48000),
    ]


def test_ace_folders_are_rooms(tmp_path):
    import soundfile as sf

    for room in ("Office_1", "Building_Lobby"):
        for position in "12":
            folder = tmp_path / "Single" / room / position
            folder.mkdir(parents=True)
            for kind in ("RIR", "Noise_Fan"):
                sf.write(folder / f"Single_x_{position}_{kind}.wav", rir_at(48000, 0.4, seconds=0.2), 48000)
    got = [(r.name, r.place, r.fs) for r in ace_rirs(tmp_path)]
    assert got == [(f"Single_x_{p}_RIR", room, 48000) for room in ("Building_Lobby", "Office_1") for p in "12"]


def test_mit_files_are_places(tmp_path):
    import soundfile as sf

    for k, place in enumerate(("Bedroom", "Office_Small")):
        sf.write(tmp_path / f"h{k:03d}_{place}_5txts.wav", rir_at(32000, 0.5, seconds=0.5), 32000)
    got = mit_rirs(tmp_path)
    assert [r.fs for r in got] == [32000, 32000]
    assert len({r.place for r in got}) == 2


def test_saved_set_feeds_the_dataset(tmp_path):
    """Round trip through the file, then a pure-delay RIR in the set returns the clean crop."""
    rirs = [MeasuredRir("a", "a", rir_at(48000, 0.5), 48000), MeasuredRir("b", "b", rir_at(48000, 0.7, seed=1), 48000)]
    rirset, names, places, table = measured_rirset(rirs, fs=FS)
    save_measured(tmp_path / "m.npz", rirset, names, places, table)
    loaded, names2, places2 = load_measured(tmp_path / "m.npz")
    assert names2 == names and places2 == places
    np.testing.assert_array_equal(loaded.rirs, rirset.rirs)

    loaded.rirs[0] = 0.0
    loaded.rirs[0, 40] = 1.0  # pure delay: reverberant input equals the target
    ds = ReverbSpeechDataset(noise_speech(2), loaded, n_items=8, f_hi=None)
    for i in range(len(ds)):
        x, y = ds[i]
        if ds.draw(i)["rir"] == 0:
            np.testing.assert_allclose(x, y, atol=1e-6)
            return
    pytest.fail("no item drew the pure-delay RIR")
