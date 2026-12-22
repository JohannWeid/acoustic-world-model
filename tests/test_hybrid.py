import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

from awm.audio import band_limit
from awm.hybrid import direct_index, hybrid_rir, hybrid_rirs
from awm.metrics import schroeder_rt60
from awm.speech import ReverbSpeechDataset, Utterance
from synthetic import FS, F_HI, decaying_rir, rir_set


def band_pass(x, lo, hi):
    return sosfiltfilt(butter(6, [lo, hi], btype="band", fs=FS, output="sos"), x)


def high_pass(x, f):
    return sosfiltfilt(butter(6, f, btype="high", fs=FS, output="sos"), x)


def make(rt60, seed=0, direct=8.0):
    """A known full-band RIR, its band-limited version (what the solver gives) and the hybrid."""
    full = decaying_rir(rt60, seed=seed, f_hi=None, direct=direct)
    low = decaying_rir(rt60, seed=seed, direct=direct)
    return full, low, hybrid_rir(low, rt60, FS, F_HI, np.random.default_rng(100 + seed))


def low_band_change_db(a, b):
    """Energy of a - b below 0.7 f_cross, relative to b there, in dB."""
    f, p_diff = welch(a - b, FS, nperseg=1024)
    _, p_ref = welch(b, FS, nperseg=1024)
    below = f < 0.7 * F_HI
    return 10 * np.log10(p_diff[below].sum() / p_ref[below].sum())


def test_low_band_is_the_solver_rir():
    """Below the crossover the hybrid is the solver RIR, up to filter leakage of about -55 dB."""
    _, low, hy = make(0.5)
    assert low_band_change_db(hy, band_limit(low, FS, F_HI)) < -40


def test_high_band_matches_a_known_full_band_rir():
    """Direct sound and late reverberation above the crossover have the level of the true RIR."""
    for rt60, seed in ((0.3, 0), (0.6, 1), (0.9, 2)):
        full, low, hy = make(rt60, seed)
        d = direct_index(low)
        assert d == 40
        direct_db = 20 * np.log10(abs(high_pass(hy, 1.5 * F_HI)[d]) / abs(high_pass(full, 1.5 * F_HI)[d]))
        late = slice(d + int(0.02 * FS), None)
        f, p_hy = welch(hy[late], FS, nperseg=512)
        _, p_full = welch(full[late], FS, nperseg=512)
        band = (f >= 1.5 * F_HI) & (f < 7000)
        late_db = 10 * np.log10(p_hy[band].mean() / p_full[band].mean())
        assert abs(direct_db) < 2.0, (rt60, direct_db)
        assert abs(late_db) < 2.0, (rt60, late_db)


def test_high_band_decays_with_the_room_rt60():
    for rt60 in (0.3, 0.9):
        _, _, hy = make(rt60)
        measured = schroeder_rt60(band_pass(hy, 2000, 4000), FS)
        assert abs(measured / rt60 - 1) < 0.05, (rt60, measured)


def test_direct_sound_stays_first_for_either_polarity():
    """The dataset aligns RIRs on their largest early peak; the high band must not move it."""
    for sign in (1.0, -1.0):
        low = sign * decaying_rir(0.6, direct=8.0)
        hy = hybrid_rir(low, 0.6, FS, F_HI, np.random.default_rng(0))
        assert direct_index(hy) == direct_index(low) == 40
        assert np.sign(hy[40]) == sign


def test_hybrid_rirs_is_deterministic_per_row():
    rirs = rir_set(decaying_rir(0.4, direct=8.0), decaying_rir(0.8, seed=1, direct=8.0), rt60=0.5)
    a, b, c = hybrid_rirs(rirs, seed=0), hybrid_rirs(rirs, seed=0), hybrid_rirs(rirs, seed=1)
    assert np.array_equal(a.rirs, b.rirs)
    assert not np.allclose(a.rirs, c.rirs)
    # a different seed changes only the synthetic high band
    assert low_band_change_db(c.rirs[0], a.rirs[0]) < -40
    assert np.array_equal(a.rt60, rirs.rt60) and np.array_equal(a.room, rirs.room)


def test_full_band_dataset_carries_energy_above_the_solver_band(tmp_path):
    import soundfile as sf

    rng = np.random.default_rng(0)
    utts = []
    for k in range(2):
        path = tmp_path / f"{k}.flac"
        sf.write(path, rng.standard_normal(4 * FS) * 0.1, FS)
        utts.append(Utterance(speaker=str(k), path=path))
    solver = rir_set(decaying_rir(0.5, direct=8.0), rt60=0.5)

    def share_above(ds):
        x, _ = ds[0]
        f, p = welch(x, FS, nperseg=512)
        return p[f > 2000].sum() / p.sum()

    band_limited = ReverbSpeechDataset(utts, solver, n_items=1)
    full_band = ReverbSpeechDataset(utts, hybrid_rirs(solver), n_items=1, f_hi=None)
    assert share_above(band_limited) < 1e-4
    assert share_above(full_band) > 0.3


def test_direct_impulse_goes_where_the_direct_sound_is():
    """With the direct sound given (from the geometry), the high-band impulse sits there even if a later
    reflection is louder; `hybrid_rirs` takes it from `RirSet.direct` and keeps it."""
    reflection = np.zeros(FS)
    reflection[200] = 16.0  # 10 ms after the direct sound at 40, twice as loud once band-limited
    low = decaying_rir(0.6, direct=8.0) + band_limit(reflection, FS, F_HI)
    assert direct_index(low) == 200
    for direct, expected in ((40, 40), (None, 200)):
        hy = hybrid_rir(low, 0.6, FS, F_HI, np.random.default_rng(0), direct=direct)
        assert np.argmax(np.abs(high_pass(hy, 1.5 * F_HI)[:400])) == expected
    rirs = rir_set(low)
    rirs = type(rirs)(rirs=rirs.rirs, rt60=rirs.rt60, room=rirs.room, fs=FS, direct=np.array([40]))
    out = hybrid_rirs(rirs)
    assert np.array_equal(out.direct, [40])
    assert np.argmax(np.abs(high_pass(out.rirs[0].astype(float), 1.5 * F_HI)[:400])) == 40
