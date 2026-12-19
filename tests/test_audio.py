import numpy as np

from awm.audio import align_rir, band_limit, early_target, reverberate, si_sdr


def test_delta_rir_leaves_signal_unchanged():
    x = np.random.default_rng(0).standard_normal(2000)
    h = np.zeros(500)
    h[40] = 1.0  # pure delay, removed by the alignment
    assert np.allclose(reverberate(x, h), x)


def test_align_moves_direct_path_to_index_zero():
    h = np.zeros(1000)
    h[123] = 1.0
    h[300] = 0.3
    a = align_rir(h)
    assert np.argmax(np.abs(a)) == 0
    assert np.isclose(a[300 - 123], 0.3)


def test_early_target_drops_the_late_tail():
    fs = 16000
    x = np.random.default_rng(1).standard_normal(4000)
    h = np.zeros(8000)
    h[0] = 1.0
    h[int(0.2 * fs)] = 0.5  # 200 ms: late reflection
    assert np.allclose(early_target(x, h, fs, early_ms=50), x)
    assert not np.allclose(reverberate(x, h), x)


def test_si_sdr_properties():
    rng = np.random.default_rng(2)
    ref = rng.standard_normal(8000)
    assert si_sdr(3.0 * ref, ref) > 100  # scale invariant
    noisy = ref + 0.1 * rng.standard_normal(8000)
    assert 15 < si_sdr(noisy, ref) < 25  # noise at -20 dB gives about 20 dB
    assert si_sdr(rng.standard_normal(8000), ref) < 0


def test_band_limit_removes_high_frequencies():
    fs = 16000
    t = np.arange(fs) / fs
    x = np.sin(2 * np.pi * 300 * t) + np.sin(2 * np.pi * 4000 * t)
    y = band_limit(x, fs, 1000)
    spec = np.abs(np.fft.rfft(y))
    assert spec[4000] < 0.01 * spec[300]
