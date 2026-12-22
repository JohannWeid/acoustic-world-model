import numpy as np

from awm.audio import band_limit, si_sdr
from awm.dereverb import late_reverb_subtraction, online_wpe, rls_filter, wpe
from awm.speech import ReverbSpeechDataset
from synthetic import F_HI, FS, decaying_rir, rir_set, syllables


def reverberant_items(rt60, n=3):
    ds = ReverbSpeechDataset([syllables(seed=k) for k in range(3)], rir_set(decaying_rir(rt60), rt60=rt60), n_items=n)
    return [tuple(s.astype(float) for s in ds[i]) for i in range(n)]


def test_outputs_keep_the_input_length():
    x = syllables(seconds=2.3)
    assert len(wpe(x)) == len(x)
    assert len(late_reverb_subtraction(x, FS, rt60=0.5)) == len(x)


def test_late_subtraction_leaves_a_dry_signal_alone_when_rt60_is_tiny():
    # With RT60 = 50 ms the predicted late energy after 48 ms is about -58 dB: nothing to remove.
    x = band_limit(syllables(), FS, F_HI)
    assert si_sdr(late_reverb_subtraction(x, FS, rt60=0.05), x) > 40


def test_late_subtraction_with_the_true_rt60_reduces_reverberation():
    gains = [si_sdr(late_reverb_subtraction(x, FS, 0.8), y) - si_sdr(x, y) for x, y in reverberant_items(0.8)]
    assert np.mean(gains) > 1.0


def test_wpe_reduces_reverberation():
    gains = [si_sdr(wpe(x), y) - si_sdr(x, y) for x, y in reverberant_items(0.8)]
    assert np.mean(gains) > 0.2


def complex_noise(rng, *shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def test_rls_filter_solves_the_weighted_least_squares_problem():
    # The recursion must end at the solution of the normal equations, with the delay of the offline WPE.
    from nara_wpe.wpe import build_y_tilde

    rng = np.random.default_rng(0)
    frames, bins, taps, delay, alpha, regularisation = 120, 4, 8, 3, 0.99, 2.0
    Y, power = complex_noise(rng, frames, bins), rng.uniform(0.5, 2.0, (frames, bins))
    _, G = rls_filter(Y, power, taps, delay, alpha, regularisation)
    for f in range(bins):
        W = np.array(build_y_tilde(Y[None, :, f], taps, delay))  # (taps, frames)
        weighted = W * alpha ** np.arange(frames - 1, -1, -1.0) / power[:, f]
        R = weighted @ W.conj().T + regularisation * alpha**frames * np.eye(taps)
        np.testing.assert_allclose(G[f], np.linalg.solve(R, weighted @ Y[:, f].conj()), atol=1e-12)


def test_rls_filter_matches_the_library():
    from nara_wpe.wpe import online_wpe_step

    rng = np.random.default_rng(1)
    frames, bins, taps, delay, alpha = 100, 4, 6, 3, 0.98
    Y, power = complex_noise(rng, frames, bins), rng.uniform(0.5, 2.0, (frames, bins))
    Z, G = rls_filter(Y, power, taps, delay, alpha, regularisation=1.0)
    padded = np.vstack([np.zeros((taps + delay - 1, bins)), Y])[:, :, None]
    P, g = np.tile(np.eye(taps, dtype=complex), (bins, 1, 1)), np.zeros((bins, taps, 1), dtype=complex)
    for t in range(frames):
        z, P, g = online_wpe_step(padded[t : t + taps + delay], power[t], P, g, alpha, taps, delay - 1)
        np.testing.assert_allclose(Z[t], z[:, 0], atol=1e-10)
    np.testing.assert_allclose(G, g[:, :, 0], atol=1e-10)


def test_online_wpe_is_causal():
    # Changing the input from sample `cut` on may only change the output within one STFT window before it.
    x = syllables(seconds=2.0)
    cut, changed = 16000, x.copy()
    changed[cut:] = syllables(seconds=2.0, seed=9)[cut:]
    a, b = online_wpe(x, taps=10), online_wpe(changed, taps=10)
    np.testing.assert_allclose(a[: cut - 512], b[: cut - 512], atol=1e-9)
    assert np.abs(a[cut:] - b[cut:]).max() > 0.1


def test_online_wpe_does_not_depend_on_the_level():
    x = syllables(seconds=2.0)
    np.testing.assert_allclose(online_wpe(100 * x, taps=10), 100 * online_wpe(x, taps=10), rtol=0, atol=1e-6)


def test_online_wpe_reduces_reverberation():
    gains = [si_sdr(online_wpe(x), y) - si_sdr(x, y) for x, y in reverberant_items(0.8)]
    assert np.mean(gains) > 0.2
