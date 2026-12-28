import numpy as np
import pytest

from awm.audio import band_limit, si_sdr
from awm.crn_numpy import stft as network_stft
from awm.dereverb import _network_estimate, dnn_wpe, late_reverb_subtraction, online_fcp, online_wpe, rls_filter, wpe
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


def test_rls_filter_with_an_estimate_is_forward_convolutive_prediction():
    # Now the filter predicts Y - D from past frames of D, and the output is still Y minus the prediction.
    from nara_wpe.wpe import build_y_tilde

    rng = np.random.default_rng(3)
    frames, bins, taps, delay, alpha, regularisation = 120, 3, 8, 2, 0.99, 2.0
    Y, D, power = complex_noise(rng, frames, bins), complex_noise(rng, frames, bins), rng.uniform(0.5, 2.0, (frames, bins))
    Z, G = rls_filter(Y, power, taps, delay, alpha, regularisation, estimate=D)
    for f in range(bins):
        W = np.array(build_y_tilde(D[None, :, f], taps, delay))
        weighted = W * alpha ** np.arange(frames - 1, -1, -1.0) / power[:, f]
        R = weighted @ W.conj().T + regularisation * alpha**frames * np.eye(taps)
        np.testing.assert_allclose(G[f], np.linalg.solve(R, weighted @ (Y - D)[:, f].conj()), atol=1e-12)
    # the last output uses the filter from the frames before it
    _, before = rls_filter(Y[:-1], power[:-1], taps, delay, alpha, regularisation, estimate=D[:-1])
    np.testing.assert_allclose(Z[-1], [Y[-1, f] - np.vdot(before[f], D[-1 - delay :: -1, f][:taps]) for f in range(bins)])


@pytest.mark.parametrize("alpha", [0.9999, 0.95])
@pytest.mark.parametrize("with_estimate", [False, True])
def test_rls_filter_puts_out_the_frame_after_the_update(alpha, with_estimate):
    # With `after`, frame t is the input minus the prediction of the filter fitted to all frames up to t itself. The frames here lie
    # at the start, inside and at the edges of the blocks that `rls_filter` updates at once.
    rng = np.random.default_rng(4)
    frames, bins, taps, delay, regularisation = 60, 3, 8, 2, 2.0
    Y, power = complex_noise(rng, frames, bins), rng.uniform(0.5, 2.0, (frames, bins))
    D = complex_noise(rng, frames, bins) if with_estimate else None
    source = D if with_estimate else Y
    before, last = rls_filter(Y, power, taps, delay, alpha, regularisation, estimate=D)
    Z, G = rls_filter(Y, power, taps, delay, alpha, regularisation, estimate=D, after=True)
    np.testing.assert_array_equal(G, last)  # the filter is the same, only the output differs
    for t in (0, 5, 15, 16, 17, 31, 40, 59):
        _, g = rls_filter(Y[: t + 1], power[: t + 1], taps, delay, alpha, regularisation, estimate=None if D is None else D[: t + 1])
        w = np.vstack([np.zeros((taps + delay, bins)), source[: t + 1]])[::-1][delay : delay + taps]
        np.testing.assert_allclose(Z[t], [Y[t, f] - np.vdot(g[f], w[:, f]) for f in range(bins)], atol=1e-10)
    assert np.abs(Z[delay + 1 :] - before[delay + 1 :]).max() > 0.1


def test_rls_filter_stays_stable_when_it_forgets_fast():
    # A memory of 20 frames for 20 taps, over 1500 frames. A version that let the two halves of P drift apart blew up after 500.
    from nara_wpe.wpe import online_wpe_step

    rng = np.random.default_rng(5)
    frames, taps, delay, alpha = 1500, 20, 6, 0.95
    Y, power = complex_noise(rng, frames, 1), rng.uniform(0.5, 2.0, (frames, 1))
    Z, _ = rls_filter(Y, power, taps, delay, alpha, regularisation=1.0)
    padded = np.vstack([np.zeros((taps + delay - 1, 1)), Y])[:, :, None]
    P, g = np.eye(taps, dtype=complex)[None], np.zeros((1, taps, 1), dtype=complex)
    for t in range(frames):
        z, P, g = online_wpe_step(padded[t : t + taps + delay], power[t], P, g, alpha, taps, delay - 1)
        P = 0.5 * (P + P.conj().transpose(0, 2, 1))  # the library drifts too
        np.testing.assert_allclose(Z[t], z[:, 0], atol=1e-6)


def causal_mask(x):
    """Stands in for the network: a mask in its layout that depends on the current frame only."""
    power = np.abs(network_stft(x)) ** 2
    return power / (power + 1.0)


def dnn_wpe_after(x, mask, **settings):
    return dnn_wpe(x, mask, after=True, **settings)


def ideal_mask(x, y):
    return np.minimum(np.abs(network_stft(y)) / (np.abs(network_stft(x)) + 1e-9), 1.0)


@pytest.mark.parametrize("position", [3000, 8000, 8064, 12345])
def test_mask_and_filter_frames_line_up(position):
    # A click must be loudest in the frame that also gets the mask of the network's loudest frame.
    from nara_wpe.utils import stft

    x = np.zeros(16000)
    x[position] = 1.0
    Y = stft(x, size=512, shift=128)
    loudest = np.argmax(np.sum(np.abs(network_stft(x)) ** 2, axis=0))
    mask = np.zeros((257, network_stft(x).shape[1]))
    mask[:, loudest] = 1.0
    kept = np.flatnonzero(np.any(_network_estimate(Y, mask)[1:] != 0, axis=1)) + 1
    assert list(kept) == [np.argmax(np.sum(np.abs(Y) ** 2, axis=1))]


@pytest.mark.parametrize("after", [False, True])
def test_dnn_wpe_without_a_mask_is_online_wpe(after):
    x = syllables(seconds=1.5)
    ones = np.ones((257, 1 + len(x) // 128))
    settings = {"taps": 10, "power_frames": 3, "regularisation": 100.0, "after": after}
    np.testing.assert_allclose(dnn_wpe(x, ones, **settings), online_wpe(x, **settings), atol=1e-12)


def test_online_fcp_without_a_mask_does_nothing():
    # The network says there is no reverberation, so there is nothing to predict.
    x = syllables(seconds=1.5)
    np.testing.assert_allclose(online_fcp(x, np.ones((257, 1 + len(x) // 128)), taps=10), x, atol=1e-12)


def test_online_fcp_needs_the_level_of_the_estimate():
    # A dry signal and a perfect estimate that is too quiet: the filter takes the missing level for reverberation and harms the
    # signal. This is why scripts/time_course.py matches the level first.
    x = syllables(seconds=1.5)
    ones = np.ones((257, 1 + len(x) // 128))
    assert si_sdr(online_fcp(x, 0.6 * ones, taps=10), x) < 30
    np.testing.assert_allclose(online_fcp(x, 0.6 * ones, taps=10), online_fcp(x, ones, taps=10, share=0.6), atol=1e-12)


@pytest.mark.parametrize("method", [dnn_wpe, dnn_wpe_after, online_fcp])
def test_assisted_filters_are_causal(method):
    # As for online WPE; the mask is recomputed, so a misplaced frame of the mask would show up here.
    x = syllables(seconds=2.0)
    cut, changed = 16000, x.copy()
    changed[cut:] = syllables(seconds=2.0, seed=9)[cut:]
    a, b = method(x, causal_mask(x), taps=10), method(changed, causal_mask(changed), taps=10)
    np.testing.assert_allclose(a[: cut - 512], b[: cut - 512], atol=1e-9)
    assert np.abs(a[cut:] - b[cut:]).max() > 0.1


@pytest.mark.parametrize("method", [dnn_wpe, dnn_wpe_after, online_fcp])
def test_assisted_filters_do_not_depend_on_the_level(method):
    x, _ = reverberant_items(0.8, n=1)[0]
    mask = causal_mask(x)
    np.testing.assert_allclose(method(100 * x, mask, taps=10), 100 * method(x, mask, taps=10), rtol=0, atol=1e-6)


@pytest.mark.parametrize("method", [dnn_wpe, online_fcp])
def test_assisted_filters_reduce_reverberation_with_an_ideal_mask(method):
    gains = [si_sdr(method(x, ideal_mask(x, y)), y) - si_sdr(x, y) for x, y in reverberant_items(0.8)]
    assert np.mean(gains) > 0.5


@pytest.mark.parametrize("after", [False, True])
def test_online_wpe_is_causal(after):
    # Changing the input from sample `cut` on may only change the output within one STFT window before it.
    x = syllables(seconds=2.0)
    cut, changed = 16000, x.copy()
    changed[cut:] = syllables(seconds=2.0, seed=9)[cut:]
    a, b = online_wpe(x, taps=10, after=after), online_wpe(changed, taps=10, after=after)
    np.testing.assert_allclose(a[: cut - 512], b[: cut - 512], atol=1e-9)
    assert np.abs(a[cut:] - b[cut:]).max() > 0.1


def test_online_wpe_does_not_depend_on_the_level():
    x = syllables(seconds=2.0)  # between its bursts there is digital silence, which magnifies the rounding to 1e-8 of the peak
    np.testing.assert_allclose(online_wpe(100 * x, taps=10), 100 * online_wpe(x, taps=10), rtol=0, atol=1e-5)


@pytest.mark.parametrize("after", [False, True])
def test_online_wpe_reduces_reverberation(after):
    gains = [si_sdr(online_wpe(x, after=after), y) - si_sdr(x, y) for x, y in reverberant_items(0.8)]
    assert np.mean(gains) > 0.2
