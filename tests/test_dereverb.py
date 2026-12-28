import numpy as np
import pytest

from awm.audio import band_limit, si_sdr
from awm.crn_numpy import stft as network_stft
from awm.dereverb import (VaryingForgetting, _network_estimate, dnn_wpe, late_reverb_subtraction, online_fcp, online_wpe, rls_filter,
                          tracking_wpe, varying_filter, wpe)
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


@pytest.mark.parametrize("follow", [0.0, 1.0])
def test_kalman_filter_follows_the_textbook(follow):
    # Equations 9 to 13 and 18 of arXiv 2204.02741 for one microphone, frame by frame.
    rng = np.random.default_rng(7)
    frames, taps, delay, drift = 70, 6, 2, 0.02
    Y, power = complex_noise(rng, frames, 2), rng.uniform(0.5, 2.0, (frames, 2))
    Z, G = rls_filter(Y, power, taps, delay, 1.0, 2.0, after=True, drift=drift, follow=follow)
    for f in range(2):
        P, g, q = np.eye(taps) / 2.0, np.zeros(taps, dtype=complex), drift
        padded = np.concatenate([np.zeros(taps + delay), Y[:, f]])
        for t in range(frames):
            w = padded[t + taps : t : -1]  # Y[t - delay], ..., newest first
            P = P + q * np.eye(taps)
            K = P @ w / (power[t, f] + np.vdot(w, P @ w))
            P = P - np.outer(K, w.conj()) @ P
            step = K * np.conj(Y[t, f] - np.vdot(g, w))
            g, q = g + step, drift + follow * np.vdot(step, step).real / taps
            np.testing.assert_allclose(Z[t, f], Y[t, f] - np.vdot(g, w), atol=1e-9)
        np.testing.assert_allclose(G[f], g, atol=1e-9)
    with pytest.raises(ValueError):
        rls_filter(Y, power, taps, delay, 0.99, 2.0, drift=drift)


@pytest.mark.parametrize("alpha", [0.999, 0.97])
def test_varying_forgetting_with_one_factor_is_rls(alpha):
    # The threshold is never reached, and before and after the first 3 s the factor is the same.
    rng = np.random.default_rng(8)
    Y, power = complex_noise(rng, 500, 2), rng.uniform(0.5, 2.0, (500, 2))
    forget = VaryingForgetting(steady=alpha, fast=alpha, scale=1e9, threshold=np.inf)
    Z, _ = varying_filter(Y, power, 6, 2, 2.0, forget)
    np.testing.assert_allclose(Z, rls_filter(Y, power, 6, 2, alpha, 2.0, after=True)[0], atol=1e-9)
    assert forget.detected == [] and forget.alpha == alpha


class Recorder:
    """A forgetting factor that depends on the change of the filters in the frame before, and what it was told."""

    def __init__(self):
        self.alpha, self.changes = 0.95, []

    def update(self, change):
        self.changes.append(change)
        self.alpha = 0.9 + 0.1 / (1 + change)


def test_varying_filter_follows_the_textbook():
    # Recursive least squares frame by frame, with the factor of each frame and the change of the filters that decides on the next one.
    rng = np.random.default_rng(10)
    frames, bins, taps, delay = 70, 10, 6, 2  # more bins than go together
    Y, power = complex_noise(rng, frames, bins), rng.uniform(0.5, 2.0, (frames, bins))
    forget, own = Recorder(), Recorder()
    Z, G = varying_filter(Y, power, taps, delay, 2.0, forget)
    P, g = np.tile(np.eye(taps, dtype=complex) / 2.0, (bins, 1, 1)), np.zeros((bins, taps), dtype=complex)
    padded = np.vstack([np.zeros((taps + delay, bins)), Y])
    for t in range(frames):
        change, alpha = 0.0, own.alpha
        for f in range(bins):
            w = padded[t + taps : t : -1, f]
            K = P[f] @ w / (alpha * power[t, f] + np.vdot(w, P[f] @ w))
            P[f] = (P[f] - np.outer(K, w.conj()) @ P[f]) / alpha
            step = K * np.conj(Y[t, f] - np.vdot(g[f], w))
            g[f] += step
            np.testing.assert_allclose(Z[t, f], Y[t, f] - np.vdot(g[f], w), atol=1e-9)
            if t >= delay:
                change += np.sqrt(power[t, f]) * np.vdot(step, step).real / np.vdot(g[f], g[f]).real
        own.update(change)
    np.testing.assert_allclose(G, g, atol=1e-9)
    np.testing.assert_allclose(forget.changes, own.changes, atol=1e-9)


def test_varying_forgetting_reacts_to_a_change():
    forget, used = VaryingForgetting(hold=100, memory=20, smooth=0.5, scale=0.1), []
    for change in np.r_[np.full(200, 0.01), 0.1, np.full(199, 0.01)]:
        used.append(forget.alpha)
        forget.update(change)
    assert forget.detected == [200]
    assert set(used[:100]) == set(used[201:301]) == {0.99}  # 100 frames of fast forgetting at the start and after the change
    np.testing.assert_allclose(used[150], 2 - np.exp(0.1 * 0.01))
    np.testing.assert_allclose(used[-1], 2 - np.exp(0.1 * 0.01))


def test_filters_for_moving_speakers_adapt_faster_after_a_jump():
    # Two rooms in the model of WPE: every frame is the wanted signal plus a filtered past of the recording. The filter changes after 1500 frames;
    # earlier the measure of Xiang et al. still falls from its high start and hides the change. It takes half a second to rise above the threshold,
    # and the old room is only forgotten after two more, so the last two seconds count.
    rng = np.random.default_rng(9)
    frames, bins, taps, delay = 2000, 40, 5, 2
    power = np.exp(rng.standard_normal((frames, bins)))
    D = complex_noise(rng, frames, bins) * np.sqrt(power / 2)
    rooms = complex_noise(rng, 2, taps, bins)
    rooms *= 0.8 / np.sum(np.abs(rooms), axis=1, keepdims=True)  # below 1, so nothing grows without bound
    Y = np.zeros((frames + taps + delay, bins), dtype=complex)
    for t in range(frames):
        w = Y[t + taps : t : -1]
        Y[t + taps + delay] = D[t] + np.sum(rooms[int(t >= 1500)].conj() * w, axis=0)
    Y = Y[taps + delay :]
    late = slice(1750, 2000)
    left = lambda Z: 10 * np.log10(np.mean(np.abs(Z - D)[late] ** 2 / power[late]))
    slow = left(rls_filter(Y, power, taps, delay, 0.9999, 1.0, after=True)[0])
    assert left(rls_filter(Y, power, taps, delay, 1.0, 1.0, after=True, drift=1e-3)[0]) < slow - 3
    forget = VaryingForgetting()
    assert left(varying_filter(Y, power, taps, delay, 1.0, forget)[0]) < slow - 3
    assert len(forget.detected) == 1 and 1500 <= forget.detected[0] < 1600


def kalman_wpe(x, mask, **settings):
    return tracking_wpe(x, mask, drift_db=-55.0, **settings)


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


def test_kalman_wpe_without_drift_is_wpe_without_forgetting():
    x = syllables(seconds=1.5)
    mask, own, net = causal_mask(x), {"taps": 10, "power_frames": 5, "regularisation": 100.0}, {"taps": 10, "power_frames": 3, "regularisation": 1000.0}
    same = {"rtol": 0, "atol": 1e-6}  # digital silence between the bursts magnifies rounding
    np.testing.assert_allclose(tracking_wpe(x, drift_db=-np.inf, **own), online_wpe(x, alpha=1.0, after=True, **own), **same)
    np.testing.assert_allclose(tracking_wpe(x, mask, drift_db=-np.inf, **net), dnn_wpe(x, mask, alpha=1.0, after=True, **net), **same)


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


@pytest.mark.parametrize("method", [dnn_wpe, dnn_wpe_after, online_fcp, kalman_wpe, tracking_wpe])
def test_assisted_filters_are_causal(method):
    # As for online WPE; the mask is recomputed, so a misplaced frame of the mask would show up here.
    x = syllables(seconds=2.0)
    cut, changed = 16000, x.copy()
    changed[cut:] = syllables(seconds=2.0, seed=9)[cut:]
    a, b = method(x, causal_mask(x), taps=10), method(changed, causal_mask(changed), taps=10)
    np.testing.assert_allclose(a[: cut - 512], b[: cut - 512], atol=1e-9)
    assert np.abs(a[cut:] - b[cut:]).max() > 0.1


@pytest.mark.parametrize("method", [dnn_wpe, dnn_wpe_after, online_fcp, kalman_wpe])
def test_assisted_filters_do_not_depend_on_the_level(method):
    x, _ = reverberant_items(0.8, n=1)[0]
    mask = causal_mask(x)
    np.testing.assert_allclose(method(100 * x, mask, taps=10), 100 * method(x, mask, taps=10), rtol=0, atol=1e-6)


@pytest.mark.parametrize("method", [dnn_wpe, online_fcp, kalman_wpe, tracking_wpe])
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
