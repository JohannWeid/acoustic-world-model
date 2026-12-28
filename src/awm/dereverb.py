"""Classical dereverberation baselines for milestone 2.

- `wpe`: weighted prediction error (Nakatani et al. 2010), single channel, the `nara_wpe`
  implementation (Drude et al. 2018). Blind: it needs no room parameters. It sees the whole signal.
- `online_wpe`: the same filter estimated recursively (RLS), frame by frame from the past only. This is
  the classical opponent with the same latency as the causal mask model: one STFT window, 32 ms.
- `dnn_wpe` and `online_fcp`: the same recursion helped by the mask network, still causal and with the same
  latency (step 2.6).
- `tracking_wpe`: online WPE and DNN-WPE with two published ways to follow a moving speaker, a Kalman filter and a forgetting
  factor that varies (step 2.14).
- `late_reverb_subtraction`: spectral subtraction of the late reverberation (Lebart et al. 2001).
  It models the late part as an exponentially decaying copy of the past power spectrum and needs
  the RT60. Here it gets the true RT60 of the simulated room (an oracle), which flatters it.

With `after=True` online WPE and DNN-WPE put out each frame with the filter that this frame has already updated, which is as
causal and has the same latency (step 2.13). Up to step 2.12 they used the filter from the frames before.

All of them should remove only what comes later than the `early_ms` kept in the target (`audio.early_target`).
For WPE that is the `delay` in frames: with 128-sample hops at 16 kHz, delay 6 = 48 ms. The library's
default of 3 frames (24 ms) also removes reflections the target keeps, which costs about 1.3 dB SI-SDR
on the validation rooms (docs/2-dereverberation.md).
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy.signal import istft, stft

BLOCK, BINS = 16, 8  # `rls_filter`: frames updated at once, and bins that go together so that their matrices stay in the cache of every process


def _fit_length(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def wpe(
    x: np.ndarray,
    n_fft: int = 512,
    hop: int = 128,
    taps: int = 40,
    delay: int = 6,
    iterations: int = 3,
    psd_context: int = 0,
) -> np.ndarray:
    """Single-channel WPE. `delay` frames are kept (early part), `taps` frames after them are
    predicted from the past and subtracted. Taps and delay: chosen on the validation rooms. The power that
    weights the frames is averaged over `psd_context` frames on either side. 0 is the library's default and
    was used up to step 2.4; 1 is 0.45 dB better on the validation rooms, but not clearly on the test rooms
    and worse on nearly dry recordings (step 2.5)."""
    from nara_wpe.utils import istft as wpe_istft
    from nara_wpe.utils import stft as wpe_stft
    from nara_wpe.wpe import wpe as nara_wpe

    x = np.asarray(x, dtype=np.float64)
    Y = wpe_stft(x, size=n_fft, shift=hop)  # (frames, bins)
    Z = nara_wpe(Y.T[:, None, :], taps=taps, delay=delay, iterations=iterations, psd_context=psd_context)
    z = wpe_istft(Z[:, 0, :].T, size=n_fft, shift=hop)
    return _fit_length(z, len(x))


def rls_filter(
    Y: np.ndarray, power: np.ndarray, taps: int, delay: int, alpha: float, regularisation: float,
    estimate: np.ndarray | None = None, after: bool = False, drift: float = 0.0, follow: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Recursive least squares behind `online_wpe`, one channel. Y and power: (frames, bins).

    Per bin, the filter g after frame T minimises
        sum_t alpha^(T-t) |Y[t] - g^H w[t]|^2 / power[t] + regularisation * alpha^(T+1) * |g|^2
    with w[t] = (Y[t - delay], ..., Y[t - delay - taps + 1]). Returns the prediction errors
    Y[t] - g[t-1]^H w[t], each with the filter from the frames before t, and the last filter (bins, taps).

    With `after` the outputs are Y[t] - g[t]^H w[t] instead: a frame first updates the filter and is then dereverberated by it.
    No later frame is needed for that.

    With `estimate`, a guess D of the wanted signal (frames, bins), this becomes forward convolutive prediction:
    w[t] holds past frames of D instead of Y, and g is fitted to Y - D, the reverberation according to that guess.
    The output is still Y[t] - g[t-1]^H w[t].

    With `drift` this becomes a Kalman filter (Braun and Habets 2016, in the form of Lemercier et al., arXiv 2204.02741, step 2.14): g is taken
    for a random walk, and in every frame, before its update, the uncertainty of each tap (at the start 1 / regularisation) grows by
    `drift` plus `follow` times the mean |change|^2 of the taps in the frame before (their equation 18 with `follow` = 1). Only
    without forgetting, alpha = 1.

    Same recursion as `nara_wpe.wpe.online_wpe_step`, which starts one frame further back for the same `delay`. The inverse
    covariance is kept without its factor alpha^-(t+1), so forgetting costs nothing. `BLOCK` frames are updated at once, for
    speed only: the Cholesky factor of the covariance of their errors gives the errors, gains and outputs that the updates
    frame by frame would give (tests/test_dereverb.py), and so no output depends on a later frame of its block."""
    if drift and alpha != 1:
        raise ValueError("a filter either forgets or drifts")
    source, wanted = (Y, Y) if estimate is None else (estimate, Y - estimate)
    weight = alpha ** np.arange(1.0, len(Y) + 1)[:, None] * np.maximum(power, 1e-20)
    Z, G = np.empty(Y.shape, dtype=complex), np.empty((Y.shape[1], taps), dtype=complex)
    together = Y.shape[1] if follow else BINS  # with `follow` every frame waits for the one before: short loops matter more than the cache
    for b in range(0, Y.shape[1], together):
        s = slice(b, b + together)
        Z[:, s], G[s] = _recursion(source[:, s], wanted[:, s], weight[:, s], taps, delay, regularisation, after, drift, follow)
    return Z if estimate is None else Z + estimate, G


def _recursion(source, wanted, weight, taps, delay, regularisation, after, drift, follow):
    """Errors of the prediction of `wanted` from the past of `source`, (frames, bins), and the last filters (bins, taps)."""
    frames, bins = source.shape
    past = np.vstack([np.zeros((taps + delay - 1, bins)), source])[::-1].T.copy()  # newest first
    P = np.tile(np.eye(taps, dtype=complex) / regularisation, (bins, 1, 1))  # inverse covariance
    g, change, errors = np.zeros((bins, taps, 1), dtype=complex), np.empty_like(P), np.empty(source.shape, dtype=complex)
    adjoint = lambda a: a.conj().transpose(0, 2, 1).copy()
    block, tap, growth = 1 if follow else BLOCK, np.arange(taps), np.full(bins, drift)
    todo = [(t, min(t + block, frames)) for t in range(0, frames, block)][::-1]
    while todo:
        t, end = todo.pop()
        now, k = frames - 1 - t + delay, np.arange(end - t)
        W = np.empty((bins, taps, end - t), dtype=complex)  # one column per frame
        for i in k:
            W[:, :, i] = past[:, now - i : now - i + taps]
        Wh, PW = adjoint(W), P @ W
        S = Wh @ PW  # covariance of the errors of the block, given the frames before it
        if drift:  # frame i has drifted i + 1 times, and two frames share the drift up to the earlier one
            S += growth[:, None, None] * (1 + np.minimum.outer(k, k)) * (Wh @ W)
            PW += growth[:, None, None] * (1 + k) * W
        S[:, k, k] += weight[t:end].T
        if len(k) == 1:  # rounding can turn D slightly negative after digital silence; cutting it off at 0 would make that worse
            D, back = S.real[:, :, 0], np.ones(S.shape)
        else:  # S = L D L^H; `back` is the inverse of L
            try:
                root = np.linalg.cholesky(S)
            except np.linalg.LinAlgError:
                root = None
            if root is None or np.any(root[:, k, k].real ** 2 < 1e-6 * S[:, k, k].real):  # almost silent frames: too much would cancel
                middle = (t + end) // 2
                todo += [(middle, end), (t, middle)]
                continue
            scale = root[:, k, k].real
            D, back = scale**2, np.linalg.inv(root) * scale[:, :, None]
        e = back @ (wanted[t:end].T.conj()[:, :, None] - Wh @ g)  # error of each frame after the update by those before it
        V = PW @ adjoint(back)
        gain = V / D[:, None, :]
        step = gain @ e
        g += step
        P -= np.matmul(gain, adjoint(V), out=change)
        if drift:
            P[:, tap, tap] += growth[:, None] * len(k)
            growth = drift + follow * np.mean(np.abs(step[:, :, 0]) ** 2, axis=1)
        P += np.conjugate(P.transpose(0, 2, 1), out=change)  # keep it Hermitian: a rounding error in that grows like alpha^-t
        P *= 0.5
        errors[t:end] = e[:, :, 0].conj().T * (weight[t:end] / D.T if after else 1.0)
    return errors, g[:, :, 0]


def varying_filter(Y: np.ndarray, power: np.ndarray, taps: int, delay: int, regularisation: float, forget) -> tuple[np.ndarray, np.ndarray]:
    """`rls_filter` with the output after the update and a forgetting factor that varies (Xiang et al., arXiv 1802.08997, step 2.14).

    `forget.alpha` is the factor of the next frame, the same for all bins. After every frame `forget.update` gets the weighted relative change
    of the filters, |g[t] - g[t-1]|^2 / |g[t]|^2 times the square root of the power, summed over the bins (their equation 20).

    So no frame can be updated before the one before it is done, in all bins. To be fast nevertheless, the changes within a block are kept as
    coefficients of the vectors P w of its frames, and the large matrices P are only touched at the ends of the block."""
    frames, bins = Y.shape
    past = np.vstack([np.zeros((taps + delay - 1, bins)), Y])[::-1].T.copy()  # newest first
    weight = np.maximum(power, 1e-20)
    root, groups = np.sqrt(weight), [slice(b, b + BINS) for b in range(0, bins, BINS)]
    adjoint = lambda a: a.conj().transpose(0, 2, 1)
    dot = lambda a, b: np.einsum("fk,fk->f", a, b)
    P, g, Z = np.tile(np.eye(taps, dtype=complex) / regularisation, (bins, 1, 1)), np.zeros((bins, taps, 1), dtype=complex), np.empty(Y.shape, dtype=complex)
    start = 0
    while start < frames:
        n, now = min(BLOCK, frames - start), frames - 1 - start + delay
        PW = np.empty((bins, taps, n), dtype=complex)
        K, G, h, first = np.empty((bins, n, n), dtype=complex), np.empty((bins, n, n), dtype=complex), np.empty((bins, n), dtype=complex), np.empty((bins, n), dtype=complex)
        for s in groups:  # inner products of the frames w and of the vectors P w
            W = np.stack([past[s, now - i : now - i + taps] for i in range(n)], axis=2)
            PW[s] = P[s] @ W
            PWh = adjoint(PW[s])
            K[s], G[s], h[s], first[s] = adjoint(W) @ PW[s], PWh @ PW[s], (PWh @ g[s])[:, :, 0], (adjoint(W) @ g[s])[:, :, 0]
        size0 = np.sum(np.abs(g[:, :, 0]) ** 2, axis=1)
        A, Ac, D = np.zeros((bins, n, n), dtype=complex), np.zeros((bins, n, n), dtype=complex), np.ones((bins, n))
        moved, scale = np.zeros((bins, n), dtype=complex), 1.0  # g is g0 + (P w) moved; the covariance is scale times the one kept
        for i in range(n):
            t, noise = start + i, weight[start + i] * forget.alpha / scale
            a = np.zeros((bins, n), dtype=complex)
            if i:
                a -= (((Ac[:, :i] @ K[:, :, i, None])[:, :, 0] / D[:, :i])[:, None, :] @ A[:, :i])[:, 0]
            a[:, i] += 1
            d = noise + dot(K[:, i], a).real
            if i and np.any(d < 1e-6 * (noise + K[:, i, i].real)):  # almost silent frames: too much would cancel, so start a new block here
                n = i
                break
            scale /= forget.alpha
            error = Y[t].conj() - first[:, i] - dot(K[:, i], moved)
            step = a * (error / d)[:, None]
            moved += step
            A[:, i], Ac[:, i], D[:, i], Z[t] = a, a.conj(), d, error.conj() * noise / d
            square = lambda c: dot(c.conj(), (G @ c[:, :, None])[:, :, 0]).real
            size = size0 + 2 * dot(h.conj(), moved).real + square(moved)
            forget.update(float(np.sum(root[t] * np.maximum(square(step), 0) / np.maximum(size, 1e-300))))
        for s in groups:
            V = PW[s] @ A[s, :n].transpose(0, 2, 1)
            P[s] -= (V / D[s, None, :n]) @ adjoint(V)
            P[s] = 0.5 * scale * (P[s] + adjoint(P[s]))
            g[s] += PW[s] @ moved[s, :, None]
        start += n
    return Z, g[:, :, 0]


class VaryingForgetting:
    """The forgetting factor of Xiang et al. (arXiv 1802.08997), their equations 21 to 23 and figure 3, with their constants.

    For `hold` frames (3 s) after the start or a detected change it is `fast`. After that it is 2 - exp(scale * T), but at least `steady`,
    with T the smoothed relative change of the filters. A change is detected when T exceeds `threshold` times its lowest value of the last
    `memory` frames; `detected` lists the frames. T grows with the level of the recording. The paper names none; the recordings of the
    walking tests all have an RMS of 0.05."""

    def __init__(self, steady=0.998, threshold=1.5, fast=0.99, hold=375, memory=35, smooth=0.99, scale=0.01):
        self.steady, self.threshold, self.fast, self.hold, self.smooth, self.scale = steady, threshold, fast, hold, smooth, scale
        self.alpha, self.timer, self.frame, self.total, self.last, self.detected = fast, 0, 0, 0.0, deque(maxlen=memory + 1), []

    def update(self, change: float) -> None:
        self.total = self.smooth * self.total + (1 - self.smooth) * change
        self.last.append(self.total)
        self.timer += 1
        if self.timer > self.hold and self.total > self.threshold * min(self.last):
            self.timer = 0
            self.detected.append(self.frame)
        self.frame += 1
        self.alpha = self.fast if self.timer < self.hold else max(2 - np.exp(min(self.scale * self.total, 1.0)), self.steady)


def causal_power(Y: np.ndarray, frames: int) -> np.ndarray:
    """Mean |Y|^2 over the last `frames` frames including the current one. Y: (frames, bins)."""
    power = np.abs(Y) ** 2
    total, n = power.copy(), np.ones(len(Y))
    for k in range(1, frames):
        total[k:] += power[:-k]
        n[k:] += 1
    return total / n[:, None]


def online_wpe(
    x: np.ndarray,
    n_fft: int = 512,
    hop: int = 128,
    taps: int = 20,
    delay: int = 6,
    alpha: float = 0.9999,
    power_frames: int = 3,
    regularisation: float = 100.0,
    after: bool = False,
) -> np.ndarray:
    """Causal single-channel WPE: each frame is dereverberated with the filter estimated from the frames
    before it, then the filter is updated (recursive least squares). With `after` the update comes first.

    `alpha` is the forgetting factor per frame, `power_frames` the number of frames, up to the current
    one, whose mean power weights the update, `regularisation` keeps the filter small until there is
    enough data (the library uses 1, which costs 1.4 dB here). `delay` counts as in `wpe`. Defaults: chosen on
    the validation rooms for 3 s items without any speech before them (scripts/tune_online_wpe.py); after
    10 s of speech, 40 taps with 5 power frames and a regularisation of 30 are better."""
    from nara_wpe.utils import istft as wpe_istft
    from nara_wpe.utils import stft as wpe_stft

    x = np.asarray(x, dtype=np.float64)
    Y = wpe_stft(x, size=n_fft, shift=hop)  # (frames, bins)
    Z, _ = rls_filter(Y, causal_power(Y, power_frames), taps, delay, alpha, regularisation, after=after)
    return _fit_length(wpe_istft(Z, size=n_fft, shift=hop), len(x))


def _network_estimate(Y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The mask of the network (bins, its frames) applied to the STFT Y of the filter (frames, bins).

    Both use 512-point windows every 128 samples, but the network's frame k is centred on sample 128 k and the
    filter's frame t ends there plus 128: frame t belongs to k = t - 1. Frames the network does not have
    keep the input (the first one, which no causal mask covers yet) or the last mask (the fade-out)."""
    k = np.minimum(np.arange(len(Y)) - 1, mask.shape[1] - 1)
    D = Y * mask[:, k].T
    D[0] = Y[0]
    return D


def dnn_wpe(
    x: np.ndarray,
    mask: np.ndarray,
    taps: int = 40,
    delay: int = 6,
    alpha: float = 0.9999,
    power_frames: int = 3,
    regularisation: float = 1000.0,
    floor: float = 0.01,
    after: bool = False,
) -> np.ndarray:
    """Online WPE weighted with the power of the network's output (Kinoshita et al. 2017) instead of the
    power of the reverberant input. `mask` is the network's mask for x (`models.mask_numpy`).

    The weight is at least `floor` times the input's power: where the mask is close to 0 the frame would
    otherwise get an almost unlimited weight. Defaults: chosen on the validation rooms for 10 s recordings from a cold
    start (scripts/tune_assisted_filter.py). `after` as in `online_wpe`."""
    from nara_wpe.utils import istft as wpe_istft
    from nara_wpe.utils import stft as wpe_stft

    x = np.asarray(x, dtype=np.float64)
    Y = wpe_stft(x, size=512, shift=128)
    power = np.maximum(causal_power(_network_estimate(Y, mask), power_frames), floor * causal_power(Y, power_frames))
    Z, _ = rls_filter(Y, power, taps, delay, alpha, regularisation, after=after)
    return _fit_length(wpe_istft(Z, size=512, shift=128), len(x))


def tracking_wpe(
    x: np.ndarray,
    mask: np.ndarray | None = None,
    drift_db: float | None = None,
    follow: float = 0.0,
    steady: float = 0.998,
    threshold: float = 1.5,
    taps: int = 20,
    delay: int = 6,
    power_frames: int = 5,
    regularisation: float = 100.0,
    floor: float = 0.01,
) -> np.ndarray:
    """WPE for a moving speaker: a Kalman filter if `drift_db` is given (growth of the uncertainty per frame, in dB), else
    recursive least squares with `VaryingForgetting(steady, threshold)`, see `rls_filter` and `varying_filter`. Weighted with the power of the input as in `online_wpe`, or with
    `mask` with that of the network's output as in `dnn_wpe`. Every frame is put out after its update."""
    from nara_wpe.utils import istft as wpe_istft
    from nara_wpe.utils import stft as wpe_stft

    x = np.asarray(x, dtype=np.float64)
    Y = wpe_stft(x, size=512, shift=128)
    power = causal_power(Y, power_frames)
    if mask is not None:
        power = np.maximum(causal_power(_network_estimate(Y, mask), power_frames), floor * power)
    if drift_db is None:
        Z, _ = varying_filter(Y, power, taps, delay, regularisation, VaryingForgetting(steady, threshold))
    else:
        Z, _ = rls_filter(Y, power, taps, delay, 1.0, regularisation, after=True, drift=10 ** (drift_db / 10), follow=follow)
    return _fit_length(wpe_istft(Z, size=512, shift=128), len(x))


def online_fcp(
    x: np.ndarray,
    mask: np.ndarray,
    taps: int = 40,
    delay: int = 6,
    alpha: float = 0.9999,
    power_frames: int = 8,
    regularisation: float = 3.0,
    share: float = 1.0,
) -> np.ndarray:
    """Forward convolutive prediction (Wang et al. 2021) with the recursion of `online_wpe`: the filter predicts the
    late reverberation from past frames of the network's output, and that prediction is subtracted from
    the input. The frames are weighted with the input's power, as in `online_wpe`.

    `mask` must give the output its true level (a network trained with SI-SDR does not: scale it first). `share` scales the
    output on purpose: below 1 the filter is fitted to the reverberation plus a part of the wanted signal, which moves it
    towards WPE, where the whole input is predicted."""
    from nara_wpe.utils import istft as wpe_istft
    from nara_wpe.utils import stft as wpe_stft

    x = np.asarray(x, dtype=np.float64)
    Y = wpe_stft(x, size=512, shift=128)
    D = share * _network_estimate(Y, mask)
    Z, _ = rls_filter(Y, causal_power(Y, power_frames), taps, delay, alpha, regularisation, estimate=D)
    return _fit_length(wpe_istft(Z, size=512, shift=128), len(x))


def late_reverb_subtraction(
    x: np.ndarray,
    fs: int,
    rt60: float,
    early_ms: float = 50.0,
    n_fft: int = 512,
    hop: int = 128,
    smoothing: float = 0.5,
    floor_db: float = -15.0,
) -> np.ndarray:
    """Lebart et al. (2001): late PSD(t) = exp(-2 delta T) * PSD(t - T), delta = 3 ln 10 / RT60,
    T = `early_ms` rounded to whole hops. Power spectral subtraction with a gain floor,
    the phase of the input is kept."""
    x = np.asarray(x, dtype=np.float64)
    _, _, X = stft(x, fs, nperseg=n_fft, noverlap=n_fft - hop)
    power = np.abs(X) ** 2
    psd = np.empty_like(power)  # recursive smoothing over time
    psd[:, 0] = power[:, 0]
    for t in range(1, power.shape[1]):
        psd[:, t] = smoothing * psd[:, t - 1] + (1 - smoothing) * power[:, t]

    shift = max(1, int(round(early_ms * 1e-3 * fs / hop)))
    delta = 3.0 * np.log(10.0) / rt60
    late = np.zeros_like(psd)
    late[:, shift:] = np.exp(-2.0 * delta * shift * hop / fs) * psd[:, :-shift]
    gain = np.sqrt(np.maximum(1.0 - late / (psd + 1e-20), 10 ** (floor_db / 10)))
    _, y = istft(gain * X, fs, nperseg=n_fft, noverlap=n_fft - hop)
    return _fit_length(y, len(x))
