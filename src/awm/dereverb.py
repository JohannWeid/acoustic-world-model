"""Classical dereverberation baselines for milestone 2.

- `wpe`: weighted prediction error (Nakatani et al. 2010), single channel, the `nara_wpe`
  implementation (Drude et al. 2018). Blind: it needs no room parameters. It sees the whole signal.
- `online_wpe`: the same filter estimated recursively (RLS), frame by frame from the past only. This is
  the classical opponent with the same latency as the causal mask model: one STFT window, 32 ms.
- `dnn_wpe` and `online_fcp`: the same recursion helped by the mask network, still causal and with the same
  latency (step 2.6).
- `late_reverb_subtraction`: spectral subtraction of the late reverberation (Lebart et al. 2001).
  It models the late part as an exponentially decaying copy of the past power spectrum and needs
  the RT60. Here it gets the true RT60 of the simulated room (an oracle), which flatters it.

Both should remove only what comes later than the `early_ms` kept in the target (`audio.early_target`).
For WPE that is the `delay` in frames: with 128-sample hops at 16 kHz, delay 6 = 48 ms. The library's
default of 3 frames (24 ms) also removes reflections the target keeps, which costs about 1.3 dB SI-SDR
on the validation rooms (docs/2-dereverberation.md).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg.blas import zhemv, zher
from scipy.signal import istft, stft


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
    estimate: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Recursive least squares behind `online_wpe`, one channel. Y and power: (frames, bins).

    Per bin, the filter g after frame T minimises
        sum_t alpha^(T-t) |Y[t] - g^H w[t]|^2 / power[t] + regularisation * alpha^(T+1) * |g|^2
    with w[t] = (Y[t - delay], ..., Y[t - delay - taps + 1]). Returns the prediction errors
    Y[t] - g[t-1]^H w[t], each with the filter from the frames before t, and the last filter (bins, taps).

    With `estimate`, a guess D of the wanted signal (frames, bins), this becomes forward convolutive prediction:
    w[t] holds past frames of D instead of Y, and g is fitted to Y - D, the reverberation according to that guess.
    The output is still Y[t] - g[t-1]^H w[t].

    Same recursion as `nara_wpe.wpe.online_wpe_step`, which starts one frame further back for the same
    `delay`. The inverse covariance is kept without its factor alpha^-(t+1), so forgetting costs nothing."""
    frames, bins = Y.shape
    source = Y if estimate is None else estimate
    newest_first = np.vstack([np.zeros((taps + delay - 1, bins)), source])[::-1]
    forget = alpha ** np.arange(1.0, frames + 1)
    Z, G = np.empty_like(Y), np.zeros((bins, taps), dtype=complex)
    for f in range(bins):
        y, g = np.ascontiguousarray(newest_first[:, f]), G[f]
        weight = (forget * np.maximum(power[:, f], 1e-20)).tolist()
        P = np.asfortranarray(np.eye(taps, dtype=complex) / regularisation)  # zhemv and zher use the upper half
        for t in range(frames):
            now = frames - 1 - t
            w = y[now + delay : now + delay + taps]
            z = Y[t, f] - np.vdot(g, w)
            Pw = zhemv(1.0, P, w)
            denominator = weight[t] + np.vdot(w, Pw).real
            P = zher(-1.0 / denominator, Pw, a=P, overwrite_a=1)
            error = z if estimate is None else z - estimate[t, f]
            g += Pw * (error.conjugate() / denominator)
            Z[t, f] = z
    return Z, G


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
) -> np.ndarray:
    """Causal single-channel WPE: each frame is dereverberated with the filter estimated from the frames
    before it, then the filter is updated (recursive least squares).

    `alpha` is the forgetting factor per frame, `power_frames` the number of frames, up to the current
    one, whose mean power weights the update, `regularisation` keeps the filter small until there is
    enough data (the library uses 1, which costs 1.4 dB here). `delay` counts as in `wpe`. Defaults: chosen on
    the validation rooms for 3 s items without any speech before them (scripts/tune_online_wpe.py); after
    10 s of speech, 40 taps with 5 power frames and a regularisation of 30 are better."""
    from nara_wpe.utils import istft as wpe_istft
    from nara_wpe.utils import stft as wpe_stft

    x = np.asarray(x, dtype=np.float64)
    Y = wpe_stft(x, size=n_fft, shift=hop)  # (frames, bins)
    Z, _ = rls_filter(Y, causal_power(Y, power_frames), taps, delay, alpha, regularisation)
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
) -> np.ndarray:
    """Online WPE weighted with the power of the network's output (Kinoshita et al. 2017) instead of the
    power of the reverberant input. `mask` is the network's mask for x (`models.mask_numpy`).

    The weight is at least `floor` times the input's power: where the mask is close to 0 the frame would
    otherwise get an almost unlimited weight. Defaults: chosen on the validation rooms for 10 s recordings from a cold
    start (scripts/tune_assisted_filter.py)."""
    from nara_wpe.utils import istft as wpe_istft
    from nara_wpe.utils import stft as wpe_stft

    x = np.asarray(x, dtype=np.float64)
    Y = wpe_stft(x, size=512, shift=128)
    power = np.maximum(causal_power(_network_estimate(Y, mask), power_frames), floor * causal_power(Y, power_frames))
    Z, _ = rls_filter(Y, power, taps, delay, alpha, regularisation)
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
