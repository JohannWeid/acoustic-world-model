"""Full-band RIRs from band-limited solver RIRs (milestone 2.3).

The solver is only valid up to about fs / (10 sqrt 2), 1.1 kHz at 16 kHz. Speech reaches 8 kHz. A
hybrid RIR keeps the solver below a crossover frequency and adds a synthetic high band above it:

- a direct-path impulse at the solver's direct sound (`RirSet.direct`, found from the geometry),
- white noise whose energy falls 60 dB in the room's RT60, starting at the same time.

Both levels are matched to the solver RIR in a reference band just below the crossover, so the
spectrum continues across the crossover without a step. The low and high parts are split with the same
zero-phase filter (`audio.band_limit`) and its exact complement, so their sum is flat.

This is a modelling choice, not physics. Above the crossover there are no discrete early reflections,
the reverberation is diffuse from the first sample on, and it decays as fast as the low band (the solver
has uniform damping; real rooms absorb more at high frequencies, and air absorbs too).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .audio import band_limit, direct_index
from .speech import RirSet

__all__ = ["direct_index", "hybrid_rir", "hybrid_rirs"]


def hybrid_rir(
    h: np.ndarray,
    rt60: float,
    fs: int,
    f_cross: float,
    rng: np.random.Generator,
    ref_band: tuple[float, float] = (0.5, 0.8),
    tail_window_ms: tuple[float, float] = (20.0, 220.0),
    direct_window_ms: float = 2.5,
    direct: int | None = None,
) -> np.ndarray:
    """Full-band RIR: `h` below `f_cross`, a direct impulse and a decaying noise tail above it.

    ref_band: the reference band, as fractions of `f_cross`, in which the levels are matched. It ends
        well below `f_cross`, where the low-pass filter is still flat.
    tail_window_ms: time window after the direct sound in which the noise level is matched.
    direct_window_ms: half-width of the window around the direct sound in which its level is matched.
    direct: index of the direct sound; default the largest early peak (`audio.direct_index`).
    """
    low = band_limit(np.asarray(h, dtype=np.float64), fs, f_cross)
    n = len(low)
    d = direct_index(low) if direct is None else int(direct)
    t = (np.arange(n) - d) / fs
    envelope = np.where(t >= 0, 10.0 ** (-3.0 * np.clip(t, 0, None) / rt60), 0.0)  # energy -60 dB at rt60
    tail = rng.standard_normal(n) * envelope
    impulse = np.zeros(n)
    impulse[d] = np.sign(low[d])  # same polarity as the solver's direct sound

    sos = butter(4, [ref_band[0] * f_cross, ref_band[1] * f_cross], btype="band", fs=fs, output="sos")
    low_ref, tail_ref, impulse_ref = (sosfiltfilt(sos, x) for x in (low, tail, impulse))

    def energy(x, start, stop):
        return float(np.sum(x[max(0, start) : min(n, stop)] ** 2))

    a, b = d + int(tail_window_ms[0] * 1e-3 * fs), d + int(tail_window_ms[1] * 1e-3 * fs)
    tail_gain = np.sqrt(energy(low_ref, a, b) / energy(tail_ref, a, b))
    # The window around the direct sound also holds some reverberation. It is not subtracted: the
    # exponential tail extrapolated back to the direct sound overestimates it, and subtracting it made
    # the direct sound in the high band weaker than noise peaks in 11 of 160 validation and test RIRs.
    w = int(direct_window_ms * 1e-3 * fs)
    direct_gain = np.sqrt(energy(low_ref, d - w, d + w + 1) / energy(impulse_ref, d - w, d + w + 1))

    synthetic = direct_gain * impulse + tail_gain * tail
    high = synthetic - band_limit(synthetic, fs, f_cross)
    return low + high


def hybrid_rirs(rirs: RirSet, f_cross: float | None = None, seed: int = 0) -> RirSet:
    """`hybrid_rir` for every row of a RirSet. Row i always gets the same noise, drawn from
    (seed, room, i): rooms differ between splits, so no two splits share a noise sequence.
    `f_cross` defaults to the solver's valid bandwidth."""
    if f_cross is None:
        f_cross = rirs.f_solver
    out = np.stack(
        [
            hybrid_rir(h, rt, rirs.fs, f_cross, np.random.default_rng([seed, int(room), i]), direct=rirs.direct_sound(i))
            for i, (h, rt, room) in enumerate(zip(rirs.rirs, rirs.rt60, rirs.room))
        ]
    ).astype(np.float32)
    return RirSet(rirs=out, rt60=rirs.rt60, room=rirs.room, fs=rirs.fs, bandwidth=rirs.bandwidth, direct=rirs.direct,
                  position=rirs.position)
