"""Synthetic test signals and RIRs shared by the tests."""
import numpy as np

from awm.audio import band_limit
from awm.fdtd import Room
from awm.speech import RirSet

FS = 16000
F_HI = Room(fs=FS).valid_bandwidth


def noise_speech(n_signals=3, seconds=4.0, seed=0):
    """White noise stands in for speech: flat spectrum, so band limits are easy to see."""
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(int(seconds * FS)) for _ in range(n_signals)]


def decaying_rir(rt60, seconds=1.0, delay=40, seed=0, f_hi=F_HI, direct=1.0):
    """Direct path plus exponentially decaying noise: energy falls 60 dB in `rt60` seconds.
    Low-passed to `f_hi` (the solver band by default); `f_hi=None` keeps the full band."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    h = 0.3 * rng.standard_normal(len(t)) * 10 ** (-3 * t / rt60)
    h[: delay + int(0.005 * FS)] = 0.0  # 5 ms of silence after the direct sound
    h[delay] = direct
    return h if f_hi is None else band_limit(h, FS, f_hi)


def rir_set(*rirs, rt60=0.5):
    rirs = np.stack(rirs)
    return RirSet(rirs=rirs, rt60=np.full(len(rirs), rt60), room=np.arange(len(rirs)), fs=FS)


def syllables(seconds=4.0, seed=0):
    """Noise bursts at 3 Hz with pauses between them: speech-like on/off energy, which is what
    lets dereverberation tell late reverberation (it fills the pauses) from the source."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    envelope = np.maximum(np.sin(2 * np.pi * 3.0 * t + rng.uniform(0, 2 * np.pi)), 0) ** 2
    return rng.standard_normal(len(t)) * envelope
