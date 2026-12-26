"""Measured impulse responses along paths: the TAU-SRIR DB, prepared for a walking speaker (step 2.11).

Nine rooms of Tampere University, in the middle of each a microphone array, around it a loudspeaker that moved slowly along circles or
straight lines while it played noise. The authors estimated a response of 300 ms about every degree as seen from the array. Fetched by
`scripts/fetch_tau_srir.py`; only for non-commercial use.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

__all__ = ["MeasuredPath", "along", "band_pass", "decay_time", "diffuse_correlation", "direct_sound", "load_path", "neighbour_correlation", "save_paths", "stretches"]

SOUND = 343.0  # m/s
BAND = (300.0, 900.0)  # Hz, as `metrics.band_rt60`


def band_pass(h: np.ndarray, fs: int, band: tuple[float, float] = BAND) -> np.ndarray:
    """Zero-phase band-pass along the last axis. Silence is put on both sides first, so that a response that breaks off does not ring back."""
    pad = int(0.05 * fs)
    h = np.pad(np.asarray(h, dtype=np.float64), [(0, 0)] * (np.ndim(h) - 1) + [(pad, pad)])
    return sosfiltfilt(butter(4, band, btype="band", fs=fs, output="sos"), h, axis=-1)[..., pad:-pad]


def decay_time(h: np.ndarray, fs: int, band: tuple[float, float] | None = BAND, fit: tuple[float, float] = (-5.0, -15.0), end: float = 0.1) -> float:
    """Decay time in s of a response that may break off before it has faded out. As `metrics.band_rt60`, but the line is fitted between `fit` dB, and the
    energy after the end is added to the energy decay curve: it follows from the energy of the last `end` seconds if the decay goes on exponentially,
    with the decay time that comes out (iterated). NaN if the curve does not reach the lower end of the fit or does not settle."""
    x = np.asarray(h, dtype=np.float64) if band is None else band_pass(h, fs, band)
    e, n = x**2, int(end * fs)
    curve, last, missing, rt60 = np.cumsum(e[::-1])[::-1], np.sum(e[-n:]), 0.0, np.nan
    for _ in range(200):
        level = 10 * np.log10((curve + missing) / (curve[0] + missing) + 1e-30)
        idx = np.flatnonzero((level <= fit[0]) & (level >= fit[1]))
        if len(idx) < 10 or level[-1] > fit[1]:
            return float("nan")
        before, rt60 = rt60, -60.0 / np.polyfit(idx / fs, level[idx], 1)[0]
        if abs(rt60 - before) < 1e-4:
            return float(rt60)
        ratio = 10.0 ** (-6.0 * end / rt60)  # energy after `end` seconds over energy before
        missing = last * ratio / (1 - ratio)
    return float("nan")


def direct_sound(h: np.ndarray, distance: np.ndarray, fs: int, search: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """(index of the direct sound in each response of a path, how far the largest peak of the first 20 ms lies from the expected index).
    The responses contain the travel time up to a constant, which is taken from the medians. The largest peak alone is not enough: in
    some responses a reflection is stronger. So it is looked for only within `search` s of where it must be by the distance."""
    size = np.abs(np.asarray(h))
    peak, travel = np.argmax(size[:, : int(0.02 * fs)], axis=1), np.asarray(distance) / SOUND * fs
    expected = np.round(travel + np.median(peak - travel)).astype(int)
    first, w = np.maximum(expected - int(search * fs), 0), int(search * fs)
    return np.array([a + np.argmax(x[a : e + w + 1]) for x, a, e in zip(size, first, expected)]), peak - expected


def neighbour_correlation(h: np.ndarray, fs: int, direct: np.ndarray, band: tuple[float, float] = BAND, span: tuple[float, float] = (0.05, 0.2)) -> np.ndarray:
    """Correlation of each response with the next, (nodes, n) -> (nodes - 1,), in the time `span` in s after the direct sound (index `direct` of each)."""
    x, out = band_pass(h, fs, band), []
    for a, b, d in zip(x[:-1], x[1:], direct):
        cut = slice(int(d + span[0] * fs), int(d + span[1] * fs))
        out.append(np.dot(a[cut], b[cut]) / np.sqrt(np.dot(a[cut], a[cut]) * np.dot(b[cut], b[cut])))
    return np.array(out)


def diffuse_correlation(distance: np.ndarray, band: tuple[float, float] = BAND) -> np.ndarray:
    """What the correlation would be in a diffuse field (three dimensions) without noise: sin(kd)/(kd), averaged over the band."""
    k = 2 * np.pi * np.linspace(*band, 201) / SOUND
    return np.mean(np.sinc(np.asarray(distance)[..., None] * k / np.pi), axis=-1)


@dataclass(frozen=True)
class MeasuredPath:
    """Responses along one path at the height of the microphone."""

    room: str
    name: str
    places: np.ndarray  # m along the path, ascending
    distance: np.ndarray  # m from the microphone
    rirs: np.ndarray  # (nodes, n) at `fs`
    direct: np.ndarray  # index of the direct sound in each
    closed: bool  # a circle: the last node is next to the first
    fs: int = 16000


def stretches(path: MeasuredPath, length: float = 2.0, max_gap: float = 0.1, min_distance: float = 0.5) -> list[np.ndarray]:
    """All stretches of the path that a walk of `length` m can use: node indices from every possible first node to the first one `length` or more
    further on. Neighbours are at most `max_gap` apart and all nodes at least `min_distance` from the microphone. On a circle
    they may go across the end."""
    n = len(path.places)
    if path.closed:
        around = 2 * np.pi * np.mean(path.distance)
        index, u = np.arange(2 * n) % n, np.concatenate([path.places, path.places + around])
    else:
        index, u = np.arange(n), path.places
    good, out = path.distance[index] >= min_distance, []
    for first in range(n):
        last = int(np.searchsorted(u, u[first] + length - 1e-9))
        if last < len(u) and np.all(good[first : last + 1]) and np.max(np.diff(u[first : last + 1])) <= max_gap + 1e-9:
            out.append(index[first : last + 1])
    return out


def along(path: MeasuredPath, nodes: np.ndarray) -> np.ndarray:
    """Places of these nodes in m from the first of them, also across the end of a circle."""
    u = path.places[nodes] - path.places[nodes[0]]
    return np.where(u < 0, u + 2 * np.pi * np.mean(path.distance), u)


def save_paths(file, paths: list[MeasuredPath], **more) -> None:
    """Uncompressed, one array per path, so that `load_path` reads only what it needs."""
    arrays = {f"{k}_{f}": getattr(p, f) for k, p in enumerate(paths) for f in ("places", "distance", "rirs", "direct")}
    np.savez(file, room=np.array([p.room for p in paths]), name=np.array([p.name for p in paths]), closed=np.array([p.closed for p in paths]),
             fs=np.array([p.fs for p in paths]), **arrays, **more)


def load_path(file, k: int) -> MeasuredPath:
    with np.load(file) as d:
        return MeasuredPath(str(d["room"][k]), str(d["name"][k]), *(d[f"{k}_{f}"] for f in ("places", "distance", "rirs", "direct")), bool(d["closed"][k]), int(d["fs"][k]))
