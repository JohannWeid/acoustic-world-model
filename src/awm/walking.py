"""Speech of someone who walks in a simulated room (step 2.10) or past measured impulse responses (2.11): what one microphone hears, and the target.

The room is linear, so a moving speaker is a sum over the moments of the speech: every sample is sent out from where the
speaker is at that moment, and goes on reverberating from there. The speaker walks back and forth on a straight path.

- Below the crossover the impulse responses come from the solver. It is reciprocal, so one run with the source at the place of the microphone
  gives the responses of all positions on the path. They are taken every grid cell (3 cm at 16 kHz), between the
  cells by bilinear interpolation, and the speech is faded linearly from one position to the next.
- Above it `hybrid.hybrid_rir` adds a direct impulse and a noise tail. Independent noise at every position would be wrong for a speaker who moves by
  centimetres. Here every value of the noise is a plane wave from one of `DIRECTIONS` directions, so a step of the speaker changes its
  delay by the way along that direction. Two positions are then correlated as in a diffuse field in 2D, by the Bessel function J0(k r).
  Levels are matched to the solver as in `hybrid_rir`, that of the tail once for the whole path.

Two simplifications: the tail starts for all positions when it can no longer come before the direct sound of any of them, at most 9 ms after that sound on
a path of 2 m; and the target ends for all of them `early_ms` after the direct sound from the middle of the path.

`talk_between` does the same with nothing but impulse responses from single points of a path, which is all that a measurement gives.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import butter, resample_poly, sosfiltfilt

from .audio import band_limit, direct_index
from .fdtd import Room, impulse_responses

__all__ = ["DIRECTIONS", "WalkingRoom", "along_path", "delayed", "plane_waves", "sample_path", "talk_between"]

DIRECTIONS = 32
OVERSAMPLE = 8  # of the speech, before it is read at fractional times


def sample_path(rng: np.random.Generator, room: Room, mic, length: float = 2.0, wall_margin: float = 0.5, min_distance: float = 0.5) -> np.ndarray:
    """End points (2, 2) in m of a random straight path, away from the walls and, all along, from the microphone."""
    low, high, mic = np.full(2, wall_margin), np.array([room.width, room.height]) - wall_margin, np.asarray(mic)
    for _ in range(100000):
        a, angle = rng.uniform(low, high), rng.uniform(0, 2 * np.pi)
        way = length * np.array([np.cos(angle), np.sin(angle)])
        if np.any(a + way < low) or np.any(a + way > high):
            continue
        nearest = a + np.clip(np.dot(mic - a, way) / length**2, 0, 1) * way
        if np.hypot(*(nearest - mic)) >= min_distance:
            return np.stack([a, a + way])
    raise ValueError(f"no path of {length} m fits into the room")


def along_path(t: np.ndarray, speed: float, start: float, forward: bool, length: float) -> np.ndarray:
    """Place on the path in m (0 to `length`) at the times t in s: from `start` at t = 0 back and forth at constant speed."""
    u = (start if forward else 2 * length - start) + speed * np.asarray(t, dtype=float)
    return length - np.abs(u % (2 * length) - length)


def delayed(x: np.ndarray, delay: np.ndarray, fine: np.ndarray | None = None) -> np.ndarray:
    """What arrives of x if sample n is sent out at time n and takes `delay[n]` samples (fractional, slowly varying): Doppler shift included.
    `fine`: x at `OVERSAMPLE` times the rate, if it is needed more than once."""
    n = np.arange(len(x), dtype=float)
    fine = resample_poly(x, OVERSAMPLE, 1) if fine is None else fine
    arrives = n + delay
    sent = np.interp(n, arrives, n, left=-1.0, right=-1.0)  # when what arrives now was sent out
    out = np.interp(sent * OVERSAMPLE, np.arange(len(fine)), fine) / np.interp(n, arrives, np.gradient(arrives))
    return np.where(sent < 0, 0.0, out)


def plane_waves(noise: np.ndarray, rng: np.random.Generator, directions: int = DIRECTIONS) -> tuple[np.ndarray, np.ndarray]:
    """Gives every value of a noise tail one of the directions: (directions, n) tails that add up to `noise`, and unit vectors (directions, 2)."""
    angle = 2 * np.pi * (np.arange(directions) + rng.random()) / directions
    which = rng.integers(0, directions, len(noise))
    return np.where(which == np.arange(directions)[:, None], noise, 0.0), np.stack([np.cos(angle), np.sin(angle)], axis=1)


def talk_between(speech: np.ndarray, places: list[np.ndarray], nodes: np.ndarray, rirs: np.ndarray, early: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """(reverberant, target) for the same speech and each way of walking, as `WalkingRoom.talk`, from the impulse responses `rirs` (nodes, n) of the
    places `nodes` in m along the path (ascending, at any distance). The speech is faded linearly from one node to the next. The target
    contains the first `early[k]` samples of response k. Nothing moves between the nodes, so the Doppler shift comes in small steps."""
    n, size = len(speech), next_fast_len(len(speech) + rirs.shape[1], real=True)
    spectra = np.zeros((len(places), 2, size // 2 + 1), dtype=np.complex64)
    to = lambda x: rfft(np.asarray(x, dtype=np.float32), size)
    weight = np.zeros(len(nodes))
    for k, h in enumerate(rirs):
        weight[k], both = 1.0, None
        for spectrum, p in zip(spectra, places):
            part = speech * np.interp(p, nodes, weight)
            if np.any(part):
                both = (to(h), to(h[: early[k]])) if both is None else both
                s = to(part)
                for j in (0, 1):
                    spectrum[j] += s * both[j]
        weight[k] = 0.0
    return [tuple(irfft(s, size)[:n].astype(np.float64) for s in both) for both in spectra]


class WalkingRoom:
    """Everything needed to let someone talk on `path` (end points in m) in `room`: impulse responses along the path and the levels of
    the synthetic part. `engine`: "numpy", or the fast kernel "cpu". `rng` draws the noise."""

    def __init__(self, room: Room, mic, path: np.ndarray, rng: np.random.Generator, duration: float = 1.2, early_ms: float = 50.0,
                 engine: str = "numpy"):
        self.room, self.fs, self.f_cross = room, int(room.fs), room.valid_bandwidth
        self.length = float(np.hypot(*(path[1] - path[0])))
        n_nodes = int(np.ceil(self.length / room.dx - 1e-9)) + 1
        self.nodes = np.linspace(0, self.length, n_nodes)  # m along the path
        points = path[0] + (path[1] - path[0]) * (self.nodes / self.length)[:, None]
        self.low = band_limit(self._solver(mic, points, duration, engine), self.fs, self.f_cross)

        row, col = room.to_cell(*mic)
        way = np.hypot(*(points - np.array([col, row]) * room.dx).T)
        self.arrival = way / room.c * self.fs  # samples, by the geometry
        direct = np.array([direct_index(h, int(a)) for h, a in zip(self.low, self.arrival)])
        self.arrival += np.mean(direct - self.arrival)  # the solver's peak comes a little later
        middle, n = 0.5 * (path[0] + path[1]), self.low.shape[1]
        self.offsets = points - middle
        centre = float(np.interp(self.length / 2, self.nodes, self.arrival))
        first = int(np.ceil(np.max(self.arrival + np.hypot(*self.offsets.T) / room.c * self.fs)))  # start of the tail
        t = np.arange(n) - centre
        noise = np.where(np.arange(n) >= first, rng.standard_normal(n) * 10.0 ** (-3.0 * t / self.fs / room.rt60), 0.0)
        self.tail_start, self.early = first, int(round(centre + early_ms * 1e-3 * self.fs))

        # levels as in hybrid_rir: in a band just below the crossover
        sos = butter(4, [0.5 * self.f_cross, 0.8 * self.f_cross], btype="band", fs=self.fs, output="sos")
        ref, noise_ref = sosfiltfilt(sos, self.low, axis=-1), sosfiltfilt(sos, noise)
        a, b = (int(centre + ms * 1e-3 * self.fs) for ms in (20.0, 220.0))
        noise *= np.sqrt(np.mean(np.sum(ref[:, a:b] ** 2, axis=1)) / np.sum(noise_ref[a:b] ** 2))
        w, impulse = int(2.5e-3 * self.fs), np.zeros(n)
        impulse[n // 2] = 1.0
        unit = np.sum(sosfiltfilt(sos, impulse)[n // 2 - w : n // 2 + w + 1] ** 2)
        level = np.array([np.sqrt(np.sum(h[max(0, d - w) : d + w + 1] ** 2) / unit) for h, d in zip(ref, direct)])
        self.direct_gain = np.sign(self.low[np.arange(n_nodes), direct].sum()) * level
        self.tails, self.directions = plane_waves(noise, rng)

    def _solver(self, mic, points, duration, engine):
        """Responses at any points, bilinear between the four grid cells around each."""
        dx = self.room.dx
        corner = np.floor(points / dx).astype(int)  # (col, row)
        frac = points / dx - corner
        cells, weights = [], []
        for right in (0, 1):
            for down in (0, 1):
                cells.append(corner + [right, down])
                weights.append(np.abs(1 - right - frac[:, 0]) * np.abs(1 - down - frac[:, 1]))
        cells = np.array(cells)
        used, where = np.unique(cells.reshape(-1, 2), axis=0, return_inverse=True)
        if engine == "numpy":
            h = impulse_responses(self.room, mic, [tuple(c * dx) for c in used], duration=duration)
        else:
            from . import kernels

            h = kernels.impulse_responses(self.room, mic, [tuple(c * dx) for c in used], duration=duration, device=engine, kernel="naive", threads=1)
        return sum(w[:, None] * h[k] for w, k in zip(weights, where.reshape(cells.shape[:2])))

    def talk(self, speech: np.ndarray, places: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """(reverberant, target) for the same speech and each way of walking: `places[k]` is the place on the path in m at every sample
        (`along_path`). Both are as long as the speech and contain the travel time of the sound."""
        n, size = len(speech), next_fast_len(len(speech) + self.low.shape[1], real=True)
        spectra = np.zeros((2, 2, len(places), size // 2 + 1), dtype=np.complex64)  # below, above the crossover; all, early
        to = lambda x: rfft(np.asarray(x, dtype=np.float32), size)

        def add(band, h, parts):
            whole, early = to(h), to(h[: self.early])
            for k, part in enumerate(parts):
                if np.any(part):
                    s = to(part)
                    spectra[band, 0, k] += s * whole
                    spectra[band, 1, k] += s * early

        step = self.nodes[1]
        for node, h in zip(self.nodes, self.low):
            add(0, h, [speech * np.clip(1 - np.abs(p - node) / step, 0, None) for p in places])
        shift = [np.stack([np.interp(p, self.nodes, o) for o in self.offsets.T], axis=1) / self.room.c * self.fs for p in places]
        fine = resample_poly(speech, OVERSAMPLE, 1)
        for h, direction in zip(self.tails, self.directions):
            add(1, h, [delayed(speech, s @ direction, fine) for s in shift])
        out = []
        for k, p in enumerate(places):
            straight = delayed(speech * np.interp(p, self.nodes, self.direct_gain), np.interp(p, self.nodes, self.arrival))
            both = []
            for part in (0, 1):
                low, high = (irfft(spectra[band, part, k], size)[:n].astype(np.float64) for band in (0, 1))
                high += straight
                both.append(low + high - band_limit(high, self.fs, self.f_cross))
            out.append(tuple(both))
        return out
