"""Small random rooms and pressure fields from the solver, for the neural surrogate (milestone 3).

A world is a square grid (64 x 64 cells by default, 1.9 m at 16 kHz) with rigid outer walls, up to three
rigid rectangular obstacles and a damping map: a uniform damping from a random RT60 plus up to two
strongly absorbing patches. The patches prepare milestone 4, where an agent places one; in this solver
they are lossy regions of the medium, not wall absorption.

A field starts at rest as a sum of Gaussian bumps wide enough (3 to 6 cells) that most of their energy
lies in the solver's valid band, and then evolves under `fdtd.step`. `FieldStream` runs many worlds at
once and hands out consecutive states (p[n-1], p[n], p[n+1]) at random ages, so training sees fresh
data at every step and nothing is stored.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fdtd import Room, step

GRID = 64


def solver_constants(fs: int = 16000) -> tuple[float, float]:
    """(lam^2, dx) of the solver at its CFL limit."""
    room = Room(fs=fs)
    return room.lam**2, room.dx


def damping_for(rt60: float, fs: int = 16000) -> float:
    return float(np.log(1000.0) / (rt60 * fs))


@dataclass(frozen=True)
class World:
    air: np.ndarray  # (n, n) bool, False = rigid solid cell
    s: np.ndarray  # (n, n) damping per cell
    rt60: float  # of the uniform part


def random_world(
    rng: np.random.Generator,
    n: int = GRID,
    fs: int = 16000,
    rt60_range=(0.2, 1.0),
    max_boxes: int = 3,
    box_cells=(3, 20),
    max_patches: int = 2,
    patch_cells=(4, 16),
    patch_rt60=(0.02, 0.2),
    max_solid: float = 0.3,
) -> World:
    air = np.ones((n, n), dtype=bool)
    for _ in range(rng.integers(0, max_boxes + 1)):
        h, w = rng.integers(box_cells[0], box_cells[1] + 1, size=2)
        r, c = rng.integers(0, n - h + 1), rng.integers(0, n - w + 1)
        trial = air.copy()
        trial[r : r + h, c : c + w] = False
        if 1 - trial.mean() <= max_solid:
            air = trial
    rt60 = float(np.exp(rng.uniform(np.log(rt60_range[0]), np.log(rt60_range[1]))))
    s = np.full((n, n), damping_for(rt60, fs))
    for _ in range(rng.integers(0, max_patches + 1)):
        h, w = rng.integers(patch_cells[0], patch_cells[1] + 1, size=2)
        r, c = rng.integers(0, n - h + 1), rng.integers(0, n - w + 1)
        local = float(np.exp(rng.uniform(np.log(patch_rt60[0]), np.log(patch_rt60[1]))))
        s[r : r + h, c : c + w] = damping_for(local, fs)
    return World(air=air, s=s, rt60=rt60)


def random_field(rng: np.random.Generator, world: World, n_bumps=(1, 3), sigma_cells=(3.0, 6.0)) -> np.ndarray:
    """Sum of Gaussian bumps centred in air, zero in solid cells, largest value 1."""
    n = world.air.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    free = np.argwhere(world.air)
    p = np.zeros((n, n))
    for _ in range(rng.integers(n_bumps[0], n_bumps[1] + 1)):
        r, c = free[rng.integers(len(free))]
        sigma = rng.uniform(*sigma_cells)
        p += rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0) * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * sigma**2))
    p *= world.air
    return p / (np.abs(p).max() + 1e-12)


HELD_OUT_SEED = 20_000  # test worlds of milestone 3; training streams use seeds below 10 000, validation 10 000


def held_out_worlds(n_worlds: int = 20, seed: int = HELD_OUT_SEED) -> list[tuple[World, np.ndarray]]:
    """The test worlds of milestone 3, each with its initial field."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_worlds):
        w = random_world(rng)
        out.append((w, random_field(rng, w)))
    return out


def trajectory(world: World, p0: np.ndarray, n_steps: int, fs: int = 16000) -> np.ndarray:
    """States p[0..n_steps] of the solver from p0 at rest (p[-1] = p[0]). Shape (n_steps + 1, n, n)."""
    lam2, _ = solver_constants(fs)
    air = world.air.astype(float)
    out = np.empty((n_steps + 1,) + p0.shape)
    p_prev, p = p0.copy(), p0.copy()
    out[0] = p
    for k in range(n_steps):
        p_prev, p = p, step(p, p_prev, world.s, lam2, air, "rigid")
        out[k + 1] = p
    return out


class FieldStream:
    """`batch` solver runs side by side. `next()` advances them by a random number of steps and returns
    float32 arrays p_prev, p, p_next (consecutive states), s and air, each (batch, n, n). A run is
    replaced by a new world and field when it reaches its lifetime (drawn up to `max_age` steps)."""

    def __init__(self, batch: int, seed: int = 0, n: int = GRID, fs: int = 16000, max_age: int = 1000,
                 skip=(1, 16), **world_kwargs):
        self.rng = np.random.default_rng(seed)
        self.batch, self.n, self.fs, self.max_age, self.skip = batch, n, fs, max_age, skip
        self.world_kwargs = world_kwargs
        self.lam2, _ = solver_constants(fs)
        self.p_prev = np.zeros((batch, n, n))
        self.p = np.zeros((batch, n, n))
        self.s = np.zeros((batch, n, n))
        self.air = np.zeros((batch, n, n))
        self.age = np.zeros(batch, dtype=int)
        self.life = np.zeros(batch, dtype=int)
        for i in range(batch):
            self._reset(i)

    def _reset(self, i: int) -> None:
        world = random_world(self.rng, self.n, self.fs, **self.world_kwargs)
        p0 = random_field(self.rng, world)
        self.p_prev[i], self.p[i] = p0, p0
        self.s[i], self.air[i] = world.s, world.air
        self.age[i] = 0
        self.life[i] = int(self.rng.integers(1, self.max_age + 1))

    def _advance(self) -> None:
        self.p_prev, self.p = self.p, step(self.p, self.p_prev, self.s, self.lam2, self.air, "rigid")
        self.age += 1

    def next(self, horizon: int = 1) -> dict:
        """With `horizon` K, p_next is the state K steps after p and p_next_prev the one before it."""
        for _ in range(int(self.rng.integers(self.skip[0], self.skip[1] + 1))):
            self._advance()
        for i in np.flatnonzero(self.age >= self.life):
            self._reset(i)
        out = {
            "p_prev": self.p_prev.astype(np.float32),
            "p": self.p.astype(np.float32),
            "s": self.s.astype(np.float32),
            "air": self.air.astype(np.float32),
        }
        for _ in range(horizon):
            self._advance()
        out["p_next"] = self.p.astype(np.float32)
        out["p_next_prev"] = self.p_prev.astype(np.float32)
        return out
