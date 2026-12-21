"""Placing an absorbing patch in a small room (milestone 4).

A task is a world of milestone 3 without absorbing patches (rigid walls, up to three rigid obstacles, a
uniform damping from an RT60 of 0.2 to 1.0 s) and a sound field that starts at rest as `N_BUMPS` Gaussian
bumps of random sign spread over the room: sound from anywhere, so that the task is to treat the room,
not one source. (With a single known source the best tile was the source's own in 16 of 16 rooms.) The
policy sees only the room, not the field, so its reward varies with the field. The room is cut into
square tiles; an action puts a strongly absorbing patch (local RT60 `PATCH_RT60`) on one tile, on its air
cells only. The reward is how much less energy is left in the room after `n_steps` solver steps than
without the patch, in dB:

    reward = 10 log10(E_without[N] / E_with[N])

with E the solver's discrete energy (`surrogate.solver_energy`), which can only fall. Rewards are
computed in batches, either with the solver (PyTorch, float32) or with the one-step surrogate of
milestone 3 and both of its corrections, which keep the solver's conserved quantity and its energy
balance. Both start from the same state: the field at rest and the solver's first step from it, since
the surrogate never saw a field at rest in training.

`PlacementEnv` wraps one task at a time as a `gymnasium` environment with a single step; training uses
the batched functions directly.
"""
from __future__ import annotations

import numpy as np
import torch

from .surrogate import S_SCALE, predict, solver_energy, solver_step
from .worlds import GRID, World, damping_for, random_field, random_world

try:  # the environment wrapper needs gymnasium (extra "rl"); the batched functions do not
    import gymnasium as _gym

    _EnvBase = _gym.Env
except ImportError:  # pragma: no cover
    _gym, _EnvBase = None, object

TILE = 8
PATCH_RT60 = 0.05
N_STEPS = 1000
N_BUMPS = 24
BUMP_SIGMA = 3.0


def n_actions(n: int = GRID, tile: int = TILE) -> int:
    return (n // tile) ** 2


def sample_field(rng: np.random.Generator, world: World, single_source: bool = False) -> np.ndarray:
    """A field from all over the room: `N_BUMPS` bumps of random sign, largest value 1. With
    `single_source`, one bump: the variant that was set aside (the source's own tile wins)."""
    k = 1 if single_source else N_BUMPS
    return random_field(rng, world, n_bumps=(k, k), sigma_cells=(BUMP_SIGMA, BUMP_SIGMA))


def sample_task(rng: np.random.Generator, n: int = GRID) -> tuple[World, np.ndarray]:
    """A room without absorbing patches and a field in it."""
    world = random_world(rng, n, max_patches=0)
    return world, sample_field(rng, world)


def tasks(seed: int, count: int, n: int = GRID) -> list[tuple[World, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return [sample_task(rng, n) for _ in range(count)]


TEST_SEED = 30_000  # held-out rooms of milestone 4; training draws from other streams


def held_out_rooms(n_rooms: int, n_fields: int, seed: int = TEST_SEED,
                   single_source: bool = False) -> list[tuple[World, list[np.ndarray]]]:
    """Held-out rooms and their fields. Each room draws from its own generator, so neither the rooms nor
    their first fields depend on how many are asked for."""
    out = []
    for i in range(n_rooms):
        rng = np.random.default_rng([seed, i])
        world = random_world(rng, max_patches=0)
        out.append((world, [sample_field(rng, world, single_source) for _ in range(n_fields)]))
    return out


def tile_slices(action: int, n: int = GRID, tile: int = TILE) -> tuple[slice, slice]:
    r, c = divmod(int(action), n // tile)
    return slice(r * tile, (r + 1) * tile), slice(c * tile, (c + 1) * tile)


def with_patch(s: np.ndarray, action: int | None, tile: int = TILE, patch_rt60: float = PATCH_RT60) -> np.ndarray:
    """The damping map with the patch on tile `action` (None: no patch). Solid cells keep no field, so
    the patch acts only on the tile's air cells."""
    out = s.copy()
    if action is not None:
        rs, cs = tile_slices(action, s.shape[-1], tile)
        out[rs, cs] = damping_for(patch_rt60)
    return out


def tile_air_fraction(air: np.ndarray, tile: int = TILE) -> np.ndarray:
    """Share of air cells per tile, flattened in action order. Shape (n_actions,)."""
    n = air.shape[-1]
    return air.reshape(n // tile, tile, n // tile, tile).mean(axis=(1, 3)).reshape(-1)


OBS_CHANNELS = 2


def observation(world: World) -> np.ndarray:
    """What the policy sees: the air mask and the uniform damping (scaled as the surrogate scales it), not
    the field. Shape (2, n, n), float32."""
    return np.stack([world.air.astype(np.float32), (world.s * S_SCALE).astype(np.float32)])


def _start(p0, s, air):
    """The field at rest and the solver's first step from it, as float32 tensors."""
    p_prev = torch.as_tensor(p0, dtype=torch.float32)
    t_s = torch.as_tensor(s, dtype=torch.float32)
    t_air = torch.as_tensor(air, dtype=torch.float32)
    p = solver_step(p_prev, p_prev, t_s, t_air)
    return p_prev, p, t_s, t_air


def energy_left(p0: np.ndarray, s: np.ndarray, air: np.ndarray, n_steps: int = N_STEPS, model=None,
                chunk: int = 64) -> np.ndarray:
    """E[N] / E[0] for a batch of configurations (p0, s, air each (B, n, n)), with the solver in float32
    or, if `model` is given, the surrogate with both corrections. E[0] is the energy of the field at rest."""
    out = np.empty(len(p0))
    with torch.no_grad():
        for i in range(0, len(p0), chunk):
            sl = slice(i, i + chunk)
            p_prev, p, t_s, t_air = _start(p0[sl], s[sl], air[sl])
            a64 = t_air.double()
            e0 = solver_energy(p_prev.double(), p_prev.double(), a64)
            for _ in range(n_steps - 1):
                if model is None:
                    p_prev, p = p, solver_step(p, p_prev, t_s, t_air)
                else:
                    p_prev, p = p, predict(model, p_prev, p, t_s, t_air, conserve=True, energy=True)
            out[sl] = (solver_energy(p.double(), p_prev.double(), a64) / e0).numpy()
    return out


def rewards(task_list, actions, n_steps: int = N_STEPS, model=None, baseline: np.ndarray | None = None):
    """Rewards (dB) for `actions[i]` (a list of tiles per task, or one tile) on task i, and the energy left
    without a patch per task (pass it back as `baseline` to skip those runs). Returns (rewards, baseline):
    rewards has shape (n_tasks, n_actions_per_task)."""
    acts = [np.atleast_1d(a).astype(int) for a in actions]
    p0, s, air, owner = [], [], [], []
    for i, ((world, f), a) in enumerate(zip(task_list, acts)):
        configs = list(a) if baseline is not None else [None] + list(a)
        for act in configs:
            p0.append(f)
            s.append(with_patch(world.s, act))
            air.append(world.air.astype(float))
            owner.append(i)
    left = energy_left(np.stack(p0), np.stack(s), np.stack(air), n_steps, model)
    out, base, k = [], [], 0
    for i, a in enumerate(acts):
        if baseline is None:
            base.append(left[k])
            k += 1
        else:
            base.append(baseline[i])
        out.append(10 * np.log10(base[-1] / left[k : k + len(a)]))
        k += len(a)
    return np.array(out), np.array(base)


class PlacementEnv(_EnvBase):
    """One task per episode, one action, then done (`gymnasium` API). The reward is computed with the
    solver unless a surrogate `model` is given."""

    metadata = {"render_modes": []}

    def __init__(self, seed: int = 0, n_steps: int = N_STEPS, model=None):
        if _gym is None:
            raise ImportError("PlacementEnv needs gymnasium: pip install -e .[rl]")
        self.rng = np.random.default_rng(seed)
        self.n_steps, self.model = n_steps, model
        # air is 0 or 1; damping times S_SCALE stays below 3 (RT60 above 15 ms)
        self.observation_space = _gym.spaces.Box(0.0, 3.0, shape=(OBS_CHANNELS, GRID, GRID), dtype=np.float32)
        self.action_space = _gym.spaces.Discrete(n_actions())
        self.task = None

    def reset(self, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.task = sample_task(self.rng)
        return observation(self.task[0]), {}

    def step(self, action):
        r, base = rewards([self.task], [int(action)], self.n_steps, self.model)
        return observation(self.task[0]), float(r[0, 0]), True, False, {"energy_left_without_patch": float(base[0])}
