"""Random room configurations for dataset generation."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .fdtd import Room, impulse_responses


@dataclass(frozen=True)
class RoomSpec:
    room: Room
    source: tuple[float, float]
    mics: tuple[tuple[float, float], ...]


def sample_room_spec(
    rng: np.random.Generator,
    n_mics: int = 4,
    fs: int = 16000,
    width_range=(3.0, 8.0),
    height_range=(3.0, 6.0),
    rt60_range=(0.2, 1.0),
    wall_margin: float = 0.5,
    min_distance: float = 0.5,
) -> RoomSpec:
    """Room size uniform, RT60 log-uniform, source and microphones away from walls and from each other."""
    width = rng.uniform(*width_range)
    height = rng.uniform(*height_range)
    rt60 = float(np.exp(rng.uniform(np.log(rt60_range[0]), np.log(rt60_range[1]))))
    room = Room(width=width, height=height, fs=fs, rt60=rt60)

    def point():
        return (rng.uniform(wall_margin, width - wall_margin), rng.uniform(wall_margin, height - wall_margin))

    source = point()
    mics = []
    while len(mics) < n_mics:
        m = point()
        if np.hypot(m[0] - source[0], m[1] - source[1]) >= min_distance:
            mics.append(m)
    return RoomSpec(room=room, source=source, mics=tuple(mics))


def arrival_times(spec: RoomSpec) -> np.ndarray:
    """Time in s at which the direct sound reaches each microphone, between the grid cells the solver uses
    for the source and the microphones. The same for a refined room (`refine`): its cells are on the
    coarse grid."""
    r = spec.room
    s = np.array(r.to_cell(*spec.source))
    return np.array([np.hypot(*(np.array(r.to_cell(*m)) - s)) * r.dx / r.c for m in spec.mics])


def refine(spec: RoomSpec, factor: int) -> RoomSpec:
    """The same room on a grid `factor` times finer in space and time. Walls, source and microphones are
    first moved to where the coarse grid puts them (up to half a coarse cell, 1.5 cm at 16 kHz); every
    coarse cell is also a cell of the fine grid, so both solvers see exactly the same geometry."""
    room = spec.room
    ny, nx = room.shape

    def snap(pos):
        row, col = room.to_cell(*pos)
        return col * room.dx, row * room.dx

    fine = replace(room, width=(nx - 1) * room.dx, height=(ny - 1) * room.dx, fs=room.fs * factor)
    return RoomSpec(room=fine, source=snap(spec.source), mics=tuple(snap(m) for m in spec.mics))


def room_rirs(spec: RoomSpec, duration: float, oversample: int = 1, engine: str = "numpy") -> np.ndarray:
    """RIRs of all microphones at the room's sample rate, shape (n_mics, int(duration * fs)).

    `oversample` = k runs the solver on the k times finer grid (`refine`), about k^3 times the work, which
    raises its valid bandwidth k times, and resamples the result. `engine`: "numpy" (float64), or the fast
    kernels in float32, "cpu" or "cuda". A unit impulse lasts one time step, so on the finer grid it is k
    times weaker; the result is multiplied by k and the level does not depend on the grid."""
    fine = spec if oversample == 1 else refine(spec, oversample)
    if engine == "numpy":
        h = impulse_responses(fine.room, fine.source, fine.mics, duration=duration)
    else:
        from . import kernels

        h = kernels.impulse_responses(fine.room, fine.source, fine.mics, duration=duration, device=engine, kernel="naive")
    if oversample == 1:
        return h
    from scipy.signal import resample_poly

    return oversample * resample_poly(h, 1, oversample, axis=-1)[:, : int(duration * spec.room.fs)]
