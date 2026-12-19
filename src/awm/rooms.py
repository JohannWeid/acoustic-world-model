"""Random room configurations for dataset generation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fdtd import Room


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
