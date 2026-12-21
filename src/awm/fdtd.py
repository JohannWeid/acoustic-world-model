"""2D acoustic wave equation on a regular grid (FDTD, leapfrog).

    p[n+1] = (2 p[n] - (1 - s) p[n-1] + lam^2 * laplace(p[n])) / (1 + s)

with lam = c * dt / dx (stability: lam <= 1/sqrt(2) in 2D) and a damping s >= 0.

Walls. With `Room.wall = "soft"` (the default, used for all RIRs of milestones 1 and 2) the outer ring
is held at p = 0: a pressure-release wall, which reflects with a sign flip. Earlier versions of this
docstring called that wall rigid; it is not. With `wall = "rigid"` the outer walls are sound-hard
(zero normal pressure gradient): a reflection keeps its sign. Obstacles (milestone 3) are cells marked
solid in a boolean mask; they are rigid too. A rigid boundary is put into the Laplacian by leaving out
the solid neighbours of a cell (a staircase approximation on the grid), which keeps the operator
symmetric, so the scheme still conserves a discrete energy when s = 0 (see `energy`).

The decay time is set by a uniform damping: the amplitude falls as exp(-s n), so
RT60 = ln(1000) / (s * fs). This is a simplification (no frequency-dependent wall impedance, 2D
instead of 3D); it gives a controllable reverberation time, which is what the learned models need.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C_AIR = 343.0  # speed of sound in m/s


@dataclass(frozen=True)
class Room:
    """Rectangular 2D room. Sizes in metres."""

    width: float = 5.0
    height: float = 4.0
    fs: int = 16000  # audio sample rate = solver time step
    rt60: float | None = 0.5  # target reverberation time in s; None = lossless
    c: float = C_AIR
    wall: str = "soft"  # "soft": p = 0 on the outer ring; "rigid": zero normal gradient

    @property
    def dt(self) -> float:
        return 1.0 / self.fs

    @property
    def dx(self) -> float:
        # Largest stable cell size choice: lam = 1/sqrt(2) (CFL limit in 2D).
        return self.c * self.dt * np.sqrt(2.0)

    @property
    def valid_bandwidth(self) -> float:
        """Upper frequency (Hz) up to which the scheme is accurate enough.

        Numerical dispersion is small with about 10 grid points per wavelength:
        c / (f * dx) >= 10, which at the CFL limit means f <= fs / (10 * sqrt(2)).
        Above it, waves travel at the wrong speed. This is the main limit of the solver.
        """
        return self.fs / (10.0 * np.sqrt(2.0))

    @property
    def lam(self) -> float:
        return self.c * self.dt / self.dx

    @property
    def shape(self) -> tuple[int, int]:
        return int(round(self.height / self.dx)) + 1, int(round(self.width / self.dx)) + 1

    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Position in metres (x right, y down) -> grid index (row, col)."""
        return int(round(y / self.dx)), int(round(x / self.dx))


WALLS = ("soft", "rigid")


def damping_value(room: Room) -> float:
    """Uniform damping s for the requested RT60 (0 for a lossless room)."""
    if room.rt60 is None:
        return 0.0
    return float(np.log(1000.0) / (room.rt60 * room.fs))


def damping_map(room: Room) -> np.ndarray:
    return np.full(room.shape, damping_value(room))


def box_mask(room: Room, boxes) -> np.ndarray:
    """Boolean mask of solid cells (True = obstacle) from rectangles (x0, y0, x1, y1) in metres."""
    solid = np.zeros(room.shape, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        r0, c0 = room.to_cell(min(x0, x1), min(y0, y1))
        r1, c1 = room.to_cell(max(x0, x1), max(y0, y1))
        solid[r0 : r1 + 1, c0 : c1 + 1] = True
    return solid


def laplacian(p: np.ndarray, air: np.ndarray | None = None, wall: str = "soft") -> np.ndarray:
    """5-point Laplacian (times dx^2). Without `air` and with soft walls it is the plain stencil on the
    interior. With `air` (float or bool mask, 0 = solid), a cell sums (p_nb - p) over its air
    neighbours only, which makes solid cells and, with rigid walls, the space outside the grid
    sound-hard. Solid cells get 0. Works on a batch too: the last two axes are the grid."""
    if air is None and wall == "soft":
        lap = np.zeros_like(p)
        lap[..., 1:-1, 1:-1] = (
            p[..., 2:, 1:-1] + p[..., :-2, 1:-1] + p[..., 1:-1, 2:] + p[..., 1:-1, :-2] - 4.0 * p[..., 1:-1, 1:-1]
        )
        return lap
    a = np.ones_like(p) if air is None else np.asarray(air, dtype=p.dtype)
    a = np.broadcast_to(a, p.shape)
    lap = np.zeros_like(p)
    lap[..., 1:, :] += a[..., :-1, :] * (p[..., :-1, :] - p[..., 1:, :])
    lap[..., :-1, :] += a[..., 1:, :] * (p[..., 1:, :] - p[..., :-1, :])
    lap[..., :, 1:] += a[..., :, :-1] * (p[..., :, :-1] - p[..., :, 1:])
    lap[..., :, :-1] += a[..., :, 1:] * (p[..., :, 1:] - p[..., :, :-1])
    return lap * a


def step(p, p_prev, s, lam2: float, air: np.ndarray | None = None, wall: str = "soft") -> np.ndarray:
    """One leapfrog step: p[n+1] from p[n] and p[n-1]. `s` is a scalar or a damping map."""
    p_next = (2.0 * p - (1.0 - s) * p_prev + lam2 * laplacian(p, air, wall)) / (1.0 + s)
    if wall == "soft":
        p_next[..., 0, :] = p_next[..., -1, :] = p_next[..., :, 0] = p_next[..., :, -1] = 0.0
    if air is not None:
        p_next = p_next * air
    return p_next


def energy(p_next, p, lam2: float, air: np.ndarray | None = None, wall: str = "soft") -> float:
    """Discrete energy between steps n and n+1:

        E = sum (p[n+1] - p[n])^2 - lam^2 * sum p[n+1] * laplacian(p[n])

    For s = 0 and no source the leapfrog scheme keeps E constant up to rounding, because the
    Laplacian is symmetric; for s > 0 it falls. E >= 0 when lam^2 <= 1/2."""
    return float(np.sum((p_next - p) ** 2) - lam2 * np.sum(p_next * laplacian(p, air, wall)))


def gaussian_pulse(n: int, fs: int, f_max: float = 2000.0) -> np.ndarray:
    """Band-limited source: first derivative of a Gaussian, energy mostly below f_max."""
    sigma = 1.0 / (2 * np.pi * f_max / 2.5)  # seconds
    t = (np.arange(n) - 4 * sigma * fs) / fs
    g = -t / sigma * np.exp(-0.5 * (t / sigma) ** 2)
    return g


def simulate(
    room: Room,
    source: tuple[float, float],
    receivers: list[tuple[float, float]],
    n_steps: int,
    signal: np.ndarray | None = None,
    return_energy: bool = False,
    obstacles: np.ndarray | None = None,
):
    """Run the solver. Returns the receiver traces (n_receivers, n_steps).

    `signal` is injected at the source cell as a soft source; default is a short pulse.
    With `signal` = an audio clip the output is that clip filtered through the room.
    `obstacles`: boolean mask of the grid's shape, True = rigid solid cell.
    `return_energy` adds sum(p^2) per step (a simple measure of how much sound is left).
    """
    if room.wall not in WALLS:
        raise ValueError(f"wall must be one of {WALLS}, not {room.wall!r}")
    ny, nx = room.shape
    s = damping_map(room)
    lam2 = room.lam**2
    src = room.to_cell(*source)
    rcv = np.array([room.to_cell(*r) for r in receivers])
    rows, cols = rcv[:, 0], rcv[:, 1]
    air = None
    if obstacles is not None:
        if obstacles.shape != (ny, nx):
            raise ValueError(f"obstacle mask has shape {obstacles.shape}, grid is {(ny, nx)}")
        if obstacles[src] or obstacles[rows, cols].any():
            raise ValueError("source or receiver inside an obstacle")
        air = (~obstacles).astype(float)
    if signal is None:
        signal = gaussian_pulse(n_steps, room.fs, f_max=room.valid_bandwidth)
    signal = np.pad(signal, (0, max(0, n_steps - len(signal))))[:n_steps]

    p_prev = np.zeros((ny, nx))
    p = np.zeros((ny, nx))
    out = np.zeros((len(rcv), n_steps))
    energy = np.zeros(n_steps) if return_energy else None
    inv = 1.0 / (1.0 + s)
    for n in range(n_steps):
        if air is None and room.wall == "soft":  # the original loop, kept for bit-identical RIRs
            lap = np.zeros_like(p)
            lap[1:-1, 1:-1] = (
                p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * p[1:-1, 1:-1]
            )
            p_next = (2.0 * p - (1.0 - s) * p_prev + lam2 * lap) * inv
            p_next[0, :] = p_next[-1, :] = p_next[:, 0] = p_next[:, -1] = 0.0
        else:
            p_next = step(p, p_prev, s, lam2, air, room.wall)
        p_next[src] += signal[n]
        p_prev, p = p, p_next
        out[:, n] = p[rows, cols]
        if energy is not None:
            energy[n] = float(np.sum(p**2))
    return (out, energy) if return_energy else out


def room_impulse_response(room: Room, source, mic, duration: float = 0.4, obstacles=None) -> np.ndarray:
    """Response between one source and one microphone to the band-limited pulse
    (the pulse shape is part of it). `duration` in seconds."""
    n_steps = int(duration * room.fs)
    return simulate(room, source, [mic], n_steps, obstacles=obstacles)[0]


def impulse_responses(room: Room, source, mics, duration: float = 1.0, obstacles=None) -> np.ndarray:
    """RIRs from one source to several microphones, from a single simulation.

    The source is a unit impulse; the result is low-passed (zero phase) to the solver's
    valid bandwidth, because above it the grid disperses the waves. Shape (n_mics, n_samples).
    """
    from scipy.signal import butter, sosfiltfilt

    n_steps = int(duration * room.fs)
    impulse = np.zeros(n_steps)
    impulse[0] = 1.0
    h = simulate(room, source, list(mics), n_steps, signal=impulse, obstacles=obstacles)
    sos = butter(8, room.valid_bandwidth, btype="low", fs=room.fs, output="sos")
    return sosfiltfilt(sos, h, axis=-1)
