"""Fast kernels of the solver (milestone 5): C++ with OpenMP, and CUDA, built by `scripts/build_kernels.py`.

They run the scheme of `awm.fdtd` in float32 and advance a state (p[n], p[n-1]) in place:

- CPU, plain: uniform damping, pressure-release outer ring, no obstacles (the RIR solver of milestones 1-2);
- CPU, general: damping map, obstacles (air mask), soft or rigid outer walls (the worlds of milestones 3-4);
- CUDA, a naive kernel and one with shared-memory tiles: the plain case only.

`simulate` and `impulse_responses` mirror the functions of the same name in `awm.fdtd`. Without the
compiled modules, `available()` is False and the functions raise.
"""
from __future__ import annotations

import numpy as np

from .fdtd import WALLS, Room, damping_value, gaussian_pulse

try:
    from . import _fdtd_cpu
except ImportError:  # not built
    _fdtd_cpu = None
try:
    from . import _fdtd_cuda
except ImportError:  # not built, or no CUDA runtime
    _fdtd_cuda = None

DEVICES = ("cpu", "cuda")
CUDA_KERNELS = ("naive", "tiled")


def available(device: str = "cpu") -> bool:
    if device == "cpu":
        return _fdtd_cpu is not None
    if device == "cuda":
        if _fdtd_cuda is None:
            return False
        try:
            return _fdtd_cuda.device_count() > 0
        except RuntimeError:
            return False
    raise ValueError(f"device must be one of {DEVICES}, not {device!r}")


def module(device: str = "cpu"):
    if not available(device):
        flag = " --cuda" if device == "cuda" else ""
        raise RuntimeError(f"the {device} kernels are not available; build them with scripts/build_kernels.py{flag}")
    return _fdtd_cpu if device == "cpu" else _fdtd_cuda


def run(p: np.ndarray, p_prev: np.ndarray, n_steps: int, s, lam2: float, air=None, wall: str = "soft",
        source=None, signal=None, receivers=(), threads: int = 0, device: str = "cpu",
        kernel: str = "tiled") -> np.ndarray:
    """Advance the state by `n_steps` solver steps in place: afterwards `p` holds p[n + n_steps] and
    `p_prev` holds p[n + n_steps - 1]. Both must be C-contiguous float32 arrays of the grid's shape.

    `s`: scalar damping or a damping map; `air`: None or a mask (nonzero = air, zero = rigid solid cell);
    `source`: (row, col), where `signal[n]` is added after step n; `receivers`: (row, col) cells recorded
    after every step. `threads` = 0 uses all cores (CPU). `kernel`: "naive" or "tiled" (CUDA).
    Returns the receiver traces, shape (n_receivers, n_steps), float32."""
    if wall not in WALLS:
        raise ValueError(f"wall must be one of {WALLS}, not {wall!r}")
    if p.ndim != 2 or p.shape != p_prev.shape:
        raise ValueError("p and p_prev must be 2D arrays of the same shape")
    ny, nx = p.shape
    rec = np.asarray(receivers, dtype=np.int64).reshape(-1, 2)
    flat_rec = np.ascontiguousarray(rec[:, 0] * nx + rec[:, 1])
    src = -1 if source is None else int(source[0]) * nx + int(source[1])
    sig = None if signal is None else np.ascontiguousarray(signal, dtype=np.float32)
    uniform = np.ndim(s) == 0
    if device == "cpu":
        mask = None if air is None else np.ascontiguousarray(np.asarray(air) != 0, dtype=np.uint8)
        s_map = None if uniform else np.ascontiguousarray(s, dtype=np.float32)
        return module("cpu").run(p, p_prev, int(n_steps), float(lam2), float(s) if uniform else 0.0, s_map, mask,
                                 wall == "rigid", src, sig, flat_rec, int(threads))
    if device == "cuda":
        if not uniform or air is not None or wall != "soft":
            raise NotImplementedError("the CUDA kernels cover the plain case: uniform damping, soft walls, no obstacles")
        if kernel not in CUDA_KERNELS:
            raise ValueError(f"kernel must be one of {CUDA_KERNELS}, not {kernel!r}")
        return module("cuda").run(p, p_prev, int(n_steps), float(lam2), float(s), src, sig, flat_rec, kernel)
    raise ValueError(f"device must be one of {DEVICES}, not {device!r}")


def simulate(room: Room, source, receivers, n_steps: int, signal=None, obstacles=None, threads: int = 0,
             device: str = "cpu", kernel: str = "tiled") -> np.ndarray:
    """`awm.fdtd.simulate` on the fast kernels, in float32: the receiver traces (n_receivers, n_steps)."""
    if room.wall not in WALLS:
        raise ValueError(f"wall must be one of {WALLS}, not {room.wall!r}")
    ny, nx = room.shape
    src = room.to_cell(*source)
    rcv = [room.to_cell(*r) for r in receivers]
    air = None
    if obstacles is not None:
        if obstacles.shape != (ny, nx):
            raise ValueError(f"obstacle mask has shape {obstacles.shape}, grid is {(ny, nx)}")
        if obstacles[src] or any(obstacles[r] for r in rcv):
            raise ValueError("source or receiver inside an obstacle")
        air = ~obstacles
    if signal is None:
        signal = gaussian_pulse(n_steps, room.fs, f_max=room.valid_bandwidth)
    signal = np.pad(signal, (0, max(0, n_steps - len(signal))))[:n_steps]
    p = np.zeros((ny, nx), dtype=np.float32)
    p_prev = np.zeros_like(p)
    return run(p, p_prev, n_steps, damping_value(room), room.lam**2, air, room.wall, src, signal, rcv,
               threads, device, kernel)


def impulse_responses(room: Room, source, mics, duration: float = 1.0, obstacles=None, threads: int = 0,
                      device: str = "cpu", kernel: str = "tiled") -> np.ndarray:
    """`awm.fdtd.impulse_responses` on the fast kernels: unit impulse at the source, then a zero-phase
    low-pass to the valid bandwidth (in float64). Shape (n_mics, n_samples)."""
    from scipy.signal import butter, sosfiltfilt

    n_steps = int(duration * room.fs)
    impulse = np.zeros(n_steps)
    impulse[0] = 1.0
    h = simulate(room, source, list(mics), n_steps, signal=impulse, obstacles=obstacles, threads=threads,
                 device=device, kernel=kernel).astype(np.float64)
    sos = butter(8, room.valid_bandwidth, btype="low", fs=room.fs, output="sos")
    return sosfiltfilt(sos, h, axis=-1)
