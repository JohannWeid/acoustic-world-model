"""Accuracy of the C++ kernel against the numpy solver (milestone 5.1).

    python scripts/check_kernels.py --out results/kernels_accuracy_5_1.json   # 20 s

Receiver traces in a 1.2 m x 0.9 m room (RT60 0.3 s, 16 kHz, a pulse source, two receivers), relative L2
error against the float64 numpy solver. For comparison, the same steps in numpy float32 in three forms:

    solver  (2 p - (1 - s) p[n-1] + lam^2 L p) / (1 + s), the numpy solver's own expression
    abc     a p - b p[n-1] + c L p with a = 2/(1+s), b = (1-s)/(1+s), c = lam^2/(1+s): the kernel's first form
    dc      p + D - d D + c L p with D = p - p[n-1], d = 2 s/(1+s): the kernel's form

The float32 forms show what float32 itself allows; with rigid walls the room's uniform mode is not
damped, so rounding errors in it are not damped either.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import fdtd, kernels  # noqa: E402

SOURCE, RECEIVERS = (0.3, 0.3), [(0.9, 0.6), (0.5, 0.7)]


def obstacles_for(room: fdtd.Room) -> np.ndarray:
    """The obstacle mask of tests/test_kernels.py (same seed and recipe)."""
    rng = np.random.default_rng(1)
    solid = np.zeros(room.shape, dtype=bool)
    ny, nx = room.shape
    for _ in range(3):
        r, c = rng.integers(2, ny - 8), rng.integers(2, nx - 8)
        solid[r : r + rng.integers(2, 6), c : c + rng.integers(2, 6)] = True
    for pos in [SOURCE, *RECEIVERS]:
        solid[room.to_cell(*pos)] = False
    return solid


def float32_run(room: fdtd.Room, n: int, obstacles, form: str) -> np.ndarray:
    f = np.float32
    s, lam2 = fdtd.damping_value(room), float(room.lam**2)
    air = None if obstacles is None else (~obstacles).astype(f)
    mask = np.ones(room.shape, f) if air is None else air
    a, b, c = f(2 / (1 + s)), f((1 - s) / (1 + s)), f(lam2 / (1 + s))
    d = f(2 * s / (1 + s))
    src, rcv = room.to_cell(*SOURCE), [room.to_cell(*r) for r in RECEIVERS]
    signal = fdtd.gaussian_pulse(n, room.fs, f_max=room.valid_bandwidth)
    p = np.zeros(room.shape, f)
    q = np.zeros_like(p)
    out = np.zeros((len(rcv), n))
    for k in range(n):
        lap = fdtd.laplacian(p, air, room.wall)
        if form == "solver":
            p_next = (f(2) * p - (f(1) - f(s)) * q + f(lam2) * lap) / (f(1) + f(s)) * mask
        elif form == "abc":
            p_next = (a * p - b * q + c * lap) * mask
        else:
            dp = p - q
            p_next = (p + dp - d * dp + c * lap) * mask
        if room.wall == "soft":
            p_next[0, :] = p_next[-1, :] = p_next[:, 0] = p_next[:, -1] = 0
        assert p_next.dtype == f
        p_next[src] += f(signal[k])
        q, p = p, p_next
        out[:, k] = [p[r] for r in rcv]
    return out


def rel(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - b) / np.linalg.norm(b))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    t0 = time.time()
    rows = []
    for wall, with_obstacles, n in [("soft", False, 3000), ("rigid", False, 3000), ("rigid", True, 1000),
                                    ("rigid", True, 3000)]:
        room = fdtd.Room(width=1.2, height=0.9, rt60=0.3, wall=wall)
        obstacles = obstacles_for(room) if with_obstacles else None
        ref = fdtd.simulate(room, SOURCE, RECEIVERS, n, obstacles=obstacles)
        row = {"wall": wall, "obstacles": with_obstacles, "steps": n,
               "kernel": rel(kernels.simulate(room, SOURCE, RECEIVERS, n, obstacles=obstacles), ref)}
        for form in ("solver", "abc", "dc"):
            row[f"numpy_float32_{form}"] = rel(float32_run(room, n, obstacles, form), ref)
        rows.append(row)
        print(f"{wall:5s} obstacles={with_obstacles!s:5s} {n:5d} steps: kernel {row['kernel']:.1e}   numpy float32: "
              + ", ".join(f"{form} {row['numpy_float32_' + form]:.1e}" for form in ("solver", "abc", "dc")), flush=True)
    res = {"rows": rows, "kernel_build": kernels.module("cpu").info(), "seconds": round(time.time() - t0, 1)}
    if args.out:
        args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
