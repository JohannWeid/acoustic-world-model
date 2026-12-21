"""Accuracy of the C++ kernel against the numpy solver (milestone 5.1).

    python scripts/check_kernels.py --out results/kernels_accuracy_5_1.json   # about 1 min

Receiver traces in a 1.2 m x 0.9 m room (RT60 0.3 s, 16 kHz, a pulse source, two receivers, 3000 steps),
relative L2 error against the solver in float64. Each case runs --nudges times with the RT60 changed by
1e-7 relative per run: physically the same room, but different last bits in every coefficient. With rigid
walls the room's mean pressure is not damped and rounding errors in it add up; how far they get depends on
those last bits, so a single run says little. The error is reported for the traces as they are and for the
traces minus the room's mean pressure at each step.

For comparison, the same steps in numpy float32 in two forms:

    solver  (2 p - (1 - s) p[n-1] + lam^2 L p) / (1 + s), the numpy solver's own expression
    abc     a p - b p[n-1] + c L p with a = 2/(1+s), b = (1-s)/(1+s), c = lam^2/(1+s): the kernel's first form

The kernel computes p + D - d D + c L p with D = p - p[n-1] and d = 2 s/(1+s).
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
CASES = [("soft", False), ("rigid", False), ("rigid", True)]  # wall, obstacles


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


def numpy_run(room: fdtd.Room, n: int, obstacles, form: str):
    """Traces and the mean pressure over the air cells after every step, in numpy: form "float64" is the
    solver's step (awm.fdtd.step), "solver" and "abc" are float32 (see the module docstring)."""
    f = np.float64 if form == "float64" else np.float32
    s, lam2 = fdtd.damping_value(room), float(room.lam**2)
    solid = np.zeros(room.shape, bool) if obstacles is None else obstacles
    air = None if obstacles is None else (~obstacles).astype(f)
    mask = np.ones(room.shape, f) if air is None else air
    a, b, c = f(2 / (1 + s)), f((1 - s) / (1 + s)), f(lam2 / (1 + s))
    src, rcv = room.to_cell(*SOURCE), [room.to_cell(*r) for r in RECEIVERS]
    signal = fdtd.gaussian_pulse(n, room.fs, f_max=room.valid_bandwidth)
    p = np.zeros(room.shape, f)
    q = np.zeros_like(p)
    out, mean = np.zeros((len(rcv), n)), np.zeros(n)
    for k in range(n):
        if form == "float64":
            p_next = fdtd.step(p, q, s, lam2, air, room.wall)
        else:
            lap = fdtd.laplacian(p, air, room.wall)
            if form == "solver":
                p_next = (f(2) * p - (f(1) - f(s)) * q + f(lam2) * lap) / (f(1) + f(s)) * mask
            else:
                p_next = (a * p - b * q + c * lap) * mask
            if room.wall == "soft":
                p_next[0, :] = p_next[-1, :] = p_next[:, 0] = p_next[:, -1] = 0
        assert p_next.dtype == f
        p_next[src] += f(signal[k])
        q, p = p, p_next
        out[:, k] = [p[r] for r in rcv]
        mean[k] = p[~solid].astype(float).mean()
    return out, mean


def kernel_run(room: fdtd.Room, n: int, obstacles):
    """The same through the C++ kernel, one step per call to read the mean pressure."""
    s, lam2 = fdtd.damping_value(room), float(room.lam**2)
    solid = np.zeros(room.shape, bool) if obstacles is None else obstacles
    src, rcv = room.to_cell(*SOURCE), [room.to_cell(*r) for r in RECEIVERS]
    signal = fdtd.gaussian_pulse(n, room.fs, f_max=room.valid_bandwidth)
    p = np.zeros(room.shape, np.float32)
    q = np.zeros_like(p)
    out, mean = np.zeros((len(rcv), n)), np.zeros(n)
    for k in range(n):
        out[:, k] = kernels.run(p, q, 1, s, lam2, None if obstacles is None else ~obstacles, room.wall, src,
                                signal[k : k + 1], rcv, threads=1)[:, 0]
        mean[k] = p[~solid].astype(float).mean()
    return out, mean


def rel(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - b) / np.linalg.norm(b))


def summary(values) -> dict:
    v = np.asarray(values)
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--nudges", type=int, default=20)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    t0 = time.time()
    cases = []
    for wall, with_obstacles in CASES:
        runs = []
        for k in range(args.nudges):
            room = fdtd.Room(width=1.2, height=0.9, rt60=0.3 * (1 + k * 1e-7), wall=wall)
            obstacles = obstacles_for(room) if with_obstacles else None
            ref, ref_mean = numpy_run(room, args.steps, obstacles, "float64")
            if k == 0:  # the float64 loop here is the solver itself
                solver = fdtd.simulate(room, SOURCE, RECEIVERS, args.steps, obstacles=obstacles)
                assert rel(ref, solver) < 1e-12
            row = {"rt60": room.rt60}
            for name, (out, mean) in [("kernel", kernel_run(room, args.steps, obstacles)),
                                      ("numpy_float32_solver", numpy_run(room, args.steps, obstacles, "solver")),
                                      ("numpy_float32_abc", numpy_run(room, args.steps, obstacles, "abc"))]:
                row[name] = rel(out, ref)
                row[name + "_without_mean"] = rel(out - mean, ref - ref_mean)
            runs.append(row)
        keys = [k for k in runs[0] if k != "rt60"]
        case = {"wall": wall, "obstacles": with_obstacles, "steps": args.steps,
                "summary": {k: summary([r[k] for r in runs]) for k in keys}, "runs": runs}
        cases.append(case)
        print(f"{wall:5s} walls, obstacles={with_obstacles!s:5s}, {args.steps} steps, {args.nudges} runs:", flush=True)
        for k in keys:
            m = case["summary"][k]
            print(f"  {k:36s} median {m['median']:.1e}  range {m['min']:.1e} .. {m['max']:.1e}", flush=True)
    res = {"steps": args.steps, "nudges": args.nudges, "rt60_step": 1e-7, "cases": cases,
           "kernel_build": kernels.module("cpu").info(), "seconds": round(time.time() - t0, 1)}
    if args.out:
        args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
