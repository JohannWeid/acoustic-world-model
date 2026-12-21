"""One-step error and speed of the surrogate against the solver on held-out worlds (milestone 3.1).

    python scripts/eval_surrogate.py --model runs/step_3_1.pt --out results/surrogate_3_1.json

20 test worlds (seed 20000, never used in training) with one field each, run by the solver for 1000
steps. At every 10th step the surrogate predicts the next state from the solver's two last states
(teacher forcing; rollouts are step 3.2). Errors, per world and then averaged over worlds (+- 95 %
interval over worlds):

- relative update error ||p_hat - p[n+1]|| / ||p[n+1] - (2 p[n] - p[n-1])||: 1 for carrying the field on
  without propagation, 0 for the solver;
- relative field error ||p_hat - p[n+1]|| / ||p[n+1]||, also for carrying on and for keeping p[n];
- the update error near boundaries (air cells next to a solid cell or a wall) and in open air, and
  inside absorbing patches.

Speed: time per step for one world, solver (numpy, float64) against surrogate (PyTorch, float32), on
one world at a time and on all 20 at once.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.fdtd import step  # noqa: E402
from awm.surrogate import load_step_model, predict  # noqa: E402
from awm.worlds import damping_for, random_field, random_world, solver_constants, trajectory  # noqa: E402

TEST_SEED = 20_000


def test_worlds(n_worlds=20, seed=TEST_SEED):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_worlds):
        w = random_world(rng)
        out.append((w, random_field(rng, w)))
    return out


def boundary_cells(air: np.ndarray) -> np.ndarray:
    """Air cells with a solid neighbour or on the outer edge."""
    solid = np.pad(~air, 1, constant_values=True)
    near = solid[:-2, 1:-1] | solid[2:, 1:-1] | solid[1:-1, :-2] | solid[1:-1, 2:]
    return air & near


def interval(x):
    x = np.asarray(x)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("runs/step_3_1.pt"))
    ap.add_argument("--n-worlds", type=int, default=20)
    ap.add_argument("--n-steps", type=int, default=1000)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    model = load_step_model(args.model)
    worlds = test_worlds(args.n_worlds)
    per_world = []
    for k, (w, p0) in enumerate(worlds):
        traj = trajectory(w, p0, args.n_steps)
        idx = np.arange(1, args.n_steps, args.every)
        p_prev, p, p_next = (torch.from_numpy(traj[idx + d].astype(np.float32)) for d in (-1, 0, 1))
        s = torch.from_numpy(np.broadcast_to(w.s, p.shape).astype(np.float32))
        air = torch.from_numpy(np.broadcast_to(w.air, p.shape).astype(np.float32))
        with torch.no_grad():
            p_hat = predict(model, p_prev, p, s, air).double().numpy()
        true_next, carry, keep = traj[idx + 1], 2 * traj[idx] - traj[idx - 1], traj[idx]
        update = true_next - carry
        err = p_hat - true_next
        regions = {"all": w.air, "boundary": boundary_cells(w.air), "open": w.air & ~boundary_cells(w.air),
                   "patch": w.air & (w.s > damping_for(w.rt60) * 1.5)}
        row = {"world": k, "rt60": w.rt60, "solid_fraction": float(1 - w.air.mean()),
               "field_error": float(np.linalg.norm(err) / np.linalg.norm(true_next)),
               "field_error_carry_on": float(np.linalg.norm(update) / np.linalg.norm(true_next)),
               "field_error_keep": float(np.linalg.norm(true_next - keep) / np.linalg.norm(true_next))}
        for name, mask in regions.items():
            if mask.any():
                row[f"update_error_{name}"] = float(np.linalg.norm(err[:, mask]) / np.linalg.norm(update[:, mask]))
        per_world.append(row)
        print(f"world {k}: update error {row['update_error_all']:.4f}, field error {row['field_error']:.2e} "
              f"(carrying on {row['field_error_carry_on']:.2e})", flush=True)

    summary = {}
    for key in dict.fromkeys(k for r in per_world for k in r):
        if key.startswith(("update_error", "field_error")):
            summary[key] = interval([r[key] for r in per_world if key in r])
            summary[key + "_n_worlds"] = sum(key in r for r in per_world)
    print()
    for key, v in summary.items():
        if not key.endswith("_n_worlds"):
            print(f"{key:28s} {v[0]:.4g} +- {v[1]:.2g}  ({summary[key + '_n_worlds']} worlds)")

    # Speed: per world-step, after a warm-up.
    lam2, _ = solver_constants()
    w, p0 = worlds[0]
    airf = w.air.astype(float)
    p_prev, p = p0.copy(), p0.copy()
    t = time.perf_counter()
    reps = 2000
    for _ in range(reps):
        p_prev, p = p, step(p, p_prev, w.s, lam2, airf, "rigid")
    solver_s = (time.perf_counter() - t) / reps
    timing = {"solver_numpy_float64_one_world": solver_s}
    with torch.no_grad():
        for n in (1, len(worlds)):
            pp = torch.from_numpy(np.stack([q for _, q in worlds[:n]]).astype(np.float32))
            s = torch.from_numpy(np.stack([ww.s for ww, _ in worlds[:n]]).astype(np.float32))
            a = torch.from_numpy(np.stack([ww.air for ww, _ in worlds[:n]]).astype(np.float32))
            prev = pp.clone()
            for _ in range(20):
                prev, pp = pp, predict(model, prev, pp, s, a)
            reps = 200
            t = time.perf_counter()
            for _ in range(reps):
                prev, pp = pp, predict(model, prev, pp, s, a)
            timing[f"surrogate_torch_float32_batch_{n}_per_world"] = (time.perf_counter() - t) / reps / n
    print()
    for key, v in timing.items():
        print(f"{key:48s} {v * 1e6:8.1f} us per world-step")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        env = {"python": platform.python_version(), "cpu": platform.processor(), "torch": torch.__version__,
               "numpy": np.__version__, "threads": torch.get_num_threads()}
        args.out.write_text(json.dumps({"args": meta, "env": env, "summary": summary, "timing": timing,
                                        "worlds": per_world}, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
