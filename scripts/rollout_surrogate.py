"""Rollouts of the one-step surrogate on held-out worlds (milestone 3.2).

    python scripts/rollout_surrogate.py --model runs/step_3_1.pt --out results/rollout_3_2.json --figure results/rollout_3_2.svg

The 20 test worlds of `eval_surrogate.py` (`held_out_worlds`, never used in training). Each starts from
the solver's first two states (field at rest, then one solver step) and then runs for `--n-steps` steps
on its own output, next to the solver (numpy, float64). As a floor for rounding alone, the same solver
also runs in float32. Training saw states up to 1000 steps old; later steps are outside that range.

Variants of the same trained model, no retraining: `plain`; `conserve`, where every update is shifted
by a constant over the air cells so that the step keeps the solver's conserved quantity
(`conserve_mean`, step 3.2); `energy`, which in addition scales the rest of every step so that it has
the solver's energy balance (`conserve_energy`, step 3.3). `--variants` picks some of them.

Per world and step:
- relative field error ||p_hat - p|| / ||p||; predicting silence gives 1;
- the discrete energy of the rollout relative to its value at the start: the solver only loses energy,
  so a value above 1 is energy the surrogate made up;
- traces at four receivers (random air cells, the same for both): relative error and the level of the
  surrogate's trace against the solver's in the last half of the rollout (does it decay as fast?).

Where the error sits, at steps 100 and 300: the share of its energy in the room's uniform mode (the
spatial mean over the air cells); at wavelengths shorter than 10 cells (outside the solver's valid band)
and shorter than 4 cells (grid scale), against the same shares of the solver's field; and in air cells
next to a wall or obstacle, against their share of the area.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.fdtd import laplacian, step  # noqa: E402
from awm.surrogate import load_step_model, predict  # noqa: E402
from awm.worlds import damping_for, held_out_worlds, solver_constants  # noqa: E402

HORIZONS = (1, 10, 100, 1000, 2000, 4000, 8000)
SNAPSHOTS = (100, 300)
VARIANTS = {"plain": (False, False), "conserve": (True, False), "energy": (True, True)}


def batch_energy(p_next, p, lam2, air):
    return np.sum((p_next - p) ** 2, axis=(-2, -1)) - lam2 * np.sum(p_next * laplacian(p, air, "rigid"), axis=(-2, -1))


def rel(a, b, axis):
    return np.linalg.norm(a - b, axis=axis) / np.linalg.norm(b, axis=axis)


def interval(x):
    """Mean, 95 % half-width over worlds, median, max."""
    x = np.asarray(x, dtype=float)
    return [float(np.mean(x)), float(1.96 * np.std(x, ddof=1) / np.sqrt(len(x))), float(np.median(x)),
            float(np.max(x))]


def short_wave_fraction(p, k_min):
    """Share of the field's energy at wavenumbers above k_min cycles per cell, per world. The field is
    mirrored at the edges first, as rigid walls mirror it."""
    n = p.shape[-1]
    q = np.concatenate([p, p[..., ::-1, :]], axis=-2)
    q = np.concatenate([q, q[..., :, ::-1]], axis=-1)
    spec = np.abs(np.fft.fft2(q)) ** 2
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(2 * n), np.fft.fftfreq(2 * n), indexing="ij"))
    return spec[..., k > k_min].sum(axis=-1) / spec.sum(axis=(-2, -1))


def boundary_cells(air):
    solid = np.pad(~air, 1, constant_values=True)
    return air & (solid[:-2, 1:-1] | solid[2:, 1:-1] | solid[1:-1, :-2] | solid[1:-1, 2:])


def run(model, worlds, n_steps, n_receivers, seed, conserve=False, energy=False):
    lam2, _ = solver_constants()
    air = np.stack([w.air for w, _ in worlds]).astype(float)
    s = np.stack([w.s for w, _ in worlds])
    p0 = np.stack([f for _, f in worlds])
    rng = np.random.default_rng(seed)
    rec = np.array([[tuple(c) for c in np.argwhere(w.air)[rng.choice(int(w.air.sum()), n_receivers, replace=False)]]
                    for w, _ in worlds])  # (worlds, receivers, 2)
    wi = np.arange(len(worlds))[:, None]

    # Solver float64, solver float32, surrogate float32; all start from p[-1] = p[0] = p0 and one solver step.
    ref_prev, ref = p0, step(p0, p0, s, lam2, air, "rigid")
    f32_prev, f32 = ref_prev.astype(np.float32), ref.astype(np.float32)
    s32, air32, lam32 = s.astype(np.float32), air.astype(np.float32), np.float32(lam2)
    t_prev, t_p = torch.from_numpy(f32_prev.copy()), torch.from_numpy(f32.copy())
    t_s, t_air = torch.from_numpy(s32), torch.from_numpy(air32)

    err = np.zeros((n_steps + 1, len(worlds)))
    err32 = np.zeros_like(err)
    e_ref = np.zeros_like(err)
    e_hat = np.zeros_like(err)
    tr_ref = np.zeros((n_steps + 1, len(worlds), n_receivers))
    tr_hat = np.zeros_like(tr_ref)
    tr_ref[0] = ref[wi, rec[..., 0], rec[..., 1]]
    tr_hat[0] = tr_ref[0]
    e_ref[0] = batch_energy(ref, ref_prev, lam2, air)
    e_hat[0] = e_ref[0]
    t_model = 0.0
    snaps = {}
    with torch.no_grad():
        for k in range(1, n_steps + 1):
            ref_prev, ref = ref, step(ref, ref_prev, s, lam2, air, "rigid")
            f32_prev, f32 = f32, step(f32, f32_prev, s32, lam32, air32, "rigid")
            t0 = time.perf_counter()
            t_prev, t_p = t_p, predict(model, t_prev, t_p, t_s, t_air, conserve, energy)
            t_model += time.perf_counter() - t0
            hat, hat_prev = t_p.double().numpy(), t_prev.double().numpy()
            err[k] = rel(hat, ref, (-2, -1))
            err32[k] = rel(f32.astype(np.float64), ref, (-2, -1))
            e_ref[k] = batch_energy(ref, ref_prev, lam2, air)
            e_hat[k] = batch_energy(hat, hat_prev, lam2, air)
            tr_ref[k] = ref[wi, rec[..., 0], rec[..., 1]]
            tr_hat[k] = hat[wi, rec[..., 0], rec[..., 1]]
            if k in SNAPSHOTS:
                snaps[k] = (hat - ref, ref.copy())
    return {"snapshots": snaps, "err": err, "err32": err32, "e_ref": e_ref, "e_hat": e_hat, "tr_ref": tr_ref,
            "tr_hat": tr_hat, "receivers": rec, "surrogate_seconds": t_model}


def analyse(res, worlds, horizons, n_steps):
    half = n_steps // 2
    e_rel = res["e_hat"] / res["e_hat"][0]
    per_world = []
    for j, (w, _) in enumerate(worlds):
        tr_ref, tr_hat = res["tr_ref"][:, j], res["tr_hat"][:, j]
        per_world.append({
            "world": j, "rt60": w.rt60, "solid_fraction": float(1 - w.air.mean()),
            "has_patch": bool(np.any(w.s > damping_for(w.rt60) * 1.5)),
            "field_error": {str(h): float(res["err"][h, j]) for h in horizons},
            "field_error_float32_solver": {str(h): float(res["err32"][h, j]) for h in horizons},
            "max_energy_ratio": float(e_rel[:, j].max()),
            "solver_energy_left_at_end": float(res["e_ref"][-1, j] / res["e_ref"][0, j]),
            "rollout_energy_left_at_end": float(e_rel[-1, j]),
            "trace_error_first_100": float(rel(tr_hat[1:101], tr_ref[1:101], 0).mean()),
            "trace_error_all": float(rel(tr_hat[1:], tr_ref[1:], 0).mean()),
            "trace_late_level_db": float(10 * np.log10(np.sum(tr_hat[half:] ** 2) / np.sum(tr_ref[half:] ** 2))),
        })

    summary = {"field_error": {}, "field_error_float32_solver": {}}
    for h in horizons:
        summary["field_error"][str(h)] = interval([r["field_error"][str(h)] for r in per_world])
        summary["field_error_float32_solver"][str(h)] = interval(
            [r["field_error_float32_solver"][str(h)] for r in per_world])
    for key in ("max_energy_ratio", "rollout_energy_left_at_end", "solver_energy_left_at_end",
                "trace_error_first_100", "trace_error_all", "trace_late_level_db"):
        summary[key] = interval([r[key] for r in per_world])
    summary["worlds_gaining_energy"] = sum(r["max_energy_ratio"] > 1 for r in per_world)
    summary["worlds_error_above_1"] = {str(h): sum(r["field_error"][str(h)] > 1 for r in per_world) for h in horizons}

    where = {}
    for k_snap, (e, ref) in res["snapshots"].items():
        rows = {"error_short_10": short_wave_fraction(e, 0.1), "field_short_10": short_wave_fraction(ref, 0.1),
                "error_short_4": short_wave_fraction(e, 0.25), "field_short_4": short_wave_fraction(ref, 0.25)}
        uni, b_err, b_area = [], [], []
        for j, (w, _) in enumerate(worlds):
            ej = e[j][w.air]
            uni.append(ej.size * ej.mean() ** 2 / np.sum(ej**2))
            b = boundary_cells(w.air)
            b_err.append(np.sum(e[j][b] ** 2) / np.sum(ej**2))
            b_area.append(b.sum() / w.air.sum())
        rows["error_share_uniform_mode"] = np.array(uni)
        rows["error_share_boundary"], rows["area_share_boundary"] = np.array(b_err), np.array(b_area)
        where[str(k_snap)] = {key: interval(v) for key, v in rows.items()}
    summary["where_the_error_is"] = where
    return per_world, summary


def report(name, per_world, summary, horizons):
    print(f"\n== {name} ==\nrelative field error, mean +- 95 % / median / max over worlds:")
    for h in horizons:
        m = summary["field_error"][str(h)]
        f = summary["field_error_float32_solver"][str(h)]
        print(f"  step {h:5d}: surrogate {m[0]:.3g} +- {m[1]:.2g} / {m[2]:.3g} / {m[3]:.3g}   "
              f"float32 solver {f[0]:.2g}   worlds above 1: {summary['worlds_error_above_1'][str(h)]}")
    for key in ("max_energy_ratio", "rollout_energy_left_at_end", "solver_energy_left_at_end",
                "trace_error_first_100", "trace_error_all", "trace_late_level_db"):
        m = summary[key]
        print(f"  {key:28s} {m[0]:.3g} +- {m[1]:.2g} / median {m[2]:.3g} / max {m[3]:.3g}")
    print(f"  worlds gaining energy: {summary['worlds_gaining_energy']} of {len(per_world)}")
    for k_snap, rows in summary["where_the_error_is"].items():
        print(f"  at step {k_snap} (median over worlds):", ", ".join(f"{key} {v[2]:.3f}" for key, v in rows.items()))
    if "spearman_error_1000" in summary:
        print("  Spearman rho (p) of error at step 1000 with:")
        for k, (rho, pv) in summary["spearman_error_1000"].items():
            print(f"    {k:40s} {rho:+.2f} ({pv:.3f})")
    last = str(horizons[-1])
    print(f"  worlds by error at step {last}:")
    for r in sorted(per_world, key=lambda r: r["field_error"][last]):
        print(f"    world {r['world']:2d}: error {r['field_error'][last]:.3g} (step 100: {r['field_error']['100']:.3g}), "
              f"RT60 {r['rt60']:.2f} s, solid {r['solid_fraction']:.2f}, patch {r['has_patch']}, "
              f"max energy {r['max_energy_ratio']:.4g}, late level {r['trace_late_level_db']:+.1f} dB")


def figure(path, results, n_steps):
    """Three panels: error against rollout length; a receiver trace of one world over the first 25 ms;
    the energy of the rollouts and the solver relative to their start."""
    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    color = {"plain": "#257de0", "conserve": "#00b894", "energy": "#6a4ce2", "float32": "#f47230"}
    label = {"plain": "surrogate", "conserve": "conserving A", "energy": "conserving A and energy balance"}
    spot = {"plain": (330, 300, "right"), "conserve": (1900, 0.03, "right"), "energy": (1900, 2e-3, "right")}
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none",
                         "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
                         "axes.titlecolor": ink, "axes.titlelocation": "left", "mathtext.default": "regular"})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    k = np.arange(1, n_steps + 1)
    steps = np.arange(n_steps + 1)
    thin = np.unique(np.geomspace(1, n_steps, 300).astype(int)) - 1  # per-world lines on the log axis
    every = steps[::5]  # per-world lines on the linear axis

    plain_any = results[next(iter(results))]
    ax = axes[0]
    ax.axvspan(1000, n_steps, color=grid, alpha=0.7, lw=0)
    for name, res in results.items():
        for j in range(res["err"].shape[1]):
            ax.loglog(k[thin], res["err"][1:, j][thin], color=color[name], alpha=0.15, lw=0.7)
    for name, res in results.items():
        ax.loglog(k, np.median(res["err"][1:], axis=1), color=color[name], lw=2)
    ax.loglog(k, np.median(plain_any["err32"][1:], axis=1), color=color["float32"], lw=2)
    ax.axhline(1, color=ink2, lw=1, ls="--")
    ax.set_ylim(1e-8, 1e4)
    ax.set_xlim(1, n_steps)
    ax.text(1.3, 1.6, "predicting silence", color=ink2, fontsize=8)
    ax.text(1060, 3e-8, "older than any\ntraining state", color=ink2, fontsize=8)
    for name in results:
        x, y, ha = spot[name]
        ax.text(x, y, label[name], color=ink, fontsize=8, ha=ha)
    ax.text(2, 2e-8, "solver in float32", color=ink, fontsize=8)
    ax.set_xlabel("rollout step (1 step = 62.5 µs)")
    ax.set_ylabel("relative field error (median bold)")
    ax.set_title("Error against the float64 solver, 20 worlds")
    ax.grid(True, which="major", color=grid, lw=0.6)

    ax = axes[1]
    plain = results[next(iter(results))]
    order = np.argsort(plain["err"][100])
    j = int(order[len(order) // 2])
    m = min(400, n_steps)
    t_ms = steps[: m + 1] / 16.0
    ax.axhline(0, color=grid, lw=0.8)
    ax.plot(t_ms, plain["tr_ref"][: m + 1, j, 0], color=ink, lw=1.6, label="solver")
    for name, res in results.items():
        ax.plot(t_ms, res["tr_hat"][: m + 1, j, 0], color=color[name], lw=1.3, label=label[name])
    ax.set_xlim(0, t_ms[-1])
    ax.set_yticks([])
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("pressure at a receiver")
    ax.set_title(f"First 25 ms at one receiver, world {j}")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[2]
    e_ref = plain["e_ref"] / plain["e_ref"][0]
    for jj in range(e_ref.shape[1]):
        ax.semilogy(every, e_ref[every, jj], color=ink2, alpha=0.2, lw=0.7)
    for name, res in results.items():
        e_hat = res["e_hat"] / res["e_hat"][0]
        for jj in range(e_hat.shape[1]):
            ax.semilogy(every, e_hat[every, jj], color=color[name], alpha=0.15, lw=0.7)
    ax.semilogy(steps, np.median(e_ref, axis=1), color=ink, lw=2, label="solver")
    for name, res in results.items():
        ax.semilogy(steps, np.median(res["e_hat"] / res["e_hat"][0], axis=1), color=color[name], lw=2,
                    label=label[name])
    ax.axhline(1, color=ink2, lw=1, ls="--")
    ax.set_xlim(0, n_steps)
    ax.set_ylim(1e-3, 1e6)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlabel("rollout step")
    ax.set_ylabel("energy / energy at start (median bold)")
    ax.set_title("Energy: the solver only loses it")
    ax.grid(True, which="major", color=grid, lw=0.6)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("runs/step_3_1.pt"))
    ap.add_argument("--n-worlds", type=int, default=20)
    ap.add_argument("--n-steps", type=int, default=2000)
    ap.add_argument("--receivers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--teacher-forced", type=Path, default=Path("results/surrogate_3_1.json"),
                    help="eval_surrogate.py output on the same worlds, to relate drift to one-step errors")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--figure", type=Path, default=None)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    horizons = [h for h in HORIZONS if h <= args.n_steps]

    model = load_step_model(args.model)
    worlds = held_out_worlds(args.n_worlds)
    tf = None
    if args.teacher_forced.exists():
        tf = {r["world"]: r for r in json.loads(args.teacher_forced.read_text())["worlds"]}

    results, out = {}, {}
    for name in args.variants:
        conserve, energy = VARIANTS[name]
        t0 = time.time()
        res = run(model, worlds, args.n_steps, args.receivers, args.seed, conserve, energy)
        print(f"{name}: {args.n_steps} steps of {len(worlds)} worlds in {time.time() - t0:.0f} s "
              f"(surrogate {res['surrogate_seconds']:.0f} s)")
        per_world, summary = analyse(res, worlds, horizons, args.n_steps)
        if "1000" in per_world[0]["field_error"]:
            # Which worlds drift: rank correlation of the error at step 1000 with the world's features and
            # with the teacher-forced one-step errors of eval_surrogate.py on the same worlds.
            drift = [r["field_error"]["1000"] for r in per_world]
            feats = {"rt60": [r["rt60"] for r in per_world], "solid_fraction": [r["solid_fraction"] for r in per_world]}
            if tf and len(tf) >= len(per_world):
                for key in ("update_error_all", "update_error_boundary", "update_error_open"):
                    feats["teacher_forced_" + key] = [tf[r["world"]][key] for r in per_world]
            summary["spearman_error_1000"] = {k: [float(v) for v in spearmanr(drift, x)] for k, x in feats.items()}
        report(name, per_world, summary, horizons)
        results[name] = res
        out[name] = {"summary": summary, "worlds": per_world, "curves": {
            "median_field_error": np.median(res["err"], axis=1).tolist(),
            "median_field_error_float32_solver": np.median(res["err32"], axis=1).tolist(),
            "median_energy_rollout": np.median(res["e_hat"] / res["e_hat"][0], axis=1).tolist(),
            "median_energy_solver": np.median(res["e_ref"] / res["e_ref"][0], axis=1).tolist()}}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        env = {"python": platform.python_version(), "cpu": platform.processor(), "torch": torch.__version__,
               "numpy": np.__version__, "threads": torch.get_num_threads()}
        args.out.write_text(json.dumps({"args": meta, "env": env, "variants": out}, indent=1))
        print(f"wrote {args.out}")
    if args.figure:
        figure(args.figure, results, args.n_steps)


if __name__ == "__main__":
    main()
