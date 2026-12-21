"""Speed against error of the solver, the one-step surrogate and jump surrogates (milestone 3.3).

    python scripts/speed_error.py --jump-models runs/jump4_3_3.pt runs/jump20_3_3.pt --out results/speed_error_3_3.json --figure results/speed_error_3_3.svg

Error: the jump models run on their own output on the 20 held-out worlds for 2000 steps, from the
solver's first two states like the one-step rollouts of `rollout_surrogate.py`: plain, with the
correction that keeps the solver's conserved quantity (`conserve_mean_jump`), and with that correction and
an energy cap (`cap_energy_jump`). The solver in float32
(PyTorch) runs alongside as the rounding floor. A second reference is a field that is only the solver's
own mean over the air cells: with rigid walls and absorbing patches the field settles to a uniform
pressure that carries no energy, so late in a rollout this baseline is much better than predicting
silence (error 1). The one-step surrogate's errors are read from the
`rollout_surrogate.py` output (`--rollouts`).

Speed: time per simulated step and world, for all 20 worlds in one batch and for one world, after a
warm-up; the median of `--repeats` timings. The solver is timed in numpy (float64, the reference
implementation) and in PyTorch (float32, same framework and thread count as the networks). A jump model's
time per call is divided by its jump. Timings depend on the machine and its power state; `--note`
records the latter.

In the result file an overflowed rollout's error or energy (infinite or not a number) is stored as null.
`--replot results/speed_error_3_3.json --figure ...` redraws the figure from a result file without
running anything.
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
from awm.surrogate import load_step_model, predict, predict_jump, solver_energy, solver_step  # noqa: E402
from awm.worlds import held_out_worlds, solver_constants  # noqa: E402

HORIZONS = (100, 1000, 2000)
JUMP_VARIANTS = {"": (False, False), ", conserving A": (True, False), ", conserving A, energy capped": (True, True)}


def rel(a, b):
    return np.linalg.norm(a - b, axis=(-2, -1)) / np.linalg.norm(b, axis=(-2, -1))


def jump_rollouts(models, worlds, n_steps):
    """Field error and energy relative to the start per world at every step a jump model lands on, for
    each model and each variant."""
    lam2, _ = solver_constants()
    air = np.stack([w.air for w, _ in worlds]).astype(float)
    s = np.stack([w.s for w, _ in worlds])
    p0 = np.stack([f for _, f in worlds])
    ref_prev, ref = p0, step(p0, p0, s, lam2, air, "rigid")
    t_s, t_air = torch.from_numpy(s.astype(np.float32)), torch.from_numpy(air.astype(np.float32))
    t32_prev, t32 = torch.from_numpy(ref_prev.astype(np.float32)), torch.from_numpy(ref.astype(np.float32))
    t_air64 = t_air.double()
    e0 = solver_energy(t32.double(), t32_prev.double(), t_air64).numpy()
    state = {}
    for name, (model, k) in models.items():
        for variant, flags in JUMP_VARIANTS.items():
            state[(name, variant)] = {"k": k, "next": 1 + k, "flags": flags, "err": {}, "energy": {},
                                      "pair": (t32_prev.clone(), t32.clone())}

    def advance(key, model):
        st = state[key]
        with torch.no_grad():
            conserve, cap = st["flags"]
            st["pair"] = predict_jump(model, *st["pair"], t_s, t_air, st["k"], conserve=conserve, cap_energy=cap)

    for key in state:
        advance(key, models[key[0]][0])
    err32, err_mean = {}, {}
    n_air = air.sum(axis=(-2, -1))
    with torch.no_grad():
        for n in range(2, n_steps + 2):
            ref_prev, ref = ref, step(ref, ref_prev, s, lam2, air, "rigid")
            t32_prev, t32 = t32, solver_step(t32, t32_prev, t_s, t_air)
            h = n - 1  # steps after the starting pair (p[0], p[1])
            err32[h] = rel(t32.double().numpy(), ref)
            err_mean[h] = rel((ref * air).sum(axis=(-2, -1))[:, None, None] / n_air[:, None, None] * air, ref)
            for key, st in state.items():
                if st["next"] == n:
                    e = rel(st["pair"][1].double().numpy(), ref)
                    st["err"][h] = np.where(np.isfinite(e), e, np.inf)  # an overflowed rollout counts as infinite
                    q1, q2 = (x.double() for x in st["pair"])
                    st["energy"][h] = solver_energy(q2, q1, t_air64).numpy() / e0
                    st["next"] += st["k"]
                    advance(key, models[key[0]][0])
    return state, err32, err_mean


def finite_or_none(x):
    """The result with every infinite or NaN float replaced by None, so that the file is strict JSON."""
    if isinstance(x, dict):
        return {k: finite_or_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite_or_none(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def timing(fn, repeats, reps):
    fn()
    out = []
    for _ in range(repeats):
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        out.append((time.perf_counter() - t) / reps)
    return float(np.median(out))


def speed(step_model, jump_models, worlds, repeats):
    lam2, _ = solver_constants()
    rows = {}
    for batch in (len(worlds), 1):
        ws = worlds[:batch]
        air = np.stack([w.air for w, _ in ws]).astype(float)
        s = np.stack([w.s for w, _ in ws])
        p = np.stack([f for _, f in ws])
        pp = 0.99 * p
        t_p, t_pp, t_s, t_air = (torch.from_numpy(x.astype(np.float32)) for x in (p, pp, s, air))
        cases = {
            "solver numpy float64": (lambda: step(p, pp, s, lam2, air, "rigid"), 1),
            "solver torch float32": (lambda: solver_step(t_p, t_pp, t_s, t_air), 1),
        }
        for name, (c, e) in {"one-step": (False, False), "one-step, conserving A": (True, False),
                             "one-step, conserving A and energy": (True, True)}.items():
            cases[name] = (lambda c=c, e=e: predict(step_model, t_pp, t_p, t_s, t_air, c, e), 1)
        for name, (model, k) in jump_models.items():
            for variant, (c, e) in JUMP_VARIANTS.items():
                if c:
                    cases[name + variant] = (lambda model=model, k=k, c=c, e=e:
                                             predict_jump(model, t_pp, t_p, t_s, t_air, k, c, e), k)
        with torch.no_grad():
            for name, (fn, k) in cases.items():
                reps = 200 if name.startswith("solver") else 20
                rows.setdefault(name, {})[f"ms_per_world_step_batch_{batch}"] = timing(fn, repeats, reps) / batch / k * 1e3
    return rows


COLOR = {"one-step": "#257de0", "one-step, conserving A": "#00b894",
         "one-step, conserving A and energy": "#6a4ce2", "solver torch float32": "#f47230",
         "jump 4, conserving A, energy capped": "#f2a600", "jump 20, conserving A, energy capped": "#008a17"}
SHORT = {"one-step": "one-step", "one-step, conserving A": "one-step, A",
         "one-step, conserving A and energy": "one-step, A + energy", "solver torch float32": "solver float32",
         "jump 4, conserving A, energy capped": "jump 4, A + cap",
         "jump 20, conserving A, energy capped": "jump 20, A + cap"}

NUDGE = {"one-step, conserving A": 6, "one-step, conserving A and energy": -6,
         "jump 20, conserving A, energy capped": -8}  # vertical label offsets (points) where points crowd


def figure(path, res, roll):
    """Left: median error against rollout step. Right: time per step and world against error at step 1000."""
    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none",
                         "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
                         "axes.titlecolor": ink, "axes.titlelocation": "left", "mathtext.default": "regular"})
    n_steps = int(res["args"]["n_steps"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    curves = {}
    for v, name in (("plain", "one-step"), ("conserve", "one-step, conserving A"),
                    ("energy", "one-step, conserving A and energy")):
        if v in roll:
            y = np.array(roll[v]["curves"]["median_field_error"][1:])
            curves[name] = (np.arange(1, len(y) + 1), y)
    for name, c in res["curves"].items():
        if name in COLOR:
            curves[name] = (np.array([int(h) for h in c]), np.array(list(c.values())))
    ax = axes[0]
    ax.axvspan(1000, n_steps, color=grid, alpha=0.7, lw=0)
    for name, (x, y) in curves.items():
        keep = x <= n_steps
        x, y = x[keep], y[keep]
        ax.loglog(x, y, color=COLOR[name], lw=2, label=SHORT[name])
    if "solver air mean only" in res["curves"]:
        c = res["curves"]["solver air mean only"]
        ax.loglog([int(h) for h in c], list(c.values()), color=ink2, lw=1.2,
                  label="solver's air mean only")
    ax.set_ylim(None, 1e6)  # room for the legend above the curves
    ax.axhline(1, color=ink2, lw=1, ls="--")
    ax.text(1.3, 0.75, "predicting silence", color=ink2, fontsize=8, va="top")
    ax.set_xlim(1, n_steps * 1.2)
    ax.set_xlabel("rollout step")
    ax.set_ylabel("relative field error, median of 20 worlds")
    ax.set_title("Error against rollout length")
    ax.grid(True, which="major", color=grid, lw=0.6)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(lb) for lb in [SHORT[n] for n in COLOR] + ["solver's air mean only"] if lb in labels]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", frameon=False,
              fontsize=8, handlelength=1.6)

    ax = axes[1]
    b = f"ms_per_world_step_batch_{res['args']['n_worlds']}"
    err, speeds = res["median_field_error"], res["speed"]
    ref = speeds["solver numpy float64"][b]
    ax.axvline(ref, color=ink2, lw=1, ls=":")
    for name in COLOR:
        if name in err and name in speeds and "1000" in err[name]:
            x, y = speeds[name][b], err[name]["1000"]
            ax.loglog([x], [y], "o", color=COLOR[name], ms=8, mec="white", mew=2, zorder=3)
            ax.annotate(SHORT[name], (x, y), xytext=(9, NUDGE.get(name, 0)), textcoords="offset points",
                        fontsize=8, color=ink, va="center")
    ax.axhline(1, color=ink2, lw=1, ls="--")
    ax.set_xlabel(f"time per simulated step and world (ms, {res['args']['n_worlds']} worlds per batch)")
    ax.set_ylabel("relative field error at step 1000")
    ax.set_title("Speed against error")
    ax.grid(True, which="major", color=grid, lw=0.6)
    ax.margins(x=0.5, y=0.35)
    lo, hi = ax.get_ylim()
    ax.text(ref * 1.08, lo * (hi / lo) ** 0.04, "solver in numpy float64:\nthe reference, error 0",
            color=ink2, fontsize=8, va="bottom")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step-model", type=Path, default=Path("runs/step_3_1.pt"))
    ap.add_argument("--jump-models", type=Path, nargs="+", default=[Path("runs/jump4_3_3.pt"), Path("runs/jump20_3_3.pt")])
    ap.add_argument("--rollouts", type=Path, default=Path("results/rollout_3_3.json"))
    ap.add_argument("--n-worlds", type=int, default=20)
    ap.add_argument("--n-steps", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--note", default="", help="power state etc., stored with the timings")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--figure", type=Path, default=None)
    ap.add_argument("--replot", type=Path, default=None, help="redraw --figure from this result file")
    args = ap.parse_args()
    if args.replot:
        res = json.loads(args.replot.read_text())
        roll = json.loads(Path(res["args"]["rollouts"]).read_text())["variants"]
        figure(args.figure, res, roll)
        return
    if args.threads:
        torch.set_num_threads(args.threads)

    worlds = held_out_worlds(args.n_worlds)
    step_model = load_step_model(args.step_model)
    jump_models = {}
    for path in args.jump_models:
        d = torch.load(path, map_location="cpu", weights_only=True)
        k = int(d["extra"]["jump"])
        jump_models[f"jump {k}"] = (load_step_model(path), k)

    t0 = time.time()
    state, err32, err_mean = jump_rollouts(jump_models, worlds, args.n_steps)
    print(f"jump rollouts in {time.time() - t0:.0f} s")
    errors = {"solver torch float32": {str(h): float(np.median(err32[h])) for h in HORIZONS},
              "solver air mean only": {str(h): float(np.median(err_mean[h])) for h in HORIZONS}}
    curves_out = {}
    energy = {}
    for (name, variant), st in state.items():
        label = name + variant
        errors[label] = {str(h): float(np.median(st["err"][h])) for h in HORIZONS if h in st["err"]}
        errors[label + " (worlds above 1)"] = {str(h): int(np.sum(st["err"][h] > 1)) for h in HORIZONS if h in st["err"]}
        e = np.stack([st["energy"][h] for h in sorted(st["energy"])])
        energy[label] = {"worlds_gaining_energy": int(np.sum(np.nanmax(e, axis=0) > 1 + 1e-6)),
                         "max_energy_ratio": float(np.nanmax(e)),
                         "median_energy_left_at_end": float(np.median(e[-1]))}
        curves_out[label] = {str(h): float(np.median(e)) for h, e in sorted(st["err"].items())}
    curves_out["solver torch float32"] = {str(h): float(np.median(e)) for h, e in sorted(err32.items())}
    curves_out["solver air mean only"] = {str(h): float(np.median(e)) for h, e in sorted(err_mean.items())}
    roll = json.loads(args.rollouts.read_text())["variants"]
    one_step_names = {"plain": "one-step", "conserve": "one-step, conserving A",
                      "energy": "one-step, conserving A and energy"}
    for v, label in one_step_names.items():
        if v in roll:
            errors[label] = {str(h): roll[v]["summary"]["field_error"][str(h)][2] for h in HORIZONS}
            errors[label + " (worlds above 1)"] = {str(h): roll[v]["summary"]["worlds_error_above_1"][str(h)]
                                                    for h in HORIZONS}
    for label, e in errors.items():
        print(f"  {label:52s} " + "  ".join(f"{h}: {v:.3g}" for h, v in e.items()))
    for label, e in energy.items():
        print(f"  {label:52s} " + "  ".join(f"{k} {v:.3g}" for k, v in e.items()))

    t0 = time.time()
    speeds = speed(step_model, jump_models, worlds, args.repeats)
    print(f"timing in {time.time() - t0:.0f} s")
    for name, row in speeds.items():
        print(f"  {name:52s} " + "  ".join(f"{k} {v:.4f}" for k, v in row.items()))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta = {k: [str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
                for k, v in vars(args).items()}
        env = {"python": platform.python_version(), "cpu": platform.processor(), "torch": torch.__version__,
               "numpy": np.__version__, "threads": torch.get_num_threads(), "note": args.note}
        res = {"args": meta, "env": env, "median_field_error": errors, "jump_energy": energy, "speed": speeds,
               "curves": curves_out}
        args.out.write_text(json.dumps(finite_or_none(res), indent=1, allow_nan=False))
        print(f"wrote {args.out}")

    if args.figure:
        res = {"args": {"n_steps": args.n_steps, "n_worlds": args.n_worlds}, "median_field_error": errors,
               "speed": speeds, "curves": curves_out}
        figure(args.figure, res, json.loads(args.rollouts.read_text())["variants"])

if __name__ == "__main__":
    main()
