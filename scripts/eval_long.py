"""Step 2.7: does the network trained on long recordings use the past? Written before the trainings were finished.

The slow parts run where they are fast, each into a file of its own, here for the 40 new rooms:

    python scripts/eval_long.py --groups wpe --new-rooms data/rirs_new.npz --seed 1 --out results/long_2_7_new_wpe.json
    python scripts/eval_long.py --groups long control --device cuda --runs DIR --new-rooms data/rirs_new.npz --seed 1 --out results/long_2_7_new_networks.json
    python scripts/eval_long.py --combine results/long_2_7_new_wpe.json results/long_2_7_new_networks.json --out results/long_2_7_new.json
    python scripts/eval_long.py --decide results/long_2_7_new.json results/long_2_7_mit.json --figure results/long_2_7.svg

and with --measured data/measured/mit.npz instead of --new-rooms ... --seed 1 for MIT.

Three groups of networks, four seeds each: "long" (trained with memory across 21 s), "control" (same recordings, state reset
every 3 s) and "reported" (step 2.3, optional: the rule does not need it), against online WPE. Items are --seconds of running speech, every method starts from nothing,
scored is the SI-SDR gain in windows of 1 s, as in scripts/time_course.py. The decision (PLAN.md, step 2.7) rests on the
mean of the seconds 11 to 20, networks averaged over the seeds, paired over rooms.

Every file also holds the SI-SDR of the inputs. --combine refuses parts whose inputs differ by more than 0.01 dB.
"""
import argparse
import json
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import time_course as tc  # also makes awm importable
from awm.audio import si_sdr_windows
from awm.dereverb import online_wpe
from awm.process import no_power_throttling

GROUPS = {"long": "runs/crn_2_7_long_seed{}.pt", "control": "runs/crn_2_7_control_seed{}.pt", "reported": "runs/crn_2_3{}.pt"}
LATE = slice(10, 20)  # the seconds 11 to 20
MARGIN = 0.2  # dB, fixed in PLAN.md
_state = None


def model_file(group, seed):
    if group == "reported":
        return Path(GROUPS[group].format("" if seed == 1 else f"_seed{seed}"))
    return Path(GROUPS[group].format(seed))


def _init(args):
    global _state
    no_power_throttling()
    _state = args, tc.dataset(args)


def _wpe(i):
    args, ds = _state
    x, y = tc.recording(ds, i, args.seconds)
    return si_sdr_windows(online_wpe(x, **tc.SETTINGS[tc.WPE]), y, ds.fs) - si_sdr_windows(x, y, ds.fs)


def score(args):
    """{(method, seed): gain (items, windows)}, the SI-SDR of the inputs, and the room of every item. WPE has the seed None."""
    ds, t0, inputs, gains, waiting = tc.dataset(args), time.time(), [], {}, deque()
    networks = [g for g in args.groups if g != "wpe"]
    if networks:
        import torch

        from awm.models import load_model

        torch.set_num_threads(args.threads)
        nets = {(g, s): load_model(args.runs / model_file(g, s).name, args.device) for g in networks for s in args.seeds}
        gains = {k: [] for k in nets}
    pool = ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args,)) if "wpe" in args.groups else None
    if pool:
        gains[tc.WPE, None] = []
    for first in range(0, args.n_items, args.batch):
        items = range(first, min(first + args.batch, args.n_items))
        x, y = (np.stack(v) for v in zip(*(tc.recording(ds, i, args.seconds) for i in items)))
        base = [si_sdr_windows(a, b, ds.fs) for a, b in zip(x, y)]
        inputs += base
        if pool:
            waiting.extend(pool.submit(_wpe, i) for i in items)
        if networks:
            with torch.inference_mode():
                batch = torch.tensor(x, dtype=torch.float32, device=args.device)
                for k, net in nets.items():
                    estimates = net.enhance(batch).cpu().double().numpy()
                    gains[k] += [si_sdr_windows(e, b, ds.fs) - c for e, b, c in zip(estimates, y, base)]
        while waiting and (len(waiting) > 4 * args.jobs or items.stop == args.n_items):
            gains[tc.WPE, None].append(waiting.popleft().result())
        if items.stop % 20 < args.batch:
            print(f"{items.stop}/{args.n_items} items, {time.time() - t0:.0f} s", flush=True)
    if pool:
        pool.shutdown()
    return {k: np.array(g) for k, g in gains.items()}, np.array(inputs), np.array([ds.draw(i)["room"] for i in range(args.n_items)])


def to_list(a):
    return [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in a]


def to_array(rows):
    return np.array([[np.nan if v is None else v for v in row] for row in rows])


def combine(parts):
    """The parts of one test set as one: {(method, seed): gains}, rooms, seeds."""
    first, gains = parts[0], {}
    for p in parts:
        if p["rooms"] != first["rooms"] or np.nanmax(np.abs(to_array(p["inputs"]) - to_array(first["inputs"]))) > 0.01:
            raise SystemExit("the parts were scored on different recordings")
        for r in p["items"]:
            gains[r["method"], r["seed"]] = to_array(r["gain"])
    return gains, np.array(first["rooms"]), sorted({s for _, s in gains if s is not None})


def paired(a, b, rooms, windows=slice(None)):
    """Mean over rooms of a - b in these windows, with the 95 % half width."""
    m, h = tc.interval(np.nanmean(tc.by_room((a - b)[:, windows], rooms), axis=1, keepdims=True))
    return [float(m[0]), float(h[0])]


def summarise(gains, rooms, seeds):
    wpe = gains[tc.WPE, None]
    mean = {g: np.mean([gains[g, s] for s in seeds], axis=0) for g in GROUPS if (g, seeds[0]) in gains} | {tc.WPE: wpe}
    pairs = {"long minus control": ("long", "control"), "long minus online WPE": ("long", tc.WPE),
             "control minus online WPE": ("control", tc.WPE), "reported minus online WPE": ("reported", tc.WPE),
             "control minus reported": ("control", "reported")}
    pairs = {k: v for k, v in pairs.items() if set(v) <= set(mean)}
    out = {"curves": {k: tc.curve(g, rooms) for k, g in mean.items()}, "late": {}, "first_two": {}, "curves_paired": {},
           "late_gain": {k: paired(g, 0 * g, rooms, LATE) for k, g in mean.items()}}
    for name, (a, b) in pairs.items():
        out["late"][name] = paired(mean[a], mean[b], rooms, LATE)
        out["first_two"][name] = paired(mean[a], mean[b], rooms, slice(0, 2))
        out["curves_paired"][name] = tc.curve(mean[a] - mean[b], rooms)
    out["late_per_seed"] = {
        "long minus control": [paired(gains["long", s], gains["control", s], rooms, LATE)[0] for s in seeds],
        "long minus online WPE": [paired(gains["long", s], wpe, rooms, LATE)[0] for s in seeds]}
    return out


def verdict(summary):
    """The two questions of PLAN.md, step 2.7, for one set."""
    (gain, half), (behind, _) = summary["late"]["long minus control"], summary["late"]["long minus online WPE"]
    return {"uses the past": gain >= MARGIN and gain - half > 0, "a matter of the training length": behind > -MARGIN}


def show(name, s):
    print(f"\n{name}\n| second | " + " | ".join(str(w + 1) for w in range(len(s["curves"][tc.WPE]["mean"]))) + " | 11 to 20 |")
    print("|---" * (len(s["curves"][tc.WPE]["mean"]) + 2) + "|")
    for part, late in ((s["curves"], s["late_gain"]), (s["curves_paired"], s["late"])):
        for k, c in part.items():
            print(f"| {k} | " + " | ".join(f"{m:+.2f}" for m in c["mean"]) + " | {:+.2f} +- {:.2f} |".format(*late[k]))
    print("first two seconds: " + "; ".join("{} {:+.2f} +- {:.2f}".format(k, *v) for k, v in s["first_two"].items()))
    print("seconds 11 to 20 per seed: " + "; ".join(f"{k} " + " ".join(f"{v:+.2f}" for v in vs) for k, vs in s["late_per_seed"].items()))
    print("by the rule: " + "; ".join(f"{k}: {'yes' if v else 'no'}" for k, v in verdict(s).items()))


def plot(results, path):
    """One panel per result file: both ways of training and online WPE over the seconds."""
    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "awm",
                         "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.spines.top": False, "axes.spines.right": False})
    styles = {tc.WPE: ("online WPE", "#257de0", "-", "o", True), "long": ("network, memory kept for 21 s in training", "#f47230", "-", "o", True),
              "control": ("network, memory reset every 3 s in training", "#8a3a10", ":", "s", False)}
    fig, axes = plt.subplots(1, len(results), figsize=(4.6 * len(results), 3.9), sharey=True, squeeze=False)
    for ax, result in zip(axes[0], results):
        ax.axhline(0, color=ink2, lw=0.8)
        for name, (label, color, line, marker, band) in styles.items():
            c = result["summary"]["curves"][name]
            mean, half = np.array(c["mean"]), np.array(c["half"])
            x = np.arange(len(mean)) + 0.5
            if band:
                ax.fill_between(x, mean - half, mean + half, color=color, alpha=0.15, lw=0)
            ax.plot(x, mean, line, color=color, lw=2, marker=marker, ms=4 if band else 6, mec=color, mfc=color if band else "none", label=label)
        ax.set_xticks(np.arange(0, len(mean) + 1, 2))
        ax.grid(True, axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("time since the start (s)")
        n, measured = len(set(result["rooms"])), result["parts"][0]["measured"]
        ax.set_title(f"MIT, {n} measured places" if measured else f"simulated, {n} new rooms", loc="left", fontsize=9.5, color=ink)
    axes[0, 0].set_ylabel("SI-SDR gain over the input (dB)")
    axes[0, -1].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None})
    print(f"wrote {path}")


def main():
    ap = tc.arguments(__doc__, n_items=300, split="test")
    ap.set_defaults(seconds=20)
    ap.add_argument("--groups", nargs="+", default=["wpe", *GROUPS], choices=["wpe", *GROUPS])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--runs", type=Path, default=Path("runs"), help="folder of the networks")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=4, help="recordings per batch of the networks")
    ap.add_argument("--threads", type=int, default=2, help="torch threads of the networks")
    ap.add_argument("--combine", type=Path, nargs="+", default=None, help="join the parts of one test set and summarise")
    ap.add_argument("--decide", type=Path, nargs="+", default=None, help="apply the rule to finished result files")
    ap.add_argument("--figure", type=Path, default=None, help="with --decide: draw the curves, one panel per file")
    args = ap.parse_args()
    read = lambda paths: [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if args.decide:
        results = read(args.decide)
        sets = [r["summary"] for r in results]
        for path, s in zip(args.decide, sets):
            show(path.name, s)
        print()
        for question in ("uses the past", "a matter of the training length"):
            answers = {verdict(s)[question] for s in sets}
            print(f"{question}: " + ({True: "yes", False: "no"}[answers.pop()] if len(answers) == 1 else "the sets disagree, no general claim"))
        if args.figure:
            plot(results, args.figure)
        return
    if args.combine:
        parts = read(args.combine)
        gains, rooms, seeds = combine(parts)
        summary = summarise(gains, rooms, seeds)
        show(str(args.out), summary)
        result = {"parts": [p["args"] for p in parts], "summary": summary, "rooms": rooms.tolist(), "items": [r for p in parts for r in p["items"]]}
    else:
        if args.new_rooms and args.seed == 0:
            ap.error("--new-rooms needs its own --seed")
        no_power_throttling()
        gains, inputs, rooms = score(args)
        kept = {k: v for k, v in vars(args).items() if k not in ("model", "combine", "decide")}
        result = {"args": tc.to_json(argparse.Namespace(**kept)), "rooms": rooms.tolist(), "inputs": to_list(inputs),
                  "items": [{"method": m, "seed": s, "gain": to_list(g)} for (m, s), g in gains.items()]}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
