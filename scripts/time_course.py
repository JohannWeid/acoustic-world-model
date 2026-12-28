"""Network, online WPE and filters helped by the network, second by second from a cold start (step 2.6).

    python scripts/time_course.py --split val --out results/time_course_2_6_val.json
    python scripts/time_course.py --model runs/crn_2_3.pt runs/crn_2_3_seed2.pt --out results/time_course_2_6_test.json
    python scripts/time_course.py --measured data/measured/mit.npz --out results/time_course_2_6_mit.json
    python scripts/time_course.py --new-rooms data/rirs_new.npz --seed 1 --without-fcp --n-items 600 --switch 2 --out results/time_course_2_7_handover.json
    python scripts/time_course.py --settings results/time_course_2_13_settings.json --new-rooms data/rirs_new.npz --seed 1 --without-fcp --n-items 600 --switch 2 --out results/time_course_2_13_new.json
    python scripts/time_course.py --replot results/time_course_2_6_test.json results/time_course_2_6_mit.json --figure results/time_course_2_6.svg

Each item is --seconds of running speech of one speaker in one room, and every method starts from nothing at its
beginning. Scored is the SI-SDR gain over the input in windows of 1 s; pauses are left out (`audio.si_sdr_windows`).
Methods, all causal with a latency of one STFT window (32 ms): the mask network, online WPE, DNN-WPE and online FCP
(`awm.dereverb`), with the settings chosen on the validation rooms (scripts/tune_assisted_filter.py): those of step 2.6, or with
--settings those of step 2.13, where the two WPE filters put out each frame after its update. Two ways to combine
the outputs of network and online WPE are computed from the scores: "oracle" takes the better one in every window, which no real
system can know, "switch at T s" takes the network before T and the filter from then on.

The networks were trained with SI-SDR, which ignores the level, so the level of their output means nothing. Before a filter uses
it, the output is brought to the level of the target with one factor per network, the median over 40 recordings
in the simulated validation rooms (`output_level`), for all test sets alike.

With several --model files (training seeds) every curve is first averaged over the seeds; the table also gives each
seed. Means and 95 % intervals are over rooms. The networks run in the main process (PyTorch), the filters in --jobs processes.
"""
import argparse
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.audio import si_sdr_windows  # noqa: E402
from awm.crn_numpy import apply_mask  # noqa: E402
from awm.dereverb import dnn_wpe, online_fcp, online_wpe, tracking_wpe  # noqa: E402
from awm.hybrid import hybrid_rirs  # noqa: E402
from awm.measured import load_measured  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.speech import ReverbSpeechDataset, list_librispeech, load_rirs, split_by_speaker  # noqa: E402

NETWORK, WPE, DNN_WPE, FCP, ORACLE = "mask network", "online WPE", "DNN-WPE", "online FCP", "oracle"
TRACKING_WPE, TRACKING_DNN_WPE = "tracking WPE", "tracking DNN-WPE"  # step 2.14
FILTERS = {WPE: lambda x, mask, **s: online_wpe(x, **s), DNN_WPE: dnn_wpe, FCP: online_fcp,
           TRACKING_WPE: lambda x, mask, **s: tracking_wpe(x, **s), TRACKING_DNN_WPE: tracking_wpe}
BLIND = (WPE, TRACKING_WPE)  # filters that do not use the network
SETTINGS = {  # chosen on the validation rooms, scripts/tune_assisted_filter.py
    WPE: {"taps": 40, "power_frames": 5, "regularisation": 100.0},
    DNN_WPE: {"taps": 40, "power_frames": 3, "regularisation": 1000.0, "floor": 0.01},
    TRACKING_WPE: {"power_frames": 5, "regularisation": 100.0},  # those of the filters with constant forgetting
    TRACKING_DNN_WPE: {"power_frames": 3, "regularisation": 1000.0, "floor": 0.01},
    FCP: {"taps": 40, "delay": 6, "power_frames": 8, "regularisation": 3.0, "share": 0.3},
}
MARGIN = 0.2  # dB, what a lead has to reach in the rules of PLAN.md
_state = None


def dataset(args):
    if args.measured:
        rirs = load_measured(args.measured)[0]
    else:
        rirs = load_rirs(args.new_rooms or args.rirs, args.split)
        rirs = hybrid_rirs(rirs, f_cross=rirs.f_solver, seed=args.seed)
    return ReverbSpeechDataset(split_by_speaker(list_librispeech(args.speech))[args.split], rirs,
                               n_items=args.n_items, seed=args.seed, f_hi=None)


def recording(ds, i, seconds):
    return tuple(s.astype(np.float64) for s in ds.recording(i, seconds - ds.crop / ds.fs))


def _init(args, jobs):
    global _state
    no_power_throttling()
    _state = args, dataset(args), jobs


def _score(i, masks):
    """Scores of item i: {(method, setting, model): gain per window}. `jobs` lists (method, setting name, settings)."""
    args, ds, jobs = _state
    x, y = recording(ds, i, args.seconds)
    base = si_sdr_windows(x, y, ds.fs)
    out = {(NETWORK, "", m): si_sdr_windows(apply_mask(mask, x), y, ds.fs) - base for m, mask in enumerate(masks)}
    for method, name, settings in jobs:
        for m, mask in enumerate(masks):
            if method == WPE and m > 0:
                continue  # does not depend on the network
            out[method, name, m] = si_sdr_windows(FILTERS[method](x, mask, **settings), y, ds.fs) - base
    return out


def output_level(net, args, n_items=40):
    """The factor that brings the output of a network to the level of the target: least squares for each recording in the
    simulated validation rooms, then the median."""
    from awm.models import mask_numpy

    here = {"split": "val", "measured": None, "new_rooms": None, "seed": 0, "n_items": n_items}
    ds, factors = dataset(argparse.Namespace(**{**vars(args), **here})), []
    for i in range(n_items):
        x, y = recording(ds, i, args.seconds)
        est = apply_mask(mask_numpy(net, x), x)
        factors.append(np.dot(est, y) / np.dot(est, est))
    return float(np.median(factors))


def score_all(args, jobs):
    """Gains per window, {(method, setting, model): (items, windows)}, and the room of every item."""
    import torch

    from awm.models import load_model, mask_numpy

    t0, results, waiting = time.time(), [], deque()
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    no_power_throttling()
    torch.set_num_threads(1)
    nets, ds = [load_model(p) for p in args.model], dataset(args)
    args.levels = [output_level(net, args) for net in nets]
    print("level factors of the networks: " + ", ".join(f"{v:.3f}" for v in args.levels), flush=True)
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args, jobs)) as pool:
        for i in range(args.n_items):
            x, _ = recording(ds, i, args.seconds)
            waiting.append(pool.submit(_score, i, [v * mask_numpy(net, x) for v, net in zip(args.levels, nets)]))
            while len(waiting) > (2 * args.jobs if i + 1 < args.n_items else 0):  # masks are large: only a short queue
                results.append(waiting.popleft().result())
                if len(results) % 20 == 0:
                    print(f"{len(results)}/{args.n_items} items, {time.time() - t0:.0f} s", flush=True)
    print(f"{args.n_items} items, {time.time() - t0:.0f} s")
    gains = {key: np.array([r[key] for r in results]) for key in results[0]}
    return gains, np.array([ds.draw(i)["room"] for i in range(args.n_items)])


def by_room(gain, rooms):
    """(items, windows) -> (rooms, windows), leaving out pauses."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a room whose items all pause in a window stays NaN
        return np.array([np.nanmean(gain[rooms == r], axis=0) for r in np.unique(rooms)])


def interval(room_means, student=False):
    """Mean over rooms and 95 % half width, per column. `student`: with the quantile of the t distribution instead of 1.96, for few rooms."""
    n = np.sum(~np.isnan(room_means), axis=0)
    q = 1.96
    if student:
        from scipy.stats import t

        q = t.ppf(0.975, n - 1)
    return np.nanmean(room_means, axis=0), q * np.nanstd(room_means, axis=0, ddof=1) / np.sqrt(n)


def curve(gain, rooms, student=False):
    """Gain per window and averaged over the windows, each with its interval."""
    means = by_room(gain, rooms)
    (m, h), (total, total_h) = interval(means, student), interval(np.nanmean(means, axis=1, keepdims=True), student)
    return {"mean": m.tolist(), "half": h.tolist(), "all": [float(total[0]), float(total_h[0])]}


def leads(gain, rooms):
    """The question of step 2.13: is the network ahead of both filters in the first second, and in the second one?"""
    few = len(np.unique(rooms)) < 20  # then 1.96 standard errors are too narrow
    out = {name: {second: [float(v[0]) for v in interval(by_room(gain[NETWORK] - gain[name], rooms)[:, [k]], few)]
                  for k, second in enumerate(("first second", "second second"))} for name in (WPE, DNN_WPE)}
    ahead = {second: all(d[second][0] >= MARGIN and d[second][0] - d[second][1] > 0 for d in out.values()) for second in out[WPE]}
    return {"network minus": out, "network ahead": ahead}


def switched(network, wpe, t):
    return np.where(np.arange(network.shape[1]) < t, network, wpe)


def summarise(gains, rooms, n_models, switch=None):
    """Curves of all methods, averaged over the models, and their paired differences to network and online WPE.
    `switch`: the switching time in s; None takes the best one on these data (only allowed on the validation rooms)."""
    per_model = {name: [gains[name, "", 0 if name == WPE else m] for m in range(n_models)]
                 for name in (NETWORK, WPE, DNN_WPE, FCP) if (name, "", 0) in gains}
    pairs = list(zip(per_model[NETWORK], per_model[WPE]))
    windows = per_model[WPE][0].shape[1]
    scores = [curve(np.mean([switched(a, b, t) for a, b in pairs], axis=0), rooms)["all"][0]
              for t in range(windows + 1)]
    best = int(np.argmax(scores))
    t = best if switch is None else switch
    per_model[ORACLE] = [np.fmax(a, b) for a, b in pairs]
    per_model[f"switch at {t} s"] = [switched(a, b, t) for a, b in pairs]
    # not in the plan, added after the first test run: hand over to the helped filter instead of the plain one
    per_model[f"switch to {DNN_WPE} at {t} s"] = [switched(a, b, t) for a, b in zip(per_model[NETWORK], per_model[DNN_WPE])]
    mean = {name: np.mean(g, axis=0) for name, g in per_model.items()}
    better = np.where(np.array(curve(mean[NETWORK], rooms)["mean"]) > np.array(curve(mean[WPE], rooms)["mean"]),
                      mean[NETWORK], mean[WPE])  # per window the one that is better on average
    return {
        "windows": windows, "switch": t, "switch_scores": scores,
        "gain": {name: curve(g, rooms) for name, g in mean.items()},
        "gain_per_model": {name: [curve(g, rooms) for g in gs] for name, gs in per_model.items() if name != WPE},
        "minus_better_of_two": {name: curve(mean[name] - better, rooms) for name in (DNN_WPE, FCP) if name in mean},
        "oracle_minus_switch": curve(mean[ORACLE] - mean[f"switch at {t} s"], rooms),
        "helped_switch_minus_switch": curve(mean[f"switch to {DNN_WPE} at {t} s"] - mean[f"switch at {t} s"], rooms),
        "start": leads(mean, rooms),
        "network_minus": {name: curve(mean[NETWORK] - mean[name], rooms) for name in (WPE, DNN_WPE)},
        "scored_windows": float(np.mean(~np.isnan(mean[WPE]))),
    }


def print_summary(s):
    print("| second | " + " | ".join(str(w + 1) for w in range(s["windows"])) + " | all |")
    print("|---" * (s["windows"] + 2) + "|")
    rows = [(name, c) for name, c in s["gain"].items()]
    rows += [(f"{name} minus the better of network and online WPE", c) for name, c in s["minus_better_of_two"].items()]
    rows += [(f"network minus {name}", c) for name, c in s["network_minus"].items()]
    rows.append(("oracle minus switch", s["oracle_minus_switch"]))
    rows.append((f"switch to {DNN_WPE} minus switch to {WPE}", s["helped_switch_minus_switch"]))
    for name, c in rows:
        cells = [f"{m:+.2f} +- {h:.2f}" for m, h in zip(c["mean"], c["half"])] + ["{:+.2f} +- {:.2f}".format(*c["all"])]
        print(f"| {name} | " + " | ".join(cells) + " |")
    print(f"windows scored: {100 * s['scored_windows']:.1f} %; best switching time on these data: {int(np.argmax(s['switch_scores']))} s; used: {s['switch']} s")
    print("network ahead of both filters: " + ", ".join(f"{second} {'yes' if yes else 'no'}" for second, yes in s["start"]["network ahead"].items()))


def plot(results, path):
    """One panel per result file."""
    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "awm",
                         "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.spines.top": False, "axes.spines.right": False})
    styles = {NETWORK: ("#f47230", "-", "o"), WPE: ("#257de0", "-", "o"), DNN_WPE: ("#257de0", "--", "s"),
              FCP: ("#f47230", "--", "s")}  # dashed: a filter helped by the network
    fig, axes = plt.subplots(1, len(results), figsize=(7.2 if len(results) == 1 else 4.6 * len(results), 3.8), sharey=True,
                             squeeze=False)
    for ax, result in zip(axes[0], results):
        summary, measured = result["summary"], result["args"]["measured"]
        ax.axhline(0, color=ink2, lw=0.8)
        x = np.arange(summary["windows"]) + 0.5
        for shift, (name, (color, line, marker)) in zip((-0.12, -0.04, 0.04, 0.12), styles.items()):
            if name not in summary["gain"]:
                continue
            c = summary["gain"][name]
            mean, half = np.array(c["mean"]), np.array(c["half"])
            ax.vlines(x + shift, mean - half, mean + half, color=color, lw=1, alpha=0.45)
            ax.plot(x + shift, mean, line, color=color, lw=2, marker=marker, ms=5.5, mec=color, mew=1.4,
                    mfc=color if line == "-" else "white", label=name)
        ax.set_xticks(np.arange(summary["windows"] + 1))
        ax.grid(True, axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("time since the start (s)")
        places = len(set(result["rooms"]))
        name = Path(measured.replace("\\", "/")).stem.upper() if measured else "simulated"
        ax.set_title(f"{name}, {places} " + ("places" if name == "MIT" else "rooms"), loc="left", fontsize=9.5, color=ink)
    axes[0, 0].set_ylabel("SI-SDR gain over the input (dB)")
    axes[0, -1].legend(frameon=False, loc="lower right", fontsize=8.5, ncols=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None})
    print(f"wrote {path}")


def arguments(doc, n_items, split):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rirs", type=Path, default=Path("data/rirs.npz"))
    ap.add_argument("--measured", type=Path, default=None, help="file of measured RIRs instead of the simulated rooms")
    ap.add_argument("--new-rooms", type=Path, default=None, help="score these simulated rooms; --rirs still gives the validation rooms")
    ap.add_argument("--seed", type=int, default=0, help="draw of the items and of the noise above the solver band; another one "
                    "for --new-rooms, or they share the noise of the old rooms with the same index")
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--split", default=split, choices=["val", "test"])
    ap.add_argument("--model", type=Path, nargs="+", default=[Path("runs/crn_2_3.pt")], help="one file per training seed")
    ap.add_argument("--n-items", type=int, default=n_items)
    ap.add_argument("--seconds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=4, help="processes for the filters, next to the one for the networks")
    ap.add_argument("--out", type=Path, default=None)
    return ap


def to_json(args):
    return {k: [x if isinstance(x, (int, float)) else str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()}


def main():
    ap = arguments(__doc__, n_items=300, split="test")
    ap.add_argument("--switch", type=int, default=None, help="switching time in s, from the validation rooms")
    ap.add_argument("--without-fcp", action="store_true", help=f"leave out {FCP}, half of the filter runs")
    ap.add_argument("--settings", type=Path, default=None, help="result of tune_assisted_filter.py instead of the settings of step 2.6")
    ap.add_argument("--figure", type=Path, default=None)
    ap.add_argument("--replot", type=Path, nargs="+", default=None, help="only draw a figure, one panel per result file")
    args = ap.parse_args()
    if args.replot:
        return plot([json.loads(p.read_text(encoding="utf-8")) for p in args.replot], args.figure)
    if args.split == "test" and args.switch is None:
        ap.error("--switch is needed on test data: it is chosen on the validation rooms")
    if args.new_rooms and args.seed == 0:
        ap.error("--new-rooms needs its own --seed")

    settings = {**SETTINGS, **(json.loads(args.settings.read_text())["chosen"] if args.settings else {})}
    if args.without_fcp:
        del settings[FCP]
    gains, rooms = score_all(args, [(m, "", s) for m, s in settings.items()])
    summary = summarise(gains, rooms, len(args.model), args.switch)
    print_summary(summary)
    if args.out:
        rows = [{"method": k[0], "model": k[2], "gain": [[None if np.isnan(v) else round(float(v), 4) for v in r] for r in g]}
                for k, g in gains.items()]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"args": to_json(args), "settings": settings, "summary": summary,
                                        "rooms": rooms.tolist(), "items": rows}, indent=1))
        print(f"wrote {args.out}")
    if args.figure:
        plot([{"args": to_json(args), "rooms": rooms.tolist(), "summary": summary}], args.figure)


if __name__ == "__main__":
    main()
