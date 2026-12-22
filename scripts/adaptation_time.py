"""How many seconds of speech the online WPE needs to overtake the mask network (step 2.5).

    python scripts/adaptation_time.py --out results/adaptation_2_5.json --figure results/adaptation_2_5.svg
    python scripts/adaptation_time.py --replot results/adaptation_2_5.json --figure results/adaptation_2_5.svg

The test items of eval_dereverb.py --full-band, each scored after 0, 1, 2, 3 and 5 s of the same speaker in the same room
(10 s: results/dereverb_2_5_test_full_context.json). The online WPE runs with both settings chosen on the validation
rooms: "short" (for a cold start) and "long" (for 10 s of speech). Reported is the SI-SDR gain over the input and the
paired difference to the network, as means over rooms with 95 % intervals. The filters run in --jobs - 1 worker
processes, the network in the main process, by default with PyTorch, which is 4 times faster than the numpy version
and gives the same output. Needs .[plot] for the figure.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.audio import si_sdr  # noqa: E402
from awm.dereverb import online_wpe  # noqa: E402
from awm.hybrid import hybrid_rirs  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.speech import ReverbSpeechDataset, list_librispeech, load_rirs, split_by_speaker  # noqa: E402

SETTINGS = {
    "online WPE, short": {"taps": 20, "power_frames": 3, "regularisation": 100.0},
    "online WPE, long": {"taps": 40, "power_frames": 5, "regularisation": 30.0},
}
NETWORK = "mask network"
_state = None


def _dataset(args):
    rirs = load_rirs(args.rirs, "test")
    return ReverbSpeechDataset(split_by_speaker(list_librispeech(args.speech))["test"],
                               hybrid_rirs(rirs, f_cross=rirs.f_solver), n_items=args.n_items, seed=0, f_hi=None)


def _init(args):
    global _state
    no_power_throttling()
    _state = args.context, _dataset(args), {name: lambda x, s=s: online_wpe(x, **s) for name, s in SETTINGS.items()}


def _score(i):
    """Gain in SI-SDR over the input of item i, per method and context."""
    contexts, ds, methods = _state
    gains = {name: [] for name in methods}
    for seconds in contexts:
        x, y, n = ds.with_context(i, seconds)
        x, y = x.astype(np.float64), y.astype(np.float64)
        base = si_sdr(x[n:], y)
        for name, method in methods.items():
            gains[name].append(float(si_sdr(method(x)[n:], y) - base))
    return gains


def network(args):
    if args.engine == "torch":
        import torch

        from awm.models import enhance_numpy, load_model

        torch.set_num_threads(1)
    else:
        from awm.crn_numpy import enhance_numpy, load_model
    net = load_model(args.model)
    return lambda x: enhance_numpy(net, x)


def interval(rows, values):
    """Mean over rooms and 95 % half width; values: (items, contexts)."""
    rooms = np.array([r["room"] for r in rows])
    means = np.array([values[rooms == room].mean(axis=0) for room in np.unique(rooms)])
    return means.mean(axis=0).tolist(), (1.96 * means.std(axis=0, ddof=1) / np.sqrt(len(means))).tolist()


def summarise(rows):
    gain = {name: np.array([r["gain"][name] for r in rows]) for name in (*SETTINGS, NETWORK)}
    out = {"gain": {name: interval(rows, g) for name, g in gain.items()}}
    out["minus_network"] = {name: interval(rows, gain[name] - gain[NETWORK]) for name in SETTINGS}
    return out


def plot(context, summary, path):
    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, grid, blue, orange = "#191919", "#666666", "#e5e5e5", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "awm",
                         "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.spines.top": False, "axes.spines.right": False})
    styles = {
        "online WPE, long": (blue, "-", "o", blue, "online WPE, setting for long recordings"),
        "online WPE, short": (blue, "--", "o", "white", "online WPE, setting for a cold start"),
        NETWORK: (orange, "-", "o", orange, "mask network (learned)"),
    }
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axhline(0, color=ink2, lw=0.8)
    for shift, (name, (color, line, marker, face, label)) in zip((0.05, -0.05, 0), styles.items()):
        mean, half = (np.array(v) for v in summary["gain"][name])
        x = np.array(context) + shift  # side by side, so that the intervals stay apart
        ax.vlines(x, mean - half, mean + half, color=color, lw=1.2, alpha=0.6)
        ax.plot(x, mean, line, color=color, lw=2, marker=marker, ms=6.5, mfc=face, mec=color, mew=1.5, label=label)
    ax.set_xticks(context, [f"{c:g}" for c in context])
    ax.grid(True, axis="y", color=grid, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("speech heard before the scored 3 s (s)")
    ax.set_ylabel("SI-SDR gain over the input (dB)")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None})
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rirs", type=Path, default=Path("data/rirs.npz"))
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--model", type=Path, default=Path("runs/crn_2_3.pt"))
    ap.add_argument("--n-items", type=int, default=300)
    ap.add_argument("--context", type=float, nargs="+", default=[0, 1, 2, 3, 5], help="seconds before the crop")
    ap.add_argument("--engine", default="torch", choices=["torch", "numpy"], help="what runs the network")
    ap.add_argument("--jobs", type=int, default=6, help="processes, at least 2: one runs the network")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--figure", type=Path, default=None)
    ap.add_argument("--replot", type=Path, default=None, help="only draw the figure of this result file")
    args = ap.parse_args()
    if args.replot:
        d = json.loads(args.replot.read_text(encoding="utf-8"))
        return plot(d["args"]["context"], d["summary"], args.figure)

    global _state
    t0, rows = time.time(), []
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    with ProcessPoolExecutor(max(1, args.jobs - 1), initializer=_init, initargs=(args,)) as pool:
        filters = pool.map(_score, range(args.n_items))  # starts now, collected below
        no_power_throttling()
        ds = _dataset(args)
        _state = args.context, ds, {NETWORK: network(args)}
        for i in range(args.n_items):
            rows.append({"item": i, "room": ds.draw(i)["room"], "gain": _score(i)})
            if (i + 1) % 50 == 0:
                print(f"network: {i + 1}/{args.n_items} items, {time.time() - t0:.0f} s", flush=True)
        for row, gains in zip(rows, filters):
            row["gain"].update(gains)
    print(f"{args.n_items} items, {time.time() - t0:.0f} s")
    summary = summarise(rows)
    print("| Speech before the crop | " + " | ".join(f"{c:g} s" for c in args.context) + " |")
    print("|---" * (len(args.context) + 1) + "|")
    for title, part in (("", summary["gain"]), (" minus network", summary["minus_network"])):
        for name, (mean, half) in part.items():
            print(f"| {name}{title} | " + " | ".join(f"{m:+.2f} +- {h:.2f}" for m, h in zip(mean, half)) + " |")
    if args.out:
        meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"args": meta, "settings": SETTINGS, "summary": summary, "rows": rows}, indent=1))
        print(f"wrote {args.out}")
    if args.figure:
        plot(args.context, summary, args.figure)


if __name__ == "__main__":
    main()
