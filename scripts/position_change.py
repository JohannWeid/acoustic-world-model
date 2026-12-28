"""Network against adaptive filter when the speaker changes position in the middle of the recording (steps 2.8 and 2.9).

    python scripts/generate_rirs.py --n-rooms 200 --only-split val --jobs 4 --out data/rirs_val_positions.npz
    python scripts/generate_rirs.py --n-rooms 400 --seed 2 --only-split test --jobs 4 --out data/rirs_move.npz
    python scripts/position_change.py --tune --rooms data/rirs_val_positions.npz --split val --seed 1 --n-items 40 --out results/position_change_2_8_settings.json
    python scripts/position_change.py --settings results/position_change_2_8_settings.json --rooms data/rirs_val_positions.npz --split val --seed 1 --n-items 40 --out results/position_change_2_8_val.json
    python scripts/position_change.py --settings ... --after-switch restarted --rooms data/rirs_move.npz --seed 2 --out results/position_change_2_8_test.json
    python scripts/position_change.py --settings ... --after-switch restarted --measured data/measured/air.npz --n-items 100 --out results/position_change_2_8_air.json
    python scripts/position_change.py --settings ... --after-switch restarted --measured data/measured/ace.npz --n-items 150 --out results/position_change_2_9_ace.json
    python scripts/position_change.py --tune --after 0 1 --dnn-taps 40 20 --rooms ... --out results/position_change_2_13_settings.json   # step 2.13, then as above
    python scripts/position_change.py --pool results/position_change_2_8_air.json results/position_change_2_9_ace.json --out results/position_change_2_9_pooled.json
    python scripts/position_change.py --summarise results/position_change_2_8_test.json   # tables and decision again, from the stored scores
    python scripts/position_change.py --replot results/position_change_2_8_test.json results/position_change_2_8_air.json --figure results/position_change_2_8.svg

Every item is running speech of one speaker in one room, 10 s from one position and 10 s from another one
(`ReverbSpeechDataset.moved`). The same speech is scored in three ways: "moved" with every method keeping its state, "stayed" with the
second position from the start, and "restarted", the moved recording with the state of the filter emptied at the change: the
filter starts at the change like at the beginning of a recording. The network keeps its state in all of them, and DNN-WPE
restarted still gets the mask of the network that ran on.

Scored is the SI-SDR gain over the input in windows of 1 s, before and after the change separately, so a pause is one for all
methods alike. The rules of the decision are in PLAN.md, step 2.8. The finished items are kept in <out>.partial, and the same
command goes on from there after an interruption.
"""
import argparse
import itertools
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import time_course as tc  # noqa: E402
from time_course import DNN_WPE, NETWORK, WPE  # noqa: E402  (also puts src on the path)

from awm.audio import si_sdr_windows  # noqa: E402
from awm.crn_numpy import apply_mask  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402

CHANGE, SECONDS = 10, 20
OLD_WPE = "online WPE, setting of 2.6"
MOVED, STAYED, RESTARTED = "moved", "stayed", "restarted"
ALPHAS = [0.9999, 0.9995, 0.999, 0.998, 0.995, 0.99]
FIRST_TWO, MARGIN = slice(CHANGE, CHANGE + 2), 0.2  # seconds and dB of the rules in PLAN.md
SWITCH = 2  # s with the network after the change, from step 2.6
_state = None


def make_dataset(args):
    return tc.dataset(argparse.Namespace(**{**vars(args), "new_rooms": args.rooms}))


def recordings(ds, i):
    """The moved and the stayed recording of item i: {way: (reverberant, target)}."""
    seconds = SECONDS - ds.crop / ds.fs
    pairs = {MOVED: ds.moved(i, seconds, change=CHANGE), STAYED: ds.recording(i, seconds)}
    return {way: tuple(s.astype(np.float64) for s in pair) for way, pair in pairs.items()}


def windows(estimate, target, fs):
    """SI-SDR per second, with the pauses found before and after the change separately."""
    c = CHANGE * fs
    return np.concatenate([si_sdr_windows(estimate[a:b], target[a:b], fs) for a, b in ((0, c), (c, None))])


def restarted(method, x, mask, settings, fs):
    """The output of a filter that is emptied at the change. Before it nothing is computed (NaN): there it is the moved one."""
    c = CHANGE * fs  # a whole number of STFT frames
    out = np.full(len(x), np.nan)
    out[c:] = tc.FILTERS[method](x[c:], None if mask is None else mask[:, c // 128 :], **settings)
    return out


def _init(args, jobs):
    global _state
    no_power_throttling()
    _state = make_dataset(args), jobs


def _score(i, masks):
    """Gains of item i: {(method, way, model): 20 values}. `jobs` lists (name, method, way, settings)."""
    ds, jobs = _state
    fs, signals = ds.fs, recordings(ds, i)
    base = {way: windows(x, y, fs) for way, (x, y) in signals.items()}
    out = {}
    for way, (x, y) in signals.items():
        for m, mask in enumerate(masks[way]):
            out[NETWORK, way, m] = windows(apply_mask(mask, x), y, fs) - base[way]
    for name, method, way, settings in jobs:
        source = MOVED if way == RESTARTED else way
        x, y = signals[source]
        for m, mask in enumerate([None] if method == WPE else masks[source]):
            run = restarted(method, x, mask, settings, fs) if way == RESTARTED else tc.FILTERS[method](x, mask, **settings)
            out[name, way, m] = windows(run, y, fs) - base[source]
    return out


def score_all(args, jobs):
    """{(method, way, model): gains (items, 20)} and the room of every item."""
    import torch

    from awm.models import load_model, mask_numpy

    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    no_power_throttling()
    torch.set_num_threads(1)
    nets, ds = [load_model(p) for p in args.model], make_dataset(args)
    args.levels = [tc.output_level(net, argparse.Namespace(**{**vars(args), "seconds": 10})) for net in nets]  # as in 2.6
    print("level factors of the networks: " + ", ".join(f"{v:.3f}" for v in args.levels), flush=True)

    partial = args.out.with_suffix(".partial")
    head = json.dumps({"args": {k: v for k, v in tc.to_json(args).items() if k != "jobs"}, "jobs": jobs})
    results = {}
    if partial.exists():
        first, *lines = partial.read_text(encoding="utf-8").splitlines()
        if first != head:
            raise SystemExit(f"{partial} belongs to other settings: remove it or choose another --out")
        for line in lines:
            row = json.loads(line)
            results[row["item"]] = {(name, way, m): np.array(g, dtype=float) for name, way, m, g in row["gains"]}
        print(f"{len(results)} items found in {partial}")
    else:
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(head + "\n", encoding="utf-8")

    todo, waiting, t0, done = [i for i in range(args.n_items) if i not in results], deque(), time.time(), 0
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args, jobs)) as pool, partial.open("a", encoding="utf-8") as f:
        for count, i in enumerate(todo, start=1):
            masks = {way: [(v * mask_numpy(net, x)).astype(np.float32) for v, net in zip(args.levels, nets)]
                     for way, (x, _) in recordings(ds, i).items()}
            waiting.append((i, pool.submit(_score, i, masks)))
            while len(waiting) > (args.jobs + 1 if count < len(todo) else 0):  # masks are large: only a short queue
                k, job = waiting.popleft()
                results[k] = job.result()
                gains = [[*key, [None if np.isnan(v) else round(float(v), 4) for v in g]] for key, g in results[k].items()]
                f.write(json.dumps({"item": k, "gains": gains}) + "\n")
                f.flush()
                done += 1
                if done % 10 == 0:
                    print(f"{done}/{len(todo)} items, {time.time() - t0:.0f} s", flush=True)
    keys = results[0].keys()
    return {k: np.array([results[i][k] for i in range(args.n_items)]) for k in keys}, np.array([ds.draw(i)["room"] for i in range(args.n_items)])


def few(rooms):
    """Below 20 rooms (the measured sets) 1.96 standard errors are too narrow: use the t distribution."""
    return len(np.unique(rooms)) < 20


def paired(a, b, rooms, span=slice(None)):
    """Mean over rooms of a - b in these seconds, with the 95 % half width."""
    m, h = tc.interval(np.nanmean(tc.by_room((a - b)[:, span], rooms), axis=1, keepdims=True), few(rooms))
    return [float(m[0]), float(h[0])]


def network_first(network, helped, start):
    """The network for `SWITCH` s from second `start` on, the filter in all other seconds."""
    seconds = np.arange(network.shape[1])
    return np.where((seconds >= start) & (seconds < start + SWITCH), network, helped)


def summarise(gains, rooms, after_switch=None):
    """Curves of all methods and ways, averaged over the networks, and the differences the rules ask for. `after_switch`: how DNN-WPE goes
    on after the network, "kept" or "restarted"; None (only on the validation rooms) takes the better one."""
    per_model = {}
    for (name, way, m), g in gains.items():
        per_model.setdefault((name, way), []).append(g)
    before = np.arange(SECONDS) < CHANGE
    for (name, way), gs in per_model.items():
        if way == RESTARTED:  # the same filter as "moved" up to the change
            per_model[name, way] = [np.where(before, a, b) for a, b in zip(per_model[name, MOVED], gs)]
    after, all_of = slice(CHANGE, None), slice(None)
    options = {}
    for how, way in (("kept", MOVED), ("restarted", RESTARTED)):
        options[how] = [network_first(n, d, CHANGE) for n, d in zip(per_model[NETWORK, MOVED], per_model[DNN_WPE, way])]
    helped = per_model[DNN_WPE, MOVED]
    over = {how: paired(np.mean(o, axis=0), np.mean(helped, axis=0), rooms, after) for how, o in options.items()}
    chosen = after_switch or max(over, key=lambda how: over[how][0])
    back = "network 2 s after the change, then DNN-WPE"
    per_model[back, MOVED] = options[chosen]
    mean = {k: np.mean(g, axis=0) for k, g in per_model.items()}
    pairs = {
        "network minus online WPE": ((NETWORK, MOVED), (WPE, MOVED)),
        "network minus online WPE, restarted": ((NETWORK, MOVED), (WPE, RESTARTED)),
        "network minus DNN-WPE": ((NETWORK, MOVED), (DNN_WPE, MOVED)),
        "network minus online WPE of 2.6": ((NETWORK, MOVED), (OLD_WPE, MOVED)),
        "network minus online WPE of 2.6, restarted": ((NETWORK, MOVED), (OLD_WPE, RESTARTED)),
        "online WPE: state kept minus restarted": ((WPE, MOVED), (WPE, RESTARTED)),
        "online WPE: moved minus stayed": ((WPE, MOVED), (WPE, STAYED)),
        "network: moved minus stayed": ((NETWORK, MOVED), (NETWORK, STAYED)),
        "DNN-WPE: state kept minus restarted": ((DNN_WPE, MOVED), (DNN_WPE, RESTARTED)),
        # not part of the rules: a device that notices the change could also just restart its filter
        "back to the network minus DNN-WPE restarted": ((back, MOVED), (DNN_WPE, RESTARTED)),
        "online WPE, stayed: new setting minus that of 2.6": ((WPE, STAYED), (OLD_WPE, STAYED)),
        "online WPE, moved: new setting minus that of 2.6": ((WPE, MOVED), (OLD_WPE, MOVED)),
        "online WPE, 2.6: state kept minus restarted": ((OLD_WPE, MOVED), (OLD_WPE, RESTARTED)),
    }
    return {
        "after_switch": chosen,
        "after_switch_scores": over,
        "gain": {f"{name}, {way}": tc.curve(g, rooms, few(rooms)) for (name, way), g in mean.items()},
        "paired": {k: {**tc.curve(mean[a] - mean[b], rooms, few(rooms)), "first two after": paired(mean[a], mean[b], rooms, FIRST_TWO),
                       "ten after": paired(mean[a], mean[b], rooms, after),
                       "first two of the recording": paired(mean[a], mean[b], rooms, slice(0, 2)),
                       "rooms above 0, first two after": int(np.sum(np.nanmean(tc.by_room((mean[a] - mean[b])[:, FIRST_TWO], rooms), axis=1) > 0))}
                   for k, (a, b) in pairs.items()},
        "windows_below_-5_dB": {f"{name}, {way}": [int(np.sum(g < -5)), float(np.nanmin(g))] for (name, way), g in mean.items() if way == MOVED},
        "per_model_first_two": {k: [paired(x, y, rooms, FIRST_TWO)[0] for x, y in zip(per_model[NETWORK, MOVED], per_model[b] * 4)]
                                for k, b in (("network minus online WPE", (WPE, MOVED)),)},
        "back_to_the_network": over[chosen],
        "scored_windows": float(np.mean(~np.isnan(mean[WPE, MOVED][:, all_of]))),
    }


def verdict(s):
    """The three questions of PLAN.md, step 2.8."""
    lead, half = s["paired"]["network minus online WPE"]["first two after"]
    kept, kept_half = s["paired"]["online WPE: state kept minus restarted"]["first two after"]
    back, back_half = s["back_to_the_network"]
    state = "worse" if kept <= -MARGIN and kept + kept_half < 0 else "better" if kept >= MARGIN and kept - kept_half > 0 else "no difference"
    return {"the network leads again": bool(lead >= MARGIN and lead - half > 0),
            "a wrong state against an empty one": state,
            "going back to the network is worth building": bool(back >= MARGIN and back - back_half > 0)}


def show(s):
    cell = lambda c: "{:+.2f} +- {:.2f}".format(*c[:2])
    seconds = [*range(-2, 0), *range(1, CHANGE + 1)]
    pick = [CHANGE + k if k < 0 else CHANGE + k - 1 for k in seconds]
    values = lambda c: " | ".join(cell((c["mean"][k], c["half"][k])) for k in pick)
    print("| second after the change | " + " | ".join(map(str, seconds)) + " | all 20 s |\n" + "|---" * (len(seconds) + 2) + "|")
    for name, c in s["gain"].items():
        print(f"| {name} | {values(c)} | {cell(c['all'])} |")
    print("\n| paired | " + " | ".join(map(str, seconds)) + " | 1 and 2 | 1 to 10 | all 20 s | first two of the recording |\n" + "|---" * (len(seconds) + 5) + "|")
    for name, c in s["paired"].items():
        print(f"| {name} | {values(c)} | {cell(c['first two after'])} (above 0 in {c['rooms above 0, first two after']} rooms) | {cell(c['ten after'])} | "
              f"{cell(c['all'])} | {cell(c['first two of the recording'])} |")
    print("windows with a gain below -5 dB, and the worst: " + "; ".join(f"{k} {n}, {v:+.1f}" for k, (n, v) in s["windows_below_-5_dB"].items()))
    print("per network, seconds 1 and 2: " + "; ".join(f"{k} " + " ".join(f"{v:+.2f}" for v in vs) for k, vs in s["per_model_first_two"].items()))
    print("network for 2 s after the change, then DNN-WPE, minus DNN-WPE throughout, seconds 1 to 10: "
          + "; ".join(f"{how} {cell(v)}" for how, v in s["after_switch_scores"].items()) + f"; used: {s['after_switch']}")
    print("by the rules: " + "; ".join(f"{k}: {v}" for k, v in verdict(s).items()))


def plot(results, path):
    """The seconds around the change, one panel per result file."""
    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, grid, orange, blue, grey = "#191919", "#666666", "#e5e5e5", "#f47230", "#257de0", "#8a8a8a"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "awm",
                         "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.spines.top": False, "axes.spines.right": False})
    lines = [(f"{WPE}, {STAYED}", "online WPE, speaker was there all along", grey, ":", "D", 0.0),
             (f"{NETWORK}, {MOVED}", "mask network", orange, "-", "o", -0.12),
             (f"{WPE}, {MOVED}", "online WPE, runs on", blue, "-", "o", 0.0),
             (f"{WPE}, {RESTARTED}", "online WPE, restarted at the change", blue, "--", "s", 0.12)]
    seconds = np.arange(-3, CHANGE)
    fig, axes = plt.subplots(1, len(results), figsize=(7.2 if len(results) == 1 else 4.6 * len(results), 4.0), sharey=True, squeeze=False)
    for ax, result in zip(axes[0], results):
        ax.axhline(0, color=ink2, lw=0.8)
        ax.axvline(0, color=ink2, lw=0.8, ls=(0, (4, 3)))
        for key, label, color, line, marker, shift in lines:
            c = result["summary"]["gain"][key]
            show_from = 0 if key.endswith((STAYED, RESTARTED)) else seconds[0]  # before the change they are another recording or the same filter
            at = seconds[seconds >= show_from]
            mean, half = (np.array(c[k])[CHANGE + at] for k in ("mean", "half"))
            ax.vlines(at + 0.5 + shift, mean - half, mean + half, color=color, lw=1, alpha=0.4)
            ax.plot(at + 0.5 + shift, mean, line, color=color, lw=2, marker=marker, ms=5, mec=color, mew=1.4,
                    mfc=color if line == "-" else "white", label=label)
        ax.set_xticks([-3, 0, 2, 4, 6, 8, 10])
        ax.grid(True, axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("time since the change of position (s)")
        n, measured = len(set(result["rooms"])), result["args"]["measured"]
        ax.set_title(f"{Path(measured.replace(chr(92), '/')).stem.upper() if measured else 'simulated'}, {n} rooms", loc="left",
                     fontsize=9.5, color=ink)
    axes[0, 0].set_ylabel("SI-SDR gain over the input (dB)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", fontsize=8.5, ncols=2)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None})
    print(f"wrote {path}")


def tune(args):
    """The settings with the best mean gain over the 20 s of the moved recordings. --add-to keeps the scores of an earlier, smaller grid."""
    grid = lambda **v: [dict(zip(v, c)) for c in itertools.product(*v.values())]
    after = [bool(v) for v in args.after]
    settings = {WPE: grid(taps=[20, 40], alpha=args.forgetting, power_frames=[5], regularisation=[30.0, 100.0], after=after),
                DNN_WPE: grid(taps=args.dnn_taps, alpha=args.forgetting, power_frames=[3], regularisation=[100.0, 1000.0], floor=[0.01], after=after)}
    earlier = json.loads(args.add_to.read_text(encoding="utf-8"))["scores"] if args.add_to else {}
    for method in settings:
        settings[method] = [s for s in settings[method] if s not in [r["settings"] for r in earlier.get(method, [])]]
    gains, rooms = score_all(args, [(json.dumps(s), method, MOVED, s) for method, options in settings.items() for s in options])
    out = {"args": tc.to_json(args), "chosen": {}, "scores": {}}
    for method, options in settings.items():
        rows = earlier.get(method, []) + [{"settings": s, **tc.curve(gains[json.dumps(s), MOVED, 0], rooms)} for s in options]
        rows.sort(key=lambda r: -r["all"][0])
        out["chosen"][method], out["scores"][method] = rows[0]["settings"], rows
        print(method + ": mean over 20 s; seconds 1, 2, 10; seconds 1, 2, 10 after the change")
        for r in rows:
            print("  " + ", ".join(f"{k} {v}" for k, v in r["settings"].items()) + ": {:+.2f} +- {:.2f}; ".format(*r["all"])
                  + " ".join(f"{r['mean'][k]:+.2f}" for k in (0, 1, 9)) + "; " + " ".join(f"{r['mean'][k]:+.2f}" for k in (10, 11, 19)))
    return out


def main():
    ap = tc.arguments(__doc__, n_items=300, split="test")
    ap.add_argument("--rooms", type=Path, default=None, help="simulated rooms with known positions; --rirs only gives the output level")
    ap.add_argument("--tune", action="store_true", help="choose the settings of the filters, validation rooms and first network only")
    ap.add_argument("--after", type=int, nargs="+", choices=[0, 1], default=[0], help="--tune: output of the filters before (0) or after (1) their update")
    ap.add_argument("--dnn-taps", type=int, nargs="+", default=[40], help="--tune")
    ap.add_argument("--forgetting", type=float, nargs="+", default=ALPHAS, help="--tune")
    ap.add_argument("--add-to", type=Path, default=None, help="--tune: result of a smaller grid that goes on being used")
    ap.add_argument("--settings", type=Path, default=None, help="result of --tune")
    ap.add_argument("--after-switch", choices=["kept", "restarted"], default=None, help="DNN-WPE after the network, from the validation rooms")
    ap.add_argument("--summarise", type=Path, default=None, help="summarise the stored scores of a finished result file again")
    ap.add_argument("--pool", type=Path, nargs="+", default=None, help="summarise the rooms of several finished result files together, into --out")
    ap.add_argument("--replot", type=Path, nargs="+", default=None, help="only draw --figure, one panel per finished result file")
    ap.add_argument("--figure", type=Path, default=None)
    ap.set_defaults(seconds=SECONDS, model=[Path(f"runs/crn_2_3{s}.pt") for s in ("", "_seed2", "_seed3", "_seed4")])
    args = ap.parse_args()
    if args.summarise:
        return show_file(args.summarise)
    if args.pool:
        return pool(args.pool, args.out)
    if args.replot:
        return plot([json.loads(p.read_text(encoding="utf-8")) for p in args.replot], args.figure)
    if args.seconds != SECONDS or not args.out or not (args.rooms or args.measured):
        ap.error("needs --out and --rooms or --measured; the length is fixed")
    if args.rooms and args.seed == 0:
        ap.error("--rooms needs its own --seed, or the noise above the solver band is that of the training rooms")
    if args.tune:
        if args.split != "val" or args.measured:
            ap.error("settings are chosen on the validation rooms only")
        args.model = args.model[:1]
        result = tune(args)
    else:
        if not args.settings or (args.split == "test" and not args.after_switch):
            ap.error("needs --settings, and on test data --after-switch, both from the validation rooms")
        chosen = json.loads(args.settings.read_text())["chosen"]
        jobs = [(WPE, WPE, way, chosen[WPE]) for way in (MOVED, STAYED, RESTARTED)]
        jobs += [(OLD_WPE, WPE, way, tc.SETTINGS[WPE]) for way in (MOVED, STAYED, RESTARTED)]
        jobs += [(DNN_WPE, DNN_WPE, way, chosen[DNN_WPE]) for way in (MOVED, RESTARTED)]
        gains, rooms = score_all(args, jobs)
        summary = summarise(gains, rooms, args.after_switch)
        show(summary)
        rows = [{"method": n, "way": w, "model": m, "gain": [[None if np.isnan(v) else round(float(v), 4) for v in r] for r in g]}
                for (n, w, m), g in gains.items()]
        result = {"args": tc.to_json(args), "settings": {**chosen, OLD_WPE: tc.SETTINGS[WPE]}, "summary": summary,
                  "decision": verdict(summary), "rooms": rooms.tolist(), "items": rows}
    args.out.write_text(json.dumps(result), encoding="utf-8")
    args.out.with_suffix(".partial").unlink()
    print(f"wrote {args.out}")


def stored(path):
    """A finished result file, its gains as `score_all` returns them, and the room of every item."""
    r = json.loads(path.read_text(encoding="utf-8"))
    return r, {(q["method"], q["way"], q["model"]): np.array(q["gain"], dtype=float) for q in r["items"]}, np.array(r["rooms"])


def pool(paths, out):
    """All rooms of several result files as one set, every room with the same weight."""
    files = [stored(p) for p in paths]
    if any(r["settings"] != files[0][0]["settings"] or r["args"]["after_switch"] != files[0][0]["args"]["after_switch"] for r, _, _ in files):
        raise SystemExit("the files were scored with different settings")
    gains = {k: np.concatenate([g[k] for _, g, _ in files]) for k in files[0][1]}
    summary = summarise(gains, np.concatenate([1000 * k + rooms for k, (_, _, rooms) in enumerate(files)]), files[0][0]["args"]["after_switch"])
    show(summary)
    out.write_text(json.dumps({"pooled": [p.as_posix() for p in paths], "summary": summary, "decision": verdict(summary)}), encoding="utf-8")
    print(f"wrote {out}")


def show_file(path):
    r, gains, rooms = stored(path)
    r["summary"] = summarise(gains, rooms, r["args"]["after_switch"])
    r["decision"] = verdict(r["summary"])
    show(r["summary"])
    path.write_text(json.dumps(r), encoding="utf-8")


if __name__ == "__main__":
    main()
