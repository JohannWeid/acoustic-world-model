"""Do the first second and the time after a jump stay with the network? (step 2.15)

    python scripts/first_seconds.py --tune start --jobs 5 --out results/first_seconds_2_15_settings_start.json
    python scripts/first_seconds.py --tune change --jobs 5 --out results/first_seconds_2_15_settings_change.json
    python scripts/first_seconds.py --check --jobs 5                       # five recordings of each test set with the settings of step 2.13, against its stored scores
    python scripts/first_seconds.py --test new --jobs 5 --out results/first_seconds_2_15_new.json      # start, 40 new simulated rooms
    python scripts/first_seconds.py --test mit --jobs 5 --out results/first_seconds_2_15_mit.json      # start, MIT
    python scripts/first_seconds.py --test move --jobs 5 --out results/first_seconds_2_15_move.json    # change of position, 40 simulated rooms
    python scripts/first_seconds.py --test ace --jobs 5 --out results/first_seconds_2_15_ace.json      # change of position, ACE
    python scripts/first_seconds.py --summarise --out results/first_seconds_2_15.json --figure results/first_seconds_2_15.svg   # from the files above and those of step 2.13
    python scripts/first_seconds.py --alone --jobs 5 --out results/first_seconds_2_15_alone.json       # not planned: the guided filter set for the first second alone, on all test sets

The network meets four filters. Two weights: the power of the input (as in online WPE) or that of the network's output (as in DNN-WPE). For each weight one filter is set
for the whole recording, by the mean gain over all its seconds, and one for the first seconds, by the mean gain in the seconds 1 and 2 after the start or after the change of position.
The second one is an upper limit: a device would have to know when to use it. Both are chosen among constant forgetting, a Kalman filter and, after a change, varying
forgetting (`awm.dereverb`), on the 40 validation recordings of step 2.13 with the first network. Every frame is put out after its update.

The recordings are those of `time_course.py` (start, 10 s) and `position_change.py` (20 s, the speaker jumps after 10 s). After a change every filter is scored twice: running on, and
emptied at the change. The networks run in numpy here (`awm.crn_numpy`). The rules are in PLAN.md, step 2.15. Finished recordings are kept in <out>.partial, and the same command
goes on from there.
"""
import argparse
import functools
import itertools
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import position_change as pc  # noqa: E402
import real_recordings as rr  # noqa: E402
import time_course as tc  # noqa: E402
import tracking_filters as tf  # noqa: E402
import walking_speaker as ws  # noqa: E402
from awm.audio import si_sdr_windows  # noqa: E402
from awm.crn_numpy import apply_mask, mask_numpy  # noqa: E402

NETWORK, RESULTS = tc.NETWORK, Path("results")
START, CHANGE = "start", "change"
FIRST = {START: 0, CHANGE: pc.CHANGE}  # the second in question
WEIGHTS = {"input": (tc.WPE, tc.TRACKING_WPE), "network": (tc.DNN_WPE, tc.TRACKING_DNN_WPE)}  # whose power weights the filter: (constant forgetting, the others)
WHOLE, EARLY = "whole recording", "first seconds"  # what a setting is chosen for
NAMES = {(w, c): f"{w}'s power, set for the {c}" for w in WEIGHTS for c in (WHOLE, EARLY)}
GUIDED = NAMES["network", WHOLE]
CONSTANT, KALMAN, VARYING = "constant forgetting", "Kalman filter", "varying forgetting"
SETS = {  # test sets: (kind, recordings, dataset, result of step 2.13)
    "new": (START, 600, {"new_rooms": "data/rirs_new.npz", "seed": 1}, "time_course_2_13_new.json"),
    "mit": (START, 300, {"measured": "data/measured/mit.npz", "seed": 0}, "time_course_2_13_mit.json"),
    "move": (CHANGE, 300, {"new_rooms": "data/rirs_move.npz", "seed": 2}, "position_change_2_13_test.json"),
    "ace": (CHANGE, 150, {"measured": "data/measured/ace.npz", "seed": 0}, "position_change_2_13_ace.json"),
}
VALIDATION = {START: {"seed": 0, "split": "val"}, CHANGE: {"new_rooms": "data/rirs_val_positions.npz", "seed": 1, "split": "val"}}
TITLES = {"new": "Start, 40 simulated rooms", "mit": "Start, 139 places (MIT)", "move": "Change of position, 40 simulated rooms", "ace": "Change of position, 6 rooms (ACE)"}

# the grids of PLAN.md, and one step beyond each end
TAPS = (40, 20, 10, 5)
DRIFTS = {START: (-45.0, -55.0, -65.0, -75.0), CHANGE: (-35.0, -45.0, -55.0, -65.0)}
ALPHAS = {START: (0.9999, 0.999, 0.99), CHANGE: (0.998, 0.995, 0.99, 0.98)}
REGULARISATION = {(START, "input"): (30.0, 100.0, 300.0), (START, "network"): (300.0, 1000.0, 3000.0), (CHANGE, "input"): (100.0,), (CHANGE, "network"): (1000.0,)}
BEYOND = {START: {"alpha": {0.9999: 0.99995, 0.99: 0.98}}, CHANGE: {"alpha": {0.998: 0.9995, 0.98: 0.97}}}


def grid(kind):
    """[(weight, idea, settings)]"""
    out = []
    for weight in WEIGHTS:
        base = tc.SETTINGS[WEIGHTS[weight][1]]
        for taps, reg in itertools.product(TAPS, REGULARISATION[kind, weight]):
            here = {**base, "taps": taps, "regularisation": reg}
            out += [(weight, KALMAN, {**here, "drift_db": d}) for d in DRIFTS[kind]]
            out += [(weight, CONSTANT, {**here, "alpha": a, "after": True}) for a in ALPHAS[kind]]
        if kind == CHANGE:
            out += [(weight, VARYING, {**base, "taps": n, "threshold": h, "steady": 0.998}) for n in (40, 20) for h in (1.5, 3.0)]
    return out


def beyond(kind, weight, settings):
    """The settings one step outside the grid, for each parameter that lies at one of its ends. The other parameters stay."""
    regs, steps = REGULARISATION[kind, weight], {"taps": {TAPS[0]: 60, TAPS[-1]: 3}, **BEYOND[kind]}
    steps["drift_db"] = {DRIFTS[kind][0]: DRIFTS[kind][0] + 10, DRIFTS[kind][-1]: DRIFTS[kind][-1] - 10}
    if len(regs) > 1:
        steps["regularisation"] = {regs[0]: regs[0] / 3, regs[-1]: regs[-1] * 3}
    return [{**settings, p: to[settings[p]]} for p, to in steps.items() if settings.get(p) in to]


def filter_of(weight, idea):
    return WEIGHTS[weight][idea != CONSTANT]


@functools.lru_cache(maxsize=1)
def dataset(spec):
    here = {"speech": Path("data/LibriSpeech/dev-clean"), "rirs": Path("data/rirs.npz"), "new_rooms": None, "measured": None, "split": "test", **json.loads(spec)}
    return tc.dataset(argparse.Namespace(**here))


def _score(i):
    """Gain per second of recording i for each network, {name: [...]}. `jobs`: [(name, method, settings, emptied at the change)]."""
    (kind, spec), nets, levels, jobs = rr._state
    ds = dataset(spec)
    if kind == START:
        (x, y), seconds = tc.recording(ds, i, 10), lambda e: si_sdr_windows(e, y, ds.fs)
    else:
        (x, y), seconds = pc.recordings(ds, i)[pc.MOVED], lambda e: pc.windows(e, y, ds.fs)
    base, masks = seconds(x), [(v * mask_numpy(net, x)).astype(np.float32) for v, net in zip(levels, nets)]
    out = {NETWORK: [seconds(apply_mask(m, x)) for m in masks]}
    for name, method, settings, emptied in jobs:
        run = (lambda m: pc.restarted(method, x, m, settings, ds.fs)) if emptied else (lambda m: tc.FILTERS[method](x, m, **settings))
        out[name] = [seconds(run(m)) for m in ([None] if method in tc.BLIND else masks)]
    return {n: [[None if np.isnan(v) else round(float(v), 4) for v in g - base] for g in gs] for n, gs in out.items()}


def score_all(kind, spec, n, jobs, models, args, partial=None):
    """{name: gains (recordings, networks, seconds)} of the first n recordings, and their rooms."""
    level = dict(zip(*(json.loads(args.levels_from.read_text(encoding="utf-8"))["args"][k] for k in ("model", "levels"))))
    level = {Path(m.replace("\\", "/")).name: v for m, v in level.items()}
    spec = json.dumps(spec)
    head = json.dumps({"kind": kind, "data": spec, "jobs": jobs, "models": [p.name for p in models], "n": n})
    scores = rr.run(_score, list(range(n)), args, ((kind, spec), models, [level[p.name] for p in models], jobs), partial, head)
    rooms = np.array([dataset(spec).draw(i)["room"] for i in range(n)])
    return {name: np.array([s[name] for s in scores], dtype=float) for name in scores[0]}, rooms


def goals(gains, rooms, kind):
    """What a setting is judged by: the mean gain over all seconds, and over the seconds 1 and 2 in question. Mean over rooms."""
    k = FIRST[kind]
    return {WHOLE: tc.curve(gains, rooms)["all"][0], EARLY: pc.paired(gains, 0 * gains, rooms, slice(k, k + 2))[0]}


def best(rows, weight, goal, idea=None):
    return max((r for r in rows if r["weight"] == weight and idea in (None, r["idea"])), key=lambda r: r[goal])


def extension(rows, kind):
    """One step beyond the grid for the best Kalman filter and the best constant forgetting of each weight and goal. Varying forgetting only
    has two values of each parameter, so it has no inside and is not extended."""
    out = []
    for weight, goal, idea in itertools.product(WEIGHTS, (WHOLE, EARLY), (KALMAN, CONSTANT)):
        for s in beyond(kind, weight, best(rows, weight, goal, idea)["settings"]):
            if (weight, idea, s) not in out:
                out.append((weight, idea, s))
    return out


def tune(args):
    kind, n = args.tune, args.n_items or 40
    spec = {**VALIDATION[kind], "n_items": 40}

    def scored(options, partial):
        gains, rooms = score_all(kind, spec, n, [(json.dumps([w, idea, s]), filter_of(w, idea), s, False) for w, idea, s in options], args.model[:1], args, partial)
        row = lambda w, idea, s, g: {"weight": w, "idea": idea, "settings": s, **goals(g, rooms, kind), "by_second": tc.curve(g, rooms)["mean"]}
        return [row(w, idea, s, gains[json.dumps([w, idea, s])][:, 0]) for w, idea, s in options], row(None, NETWORK, {}, gains[NETWORK][:, 0])

    partials = [args.out.with_name(args.out.stem + f"{p}.partial") for p in ("", "_extension", "_switch")]
    rows, network = scored(grid(kind), partials[0])
    more = extension(rows, kind)
    if more:
        print(f"the best lies at an end of the grid: {len(more)} settings more", flush=True)
        rows += scored(more, partials[1])[0]
    chosen = {NAMES[w, goal]: {k: best(rows, w, goal)[k] for k in ("weight", "idea", "settings")} for w in WEIGHTS for goal in (WHOLE, EARLY)}
    k = FIRST[kind]
    text = lambda r: r["idea"] + (" (" + ", ".join(f"{a} {b:g}" for a, b in r["settings"].items() if a not in ("power_frames", "floor", "after")) + ")" if r["settings"] else "")
    print("| filter | second 1 | second 2 | 1 and 2 | whole recording |\n|---|---|---|---|---|")
    line = lambda name, r: print(f"| {name}: {text(r)} | {r['by_second'][k]:+.2f} | {r['by_second'][k + 1]:+.2f} | {r[EARLY]:+.2f} | {r[WHOLE]:+.2f} |")
    line("network 1", network)
    for (w, goal), name in NAMES.items():
        for idea in (CONSTANT, KALMAN, VARYING)[: 3 if kind == CHANGE else 2]:
            line(name + (" **chosen**" if best(rows, w, goal)["idea"] == idea else ""), best(rows, w, goal, idea))
    out = {"args": tc.to_json(args), "chosen": chosen, "network": network, "scores": rows}
    if kind == CHANGE:  # does the guided filter go on after the network, or restart at the change? All networks, as in steps 2.8 and 2.13
        c = chosen[GUIDED]
        jobs = [(how, filter_of(c["weight"], c["idea"]), c["settings"], how == "restarted") for how in ("kept", "restarted")]
        gains, rooms = score_all(kind, spec, n, jobs, args.model, args, partials[2])
        out["after switch"] = {how: back_to_network(gains[NETWORK], gains["kept"], gains[how], rooms) for how in ("kept", "restarted")}
        out["used"] = max(out["after switch"], key=lambda how: out["after switch"][how][0])
        print("network for 2 s after the change, then the guided filter, minus that filter throughout, seconds 1 to 10: "
              + "; ".join("{} {:+.2f} +- {:.2f}".format(how, *v) for how, v in out["after switch"].items()) + f"; used: {out['used']}")
    for p in partials[1:]:
        p.unlink(missing_ok=True)
    return out


def back_to_network(network, kept, after, rooms):
    """The rule of step 2.8: the network for 2 s after the change, then the filter (`after`: as it goes on), minus the filter throughout. Seconds 1 to 10."""
    helped = [pc.network_first(network[:, m], after[:, m], pc.CHANGE) for m in range(network.shape[1])]
    return pc.paired(np.mean(helped, axis=0), kept.mean(axis=1), rooms, slice(pc.CHANGE, None))


def jobs_of(settings, kind):
    """The four chosen filters, after a change also emptied at the change. A setting that two filters share is scored once."""
    jobs, same = [], {}
    for name, c in settings["chosen"].items():
        key = json.dumps([c["weight"], c["idea"], c["settings"]])
        same[name] = same.get(key, name)
        if key not in same:
            same[key] = name
            jobs += [(name + ", emptied" * e, filter_of(c["weight"], c["idea"]), c["settings"], e) for e in ((False, True) if kind == CHANGE else (False,))]
    return jobs, {n: same[n] for n in settings["chosen"]}


def test(args):
    kind, n, spec, _ = SETS[args.test]
    settings = json.loads((RESULTS / f"first_seconds_2_15_settings_{kind}.json").read_text(encoding="utf-8"))
    jobs, same = jobs_of(settings, kind)
    gains, rooms = score_all(kind, {**spec, "n_items": n}, args.n_items or n, jobs, args.model, args, args.out.with_suffix(".partial"))
    rows = [{"method": name, "gain": [[[None if np.isnan(v) else v for v in s] for s in net] for net in g.tolist()]} for name, g in gains.items()]
    return {"args": tc.to_json(args), "settings": settings["chosen"], "same as": same, "rooms": rooms.tolist(), "items": rows}


def alone(args):
    """Not in the plan, added after the results: the guided filter with the best first second on the validation rooms, whatever it does in the second one. One step beyond the grid as before."""
    out = {"args": tc.to_json(args), "chosen": {}, "sets": {}}
    for kind in (START, CHANGE):
        k, rows = FIRST[kind], json.loads((RESULTS / f"first_seconds_2_15_settings_{kind}.json").read_text(encoding="utf-8"))["scores"]
        rows = [{**r, "second 1": r["by_second"][k]} for r in rows if r["weight"] == "network"]
        first = best(rows, "network", "second 1")
        for s in beyond(kind, "network", first["settings"]):
            gains, rooms = score_all(kind, {**VALIDATION[kind], "n_items": 40}, 40, [("further", filter_of("network", first["idea"]), s, False)], args.model[:1], args)
            by_second = tc.curve(gains["further"][:, 0], rooms)["mean"]
            rows.append({"weight": "network", "idea": first["idea"], "settings": s, "by_second": by_second, "second 1": by_second[k]})
            print(f"{kind}: {s}: second 1 {by_second[k]:+.2f} dB", flush=True)
        out["chosen"][kind] = c = best(rows, "network", "second 1")
        print(f"{kind}, chosen: {c['idea']} {c['settings']}: second 1 {c['second 1']:+.2f} dB on the validation rooms", flush=True)
    for name, (kind, n, spec, _) in SETS.items():
        c, k = out["chosen"][kind], FIRST[kind]
        gains, rooms = score_all(kind, {**spec, "n_items": n}, args.n_items or n, [("alone", filter_of("network", c["idea"]), c["settings"], False)], args.model, args, args.out.with_name(args.out.stem + f"_{name}.partial"))
        network, other = (gains[m].mean(axis=1) for m in (NETWORK, "alone"))
        lead = {s: pc.paired(network, other, rooms, span) for s, span in {"1": slice(k, k + 1), "2": slice(k + 1, k + 2), "1 and 2": slice(k, k + 2), "3 to 10": slice(k + 2, k + 10)}.items()}
        out["sets"][name] = {"gain": tc.curve(other, rooms, pc.few(rooms)), "network minus": lead, "answer, second 1": ws.answer(lead["1"]), "rooms": rooms.tolist(),
                             "items": [[[None if np.isnan(v) else v for v in s] for s in net] for net in gains["alone"].tolist()]}
        print(f"{TITLES[name]}: network minus this filter: " + "; ".join("second {}: {:+.2f} +- {:.2f}".format(s, *v) for s, v in lead.items()) + f"; {out['sets'][name]['answer, second 1']}", flush=True)
    return out


def stored(name):
    """Scores of step 2.13 in the same form: the network and its two filters (running on), {name: (recordings, networks, seconds)}, and their settings."""
    r = json.loads((RESULTS / SETS[name][3]).read_text(encoding="utf-8"))
    pick = lambda m: np.stack([np.array(q["gain"], dtype=float) for q in r["items"] if q["method"] == m and q.get("way", pc.MOVED) == pc.MOVED], axis=1)
    return {m: pick(m) for m in (NETWORK, tc.WPE, tc.DNN_WPE)}, r["settings"], np.array(r["rooms"])


def check(args, n=5):
    """The new script on the first recordings of each test set with the filters of step 2.13, against the stored scores."""
    for name, (kind, total, spec, _) in SETS.items():
        old, settings, rooms = stored(name)
        gains, here = score_all(kind, {**spec, "n_items": total}, n, [(m, m, settings[m], False) for m in (tc.WPE, tc.DNN_WPE)], args.model, args)
        if not np.array_equal(here, rooms[:n]):
            raise SystemExit(f"{name}: other rooms than in step 2.13")
        print(f"{name}: largest difference to step 2.13 in {n} recordings: " + ", ".join(f"{m} {np.nanmax(np.abs(g - old[m][:n])):.4f} dB" for m, g in gains.items()), flush=True)


def summarise(gains, rooms, kind, used=None):
    """Curves of all methods, the leads of the network in the seconds in question, and after a change what going back to it is worth."""
    few, k = pc.few(rooms), FIRST[kind]
    mean, spans = {n: g.mean(axis=1) for n, g in gains.items()}, {"1": slice(k, k + 1), "2": slice(k + 1, k + 2), "1 and 2": slice(k, k + 2)}
    later = slice(k + 2, k + 10)
    out = {"recordings": len(rooms), "rooms": len(np.unique(rooms)), "gain": {n: tc.curve(g, rooms, few) for n, g in mean.items()}, "network minus": {}}
    for n in gains:
        if n == NETWORK:
            continue
        one = lambda span, m: pc.paired(gains[NETWORK][:, m], gains[n][:, min(m, gains[n].shape[1] - 1)], rooms, span)[0]
        lead = lambda span: np.nanmean(tc.by_room((mean[NETWORK] - mean[n])[:, span], rooms), axis=1)
        above = lambda span: [int(np.sum(lead(span) > 0)), int(np.sum(~np.isnan(lead(span))))]  # rooms with speech in these seconds
        out["network minus"][n] = {**{s: pc.paired(mean[NETWORK], mean[n], rooms, span) for s, span in spans.items()}, "3 to 10": pc.paired(mean[NETWORK], mean[n], rooms, later),
                                   "by second": tc.curve(mean[NETWORK] - mean[n], rooms, few), "rooms above 0": {s: above(span) for s, span in spans.items()},
                                   "per network": {s: [one(span, m) for m in range(gains[NETWORK].shape[1])] for s, span in spans.items()}}
    out["set for the first seconds minus for the whole recording"] = {
        w: {s: pc.paired(mean[NAMES[w, EARLY]], mean[NAMES[w, WHOLE]], rooms, span) for s, span in {**spans, "3 to 10": later}.items()} for w in WEIGHTS}
    if kind == CHANGE:
        out["back to the network"] = {how: back_to_network(gains[NETWORK], gains[GUIDED], gains[GUIDED + ", emptied" * (how == "restarted")], rooms) for how in ("kept", "restarted")}
        out["back to the network"]["restart alone"] = pc.paired(mean[GUIDED + ", emptied"], mean[GUIDED], rooms, slice(k, None))
        out["used"] = used
    return out


def verdict(summary):
    """The questions of PLAN.md, step 2.15. For each: the answer for every filter, over all four, and over the two set for the whole recording."""
    def ahead(sets, span):
        each = {s: {n: ws.answer(summary[s]["network minus"][n][span]) for n in NAMES.values()} for s in sets}
        over = lambda goals: ws.both(each[s][NAMES[w, c]] for s in sets for w in WEIGHTS for c in goals)
        return {"over all four filters": over((WHOLE, EARLY)), "over those set for the whole recording": over((WHOLE,)), "each": each}

    back = {s: ws.answer(summary[s]["back to the network"][summary[s]["used"]]) for s in ("move", "ace")}
    return {"1. the first second of a recording stays with the network": ahead(("new", "mit"), "1"), "1. the second one": ahead(("new", "mit"), "2"),
            "2. the first second after a change of position stays with the network": ahead(("move", "ace"), "1"),
            "2. the seconds 1 and 2 after it (rule of 2.8)": ahead(("move", "ace"), "1 and 2"), "2. the second one alone": ahead(("move", "ace"), "2"),
            "3. going back to the network is worth building": {**back, "both": ws.both(back.values())}}


def show(result):
    cell = lambda c: "{:+.2f} +- {:.2f}".format(*c[:2])
    for name, s in result["summary"].items():
        k = FIRST[SETS[name][0]]
        print(f"\n{TITLES[name]}, {s['recordings']} recordings\n| gain in second | " + " | ".join(str(v + 1) for v in range(10)) + " |\n" + "|---" * 11 + "|")
        for n, c in s["gain"].items():
            print(f"| {n} | " + " | ".join(cell((c["mean"][k + v], c["half"][k + v])) for v in range(10)) + " |")
        print("| network minus | second 1 | second 2 | 1 and 2 | 3 to 10 | rooms above 0 | each network, second 1; second 2 |\n|---|---|---|---|---|---|---|")
        for n, d in s["network minus"].items():
            each = "; ".join(" ".join(f"{v:+.2f}" for v in d["per network"][q]) for q in ("1", "2"))
            print(f"| {n} | " + " | ".join(cell(d[q]) for q in ("1", "2", "1 and 2", "3 to 10")) + f" | {'; '.join('{} of {}'.format(*d['rooms above 0'][q]) for q in ('1', '2'))} | {each} |")
        for w, d in s["set for the first seconds minus for the whole recording"].items():
            print(f"{w}'s power, set for the first seconds minus set for the whole recording: " + "; ".join(f"{q}: {cell(v)}" for q, v in d.items()))
        if "used" in s:
            print("network for 2 s, then the guided filter, minus that filter throughout, seconds 1 to 10: " + "; ".join(f"{h} {cell(v)}" for h, v in s["back to the network"].items()) + f"; used: {s['used']}")
    print("\nby the rules:")
    for q, a in result["decision"].items():
        print(f"  {q}: " + "; ".join(f"{k}: {v}" for k, v in a.items() if k != "each"))
        for s, each in a.get("each", {}).items():
            print(f"    {s}: " + "; ".join(f"{n}: {v}" for n, v in each.items()))


def plot(summary, path, lines=None, until=5):
    """Gain per second around the start and around the change of position. `lines`: (method, label, colour, line style, marker, its filling); the default is the figure of step 2.15."""
    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, line, orange, blue = "#191919", "#666666", "#e5e5e5", "#f47230", "#257de0"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "awm", "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False})
    lines = lines or ((NETWORK, "mask network", orange, "-", "o", orange), (NAMES["input", WHOLE], "filter without network, set for the whole recording", blue, "-", "o", blue),
             (NAMES["input", EARLY], "the same, set for the first seconds", blue, ":", "o", "white"), (NAMES["network", WHOLE], "filter guided by the network, set for the whole recording", blue, "-", "s", blue),
             (NAMES["network", EARLY], "the same, set for the first seconds", blue, ":", "s", "white"))
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6), sharey=True)
    for ax, name in zip(axes.flat, SETS):
        kind = SETS[name][0]
        seconds = np.arange(0 if kind == START else -2, until)
        ax.axhline(0, color=ink2, lw=0.8)
        ax.grid(axis="y", color=line, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
        if kind == CHANGE:
            ax.axvline(0.5, color=ink2, lw=0.8, ls=(0, (4, 3)))
        for shift, (method, label, colour, style, marker, fill) in zip((-0.16, -0.08, 0.0, 0.08, 0.16), lines):
            c = summary[name]["gain"][method]
            m, h = (np.array(c[q])[FIRST[kind] + seconds] for q in ("mean", "half"))
            x = seconds + 1 + shift
            ax.vlines(x, m - h, m + h, color=colour, alpha=0.4, lw=1.2)
            ax.plot(x, m, label=label, color=colour, ls=style, marker=marker, lw=1.8 if style == "-" else 1.3, ms=5, mfc=fill, mew=1.3)
        ax.set_xticks(seconds + 1)
        ax.set_xlabel("second of the recording" if kind == START else "second after the change (0 and -1: before it)")
        ax.set_title(TITLES[name], loc="left", fontsize=9, color=ink)
    for ax in axes[:, 0]:
        ax.set_ylabel("SI-SDR gain over the input (dB)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(path, metadata={"Date": None})
    print(f"wrote {path}")


def collect():
    """The scores of the four test sets next to those of step 2.13, {set: (gains, rooms)}. The networks must score as they did there."""
    out = {}
    for name in SETS:
        r = json.loads((RESULTS / f"first_seconds_2_15_{name}.json").read_text(encoding="utf-8"))
        gains, (old, _, rooms) = {q["method"]: np.array(q["gain"], dtype=float) for q in r["items"]}, stored(name)
        if r["rooms"] != rooms.tolist():
            raise SystemExit(f"{name}: other recordings than in step 2.13")
        tf.same(gains[NETWORK], old[NETWORK])
        for n, source in r["same as"].items():
            for e in ("", ", emptied"):
                if source + e in gains:
                    gains[n + e] = gains[source + e]
        order = [NETWORK, *NAMES.values(), *(n + ", emptied" for n in NAMES.values())]
        out[name] = {n: gains[n] for n in order if n in gains} | {f"{m} of step 2.13": old[m] for m in (tc.WPE, tc.DNN_WPE)}, rooms
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--tune", choices=[START, CHANGE])
    what.add_argument("--test", choices=list(SETS))
    what.add_argument("--check", action="store_true")
    what.add_argument("--summarise", action="store_true")
    what.add_argument("--alone", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-items", type=int, default=None, help="fewer recordings, for a trial")
    ap.add_argument("--model", type=Path, nargs="+", default=[Path(f"runs/crn_2_3{s}.pt") for s in ("", "_seed2", "_seed3", "_seed4")])
    ap.add_argument("--levels-from", type=Path, default=RESULTS / "position_change_2_8_test.json", help="result file with the level factors of the networks")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--figure", type=Path, default=None)
    args = ap.parse_args()
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    if args.check:
        return check(args)
    if not args.out:
        ap.error("--out is needed")
    if args.summarise:
        warnings.filterwarnings("ignore", "Mean of empty slice|Degrees of freedom", RuntimeWarning)  # rooms whose recordings all pause in a second
        used = json.loads((RESULTS / f"first_seconds_2_15_settings_{CHANGE}.json").read_text(encoding="utf-8"))["used"]
        result = {"summary": {n: summarise(g, rooms, SETS[n][0], used) for n, (g, rooms) in collect().items()}}
        result["decision"] = verdict(result["summary"])
        show(result)
        if args.figure:
            plot(result["summary"], args.figure)
    else:
        result = tune(args) if args.tune else alone(args) if args.alone else test(args)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    for p in (args.out.with_suffix(".partial"), *(args.out.with_name(args.out.stem + f"_{s}.partial") for s in SETS)):
        p.unlink(missing_ok=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
