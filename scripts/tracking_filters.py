"""Network against filters made for moving speakers (step 2.14).

    python scripts/tracking_filters.py --tune --jobs 5 --out results/tracking_2_14_settings.json
    python scripts/tracking_filters.py --test realman --settings results/tracking_2_14_settings.json --jobs 5 --out results/tracking_2_14_realman.json
    python scripts/tracking_filters.py --test tau --settings results/tracking_2_14_settings.json --jobs 5 --out results/tracking_2_14_tau.json
    python scripts/tracking_filters.py --best-of --jobs 5 --out results/tracking_2_14_best_of.json
    python scripts/tracking_filters.py --summarise --out results/tracking_2_14.json --figure results/tracking_2_14.svg   # from the four files above and those of step 2.13

Two published ideas, `awm.dereverb.tracking_wpe`: a Kalman filter and recursive least squares with a forgetting factor that varies. Each is weighted with the
power of the input ("tracking WPE") or with that of the network's output ("tracking DNN-WPE"), as online WPE and DNN-WPE are.

--tune: the 40 validation recordings of step 2.10 and the first network. Every setting is scored at every speed, seconds 11 to 20. The best setting at each speed counts,
and for each weight only the idea with the better mean over 0.1, 0.3 and 1.0 m/s goes to the test. If the best Kalman filter lies at an end of the grid, the grid is
extended once there (constant by 10 dB, taps to 60 or 5), for that weight and speed. The published form of the Kalman filter is scored too, but cannot be chosen.

--test: the recordings, targets and groups of step 2.12 (real recordings) or 2.11 (TAU-SRIR), with the settings of the matching speed. Networks are scored again as a check; the
filters of step 2.13 come from its result files. --best-of: in every second the best of twelve filters, chosen with the target known, for the moving
recordings of step 2.12. The rules are in PLAN.md, step 2.14. Finished recordings are kept in <out>.partial, and the same command goes on from there.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_recordings as rr  # noqa: E402
import time_course as tc  # noqa: E402
import walking_speaker as ws  # noqa: E402
from awm.audio import si_sdr_windows  # noqa: E402
from awm.crn_numpy import apply_mask, mask_numpy  # noqa: E402
from awm.reference import early_target  # noqa: E402

NETWORK, OWN, NET = tc.NETWORK, tc.TRACKING_WPE, tc.TRACKING_DNN_WPE
OLD = {OWN: tc.WPE, NET: tc.DNN_WPE}  # the filter of step 2.13 with the same weight
KALMAN, VARYING, PUBLISHED = "Kalman filter", "varying forgetting", "Kalman filter as published"
DRIFTS, TAPS = (-45.0, -55.0, -65.0, -75.0), (40, 20, 10)
BEYOND = {-45.0: -35.0, -75.0: -85.0, 40: 60, 10: 5}  # where the grid goes on if the best lies at its end
MOVING = (0.1, 0.3, 1.0)  # m/s, the mean over these decides between the ideas
CONSTANT = (0.999, 0.995, 0.99, 0.98)  # --best-of
RESULTS = Path("results")


def kalman(drift, taps, **more):
    return {"drift_db": drift, "taps": taps, **more}


def grid():
    """[(weight, idea, speed index, settings)]"""
    ideas = [(KALMAN, kalman(d, n)) for n in TAPS for d in DRIFTS]
    ideas += [(VARYING, {"steady": s, "threshold": h, "taps": n}) for n in (40, 20) for s in (0.998, 0.99) for h in (1.5, 3.0)]
    ideas += [(PUBLISHED, kalman(-35.0, 10, follow=1.0))]
    return [(weight, idea, k, {**tc.SETTINGS[weight], **s}) for weight in (OWN, NET) for idea, s in ideas for k in range(len(ws.SPEEDS))]


def best(rows, weight, idea, speed):
    return max((r for r in rows if (r["weight"], r["idea"], r["speed"]) == (weight, idea, speed)), key=lambda r: r["late"][0])


def extension(rows):
    """The part of the grid that is added because the best Kalman filter of a weight and speed lies at an end."""
    out = []
    for weight in (OWN, NET):
        for k, v in enumerate(ws.SPEEDS):
            s = best(rows, weight, KALMAN, v)["settings"]
            drift, taps = BEYOND.get(s["drift_db"]), BEYOND.get(s["taps"])
            pairs = [(drift, n) for n in TAPS] * (drift is not None) + [(d, taps) for d in DRIFTS] * (taps is not None)
            pairs += [(drift, taps)] * (drift is not None and taps is not None)
            out += [(weight, KALMAN, k, {**tc.SETTINGS[weight], **kalman(d, n)}) for d, n in pairs]
    return out


def tune(args):
    here = argparse.Namespace(speech=args.speech, split="val", seed=0, n_rooms=200, measured=None, n_items=args.n_items or 40, model=args.model[:1],
                              levels_from=args.levels_from, jobs=args.jobs)

    def scored(options, out):
        gains, rooms = ws.score_all(argparse.Namespace(**vars(here), out=out), [(json.dumps([idea, s]), weight, k, s) for weight, idea, k, s in options])
        late = lambda g: ws.paired(g, 0 * g, rooms, ws.LATE)
        # the names hold the settings, which contain those of the weight, so no two options share one
        return [{"weight": weight, "idea": idea, "speed": ws.SPEEDS[k], "settings": s, "late": late(gains[json.dumps([idea, s]), k, 0]),
                 "by_second": tc.curve(gains[json.dumps([idea, s]), k, 0], rooms)["mean"]} for weight, idea, k, s in options], [late(gains[NETWORK, k, 0]) for k in range(len(ws.SPEEDS))]

    rows, network = scored(grid(), args.out)
    more = extension(rows)
    if more:
        print(f"the best lies at an end of the grid: {len(more)} settings more", flush=True)
        rows += scored(more, args.out.with_name(args.out.stem + "_extension.json"))[0]
    chosen, mean = {}, {}
    old = json.loads((RESULTS / "walking_2_13_settings.json").read_text(encoding="utf-8"))
    for weight in (OWN, NET):
        winners = {idea: [best(rows, weight, idea, v) for v in ws.SPEEDS] for idea in (KALMAN, VARYING, PUBLISHED)}
        mean[weight] = {idea: float(np.mean([r["late"][0] for r in rs if r["speed"] in MOVING])) for idea, rs in winners.items()}
        idea = max((KALMAN, VARYING), key=mean[weight].get)
        chosen[weight] = [r["settings"] for r in winners[idea]]
        before = [max(r["late"][0] for r in old["scores"] if r["method"] == OLD[weight] and r["speed"] == v) for v in ws.SPEEDS]
        print(f"{weight}: " + "; ".join(f"{i} {m:+.2f}" for i, m in mean[weight].items()) + f" at {MOVING} m/s, so {idea}\n| m/s | " + " | ".join(map(str, ws.SPEEDS)) + " |")
        print(f"| {OLD[weight]} of step 2.13 | " + " | ".join(f"{v:+.2f}" for v in before) + " |")
        for i, rs in winners.items():
            print(f"| {i} | " + " | ".join("{:+.2f} ({})".format(r["late"][0], ", ".join(f"{a} {b:g}" for a, b in r["settings"].items() if a not in tc.SETTINGS[weight])) for r in rs) + " |")
    print("| network 1 | " + " | ".join("{:+.2f}".format(v[0]) for v in network) + " |")
    args.out.with_name(args.out.stem + "_extension.partial").unlink(missing_ok=True)
    return {"args": tc.to_json(args), "speeds": ws.SPEEDS, "chosen": chosen, "mean while moving": mean, "network": network, "scores": rows}


def _score(row):
    """Gains of one real recording, {estimate of the target: {name: gain per second for each network}}. `jobs`: {group: [(name, method, settings)]}."""
    folder, nets, levels, jobs = rr._state
    x, d = rr.load(folder, row)
    masks = [(v * mask_numpy(net, x)).astype(np.float32) for v, net in zip(levels, nets)]
    estimates = {NETWORK: [apply_mask(m, x) for m in masks]}
    for name, method, settings in jobs[row["group"]]:
        estimates[name] = [tc.FILTERS[method](x, m, **settings) for m in ([None] if method in tc.BLIND else masks)]
    clean, out = lambda v: [None if np.isnan(q) else round(float(q), 4) for q in v], {}
    for estimate, memory in rr.MEMORY.items():
        y = early_target(x, d, rr.FS, memory=memory)
        base = si_sdr_windows(x, y, rr.FS)
        out[estimate] = {n: [clean(si_sdr_windows(e, y, rr.FS) - base) for e in es] for n, es in estimates.items()}
    return out


def real(args, jobs, models):
    """The usable recordings of the groups in `jobs`, and their scores."""
    level = {Path(m.replace("\\", "/")).name: v for m, v in zip(*(json.loads(args.levels_from.read_text(encoding="utf-8"))["args"][k] for k in ("model", "levels")))}
    rows = [r for r in rr.usable(json.loads(args.checks.read_text(encoding="utf-8"))["recordings"]) if r["group"] in jobs]
    rows = rows[: args.n_items or None]
    head = json.dumps({"jobs": jobs, "models": [p.name for p in models], "recordings": len(rows)})
    return rows, rr.run(_score, rows, args, (args.data, models, [level[p.name] for p in models], jobs), args.out.with_suffix(".partial"), head)


def test(args):
    chosen = json.loads(args.settings.read_text(encoding="utf-8"))["chosen"]
    if args.test == "realman":
        jobs = {g: [(w, w, chosen[w][ws.SPEEDS.index(v)]) for w in (OWN, NET)] for g, v in rr.SPEED.items()}
        rows, scores = real(args, jobs, args.model)
        return {"args": tc.to_json(args), "settings": chosen, "recordings": [{k: r[k] for k in ("room", "group", "sentences")} for r in rows], "scores": scores}
    here = argparse.Namespace(speech=args.speech, split="test", seed=4, n_rooms=200, measured=args.measured, n_items=args.n_items or 140, model=args.model,
                              levels_from=args.levels_from, jobs=args.jobs, out=args.out)
    gains, rooms = ws.score_all(here, [(w, w, k, chosen[w][k]) for w in (OWN, NET) for k in range(len(ws.SPEEDS))])
    return {"args": tc.to_json(args), "settings": chosen, "room_names": list(ws.measured_rooms(args.measured)), "rooms": rooms.tolist(),
            "items": [{"name": n, "speed": k, "model": m, "gain": [[None if np.isnan(v) else v for v in r] for r in g.tolist()]} for (n, k, m), g in gains.items()]}


def best_of(args):
    """The twelve filters of PLAN.md on the moving recordings of step 2.12, first network."""
    twelve = []
    for weight in (OWN, NET):
        base = {**tc.SETTINGS[weight], "taps": 20}
        twelve += [(f"{OLD[weight]}, forgetting {a}", OLD[weight], {**base, "alpha": a, "after": True}) for a in CONSTANT]
        twelve += [(f"{weight}, Kalman {d:g} dB", weight, {**base, "drift_db": d}) for d in (-55.0, -65.0)]
    rows, scores = real(args, {"slow": twelve, "brisk": twelve}, args.model[:1])
    return {"args": tc.to_json(args), "filters": [n for n, _, _ in twelve], "recordings": [{k: r[k] for k in ("room", "group", "sentences")} for r in rows], "scores": scores}


def groups(realman, realman_old, tau, tau_old, estimate=""):
    """{group: (rooms, {method: gains (recordings, networks, seconds)})}, the new filters next to the scores of step 2.13."""
    key = lambda r: (r["room"], r["group"], tuple(r["sentences"]))
    old = {key(r): s for r, s in zip(realman_old["recordings"], realman_old["scores"])}
    out = {}
    for g, v in rr.SPEED.items():
        mine = [(r, s) for r, s in zip(realman["recordings"], realman["scores"]) if r["group"] == g]
        take = lambda name, of: np.array([of(r, s)[estimate][name] for r, s in mine], dtype=float)
        now, before = lambda r, s: s, lambda r, s: old[key(r)]
        gains = {n: take(n, before) for n in (NETWORK, tc.WPE, tc.DNN_WPE)} | {n: take(n, now) for n in (OWN, NET)}
        same(take(NETWORK, now), gains[NETWORK])
        out[f"RealMAN, {g}"] = np.array([r["room"] for r, _ in mine]), gains
    if tau["rooms"] != tau_old["rooms"]:
        raise SystemExit("the recordings on TAU-SRIR are not those of step 2.13")
    for k in reversed(range(len(ws.SPEEDS))):
        take = lambda r, name: np.stack([np.array(q["gain"], dtype=float) for q in r["items"] if (q["name"], q["speed"]) == (name, k)], axis=1)
        gains = {n: take(tau_old, n) for n in (NETWORK, tc.WPE, tc.DNN_WPE)} | {n: take(tau, n) for n in (OWN, NET)}
        same(take(tau, NETWORK), gains[NETWORK])
        out[f"TAU-SRIR, {ws.SPEEDS[k]:g} m/s"] = np.array(tau["rooms"]), gains
    return out


def same(a, b):
    """The networks have not changed since step 2.13, so neither may their scores."""
    if not np.allclose(a, b, atol=2e-3, equal_nan=True):
        raise SystemExit(f"the networks score differently from step 2.13, by up to {np.nanmax(np.abs(a - b)):.3f} dB")


def compare(a, b, rooms):
    """a minus b in the seconds 11 to 20. Both (recordings, networks, seconds); a filter without a network has one entry instead of four."""
    d = a.mean(axis=1) - b.mean(axis=1)
    per_room = np.nanmean(tc.by_room(d[:, ws.LATE], rooms), axis=1)
    n = max(a.shape[1], b.shape[1])
    each = [np.nanmean(tc.by_room((a[:, min(m, a.shape[1] - 1)] - b[:, min(m, b.shape[1] - 1)])[:, ws.LATE], rooms), axis=1).mean() for m in range(n)]
    return {"late": rr.interval(per_room), "rooms above 0": int(np.sum(per_room > 0)), "rooms": len(per_room), "per room": per_room.tolist(),
            "recordings above 0": float(np.mean(np.nanmean(d[:, ws.LATE], axis=1) > 0)), "per network": [float(v) for v in each],
            "median second": rr.interval([np.nanmedian(d[rooms == r][:, ws.LATE]) for r in np.unique(rooms)])}


def summarise(found):
    out = {}
    for g, (rooms, gains) in found.items():
        out[g] = {"recordings": len(rooms), "rooms": [str(r) for r in np.unique(rooms)], "gain": {n: compare(v, 0 * v, rooms)["late"] for n, v in gains.items()},
                  "network minus": {n: compare(gains[NETWORK], gains[n], rooms) for n in (tc.WPE, tc.DNN_WPE, OWN, NET)},
                  "new minus old": {n: compare(gains[n], gains[OLD[n]], rooms) for n in (OWN, NET)},
                  "seconds more than 5 dB below the input": {n: [int(np.sum(v.mean(axis=1)[:, ws.LATE] < -5)), int(np.sum(np.isfinite(v.mean(axis=1)[:, ws.LATE])))] for n, v in gains.items()}}
    return out


def summarise_best(r, estimate=""):
    """Best of the twelve in every second against the first network, and how often each filter is the best one."""
    out = {}
    for g in ("slow", "brisk"):
        mine = [(q, s[estimate]) for q, s in zip(r["recordings"], r["scores"]) if q["group"] == g]
        rooms = np.array([q["room"] for q, _ in mine])
        filters = np.array([[s[n][0] for n in r["filters"]] for _, s in mine], dtype=float)  # (recordings, filters, seconds)
        network = np.array([s[NETWORK] for _, s in mine], dtype=float)
        scored = np.isfinite(network[:, 0, ws.LATE])
        top = np.where(np.isnan(filters), -np.inf, filters)
        highest = np.where(np.isfinite(top.max(axis=1)), top.max(axis=1), np.nan)[:, None]
        wins = np.bincount(top.argmax(axis=1)[:, ws.LATE][scored], minlength=len(r["filters"])) / scored.sum()
        single = [compare(filters[:, [k]], 0 * network, rooms)["late"] for k in range(len(r["filters"]))]
        out[g] = {"network": compare(network, 0 * network, rooms)["late"], "best of twelve": compare(highest, 0 * highest, rooms)["late"],
                  "network minus best of twelve": compare(network, highest, rooms), "best single filter": [r["filters"][int(np.argmax([s[0] for s in single]))], max(single, key=lambda s: s[0])],
                  "each": dict(zip(r["filters"], single)), "best in": dict(zip(r["filters"], wins.tolist()))}
    return out


def verdict(s):
    """The questions of PLAN.md, step 2.14."""
    lead = lambda g: {n: ws.answer(s[g]["network minus"][n]["late"]) for n in (OWN, NET)}
    with_both = lambda g: (lambda v: v | {"both": ws.both(v.values())})(lead(g))
    first = with_both("RealMAN, brisk")
    return {"1. network ahead of both new filters, RealMAN, brisk": first, "the main result holds against filters made for moving speakers": first["both"] == "confirmed",
            "2. the same on TAU-SRIR at 1.0 m/s": with_both("TAU-SRIR, 1 m/s"), "2. the same on TAU-SRIR at 0.3 m/s": with_both("TAU-SRIR, 0.3 m/s"),
            "3. following the speaker helps, RealMAN, brisk": {n: ws.answer(s["RealMAN, brisk"]["new minus old"][n]["late"]) for n in (OWN, NET)},
            "decides nothing: the same as 1 in the slow recordings": with_both("RealMAN, slow"), "decides nothing: the same as 1 on TAU-SRIR at 0.1 m/s": with_both("TAU-SRIR, 0.1 m/s")}


def show(result):
    cell = lambda c: "{:+.2f} +- {:.2f}".format(*c)
    for data in ("RealMAN", "TAU-SRIR"):
        mine = {g: q for g, q in result["summary"].items() if g.startswith(data)}
        print("\n| SI-SDR gain in dB, seconds 11 to 20 | " + " | ".join(f"{g}, {q['recordings']} in {len(q['rooms'])} rooms" for g, q in mine.items()) + " |\n" + "|---" * (len(mine) + 1) + "|")
        for n in (NETWORK, tc.WPE, OWN, tc.DNN_WPE, NET):
            print(f"| {n} | " + " | ".join(cell(q["gain"][n]) for q in mine.values()) + " |")
        for what in ("network minus", "new minus old"):
            for n in next(iter(mine.values()))[what]:
                print(f"| {what} {n} | " + " | ".join(cell(q[what][n]["late"]) for q in mine.values()) + " |")
                print("|   rooms, recordings above 0; per network; median second | " + " | ".join("{} of {}, {:.0%}; {}; {}".format(
                    c["rooms above 0"], c["rooms"], c["recordings above 0"], " ".join(f"{v:+.2f}" for v in c["per network"]), cell(c["median second"])) for q in mine.values() for c in [q[what][n]]) + " |")
        print("| seconds more than 5 dB below the input | " + " | ".join("; ".join(f"{n} {a} of {b}" for n, (a, b) in q["seconds more than 5 dB below the input"].items()) for q in mine.values()) + " |")
    for g, q in result["best of twelve"].items():
        lead = q["network minus best of twelve"]
        print(f"\nRealMAN, {g}, network 1 {cell(q['network'])}, best of twelve {cell(q['best of twelve'])}, network minus that {cell(lead['late'])} ({lead['rooms above 0']} of {lead['rooms']} rooms); "
              f"best single filter: {q['best single filter'][0]} {cell(q['best single filter'][1])}")
        print("  gain, share of the seconds in which it is the best: " + "; ".join(f"{n} {v[0]:+.2f}, {q['best in'][n]:.0%}" for n, v in q["each"].items()))
    print("\nby the rules:\n  " + "\n  ".join(f"{k}: {v}" for k, v in result["decision"].items()))
    print("target estimated with 0.25 s instead: " + "; ".join(f"network minus {n}, {g} {cell(q['network minus'][n]['late'])}" for g, q in result["summary, window of 0.25 s"].items() for n in (OWN, NET)))


def plot(summary, path, lines=None):
    """Gain of the network, the filters of step 2.13 and the new ones, in real recordings and on TAU-SRIR. `lines`: other methods, (name, label, colour, line, marker, its filling, shift)."""
    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, line, orange, blue = "#191919", "#666666", "#e5e5e5", "#f47230", "#257de0"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "awm", "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False})
    panels = (("Real recordings (RealMAN)", {g: f"RealMAN, {g}" for g in rr.SPEED}, "movement of the loudspeaker"),
              ("Speech through measured impulse responses (TAU-SRIR)", {f"{v:g}": f"TAU-SRIR, {v:g} m/s" for v in ws.SPEEDS}, "speed of the speaker (m/s)"))
    lines = lines or ((NETWORK, "mask network", orange, "-", "o", orange, -0.12), (tc.WPE, "online WPE, constant forgetting", blue, ":", "o", "white", -0.06), (OWN, "tracking WPE (Kalman filter)", blue, "-", "o", blue, 0.0),
                      (tc.DNN_WPE, "DNN-WPE, constant forgetting", blue, ":", "s", "white", 0.06), (NET, "tracking DNN-WPE (Kalman filter)", blue, "-", "s", blue, 0.12))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharey=True, gridspec_kw={"width_ratios": [3, 4]})
    for ax, (title, labels, below) in zip(axes, panels):
        ax.axhline(0, color=ink2, lw=0.8)
        ax.grid(axis="y", color=line, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
        for name, label, colour, style, marker, fill, shift in lines:
            m, h = np.array([summary[g]["gain"][name] for g in labels.values()]).T
            x = np.arange(len(m)) + shift
            ax.vlines(x, m - h, m + h, color=colour, alpha=0.4, lw=1.2)
            ax.plot(x, m, label=label, color=colour, ls=style, marker=marker, lw=1.8 if style == "-" else 1.3, ms=5, mfc=fill, mew=1.3)
        ax.set_xticks(range(len(labels)), list(labels))
        ax.set_xlabel(below)
        ax.set_title(title, loc="left", fontsize=9, color=ink)
    axes[0].set_ylabel("SI-SDR gain over the input,\nseconds 11 to 20 (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, metadata={"Date": None})
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--tune", action="store_true")
    what.add_argument("--test", choices=["realman", "tau"])
    what.add_argument("--best-of", action="store_true")
    what.add_argument("--summarise", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--settings", type=Path, default=RESULTS / "tracking_2_14_settings.json")
    ap.add_argument("--n-items", type=int, default=None, help="fewer recordings, for a trial")
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--measured", type=Path, default=Path("data/measured/tau.npz"))
    ap.add_argument("--data", type=Path, default=Path("data/measured/realman"))
    ap.add_argument("--checks", type=Path, default=RESULTS / "realman_checks_2_12.json")
    ap.add_argument("--model", type=Path, nargs="+", default=[Path(f"runs/crn_2_3{s}.pt") for s in ("", "_seed2", "_seed3", "_seed4")])
    ap.add_argument("--levels-from", type=Path, default=RESULTS / "position_change_2_8_test.json", help="result file with the level factors of the networks")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--figure", type=Path, default=None)
    args = ap.parse_args()
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    if args.summarise:
        files = [json.loads((RESULTS / f).read_text(encoding="utf-8")) for f in ("tracking_2_14_realman.json", "realman_2_13.json", "tracking_2_14_tau.json", "walking_2_13_tau.json")]
        best_file = json.loads((RESULTS / "tracking_2_14_best_of.json").read_text(encoding="utf-8"))
        wider = {g: q for g, q in groups(*files, "0.25 s").items() if g.startswith("RealMAN")}
        result = {"summary": summarise(groups(*files)), "summary, window of 0.25 s": summarise(wider), "best of twelve": summarise_best(best_file)}
        result["decision"] = verdict(result["summary"])
        show(result)
        if args.figure:
            plot(result["summary"], args.figure)
    else:
        result = tune(args) if args.tune else test(args) if args.test else best_of(args)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    args.out.with_suffix(".partial").unlink(missing_ok=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
