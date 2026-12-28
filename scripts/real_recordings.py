"""Network against adaptive filter in real recordings with a moving loudspeaker (step 2.12).

    python scripts/fetch_realman.py                                                             # chooses and fetches the recordings, 0.7 GB
    python scripts/real_recordings.py --check --jobs 5 --out results/realman_checks_2_12.json    # which recordings may be scored; no method is run
    python scripts/real_recordings.py --checks results/realman_checks_2_12.json --jobs 5 --out results/realman_2_12.json    # 2.1 h
    python scripts/real_recordings.py --summarise results/realman_2_12.json                       # tables and decision again, from the stored scores
    python scripts/real_recordings.py --look results/realman_2_12.json                            # what else differs between the groups; decides nothing
    python scripts/real_recordings.py --replot results/walking_2_11.json results/realman_2_12.json --figure results/realman_2_12.svg

A recording is 20 s of sentences of one session, joined without the gaps between them, microphone 0, 16 kHz, high-pass at 100 Hz (`awm.realman`,
scripts/fetch_realman.py). Three groups: the loudspeaker stands, moves slowly (0.05 to 0.15 m/s) or briskly (at least 0.25 m/s). The target, the direct sound
with the first 50 ms after it, is estimated from the published direct sound (`awm.reference`, checked in scripts/check_reference.py).

Networks, filters and their settings are those of steps 2.10 and 2.11, for 0, 0.1 and 0.3 m/s. Nothing is trained or tuned. Every recording has the
same level (RMS of the last 3 s) as there. The rules are in PLAN.md, step 2.12. The scores against a second estimate of the target, with a window of 0.25 s
instead of 0.15 s, are stored too; they decide nothing. Finished recordings are kept in <out>.partial, and the same command goes on from there.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import time_course as tc  # noqa: E402
import walking_speaker as ws  # noqa: E402
from awm.audio import si_sdr_windows  # noqa: E402
from awm.crn_numpy import apply_mask, load_model, mask_numpy  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.realman import FILE_RATE, GROUPS, HOP, read_places, speed, track  # noqa: E402
from awm.reference import early_target, high_pass  # noqa: E402
from check_reference import AT_LEAST, QUIET, checks, passes  # noqa: E402

FS, SECONDS, LATE = ws.FS, ws.SECONDS, ws.LATE
NETWORK, FILTERS = ws.NETWORK, (ws.WPE, ws.DNN_WPE)
SPEED = {"standing": 0.0, "slow": 0.1, "brisk": 0.3}  # m/s: which settings of step 2.10 the filters get
LEVEL, LEVEL_SECONDS = 0.05, 3  # RMS of the last seconds, as in `speech.ReverbSpeechDataset`
SMALLEST = 6  # recordings a room needs in a group
MEMORY = {"": 0.15, "0.25 s": 0.25}  # windows of the estimated target; the first one decides
_state = None


def load(folder, row):
    """(recording, direct sound) of 20 s at 16 kHz."""
    import soundfile as sf

    out = []
    for what in ("ma", "dp"):
        parts = []
        for name in row["sentences"]:
            x, rate = sf.read(folder / what / f"{name}.flac")
            if rate != FILE_RATE or x.ndim != 1:
                raise ValueError(f"{name}: {rate} Hz, {x.ndim} dimensions")
            parts.append(resample_poly(x, 1, FILE_RATE // FS))
        out.append(parts)
    if any(len(a) != len(b) for a, b in zip(*out)):
        raise ValueError(f"{row['sentences']}: recording and direct sound have different lengths")
    x, d = (high_pass(np.concatenate(parts)[: SECONDS * FS], FS) for parts in out)
    if len(x) < SECONDS * FS:
        raise ValueError(f"{row['sentences']}: shorter than {SECONDS} s")
    g = LEVEL / np.sqrt(np.mean(x[-LEVEL_SECONDS * FS :] ** 2))
    return g * x, g * d


def _init(*state):
    global _state
    no_power_throttling()
    folder, models, levels, chosen = state
    _state = folder, [load_model(p) for p in models], levels, chosen


def _check(row):
    return checks(*load(_state[0], row))


def _score(row):
    """{estimate of the target: {method: gain per second for each network}}"""
    folder, nets, levels, chosen = _state
    x, d = load(folder, row)
    masks = [(v * mask_numpy(net, x)).astype(np.float32) for v, net in zip(levels, nets)]
    k = ws.SPEEDS.index(SPEED[row["group"]])
    estimates = {NETWORK: [apply_mask(m, x) for m in masks]}
    for method in FILTERS:
        estimates[method] = [tc.FILTERS[method](x, m, **chosen[method][k]) for m in ([None] if method == ws.WPE else masks)]
    clean, out = lambda v: [None if np.isnan(q) else round(float(q), 4) for q in v], {}
    for name, memory in MEMORY.items():
        y = early_target(x, d, FS, memory=memory)
        base = si_sdr_windows(x, y, FS)
        out[name] = {"input": [clean(base)]} | {m: [clean(si_sdr_windows(e, y, FS) - base) for e in es] for m, es in estimates.items()}
    return out


def run(job, rows, args, state, partial=None, head=""):
    """The results of `job` for all rows, in their order. With `partial`, finished ones are kept in that file."""
    results = {}
    if partial and partial.exists():
        first, *lines = partial.read_text(encoding="utf-8").splitlines()
        if first != head:
            raise SystemExit(f"{partial} belongs to other settings: remove it or choose another --out")
        results = {q["item"]: q["result"] for q in map(json.loads, lines)}
        print(f"{len(results)} recordings found in {partial}")
    elif partial:
        partial.write_text(head + "\n", encoding="utf-8")
    todo, t0 = [i for i in range(len(rows)) if i not in results], time.time()
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=state) as pool:
        for n, (i, result) in enumerate(zip(todo, pool.map(job, [rows[i] for i in todo])), start=1):
            results[i] = result
            if partial:
                with partial.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"item": i, "result": result}) + "\n")
            if n % 20 == 0:
                print(f"{n}/{len(todo)} recordings, {time.time() - t0:.0f} s", flush=True)
    return [results[i] for i in range(len(rows))]


def usable(rows):
    """The rows that passed both checks, from rooms with at least `SMALLEST` of them in the group."""
    kept = [r for r in rows if r["place"] >= AT_LEAST and r["quiet"] <= QUIET]
    count = lambda r: sum(q["room"] == r["room"] and q["group"] == r["group"] for q in kept)
    return [r for r in kept if count(r) >= SMALLEST]


def show_checks(rows):
    kept = usable(rows)
    print("| room | " + " | ".join(f"{g}: chosen, in place, quiet enough, scored" for g in GROUPS) + " | quietest 2 % of the frames (dB) | seconds in place |\n|---|---|---|---|---|---|")
    for room in dict.fromkeys(r["room"] for r in rows):
        mine = [r for r in rows if r["room"] == room]
        cells = [f"{len(q)}, {sum(passes(r['place'], r['quiet'])[0] for r in q)}, {sum(passes(r['place'], r['quiet'])[1] for r in q)}, "
                 f"{sum(r['room'] == room and r['group'] == g for r in kept)}" if q else "-" for g in GROUPS for q in [[r for r in mine if r["group"] == g]]]
        print(f"| {room} | " + " | ".join(cells) + f" | {np.median([r['quiet'] for r in mine]):.0f} | " + ", ".join(f"{np.mean([r['place'] for r in mine if r['group'] == g]):.0%}" if any(r["group"] == g for r in mine) else "-" for g in GROUPS) + " |")
    print("scored: " + ", ".join(f"{g} {sum(r['group'] == g for r in kept)} of {sum(r['group'] == g for r in rows)} in {len({r['room'] for r in kept if r['group'] == g})} rooms" for g in GROUPS))


def interval(values):
    """Mean over rooms with the 95 % half width of the t distribution."""
    m, h = tc.interval(np.asarray(values, dtype=float)[:, None], True)
    return [float(m[0]), float(h[0])]


def summarise(rows, scores, estimate=""):
    """Gains and leads for each group, and how the lead differs between the groups, paired over the rooms they share."""
    names, out = (NETWORK, *FILTERS), {"groups": {}, "lead differs": {}}
    room_lead = {}
    for g in GROUPS:
        mine = [k for k, r in enumerate(rows) if r["group"] == g]
        if not mine:
            continue
        rooms = np.array([rows[k]["room"] for k in mine])
        order = np.unique(rooms).tolist()
        each = {n: np.array([scores[k][estimate][n] for k in mine], dtype=float) for n in ("input", *names)}  # (recording, network, second)
        mean = {n: v.mean(axis=1) for n, v in each.items()}
        per_room = lambda v: np.nanmean(tc.by_room(v[:, LATE], rooms), axis=1)
        q = {"rooms": order, "recordings": len(mine), "input": interval(per_room(mean["input"])), "input per room": per_room(mean["input"]).tolist(),
             "gain": {n: {"late": interval(per_room(mean[n])), "first two": interval(np.nanmean(tc.by_room(mean[n][:, ws.FIRST_TWO], rooms), axis=1)),
                          "per room": per_room(mean[n]).tolist(), "by second": tc.curve(mean[n], rooms, True)} for n in names}, "lead": {}}
        for n in FILTERS:
            lead = mean[NETWORK] - mean[n]
            room_lead[g, n] = dict(zip(order, per_room(lead)))
            q["lead"][n] = {"late": interval(per_room(lead)), "per room": per_room(lead).tolist(), "rooms above 0": int(np.sum(per_room(lead) > 0)),
                            "recordings above 0": float(np.mean(np.nanmean(lead[:, LATE], axis=1) > 0)),
                            "median second": interval([np.nanmedian(lead[rooms == r][:, LATE]) for r in order]),
                            "per network": [float(np.mean(per_room(each[NETWORK][:, m] - each[n][:, m if n == ws.DNN_WPE else 0]))) for m in range(each[NETWORK].shape[1])]}
        out["groups"][g] = q
    for a, b in (("brisk", "standing"), ("brisk", "slow"), ("slow", "standing")):
        for n in FILTERS:
            shared = [r for r in room_lead.get((a, n), {}) if r in room_lead.get((b, n), {})]
            if len(shared) > 1:
                d = [room_lead[a, n][r] - room_lead[b, n][r] for r in shared]
                out["lead differs"].setdefault(f"{a} minus {b}", {})[n] = {"late": interval(d), "rooms": len(shared), "rooms above 0": int(np.sum(np.array(d) > 0))}
    return out


def look(rows, scores, moves):
    """Looked at after scoring, decides nothing: what else differs between the groups (paired over the rooms they share), how often a method fails and how
    steadily the loudspeaker moves. `moves`: the speeds in the seconds 6 to 20 of every recording that is not a standing one."""
    late = lambda n: np.array([np.nanmean(np.mean(np.array(s[""][n], dtype=float), axis=0)[LATE]) for s in scores])
    values = {"quietest frames (dB)": np.array([r["quiet"] for r in rows]), "distance (m)": np.array([r["distance"] for r in rows]),
              "input": late("input")} | {f"{n}, gain": late(n) for n in (NETWORK, *FILTERS)}
    mine = lambda room, g: [k for k, r in enumerate(rows) if r["room"] == room and r["group"] == g]
    out = {"differs": {}, "seconds more than 5 dB below the input": {}, "movement": {}}
    for a, b in (("brisk", "standing"), ("slow", "standing"), ("brisk", "slow")):
        shared = [room for room in dict.fromkeys(r["room"] for r in rows) if mine(room, a) and mine(room, b)]
        if len(shared) > 1:
            out["differs"][f"{a} minus {b}"] = {n: interval([v[mine(room, a)].mean() - v[mine(room, b)].mean() for room in shared]) for n, v in values.items()}
    for n in (NETWORK, *FILTERS):
        v = np.array([np.mean(np.array(s[""][n], dtype=float), axis=0)[LATE] for s in scores])
        out["seconds more than 5 dB below the input"][n] = [int(np.sum(v < -5)), int(np.sum(np.isfinite(v)))]
    for g in ("slow", "brisk"):
        v = [m for r, m in zip(rows, moves) if r["group"] == g]
        if v:
            out["movement"][g] = {"mean speed": float(np.mean([m.mean() for m in v])), "share of the time below 0.03 m/s": float(np.mean([np.mean(m < 0.03) for m in v]))}
    return out


def show_look(q):
    for pair, d in q["differs"].items():
        print(f"{pair}: " + "; ".join(f"{n} {m:+.2f} +- {h:.2f}" for n, (m, h) in d.items()))
    print("seconds more than 5 dB below the input: " + "; ".join(f"{n} {a} of {b}" for n, (a, b) in q["seconds more than 5 dB below the input"].items()))
    print("movement: " + "; ".join(f"{g} " + ", ".join(f"{k} {v:.2f}" for k, v in m.items()) for g, m in q["movement"].items()))


def speeds(folder, rows, settled=5.0):
    """m/s every HOP s over the seconds 6 to 20 of the recordings (gaps between the sentences included), None for the standing ones."""
    lists = [s for part in ("train", "val", "test") for s in read_places((folder / f"{part}_moving_source_location.csv").read_text(encoding="utf-8"), part)]
    named, out = {s.name: s for s in lists}, []
    for r in rows:
        v = None if r["group"] == "standing" else speed(track([named[n] for n in r["sentences"]]))
        out.append(None if v is None else v[int(settled / HOP) : int(SECONDS / HOP)])
    return out


def verdict(s):
    """The questions of PLAN.md, step 2.12."""
    lead = lambda g, sign: {n: ws.answer(s["groups"][g]["lead"][n]["late"], sign) for n in FILTERS}
    differs = lambda pair: {n: ws.answer(s["lead differs"][pair][n]["late"]) for n in FILTERS}
    out = {"1. walking shifts the balance towards the network": differs("brisk minus standing"), "2. network ahead in the brisk recordings": lead("brisk", 1),
           "3. filters ahead in the standing ones": lead("standing", -1)}
    out = {k: v | {"both": ws.both(v.values())} for k, v in out.items()}
    first, second = (v["both"] for v in list(out.values())[:2])
    out["step 2.11 holds in real recordings"] = first == second == "confirmed"
    for name, pair in (("brisk against slow", "brisk minus slow"),):
        if pair in s["lead differs"]:
            out[f"decides nothing: {name}"] = differs(pair)
    if "slow" in s["groups"]:
        out["decides nothing: network ahead in the slow ones"] = lead("slow", 1)
    return out


def show(s):
    cell = lambda c: "{:+.2f} +- {:.2f}".format(*c)
    groups = s["groups"]
    print("SI-SDR in dB, seconds 11 to 20 (1 and 2)\n| | " + " | ".join(f"{g}, {q['recordings']} recordings, {len(q['rooms'])} rooms" for g, q in groups.items()) + " |\n" + "|---" * (1 + len(groups)) + "|")
    print("| input | " + " | ".join(cell(q["input"]) for q in groups.values()) + " |")
    for n in (NETWORK, *FILTERS):
        print(f"| {n}, gain | " + " | ".join(f"{cell(q['gain'][n]['late'])} ({cell(q['gain'][n]['first two'])})" for q in groups.values()) + " |")
    for n in FILTERS:
        print(f"| network minus {n} | " + " | ".join(cell(q["lead"][n]["late"]) for q in groups.values()) + " |")
        print("|   rooms above 0, recordings above 0; per network; median second | " + " | ".join(
            f"{q['lead'][n]['rooms above 0']}, {q['lead'][n]['recordings above 0']:.0%}; " + " ".join(f"{v:+.2f}" for v in q["lead"][n]["per network"]) + f"; {cell(q['lead'][n]['median second'])}"
            for q in groups.values()) + " |")
    for pair, v in s["lead differs"].items():
        print(f"lead {pair}: " + "; ".join(f"{n} {cell(d['late'])} ({d['rooms above 0']} of {d['rooms']} rooms above 0)" for n, d in v.items()))
    for g, q in groups.items():
        print(f"{g}, network minus {' and '.join(FILTERS)} by room (input): " + "; ".join(
            f"{r} " + " ".join(f"{q['lead'][n]['per room'][k]:+.1f}" for n in FILTERS) + f" ({q['input per room'][k]:+.1f})" for k, r in enumerate(q["rooms"])))


def plot(measured, real, path):
    """Gain in the seconds 11 to 20: speech through measured impulse responses (step 2.11) and real recordings."""
    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, grid, orange, blue = "#191919", "#666666", "#e5e5e5", "#f47230", "#257de0"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "awm", "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    groups = real["summary"]["groups"]
    speeds = [ws.SPEEDS.index(v) for v in SPEED.values()]
    of = lambda g: [r["speed"] for r in real["recordings"] if r["group"] == g]
    span = {g: "0 m/s" if g == "standing" else f"{min(of(g)):.2f} to {max(of(g)):.2f} m/s" for g in groups}
    panels = ((f"Speech through measured\nimpulse responses, {len(set(measured['rooms']))} rooms", [f"{ws.SPEEDS[k]:g} m/s" for k in speeds],
               {n: [measured["summary"]["gain"][n][k]["late"] for k in speeds] for n in (NETWORK, *FILTERS)}),
              ("Real recordings of a\nmoving loudspeaker", [f"{g}\n{span[g]}\n{len(q['rooms'])} rooms" for g, q in groups.items()],
               {n: [q["gain"][n]["late"] for q in groups.values()] for n in (NETWORK, *FILTERS)}))
    for ax, (title, labels, values) in zip(axes, panels):
        ax.axhline(0, color=ink2, lw=0.8)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
        for (name, label, colour, style, marker, shift) in ((NETWORK, "mask network", orange, "-", "o", -0.06), (ws.WPE, "online WPE", blue, "-", "o", 0.0), (ws.DNN_WPE, "DNN-WPE", blue, "--", "s", 0.06)):
            m, h = np.array(values[name]).T
            x = np.arange(len(m)) + shift
            ax.vlines(x, m - h, m + h, color=colour, alpha=0.4, lw=1.2)
            ax.plot(x, m, label=label, color=colour, ls=style, marker=marker, lw=1.8, ms=5, mfc=colour if style == "-" else "white", mew=1.3)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_title(title, loc="left", fontsize=9, color=ink)
    axes[0].set_ylabel("SI-SDR gain over the input,\nseconds 11 to 20 (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, metadata={"Date": None})
    print(f"wrote {path}")


def finish(result):
    """Summary and decision from the stored scores, printed."""
    result["summary"] = summarise(result["recordings"], result["scores"])
    result["summary, window of 0.25 s"] = summarise(result["recordings"], result["scores"], "0.25 s")
    result["decision"] = verdict(result["summary"])
    show(result["summary"])
    print("by the rules: " + "\n  ".join(f"{k}: {v}" for k, v in result["decision"].items()))
    other = result["summary, window of 0.25 s"]
    print("target estimated with 0.25 s instead: " + "; ".join(f"network minus {n} {g} {q['lead'][n]['late'][0]:+.2f}" for g, q in other["groups"].items() for n in FILTERS))
    print(f"  the rules would say: {[v['both'] if isinstance(v, dict) and 'both' in v else v for v in verdict(other).values()]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/measured/realman"))
    ap.add_argument("--choice", type=Path, default=Path("results/realman_choice_2_12.json"))
    ap.add_argument("--check", action="store_true", help="only check the recordings")
    ap.add_argument("--checks", type=Path, default=None, help="result of --check")
    ap.add_argument("--model", type=Path, nargs="+", default=[Path(f"runs/crn_2_3{s}.pt") for s in ("", "_seed2", "_seed3", "_seed4")])
    ap.add_argument("--levels-from", type=Path, default=Path("results/position_change_2_8_test.json"), help="result file with the level factors of the networks")
    ap.add_argument("--settings", type=Path, default=Path("results/walking_2_10_settings.json"))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summarise", type=Path, default=None)
    ap.add_argument("--look", type=Path, default=None, help="result file: what else differs between the groups; needs the lists of places in --data")
    ap.add_argument("--replot", type=Path, nargs=2, default=None, help="results of steps 2.11 and 2.12")
    ap.add_argument("--figure", type=Path, default=None)
    args = ap.parse_args()
    if args.replot:
        return plot(*(json.loads(p.read_text(encoding="utf-8")) for p in args.replot), args.figure)
    if args.summarise:
        result = json.loads(args.summarise.read_text(encoding="utf-8"))
        finish(result)
        args.summarise.write_text(json.dumps(result), encoding="utf-8")
        return
    if args.look:
        result = json.loads(args.look.read_text(encoding="utf-8"))
        result["looked at afterwards"] = look(result["recordings"], result["scores"], speeds(args.data, result["recordings"]))
        show_look(result["looked at afterwards"])
        args.look.write_text(json.dumps(result), encoding="utf-8")
        return
    if not args.out or not (args.check or args.checks):
        ap.error("needs --out, and --check or --checks")
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    if args.check:
        rows = json.loads(args.choice.read_text(encoding="utf-8"))["recordings"]
        for r, (place, quiet) in zip(rows, run(_check, rows, args, (args.data, [], [], {}))):
            r["place"], r["quiet"] = round(place, 3), round(quiet, 2)
        show_checks(rows)
        args.out.write_text(json.dumps({"in place in at least": AT_LEAST, "quietest frames at most (dB)": QUIET, "at least per room and group": SMALLEST, "recordings": rows}, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")
        return
    stored = json.loads(args.levels_from.read_text(encoding="utf-8"))["args"]
    level = {Path(m.replace("\\", "/")).name: v for m, v in zip(stored["model"], stored["levels"])}
    chosen = json.loads(args.settings.read_text(encoding="utf-8"))["chosen"]
    rows = usable(json.loads(args.checks.read_text(encoding="utf-8"))["recordings"])
    settings = {k: v for k, v in tc.to_json(args).items() if k != "jobs"}
    partial = args.out.with_suffix(".partial")
    scores = run(_score, rows, args, (args.data, args.model, [level[p.name] for p in args.model], chosen), partial, json.dumps(settings))
    result = {"args": tc.to_json(args), "settings": chosen, "recordings": rows, "scores": scores}
    finish(result)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    partial.unlink()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
