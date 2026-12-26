"""Network against adaptive filter when the speaker walks (step 2.10).

    python scripts/walking_speaker.py --tune --split val --jobs 5 --out results/walking_2_10_settings.json
    python scripts/walking_speaker.py --settings results/walking_2_10_settings.json --split val --n-items 40 --jobs 5 --out results/walking_2_10_val.json
    python scripts/walking_speaker.py --settings results/walking_2_10_settings.json --seed 3 --n-rooms 400 --jobs 5 --out results/walking_2_10_test.json
    python scripts/walking_speaker.py --summarise results/walking_2_10_test.json   # tables and decision again, from the stored scores
    python scripts/walking_speaker.py --replot results/walking_2_10_test.json --figure results/walking_2_10.svg

Every item is 20 s of running speech of one speaker in one simulated room (`awm.walking`). The speaker goes back and forth on a random path of
2 m at 0, 0.1, 0.3 or 1.0 m/s; speech, room, path, start and noise are the same for the four speeds. The room is that of
`scripts/generate_rirs.py` with the same --seed and --n-rooms, the microphone is where its source was.

Scored is the SI-SDR gain over the input in windows of 1 s. The rules in PLAN.md, step 2.10, look at the seconds 11 to 20. The settings of the filters
are chosen for each speed separately (--tune), which no device could do: an upper limit for the filters. "Online WPE set for
standing" keeps the setting chosen for 0 m/s at every speed.

Networks (in numpy, `awm.crn_numpy`) and filters run in --jobs processes. The factors that bring the networks to the level of the target are
those of step 2.8. The finished items are kept in <out>.partial, and the same command goes on from there after an interruption.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import time_course as tc  # noqa: E402
from awm import kernels  # noqa: E402
from awm.audio import si_sdr_windows  # noqa: E402
from awm.crn_numpy import apply_mask, load_model, mask_numpy  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.rooms import sample_room_spec  # noqa: E402
from awm.speech import ReverbSpeechDataset, RirSet, list_librispeech, split_by_speaker  # noqa: E402
from awm.walking import WalkingRoom, along_path, sample_path  # noqa: E402
from position_change import paired  # noqa: E402

NETWORK, WPE, DNN_WPE = tc.NETWORK, tc.WPE, tc.DNN_WPE
STANDING_WPE = "online WPE set for standing"
SPEEDS = (0.0, 0.1, 0.3, 1.0)  # m/s
SECONDS, FS, RIR_SECONDS, LENGTH = 20, 16000, 1.2, 2.0
LATE, FIRST_TWO, MARGIN = slice(10, 20), slice(0, 2), 0.2
FORGETTING, TAPS = (0.9999, 0.999, 0.995, 0.99, 0.98, 0.95), (40, 20, 10)
_state = None


def rooms_of(seed, n_rooms, split):
    """(index, RoomSpec) of the rooms that `scripts/generate_rirs.py` draws for this split."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_rooms)
    a, b = int(0.8 * n_rooms), int(0.9 * n_rooms)
    wanted = set(order[a:b] if split == "val" else order[b:])
    return [(i, spec) for i, spec in enumerate(sample_room_spec(rng, n_mics=4, fs=FS) for _ in range(n_rooms)) if i in wanted]


class Walkers:
    """The recordings: item i is in room i modulo the number of rooms."""

    def __init__(self, speech, split, seed, n_rooms, n_items):
        self.rooms, self.seed = rooms_of(seed, n_rooms, split), seed
        nothing = RirSet(rirs=np.zeros((1, int(RIR_SECONDS * FS)), dtype=np.float32), rt60=np.array([0.5]), room=np.array([0]), fs=FS)
        self.speech = ReverbSpeechDataset(split_by_speaker(list_librispeech(speech))[split], nothing, n_items=n_items, seed=seed, f_hi=None)
        self.engine = "cpu" if kernels.available("cpu") else "numpy"

    def room(self, i):
        return self.rooms[i % len(self.rooms)]

    def __call__(self, i):
        """[(reverberant, target) at each of SPEEDS], 20 s each."""
        _, spec = self.room(i)
        rng, before = np.random.default_rng([self.seed, i, 2]), RIR_SECONDS
        path = sample_path(rng, spec.room, spec.source, LENGTH)
        start, forward = rng.uniform(0, LENGTH), bool(rng.integers(2))
        room = WalkingRoom(spec.room, spec.source, path, np.random.default_rng([self.seed, i, 3]), duration=RIR_SECONDS, engine=self.engine)
        n = int(round((SECONDS + before) * FS))
        speech = self.speech._speech(i, SECONDS + before - self.speech.crop / FS)[0][-n:]
        t = np.arange(n) / FS - before
        out = []
        for x, y in room.talk(speech, [along_path(t, v, start, forward, LENGTH) for v in SPEEDS]):
            g = self.speech.level / (np.sqrt(np.mean(x[-self.speech.crop :] ** 2)) + 1e-12)
            out.append((g * x[-SECONDS * FS :], g * y[-SECONDS * FS :]))
        return out


def _init(args, jobs, levels):
    global _state
    no_power_throttling()
    _state = Walkers(args.speech, args.split, args.seed, args.n_rooms, args.n_items), [load_model(p) for p in args.model], levels, jobs


def _score(i):
    """Gains of item i: [name, speed index, model, 20 values]. `jobs` lists (name, method, speed index, settings)."""
    walkers, nets, levels, jobs = _state
    out = []
    for k, (x, y) in enumerate(walkers(i)):
        base = si_sdr_windows(x, y, FS)
        masks = [(v * mask_numpy(net, x)).astype(np.float32) for v, net in zip(levels, nets)]
        gain = lambda estimate: [None if np.isnan(v) else round(float(v), 4) for v in si_sdr_windows(estimate, y, FS) - base]
        for m, mask in enumerate(masks):
            out.append([NETWORK, k, m, gain(apply_mask(mask, x))])
        out.append(["input", k, 0, [None if np.isnan(v) else round(float(v), 4) for v in base]])
        for name, method, speed, settings in jobs:
            if speed == k:
                for m, mask in enumerate([None] if method == WPE else masks):
                    out.append([name, k, m, gain(tc.FILTERS[method](x, mask, **settings))])
    return out


def score_all(args, jobs):
    """{(name, speed index, model): gains (items, 20)} and the room of every item."""
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    no_power_throttling()
    stored = json.loads(args.levels_from.read_text(encoding="utf-8"))["args"]
    level = {Path(m.replace("\\", "/")).name: v for m, v in zip(stored["model"], stored["levels"])}
    levels = [level[p.name] for p in args.model]
    partial = args.out.with_suffix(".partial")
    head = json.dumps({"args": {k: v for k, v in tc.to_json(args).items() if k != "jobs"}, "jobs": jobs})
    results = {}
    if partial.exists():
        first, *lines = partial.read_text(encoding="utf-8").splitlines()
        if first != head:
            raise SystemExit(f"{partial} belongs to other settings: remove it or choose another --out")
        results = {row["item"]: row["gains"] for row in map(json.loads, lines)}
        print(f"{len(results)} items found in {partial}")
    else:
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(head + "\n", encoding="utf-8")
    todo, waiting, t0, done = [i for i in range(args.n_items) if i not in results], deque(), time.time(), 0
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args, jobs, levels)) as pool, partial.open("a", encoding="utf-8") as f:
        waiting.extend((i, pool.submit(_score, i)) for i in todo)
        while waiting:
            i, job = waiting.popleft()
            results[i] = job.result()
            f.write(json.dumps({"item": i, "gains": results[i]}) + "\n")
            f.flush()
            done += 1
            if done % 10 == 0:
                print(f"{done}/{len(todo)} items, {time.time() - t0:.0f} s", flush=True)
    rooms = [i for i, _ in rooms_of(args.seed, args.n_rooms, args.split)]
    gains = {}
    for i in range(args.n_items):
        for name, k, m, g in results[i]:
            gains.setdefault((name, k, m), []).append(g)
    return {key: np.array(g, dtype=float) for key, g in gains.items()}, np.array([rooms[i % len(rooms)] for i in range(args.n_items)])


def tune(args):
    """Every setting at every speed with the first network; the best mean over the seconds 11 to 20 wins. --add-to keeps the scores of an
    earlier, smaller grid."""
    options = [(method, {**tc.SETTINGS[method], "taps": taps, "alpha": alpha}) for method in (WPE, DNN_WPE) for taps in args.taps for alpha in args.forgetting]
    before = json.loads(args.add_to.read_text(encoding="utf-8")) if args.add_to else {"scores": []}
    known = {json.dumps([r["method"], r["speed"], r["settings"]], sort_keys=True) for r in before["scores"]}
    jobs = [(json.dumps(s), method, k, s) for method, s in options for k, v in enumerate(SPEEDS)
            if json.dumps([method, v, s], sort_keys=True) not in known]
    gains, rooms = score_all(args, jobs)
    late = lambda g: paired(g, 0 * g, rooms, LATE)
    rows = before["scores"] + [{"method": method, "speed": SPEEDS[k], "settings": s, "late": late(gains[name, k, 0]),
                                "by_second": tc.curve(gains[name, k, 0], rooms)["mean"]} for name, method, k, s in jobs]
    chosen = {}
    for method in (WPE, DNN_WPE):
        chosen[method] = []
        for v in SPEEDS:
            mine = sorted((r for r in rows if r["method"] == method and r["speed"] == v), key=lambda r: -r["late"][0])
            chosen[method].append(mine[0]["settings"])
            print(f"{method} at {v} m/s, seconds 11 to 20: " + "; ".join("{} taps {}: {:+.2f}".format(r["settings"]["taps"], r["settings"]["alpha"], r["late"][0]) for r in mine))
    network = [late(gains[NETWORK, k, 0]) for k in range(len(SPEEDS))]
    print("network 1 at the same speeds: " + " ".join("{:+.2f} +- {:.2f}".format(*v) for v in network))
    return {"args": tc.to_json(args), "speeds": SPEEDS, "chosen": chosen, "network": network, "scores": rows}


def summarise(gains, rooms):
    """Mean gains and paired differences per speed, over the networks and then over the rooms."""
    mean, per_model = {}, {}
    for (name, k, m), g in gains.items():
        per_model.setdefault((name, k), []).append(g)
    for key, g in per_model.items():
        mean[key] = np.mean(g, axis=0)
    names = [n for n in (NETWORK, WPE, DNN_WPE, STANDING_WPE) if (n, 0) in mean]
    spans = {"late": LATE, "first two": FIRST_TWO}
    speeds = range(len(SPEEDS))
    diff = lambda a, b: {**tc.curve(a - b, rooms), **{s: paired(a, b, rooms, span) for s, span in spans.items()}}
    by_room = lambda a, b: np.nanmean(tc.by_room((a - b)[:, LATE], rooms), axis=1)
    # looked at after the test: single seconds, mostly pauses in the speech, in which a filter is far worse than the input
    floored = lambda a, b: paired(np.maximum(a, -5), np.maximum(b, -5), rooms, LATE)

    def median(a, b):
        m = np.array([np.nanmedian((a - b)[rooms == r][:, LATE]) for r in np.unique(rooms)])
        return [float(v[0]) for v in tc.interval(m[:, None])]

    return {
        "speeds": SPEEDS,
        "input": [paired(mean["input", k], 0 * mean["input", k], rooms, LATE) for k in speeds],
        "gain": {n: [diff(mean[n, k], 0 * mean[n, k]) for k in speeds] for n in names},
        "network minus": {n: [{**diff(mean[NETWORK, k], mean[n, k]), "rooms above 0": int(np.sum(by_room(mean[NETWORK, k], mean[n, k]) > 0)),
                               "floored": floored(mean[NETWORK, k], mean[n, k]), "median": median(mean[NETWORK, k], mean[n, k]),
                               "per network": [paired(a, b, rooms, LATE)[0] for a, b in zip(per_model[NETWORK, k], per_model[n, k] * 4)]}
                              for k in speeds] for n in names[1:]},
        "walking minus standing": {n: [diff(mean[n, k], mean[n, 0]) for k in speeds[1:]] for n in names},
        "scored_windows": float(np.mean(~np.isnan(mean[NETWORK, 0]))),
        "windows_below_-5_dB": {n: [[int(np.sum(mean[n, k] < -5)), float(np.nanmin(mean[n, k]))] for k in speeds] for n in names},
        "n_rooms": len(np.unique(rooms)),
    }


def verdict(s):
    """The three rules of PLAN.md, step 2.10."""
    above = lambda d: bool(d[0] >= MARGIN and d[0] - d[1] > 0)
    below = lambda d: bool(d[0] <= -MARGIN and d[0] + d[1] < 0)
    leads = [all(above(s["network minus"][n][k]["late"]) for n in (WPE, DNN_WPE)) for k in range(len(SPEEDS))]
    behind = [any(below(s["network minus"][n][k]["late"]) for n in (WPE, DNN_WPE)) for k in range(len(SPEEDS))]
    first = next((SPEEDS[k] for k in range(len(SPEEDS)) if all(leads[k:])), None)
    return {"at walking pace the network is the better choice": leads[-1], "from which speed on": first,
            "a filter is ahead at": [v for v, b in zip(SPEEDS, behind) if b],
            "walking harms the network": below(s["walking minus standing"][NETWORK][-1]["late"])}


def show(s):
    cell = lambda c: "{:+.2f} +- {:.2f}".format(*c)
    print(f"SI-SDR gain in dB, seconds 11 to 20 (1 and 2), {s['n_rooms']} rooms\n| m/s | " + " | ".join(map(str, SPEEDS)) + " |\n|---|---|---|---|---|")
    print("| input SI-SDR | " + " | ".join(cell(c) for c in s["input"]) + " |")
    row = lambda name, cs: print(f"| {name} | " + " | ".join(f"{cell(c['late'])} ({cell(c['first two'])})" for c in cs) + " |")
    for n, cs in s["gain"].items():
        row(n, cs)
    for n, cs in s["network minus"].items():
        row("network minus " + n, cs)
        print("|   rooms above 0; per network | " + " | ".join(f"{c['rooms above 0']}; " + " ".join(f"{v:+.2f}" for v in c["per network"]) for c in cs) + " |")
        print("|   gains floored at -5 dB; median second of a room | " + " | ".join(f"{cell(c['floored'])}; {cell(c['median'])}" for c in cs) + " |")
    for n, cs in s["walking minus standing"].items():
        print(f"| {n}, walking minus standing | | " + " | ".join(cell(c["late"]) for c in cs) + " |")
    print("gain by second at the fastest speed:")
    for n, cs in s["gain"].items():
        print(f"  {n}: " + " ".join(f"{v:+.2f}" for v in cs[-1]["mean"]))
    print("windows below -5 dB, and the worst: " + "; ".join(f"{n} " + ", ".join(f"{a} ({b:+.1f})" for a, b in v) for n, v in s["windows_below_-5_dB"].items()))
    print("by the rules: " + "; ".join(f"{k}: {v}" for k, v in verdict(s).items()))


def plot(result, path):
    """Left: the gain in the seconds 11 to 20 at each speed. Right: second by second at the fastest."""
    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, grid, orange, blue, grey = "#191919", "#666666", "#e5e5e5", "#f47230", "#257de0", "#8a8a8a"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "awm",
                         "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.spines.top": False, "axes.spines.right": False})
    lines = [(NETWORK, "mask network", orange, "-", "o", -0.09), (WPE, "online WPE", blue, "-", "o", -0.03),
             (DNN_WPE, "DNN-WPE", blue, "--", "s", 0.03), (STANDING_WPE, "online WPE, set for a standing speaker", grey, ":", "D", 0.09)]
    s = result["summary"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True, gridspec_kw={"width_ratios": [2, 3]})
    for ax in (left, right):
        ax.axhline(0, color=ink2, lw=0.8)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    for name, label, colour, style, marker, shift in lines:
        look = {"color": colour, "ls": style, "marker": marker, "lw": 1.8, "ms": 5, "mfc": colour if style == "-" else "white", "mew": 1.3}
        cs = s["gain"][name]
        x, m, h = np.arange(len(SPEEDS)) + shift, np.array([c["late"][0] for c in cs]), np.array([c["late"][1] for c in cs])
        left.vlines(x, m - h, m + h, color=colour, alpha=0.4, lw=1.2)
        left.plot(x, m, label=label, **look)
        x, m, h = np.arange(SECONDS) + 1 + 2 * shift, np.array(cs[-1]["mean"]), np.array(cs[-1]["half"])
        right.vlines(x, m - h, m + h, color=colour, alpha=0.4, lw=1.2)
        right.plot(x, m, **look)
    left.set_xticks(range(len(SPEEDS)), [f"{v:g}" for v in SPEEDS])
    left.set_xlabel("speed of the speaker (m/s)")
    left.set_ylabel("SI-SDR gain over the input (dB)")
    left.set_title("seconds 11 to 20", loc="left", fontsize=9, color=ink)
    right.set_xticks([1, 5, 10, 15, 20])
    right.set_xlabel("second of the recording")
    right.set_title(f"second by second at {SPEEDS[-1]:g} m/s", loc="left", fontsize=9, color=ink)
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None})
    print(f"wrote {path}")


def stored(path):
    r = json.loads(path.read_text(encoding="utf-8"))
    return r, {(q["name"], q["speed"], q["model"]): np.array(q["gain"], dtype=float) for q in r["items"]}, np.array(r["rooms"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--seed", type=int, default=0, help="of the rooms, paths, speech and noise")
    ap.add_argument("--n-rooms", type=int, default=200, help="rooms drawn before the split, as in generate_rirs.py")
    ap.add_argument("--n-items", type=int, default=None, help="default 40 for --tune, else 200")
    ap.add_argument("--model", type=Path, nargs="+", default=[Path(f"runs/crn_2_3{s}.pt") for s in ("", "_seed2", "_seed3", "_seed4")])
    ap.add_argument("--levels-from", type=Path, default=Path("results/position_change_2_8_test.json"), help="result file with the level factors of the networks")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--tune", action="store_true", help="choose the settings of the filters, validation rooms and first network only")
    ap.add_argument("--forgetting", type=float, nargs="+", default=list(FORGETTING))
    ap.add_argument("--taps", type=int, nargs="+", default=list(TAPS))
    ap.add_argument("--add-to", type=Path, default=None, help="--tune: result of a smaller grid that goes on being used")
    ap.add_argument("--settings", type=Path, default=None, help="result of --tune")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summarise", type=Path, default=None)
    ap.add_argument("--replot", type=Path, default=None)
    ap.add_argument("--figure", type=Path, default=None)
    args = ap.parse_args()
    if args.replot:
        return plot(json.loads(args.replot.read_text(encoding="utf-8")), args.figure)
    if args.summarise:
        r, gains, rooms = stored(args.summarise)
        r["summary"] = summarise(gains, rooms)
        r["decision"] = verdict(r["summary"])
        show(r["summary"])
        args.summarise.write_text(json.dumps(r), encoding="utf-8")
        return
    args.n_items = args.n_items or (40 if args.tune else 200)
    if not args.out:
        ap.error("needs --out")
    if args.tune:
        if args.split != "val":
            ap.error("settings are chosen on the validation rooms only")
        args.model = args.model[:1]
        result = tune(args)
    else:
        if not args.settings:
            ap.error("needs --settings from the validation rooms")
        if args.split == "test" and args.seed in (0, 1, 2):
            ap.error("the test needs rooms that nothing was scored on: --seed 3")
        chosen = json.loads(args.settings.read_text(encoding="utf-8"))["chosen"]
        jobs = [(method, method, k, chosen[method][k]) for method in (WPE, DNN_WPE) for k in range(len(SPEEDS))]
        jobs += [(STANDING_WPE, WPE, k, chosen[WPE][0]) for k in range(len(SPEEDS))]
        gains, rooms = score_all(args, jobs)
        summary = summarise(gains, rooms)
        show(summary)
        result = {"args": tc.to_json(args), "settings": chosen, "summary": summary, "decision": verdict(summary), "rooms": rooms.tolist(),
                  "items": [{"name": n, "speed": k, "model": m, "gain": [[None if np.isnan(v) else v for v in r] for r in g.tolist()]}
                            for (n, k, m), g in gains.items()]}
    args.out.write_text(json.dumps(result), encoding="utf-8")
    args.out.with_suffix(".partial").unlink()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
