"""How much the results of the mask models depend on the training seed (rule fixed in PLAN.md, step 2.2).

    python scripts/summarise_seeds.py results/seeds_2_3_*.json --out results/seeds_summary.json

Reads result files of eval_dereverb.py that score several trainings of the same model. For every file: the SI-SDR gain of each training
and its paired difference to each WPE, as means over rooms with 95 % intervals; then mean and standard deviation
over the trainings; then the same two numbers after averaging every item over the trainings, with the interval over rooms. That
last interval does not contain the spread over trainings, which is why both are given.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def interval(values, rooms):
    """Mean over rooms, 95 % half width, and the number of rooms with a positive mean."""
    means = np.array([values[rooms == r].mean() for r in np.unique(rooms)])
    return float(means.mean()), float(1.96 * means.std(ddof=1) / np.sqrt(len(means))), int((means > 0).sum())


def summarise(path):
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    of = {m: [r for r in rows if r["method"] == m] for m in methods}
    rooms = np.array([r["room"] for r in of["unprocessed"]])
    for m in methods:
        assert [r["item"] for r in of[m]] == [r["item"] for r in of["unprocessed"]]
    score = {m: np.array([r["si_sdr"] for r in of[m]]) for m in methods}
    gain = {m: score[m] - score["unprocessed"] for m in methods}
    trainings, opponents = [m for m in methods if m.startswith("CRN")], [m for m in methods if "WPE" in m]
    mean_gain = np.mean([gain[m] for m in trainings], axis=0)
    out = {"file": path.name, "rooms": len(np.unique(rooms)), "items": len(rooms),
           "opponents": {o: interval(gain[o], rooms) for o in opponents}, "trainings": {}, "minus": {}}
    for m in trainings:
        out["trainings"][m] = {
            "gain": interval(gain[m], rooms), "stoi": interval(np.array([r["stoi"] for r in of[m]]), rooms)[0],
            "worse_than_input": int((gain[m] < 0).sum()),
            "minus": {o: interval(gain[m] - gain[o], rooms) for o in opponents},
        }
    each = np.array([t["gain"][0] for t in out["trainings"].values()])
    out["gain"] = {"mean": interval(mean_gain, rooms), "sd_over_trainings": float(each.std(ddof=1))}
    for o in opponents:
        each = np.array([t["minus"][o][0] for t in out["trainings"].values()])
        out["minus"][o] = {"mean": interval(mean_gain - gain[o], rooms), "sd_over_trainings": float(each.std(ddof=1)),
                           "range": [float(each.min()), float(each.max())]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    results = [summarise(p) for p in args.files]
    show = lambda v: f"{v[0]:+.2f} +- {v[1]:.2f}"
    for r in results:
        print(f"\n{r['file']}: {r['items']} items, {r['rooms']} rooms; "
              + "; ".join(f"{o} {show(v)}" for o, v in r["opponents"].items()))
        print("| Training | gain | worse than input | STOI | " + " | ".join(f"minus {o} (rooms ahead)" for o in r["opponents"]) + " |")
        print("|---" * (4 + len(r["opponents"])) + "|")
        for m, t in r["trainings"].items():
            print(f"| {m} | {show(t['gain'])} | {t['worse_than_input']} | {t['stoi']:.3f} | "
                  + " | ".join(f"{show(v)} ({v[2]})" for v in t["minus"].values()) + " |")
        print(f"| mean over trainings (sd over trainings) | {show(r['gain']['mean'])} ({r['gain']['sd_over_trainings']:.2f}) | | | "
              + " | ".join(f"{show(v['mean'])} ({v['sd_over_trainings']:.2f})" for v in r["minus"].values()) + " |")
    if args.out:
        args.out.write_text(json.dumps(results, indent=1))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
