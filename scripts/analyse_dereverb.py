"""Breakdowns of an `eval_dereverb.py` result file, behind the "what the numbers show" lists in
docs/2-dereverberation.md.

Prints, per method: gains over the unprocessed input (room means and 95 % intervals over rooms), also
below and above the solver band when the file has them; SI-SDR by RT60 range; the items that end up
worse than the input, by room and by speaker; the gain per speaker with the room effect removed.
With a learned model in the file, also the paired difference to the classical method, per room.

    python scripts/analyse_dereverb.py results/dereverb_2_3_test.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

UNPROCESSED = "unprocessed"
RT60_BINS = ((0.0, 0.4), (0.4, 0.7), (0.7, 10.0))
INPUT_BINS = ((-100.0, 10.0), (10.0, 15.0), (15.0, 100.0))


def room_interval(values_by_room):
    """Mean over rooms of the per-room means, +- 1.96 * std / sqrt(n_rooms) as in `eval_dereverb.py`."""
    x = np.array([np.mean(v) for v in values_by_room.values()])
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(half), x


def speaker(row):
    return row["utterance"].split("-")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--model", default=None, help="method name of the learned model (default: the first CRN)")
    ap.add_argument("--against", default=None, help="method to compare it with (default: the first WPE)")
    args = ap.parse_args()

    d = json.loads(args.results.read_text())
    methods = list(d["summary"])
    by_item = defaultdict(dict)
    for r in d["rows"]:
        by_item[r["item"]][r["method"]] = r
    items = sorted(by_item)
    n = len(items)
    keys = [k for k in ("si_sdr", "si_sdr_low", "si_sdr_high", "stoi_band", "stoi") if k in d["rows"][0]]

    print(f"{args.results}: {n} items, {len({by_item[i][UNPROCESSED]['room'] for i in items})} rooms")
    print("\nscore and gain over the input (room means, +- 95 % over rooms)")
    for m in methods:
        for key in keys:
            score, gain = defaultdict(list), defaultdict(list)
            for i in items:
                r, u = by_item[i][m], by_item[i][UNPROCESSED]
                score[r["room"]].append(r[key])
                gain[r["room"]].append(r[key] - u[key])
            ms, hs, _ = room_interval(score)
            mg, hg, _ = room_interval(gain)
            print(f"  {m:38s} {key:12s} {ms:7.3f} +- {hs:5.3f}   gain {mg:+7.3f} +- {hg:5.3f}")

    print("\nSI-SDR by RT60 (item means; items per range in brackets)")
    for m in methods:
        cells = []
        for lo, hi in RT60_BINS:
            x = [by_item[i][m]["si_sdr"] for i in items if lo <= by_item[i][m]["rt60"] < hi]
            cells.append(f"{lo:.1f}-{hi:.1f} s: {np.mean(x):6.2f} ({len(x)})" if x else f"{lo:.1f}-{hi:.1f} s: -")
        print(f"  {m:38s} " + "   ".join(cells))

    print("\nSI-SDR gain over the input by RT60 (item means)")
    for m in methods:
        if m == UNPROCESSED:
            continue
        cells = []
        for lo, hi in RT60_BINS:
            g = [by_item[i][m]["si_sdr"] - by_item[i][UNPROCESSED]["si_sdr"] for i in items
                 if lo <= by_item[i][m]["rt60"] < hi]
            cells.append(f"{lo:.1f}-{hi:.1f} s: {np.mean(g):+6.2f}" if g else f"{lo:.1f}-{hi:.1f} s: -")
        print(f"  {m:38s} " + "   ".join(cells))

    print("\nitems worse than the input (SI-SDR)")
    for m in methods:
        if m == UNPROCESSED:
            continue
        loss = {i: by_item[i][UNPROCESSED]["si_sdr"] - by_item[i][m]["si_sdr"] for i in items}
        worse = [i for i in items if loss[i] > 0]
        rooms, speakers = defaultdict(int), defaultdict(int)
        for i in worse:
            rooms[(by_item[i][m]["room"], round(by_item[i][m]["rt60"], 2))] += 1
            speakers[speaker(by_item[i][m])] += 1
        print(f"  {m:38s} {len(worse)} / {n}, largest loss {max(loss.values()):.2f} dB, "
              f"{sum(v > 1 for v in loss.values())} lose more than 1 dB")
        print("    by (room, RT60):", dict(sorted(rooms.items(), key=lambda kv: -kv[1])))
        print("    by speaker:", dict(sorted(speakers.items())))
        if worse:
            inputs = [by_item[i][UNPROCESSED]["si_sdr"] for i in worse]
            print(f"    median input SI-SDR of these items {np.median(inputs):.2f} dB "
                  f"(all items {np.median([by_item[i][UNPROCESSED]['si_sdr'] for i in items]):.2f} dB)")
            largest = sorted(worse, key=lambda i: -loss[i])[:5]
            print("    largest losses (dB, RIR):", ", ".join(
                f"{loss[i]:.2f} {by_item[i][m].get('rir', by_item[i][m]['room'])}" for i in largest))

    print("\nSI-SDR gain by input SI-SDR (item means; items in brackets)")
    for m in methods:
        if m == UNPROCESSED:
            continue
        cells = []
        for lo, hi in INPUT_BINS:
            g = [by_item[i][m]["si_sdr"] - by_item[i][UNPROCESSED]["si_sdr"] for i in items
                 if lo <= by_item[i][UNPROCESSED]["si_sdr"] < hi]
            cells.append(f"input {lo:g} to {hi:g} dB: {np.mean(g):+6.2f} ({len(g)})" if g else f"input {lo:g} to {hi:g} dB: -")
        print(f"  {m:38s} " + "   ".join(cells))

    print("\nSI-SDR gain per speaker, room mean removed (items in brackets)")
    for m in methods:
        if m == UNPROCESSED:
            continue
        gain = {i: by_item[i][m]["si_sdr"] - by_item[i][UNPROCESSED]["si_sdr"] for i in items}
        per_room = defaultdict(list)
        for i in items:
            per_room[by_item[i][m]["room"]].append(gain[i])
        room_mean = {k: np.mean(v) for k, v in per_room.items()}
        per_speaker = defaultdict(list)
        for i in items:
            per_speaker[speaker(by_item[i][m])].append(gain[i] - room_mean[by_item[i][m]["room"]])
        print(f"  {m:38s} " + ", ".join(f"{k}: {np.mean(v):+.2f} ({len(v)})" for k, v in sorted(per_speaker.items())))

    model = args.model or next((m for m in methods if "CRN" in m), None)
    against = args.against or next((m for m in methods if m.startswith("WPE")), None)
    if model is None or against is None:
        return
    print(f"\npaired: {model} minus {against} (room means, +- 95 % over rooms)")
    for key in keys:
        diff = defaultdict(list)
        for i in items:
            diff[by_item[i][model]["room"]].append(by_item[i][model][key] - by_item[i][against][key])
        mean, half, x = room_interval(diff)
        ahead = sum(by_item[i][model][key] > by_item[i][against][key] for i in items)
        print(f"  {key:12s} {mean:+.3f} +- {half:.3f}; ahead in {np.sum(x > 0)} of {len(x)} rooms, {ahead} of {n} items")
    per_room = defaultdict(list)
    for i in items:
        r = by_item[i][model]
        per_room[(r["room"], round(r["rt60"], 2))].append(r["si_sdr"] - by_item[i][against]["si_sdr"])
    print("  SI-SDR per (room, RT60):",
          ", ".join(f"{k}: {np.mean(v):+.2f}" for k, v in sorted(per_room.items(), key=lambda kv: kv[0][1])))


if __name__ == "__main__":
    main()
