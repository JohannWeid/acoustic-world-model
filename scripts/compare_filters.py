"""What the output after the update of the filter changes: the results of step 2.13 against those of steps 2.7 to 2.12.

    python scripts/compare_filters.py --out results/stronger_filters_2_13.json

Each pair of result files holds the same recordings, scored with the filters of the earlier step and with those of 2.13. The networks did
not change, so their scores have to be the same; that is checked first. The lead of the network over each filter is given before and now, in the
seconds that the rules of PLAN.md look at, with 95 % intervals over the rooms. The decisions are those stored in the result files.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import position_change as pc  # noqa: E402
import walking_speaker as ws  # noqa: E402
from time_course import DNN_WPE, NETWORK, WPE  # noqa: E402

PAIRS = {  # set: (earlier, now)
    "start, 40 new rooms": ("time_course_2_7_handover", "time_course_2_13_new"),
    "start, MIT": ("time_course_2_6_mit", "time_course_2_13_mit"),
    "change of position, 40 simulated rooms": ("position_change_2_8_test", "position_change_2_13_test"),
    "change of position, ACE": ("position_change_2_9_ace", "position_change_2_13_ace"),
    "walking, 40 simulated rooms": ("walking_2_10_test", "walking_2_13_test"),
    "walking, TAU-SRIR": ("walking_2_11", "walking_2_13_tau"),
    "real recordings, RealMAN": ("realman_2_12", "realman_2_13"),
}
METHODS = (NETWORK, WPE, DNN_WPE)


def scores(r):
    """[(which seconds, {method: gains (recordings, seconds), averaged over the networks}, rooms)] of a result file of any of these steps."""
    if "scores" in r:  # real_recordings.py
        out = []
        for group in dict.fromkeys(q["group"] for q in r["recordings"]):
            mine = [k for k, q in enumerate(r["recordings"]) if q["group"] == group]
            gains = {n: np.array([r["scores"][k][""][n] for k in mine], dtype=float).mean(axis=1) for n in METHODS}
            out.append((f"{group}, seconds 11 to 20", {n: g[:, ws.LATE] for n, g in gains.items()}, np.array([r["recordings"][k]["room"] for k in mine])))
        return out
    rooms, by = np.array(r["rooms"]), {}
    for q in r["items"]:
        by.setdefault((q.get("method", q.get("name")), q.get("way", q.get("speed"))), []).append(np.array(q["gain"], dtype=float))
    by = {k: np.mean(v, axis=0) for k, v in by.items()}
    if "speed" in r["items"][0]:
        parts = [(f"{v} m/s, seconds 11 to 20", k, ws.LATE) for k, v in enumerate(ws.SPEEDS)]
    elif "way" in r["items"][0]:
        parts = [("seconds 1 and 2 after the change", pc.MOVED, pc.FIRST_TWO), ("seconds 1 to 10 after the change", pc.MOVED, slice(pc.CHANGE, None))]
    else:
        parts = [("second 1", None, slice(0, 1)), ("second 2", None, slice(1, 2)), ("seconds 3 to 10", None, slice(2, 10))]
    return [(label, {n: by[n, way][:, span] for n in METHODS}, rooms) for label, way, span in parts]


def compare(old, new):
    """How far the scores of the networks differ (dB), and for each span the gains and leads before and now."""
    before, now = scores(old), scores(new)
    if [(a, b.tolist()) for a, _, b in before] != [(a, b.tolist()) for a, _, b in now]:
        raise SystemExit("the two files do not hold the same recordings")
    off, rows = 0.0, {}
    for (label, a, rooms), (_, b, _) in zip(before, now):
        if a[NETWORK].shape != b[NETWORK].shape or not np.array_equal(np.isnan(a[NETWORK]), np.isnan(b[NETWORK])):
            raise SystemExit(f"{label}: the two files score different seconds")
        off = max(off, float(np.nanmax(np.abs(a[NETWORK] - b[NETWORK]))))
        rows[label] = {"network": pc.paired(b[NETWORK], 0 * b[NETWORK], rooms)}
        for n in METHODS[1:]:
            rows[label][n] = {"gain before": pc.paired(a[n], 0 * a[n], rooms), "gain now": pc.paired(b[n], 0 * b[n], rooms), "change": pc.paired(b[n], a[n], rooms),
                              "lead of the network before": pc.paired(a[NETWORK], a[n], rooms), "lead of the network now": pc.paired(b[NETWORK], b[n], rooms)}
    return off, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)  # a room whose recordings all pause in a second does not count in it
    cell, out = lambda c: "{:+.2f} +- {:.2f}".format(*c), {}
    for name, files in PAIRS.items():
        old, new = (json.loads((args.results / f"{f}.json").read_text(encoding="utf-8")) for f in files)
        off, rows = compare(old, new)
        decisions = {step: r.get("decision", r["summary"].get("start")) for step, r in (("before", old), ("now", new))}
        out[name] = {"files": files, "largest difference between the scores of the networks (dB)": off, "settings before": old["settings"], "settings now": new["settings"],
                     "seconds": rows, "decision": decisions}
        print(f"\n{name}: networks differ by at most {off:.4f} dB in a second")
        print("| seconds | network | filter | gain before | gain now | change | lead of the network before | now |\n" + "|---" * 8 + "|")
        for label, q in rows.items():
            for n in METHODS[1:]:
                print(f"| {label} | {cell(q['network'])} | {n} | " + " | ".join(cell(v) for v in q[n].values()) + " |")
        for step, d in decisions.items():
            print(f"{step}: {json.dumps(d)}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
