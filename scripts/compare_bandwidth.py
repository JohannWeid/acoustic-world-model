r"""The same rooms with the solver at 16 kHz and at 48 kHz (milestone 5.4).

    python scripts/generate_rirs.py --oversample 3 --engine cpu --only-split test --out data/rirs_48k.npz
    python scripts/compare_bandwidth.py --out results/bandwidth_5_4.json   # 2.5 min, nothing else running

The script also reads two evaluations with those RIRs if they exist (5 min each):

    python scripts/eval_dereverb.py --split test --n-items 300 --full-band --band-edges 1131.37 3394.11 \
        --model runs/crn_2_3.pt --rirs data/rirs_48k.npz --out results/dereverb_5_4_48k.json
    (and the same with --rirs data/rirs.npz --out results/dereverb_5_4_16k.json)

Both files hold the same 20 test rooms with 4 microphones each. The walls, sources and microphones sit on
cells of the coarse grid in both, so below the 16 kHz solver's valid bandwidth (1131 Hz) any difference is
the numerical error of the coarser grid. Every RIR is aligned on its direct sound, found from the
geometry (`RirSet.direct`). Three parts:

1. the 16 kHz solver against the 48 kHz solver, by frequency band, with decay times and C50;
2. the synthetic band of the hybrid RIRs of step 2.3 (awm.hybrid) between 1131 and 3394 Hz against the
   48 kHz solver, which covers that band;
3. cost: seconds per room for numpy at 16 kHz and for the C++ kernel at 16 and 48 kHz (skip: --no-timing).
   The numpy runs must reproduce the 16 kHz file bit for bit. The kernel's float32 error at 48 kHz is
   checked against numpy on the smallest room over the first 0.1 s.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm.audio import band_limit  # noqa: E402
from awm.hybrid import direct_index, hybrid_rirs  # noqa: E402
from awm.metrics import band_rt60, clarity  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.rooms import refine, room_rirs, sample_room_spec  # noqa: E402
from awm.speech import load_rirs  # noqa: E402

BANDS = [(100, 300), (300, 500), (500, 700), (700, 900), (900, 1100)]


def bandpass(h, fs, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], btype="band", fs=fs, output="sos"), np.asarray(h, float), axis=-1)


def db(a, b) -> float:
    return float(10 * np.log10(np.sum(a**2) / np.sum(b**2)))


def spread(values) -> dict:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "median": float(np.median(v)),
            "min": float(v.min()), "max": float(v.max())}


def compare_low_band(coarse, fine) -> dict:
    """Error of the 16 kHz solver per band: over the first 50 ms after the direct sound, and over 1.2 s.
    The 16 kHz RIRs were low-passed at 1131 Hz when they were made; the 48 kHz ones get the same filter."""
    fs, out = coarse.fs, {"by_band": []}
    reference = band_limit(fine.rirs.astype(float), fs, coarse.f_solver)
    starts = fine.direct
    for lo, hi in BANDS:
        a, b = bandpass(coarse.rirs, fs, lo, hi), bandpass(reference, fs, lo, hi)
        n50 = int(0.05 * fs)
        early = [np.linalg.norm((x - y)[: s + n50]) / np.linalg.norm(y[: s + n50]) for x, y, s in zip(a, b, starts)]
        full = [np.linalg.norm(x - y) / np.linalg.norm(y) for x, y in zip(a, b)]
        level = [db(x, y) for x, y in zip(a, b)]
        out["by_band"].append({"band": [lo, hi], "error_first_50_ms": spread(early), "error": spread(full),
                               "level_db": spread(level)})
    rt = {name: np.array([band_rt60(h, fs) for h in r.rirs]) for name, r in [("16k", coarse), ("48k", fine)]}
    out["direct_sound_offset_48k_minus_16k_samples"] = spread(fine.direct - coarse.direct)
    out["rt60_300_900_relative_to_target"] = {k: spread(v / coarse.rt60) for k, v in rt.items()}
    out["rt60_1500_3000_relative_to_target_48k"] = spread([band_rt60(h, fs, 1500, 3000) / t
                                                          for h, t in zip(fine.rirs, fine.rt60)])
    low = [(clarity(bandpass(x, fs, 100, 1100), fs, start=i), clarity(bandpass(y, fs, 100, 1100), fs, start=j))
           for x, y, i, j in zip(coarse.rirs, reference, coarse.direct, fine.direct)]
    out["c50_100_1100_difference_db"] = spread([a - b for a, b in low])
    return out


def compare_hybrid_band(coarse, fine) -> dict:
    """The hybrid's direct impulse plus decaying noise against the 48 kHz solver, inside 1200 to 3300 Hz.
    Hybrid minus solver in dB, relative to the late level of the two in 500 to 900 Hz, where both come from
    a solver. Windows start at each RIR's own direct sound, as in the evaluation. In 2D the spectrum of a
    point impulse falls as 1/f in energy, the hybrid continues it flat; `flat_minus_2d_db` is the level
    difference between the two bands that this alone predicts."""
    fs, high, low = coarse.fs, (1200.0, 3300.0), (500.0, 900.0)
    w, k20, k50, k220 = (int(s * fs) for s in (0.0025, 0.02, 0.05, 0.22))

    def levels(h, d):
        hb, lb = bandpass(h, fs, *high), bandpass(h, fs, *low)
        e = {"direct": hb[max(0, d - w) : d + w + 1], "early": hb[d + w + 1 : d + k50], "late": hb[d + k20 : d + k220]}
        ref = np.sum(lb[d + k20 : d + k220] ** 2)
        out = {k: 10 * np.log10(np.sum(v**2) / ref) for k, v in e.items()}
        out["c50"] = 10 * np.log10(np.sum(hb[max(0, d - w) : d + k50] ** 2) / np.sum(hb[d + k50 :] ** 2))
        return out

    pairs = [(levels(x, i), levels(y, j)) for x, y, i, j in zip(hybrid_rirs(coarse).rirs, fine.rirs, coarse.direct, fine.direct)]
    out = {f"{k}_hybrid_minus_solver_db": spread([a[k] - b[k] for a, b in pairs]) for k in pairs[0][0]}
    density = [np.log(hi / lo) / (hi - lo) for lo, hi in (low, high)]  # mean of 1/f over each band
    out["flat_minus_2d_db"] = float(10 * np.log10(density[0] / density[1]))
    return out


def room_specs(d) -> list:
    """The rooms of a generate_rirs.py file (seed 0), drawn again."""
    rng = np.random.default_rng(0)
    rng.permutation(len(d["split"]))
    return [sample_room_spec(rng, n_mics=d["rirs"].shape[1], fs=int(d["fs"])) for _ in range(len(d["split"]))]


def direct_sound(base: Path, fine) -> dict:
    """The direct sound found from the geometry (`RirSet.direct`) against the rule used before: the largest
    peak in the first quarter of the RIR. Counts the RIRs where that peak is more than 1 ms later."""
    out = {}
    sets = [(f"16k_{s}", load_rirs(base, s)) for s in ("train", "val", "test")] + [("48k_test", fine)]
    for name, r in sets:
        late = np.array([direct_index(h) - d for h, d in zip(r.rirs, r.direct)]) / r.fs * 1e3
        out[name] = {"n": len(late), "peak_later_than_1_ms": int(np.sum(late > 1.0)), "peak_earlier_than_1_ms": int(np.sum(late < -1.0)),
                     "later_ms": spread(late[late > 1.0]) if np.sum(late > 1.0) > 1 else None}
    return out


def dereverb(files: dict) -> dict:
    """Gains per band from two eval_dereverb.py result files (same items, --band-edges 1131.37 3394.11), and
    the learned model minus WPE, paired by item; means over rooms +- 1.96 standard errors."""
    out = {}
    for name, path in files.items():
        rows = json.loads(Path(path).read_text(encoding="utf-8"))["rows"]
        by = {}
        for r in rows:
            by.setdefault(r["method"], {})[r["item"]] = r
        wpe, crn = (next(m for m in by if m.startswith(s)) for s in ("WPE", "CRN"))
        base = by["unprocessed"]
        items = list(base)

        def over_rooms(values):
            rooms = {}
            for i, v in zip(items, values):
                rooms.setdefault(base[i]["room"], []).append(v)
            m = np.array([np.mean(v) for v in rooms.values()])
            return [float(m.mean()), float(1.96 * m.std(ddof=1) / np.sqrt(len(m)))]

        res = {"items": len(items), "rooms": len({base[i]["room"] for i in items})}
        for key in ("si_sdr", "si_sdr_band_0", "si_sdr_band_1", "si_sdr_band_2", "stoi"):
            res[key] = {"unprocessed": over_rooms([base[i][key] for i in items])}
            for m in by:
                if m != "unprocessed":
                    res[key][m + " gain"] = over_rooms([by[m][i][key] - base[i][key] for i in items])
            res[key]["CRN minus WPE"] = over_rooms([by[crn][i][key] - by[wpe][i][key] for i in items])
        out[name] = res
    return out


def timing(base: Path, n_rooms: int, duration: float) -> dict:
    d = dict(np.load(base))
    specs = room_specs(d)
    test = np.flatnonzero(d["split"] == "test")
    some = test[:n_rooms]
    out, work = {}, {}
    for name, k, engine in [("numpy, 16 kHz", 1, "numpy"), ("C++, 16 kHz", 1, "cpu"), ("C++, 48 kHz", 3, "cpu")]:
        t = []
        for i in some:
            t0 = time.perf_counter()
            h = room_rirs(specs[i], duration, k, engine)
            t.append(time.perf_counter() - t0)
            if engine == "numpy":
                assert np.array_equal(h.astype(np.float32), d["rirs"][i]), "the 16 kHz file is not reproduced"
        rooms = [specs[i].room if k == 1 else refine(specs[i], k).room for i in some]
        work[name] = sum(np.prod(r.shape) * int(duration * r.fs) for r in rooms)
        out[name] = {"seconds_per_room": float(np.mean(t)), "cell_updates_per_room": float(work[name] / n_rooms)}
        print(f"  {name:14s} {np.mean(t):6.2f} s per room, {work[name] / n_rooms:.2e} cell updates", flush=True)
    out["rooms"] = [int(i) for i in some]
    out["work_ratio_48_to_16"] = float(work["C++, 48 kHz"] / work["C++, 16 kHz"])
    small = min(test, key=lambda i: np.prod(specs[i].room.shape))
    a, b = (room_rirs(specs[small], 0.1, 3, e) for e in ("cpu", "numpy"))
    out["float32_error_48k_first_100_ms"] = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=Path("data/rirs.npz"))
    ap.add_argument("--fine", type=Path, default=Path("data/rirs_48k.npz"))
    ap.add_argument("--eval-16k", type=Path, default=Path("results/dereverb_5_4_16k.json"))
    ap.add_argument("--eval-48k", type=Path, default=Path("results/dereverb_5_4_48k.json"))
    ap.add_argument("--timing-rooms", type=int, default=4)
    ap.add_argument("--no-timing", action="store_true", help="keep the timing of an existing --out file")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    no_power_throttling()
    coarse, fine = load_rirs(args.base, "test"), load_rirs(args.fine, "test")
    assert np.array_equal(coarse.room, fine.room) and np.allclose(coarse.rt60, fine.rt60)
    res = {"n_rirs": len(coarse.rirs), "bandwidth": [coarse.f_solver, fine.f_solver],
           "low_band": compare_low_band(coarse, fine), "hybrid_band": compare_hybrid_band(coarse, fine),
           "direct_sound": direct_sound(args.base, fine)}
    print("direct sound against the geometry:", res["direct_sound"])
    for r in res["low_band"]["by_band"]:
        print(f"{r['band'][0]:5d}-{r['band'][1]:<5d} Hz: error first 50 ms {r['error_first_50_ms']['median']:.3f}, "
              f"1.2 s {r['error']['median']:.3f} (median), level {r['level_db']['mean']:+.2f} dB")
    for part in ("low_band", "hybrid_band"):
        for k, v in res[part].items():
            if isinstance(v, (int, float)):
                print(f"{part}: {k}: {v}")
            elif k != "by_band":
                for name, s in (v.items() if "mean" not in v else [("", v)]):
                    print(f"{part}: {k} {name}: {s['mean']:.3f} +- {s['std']:.3f} ({s['min']:.3f} to {s['max']:.3f})")
    if args.eval_16k.exists() and args.eval_48k.exists():
        res["dereverb"] = dereverb({"16k": args.eval_16k, "48k": args.eval_48k})
        for name, r in res["dereverb"].items():
            print(f"{name}: {r['items']} items, {r['rooms']} rooms")
            for key in ("si_sdr", "si_sdr_band_0", "si_sdr_band_1", "si_sdr_band_2", "stoi"):
                print(f"  {key:14s} " + "; ".join(f"{m} {v[0]:+.3f} +- {v[1]:.3f}" for m, v in r[key].items()))
    if not args.no_timing:
        res["timing"] = timing(args.base, args.timing_rooms, coarse.rirs.shape[1] / coarse.fs)
        print("float32 error of the kernel at 48 kHz:", res["timing"]["float32_error_48k_first_100_ms"])
    elif args.out and args.out.exists():
        res["timing"] = json.loads(args.out.read_text(encoding="utf-8")).get("timing")
    if args.out:
        args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
