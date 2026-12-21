"""Check the hybrid full-band RIRs (step 2.3) on the simulated RIR dataset.

For every RIR of the chosen splits it reports:
- whether the direct sound stays where the solver put it,
- the late level step across the crossover: power of the reverberation (50 ms after the direct sound
  onwards) in 1.5 to 2.5 kHz minus that in 0.57 to 0.9 kHz, in dB (0 means no step),
- the decay time in 2 to 4 kHz and in 300 to 900 Hz against the room's target RT60.

    python scripts/check_hybrid.py --out results/hybrid_check.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.audio import band_limit  # noqa: E402
from awm.fdtd import Room  # noqa: E402
from awm.hybrid import direct_index, hybrid_rirs  # noqa: E402
from awm.metrics import schroeder_rt60  # noqa: E402
from awm.speech import load_rirs  # noqa: E402


def band_rt60(h, fs, lo, hi):
    sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    return schroeder_rt60(sosfiltfilt(sos, h), fs)


def late_step_db(h, fs, d):
    late = h[d + int(0.05 * fs):]
    f, p = welch(late, fs=fs, nperseg=512)
    high = p[(f >= 1500) & (f <= 2500)].mean()
    low = p[(f >= 570) & (f <= 900)].mean()
    return float(10 * np.log10(high / low))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rirs", type=Path, default=Path("data/rirs.npz"))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = []
    for split in args.splits:
        solver = load_rirs(args.rirs, split)
        fs = solver.fs
        f_cross = Room(fs=fs).valid_bandwidth
        hybrid = hybrid_rirs(solver)
        for h_s, h_h, rt, room in zip(solver.rirs, hybrid.rirs, solver.rt60, solver.room):
            d = direct_index(band_limit(h_s.astype(np.float64), fs, f_cross))
            h_h = h_h.astype(np.float64)
            rows.append({
                "split": split, "room": int(room), "rt60": float(rt),
                "direct_moved": int(direct_index(h_h) != d),
                "late_step_db": late_step_db(h_h, fs, d),
                "rt60_high": band_rt60(h_h, fs, 2000, 4000),
                "rt60_low": band_rt60(h_h, fs, 300, 900),
            })

    print(f"crossover {f_cross:.0f} Hz, {len(rows)} RIRs from splits {', '.join(args.splits)}")
    moved = sum(r["direct_moved"] for r in rows)
    print(f"direct sound moved: {moved} of {len(rows)}")
    step = np.array([r["late_step_db"] for r in rows])
    print(f"late level step across the crossover: mean {step.mean():+.2f} dB, "
          f"5-95 % {np.percentile(step, 5):+.2f} to {np.percentile(step, 95):+.2f} dB, "
          f"range {step.min():+.2f} to {step.max():+.2f} dB")
    summary = {"n": len(rows), "direct_moved": moved, "late_step_db_mean": float(step.mean()),
               "late_step_db_p5": float(np.percentile(step, 5)),
               "late_step_db_p95": float(np.percentile(step, 95))}
    for key, name in (("rt60_low", "300-900 Hz (solver)"), ("rt60_high", "2-4 kHz (synthetic)")):
        err = np.array([r[key] / r["rt60"] - 1 for r in rows]) * 100
        print(f"RT60 error {name}: mean {err.mean():+.1f} %, mean |error| {np.abs(err).mean():.1f} %, "
              f"largest |error| {np.abs(err).max():.1f} %")
        summary[key + "_error_pct"] = {"mean": float(err.mean()), "mean_abs": float(np.abs(err).mean()),
                                       "max_abs": float(np.abs(err).max())}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"args": {k: str(v) if isinstance(v, Path) else v
                                                 for k, v in vars(args).items()},
                                        "summary": summary, "rows": rows}, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
