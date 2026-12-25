"""Bring the measured RIRs into the form of the simulated ones (steps 2.4 and 2.9).

    python scripts/fetch_measured_rirs.py --out data/measured
    python scripts/prepare_measured_rirs.py --out results/measured_rirs.json
    python scripts/prepare_measured_rirs.py --sets ace --out results/measured_rirs_ace.json

Writes data/measured/<set>.npz (16 kHz, 1.2 s, direct sound at 2.5 ms, only
RIRs with a decay time of 0.2 to 1.0 s in 300 to 900 Hz, the range of the simulated rooms) and lists
every RIR with its decay time and whether it was kept. The simulated test rooms are listed the same way.
It also prints C50 (early-to-late energy, 50 ms from the direct sound) in the solver band, for the
simulated test RIRs and the kept measured ones.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.audio import band_limit  # noqa: E402
from awm.fdtd import Room  # noqa: E402
from awm.measured import ace_rirs, air_rirs, measured_rirset, mit_rirs, save_measured  # noqa: E402
from awm.metrics import band_rt60, clarity  # noqa: E402
from awm.speech import load_rirs  # noqa: E402

LOADERS = {"air": air_rirs, "mit": mit_rirs, "ace": ace_rirs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured", type=Path, default=Path("data/measured"))
    ap.add_argument("--rirs", type=Path, default=Path("data/rirs.npz"), help="simulated RIRs, for comparison")
    ap.add_argument("--sets", nargs="+", choices=list(LOADERS), default=["air", "mit"])
    ap.add_argument("--rt60-range", type=float, nargs=2, default=[0.2, 1.0])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    sim = load_rirs(args.rirs, "test")
    fs, n = sim.fs, sim.rirs.shape[1]
    sim_rt60 = np.array([band_rt60(h, fs) for h in sim.rirs])
    f_solver = Room(fs=fs).valid_bandwidth

    def c50(rirset):  # simulated: direct sound from the geometry; measured: largest early peak
        return np.array([clarity(band_limit(h.astype(np.float64), fs, f_solver), fs,
                                 start=None if rirset.direct is None else rirset.direct[i])
                         for i, h in enumerate(rirset.rirs)])

    def c50_line(name, c, rt):
        bins = [(0.0, 0.4), (0.4, 0.7), (0.7, 1.01)]
        cells = [f"{lo:.1f}-{min(hi, 1.0):.1f} s: {np.median(c[(rt >= lo) & (rt < hi)]):+.1f} dB ({np.sum((rt >= lo) & (rt < hi))})"
                 for lo, hi in bins if np.any((rt >= lo) & (rt < hi))]
        print(f"  C50 below {f_solver:.0f} Hz, median by decay time, {name}: " + ", ".join(cells))

    sim_c50 = c50(sim)
    report = {"simulated_test": {"n": len(sim_rt60), "rt60_target": sim.rt60.tolist(), "rt60_measured": sim_rt60.tolist(),
                                 "c50_db": sim_c50.tolist()}}
    err = sim_rt60 / sim.rt60 - 1
    print(f"simulated test RIRs: {len(sim_rt60)}, decay time 300-900 Hz against target: mean {100 * err.mean():+.1f} %")
    c50_line("simulated test", sim_c50, sim_rt60)

    for name in args.sets:
        rirs = LOADERS[name](args.measured / name)
        rirset, names, places, table = measured_rirset(rirs, fs=fs, n=n, rt60_range=tuple(args.rt60_range))
        save_measured(args.measured / f"{name}.npz", rirset, names, places, table)
        rt = np.array([t["rt60"] for t in table])
        kept = np.array([t["kept"] for t in table])
        short = np.sum(~(rt >= args.rt60_range[0]))  # NaN counts as too short: the decay could not be fitted
        print(f"\n{name}: {len(table)} RIRs from {len({r.place for r in rirs})} places; kept {kept.sum()} "
              f"from {len(set(rirset.room))} places; {short} below {args.rt60_range[0]} s or not measurable, "
              f"{np.sum(rt > args.rt60_range[1])} above {args.rt60_range[1]} s")
        print(f"  decay time of the kept RIRs: median {np.median(rirset.rt60):.2f} s, "
              f"{np.min(rirset.rt60):.2f} to {np.max(rirset.rt60):.2f} s")
        if name != "mit":
            for place in sorted({t["place"] for t in table}):
                rows = [t for t in table if t["place"] == place]
                print(f"  {place:14s} " + ", ".join(f"{t['rt60']:.2f}{'' if t['kept'] else ' (out)'}" for t in rows))
        kept_c50 = c50(rirset)
        c50_line(name, kept_c50, rirset.rt60)
        report[name] = {"n": len(table), "kept": int(kept.sum()), "places_kept": len(set(rirset.room)), "rirs": table,
                        "kept_names": names, "kept_c50_db": kept_c50.tolist()}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
