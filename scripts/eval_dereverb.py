"""Score dereverberation methods on held-out rooms and held-out speakers (milestone 2).

    python scripts/eval_dereverb.py --split test --n-items 300

WPE defaults (40 taps, delay 6) were chosen on the validation split.

Step 2.1, band-limited pipeline: LibriSpeech speech low-passed to the solver band (about 1.1 kHz),
convolved with simulated RIRs, target = direct path + first 50 ms. Step 2.3, --full-band: speech is
not low-passed and the RIRs are hybrid (solver below the crossover, decaying noise above, see
awm.hybrid); SI-SDR is also reported below and above the crossover. Step 2.4, --measured FILE: the RIRs
come from a file of measured RIRs (scripts/prepare_measured_rirs.py) instead of the simulation, and are
used as they are in both modes; --split then only selects the speakers. Step 5.4: --rirs with the 48 kHz
file moves the crossover to 3.4 kHz; --band-edges reports SI-SDR in more than two bands. --engine numpy runs the
models without PyTorch (awm.crn_numpy). Step 2.5: --online-wpe adds the causal WPE, --context 10 lets every method
hear 10 s of the same speaker in the same room before the crop, which alone is scored. --jobs spreads the items over processes, which
changes the times but not the scores. Prints a markdown table and writes per-item scores to --out. Means and 95 %
intervals are over rooms (items from one room are not independent): per-room means first, then their mean +- 1.96 * std / sqrt(n_rooms).
"""
import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.audio import band_limit, si_sdr  # noqa: E402
from awm.dereverb import late_reverb_subtraction, online_wpe, wpe  # noqa: E402
from awm.hybrid import hybrid_rirs  # noqa: E402
from awm.measured import load_measured  # noqa: E402
from awm.metrics import stoi  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.speech import ReverbSpeechDataset, list_librispeech, load_rirs, split_by_speaker  # noqa: E402

RT60_BINS = [(0.0, 0.4), (0.4, 0.7), (0.7, 10.0)]


def interval(values_by_room: dict) -> tuple[float, float]:
    means = np.array([np.mean(v) for v in values_by_room.values()])
    half = 1.96 * means.std(ddof=1) / np.sqrt(len(means)) if len(means) > 1 else float("nan")
    return float(means.mean()), float(half)


class Scorer:
    """The items, the methods and the scores of one evaluation; calling it scores one item."""

    def __init__(self, args):
        self.args, self.rir_names = args, None
        if args.measured:
            rirs, self.rir_names, _ = load_measured(args.measured)
        else:
            rirs = load_rirs(args.rirs, args.split)
        self.f_solver = rirs.f_solver
        if args.full_band and not args.measured:
            rirs = hybrid_rirs(rirs, f_cross=self.f_solver)
        self.rirs = rirs
        self.utterances = split_by_speaker(list_librispeech(args.speech))[args.split]
        self.ds = ReverbSpeechDataset(
            self.utterances, rirs, n_items=args.n_items, crop_s=args.crop, seed=args.seed,
            f_hi=None if args.full_band else "solver",
        )
        fs = self.ds.fs
        self.methods = {"unprocessed": lambda x, d: x}
        for taps in args.wpe_taps:
            for c in args.wpe_psd_context:
                name = f"WPE (taps {taps}, delay {args.wpe_delay}" + (f", psd context {c})" if c else ")")
                self.methods[name] = lambda x, d, taps=taps, c=c: wpe(x, taps=taps, delay=args.wpe_delay, psd_context=c)
        if args.online_wpe:
            self.methods["online WPE"] = lambda x, d: online_wpe(
                x, taps=args.online_taps, delay=args.wpe_delay, alpha=args.online_alpha,
                power_frames=args.online_power_frames, regularisation=args.online_regularisation,
            )
        self.methods["late-reverb subtraction, true RT60"] = lambda x, d: late_reverb_subtraction(x, fs, d["rt60"])
        self.parameters = {}
        for path in args.model:
            if args.engine == "numpy":
                from awm.crn_numpy import enhance_numpy, load_model, n_parameters
            else:
                from awm.models import enhance_numpy, load_model, n_parameters

            net = load_model(path)
            self.parameters[path] = n_parameters(net)
            self.methods[f"CRN mask ({path.stem})"] = lambda x, d, net=net: enhance_numpy(net, x)
        n_bands = len(args.band_edges) + 1 if args.band_edges else 0
        self.band_keys = tuple(f"si_sdr_band_{k}" for k in range(n_bands))

    def bands(self, x):
        lows = [band_limit(x, self.ds.fs, f) for f in self.args.band_edges] + [x]
        return [lows[0]] + [b - a for a, b in zip(lows, lows[1:])]

    def __call__(self, i: int) -> tuple[list[dict], dict]:
        fs, full_band = self.ds.fs, self.args.full_band
        x, y, before = self.ds.with_context(i, self.args.context)
        x, y = x.astype(np.float64), y.astype(np.float64)
        d = self.ds.draw(i)
        if full_band:
            y_low = band_limit(y, fs, self.f_solver)
            y_high = y - y_low
        y_bands = self.bands(y) if self.band_keys else []
        rows, seconds = [], {}
        for name, method in self.methods.items():
            t = time.perf_counter()
            est = method(x, d)[before:]
            seconds[name] = time.perf_counter() - t
            rows.append({
                "item": i, "method": name, "room": d["room"], "rt60": d["rt60"],
                "rir": self.rir_names[d["rir"]] if self.rir_names else d["rir"],
                "utterance": self.utterances[d["utterance"]].path.stem,
                "si_sdr": si_sdr(est, y),
                "stoi_band": stoi(y, est, fs, f_max=self.f_solver),
                "stoi": stoi(y, est, fs),
            })
            if full_band:
                est_low = band_limit(est, fs, self.f_solver)
                rows[-1]["si_sdr_low"] = si_sdr(est_low, y_low)
                rows[-1]["si_sdr_high"] = si_sdr(est - est_low, y_high)
            if self.band_keys:
                rows[-1].update({k: si_sdr(e, r) for k, e, r in zip(self.band_keys, self.bands(est), y_bands)})
        return rows, seconds


_scorer = None  # one per worker process


def _init_worker(args):
    global _scorer
    no_power_throttling()
    _scorer = Scorer(args)


def _score(i: int):
    return _scorer(i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rirs", type=Path, default=Path("data/rirs.npz"))
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--n-items", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop", type=float, default=3.0)
    ap.add_argument("--wpe-taps", type=int, nargs="+", default=[40])
    ap.add_argument("--wpe-delay", type=int, default=6, help="frames of 8 ms; 6 matches the 50 ms target")
    ap.add_argument("--wpe-psd-context", type=int, nargs="+", default=[0],
                    help="step 2.5: frames on either side in WPE's power average")
    ap.add_argument("--online-wpe", action="store_true", help="step 2.5: also score the causal WPE")
    ap.add_argument("--online-taps", type=int, default=20)
    ap.add_argument("--online-alpha", type=float, default=0.9999, help="forgetting factor per frame of 8 ms")
    ap.add_argument("--online-power-frames", type=int, default=3)
    ap.add_argument("--online-regularisation", type=float, default=100.0)
    ap.add_argument("--context", type=float, default=0.0, help="step 2.5: seconds of speech before each crop")
    ap.add_argument("--model", type=Path, nargs="*", default=[], help="checkpoints from train_dereverb.py")
    ap.add_argument("--engine", default="torch", choices=["torch", "numpy"], help="what runs the models")
    ap.add_argument("--jobs", type=int, default=1, help="processes; use 1 to compare the times of the methods")
    ap.add_argument("--full-band", action="store_true", help="step 2.3: hybrid RIRs, speech not low-passed")
    ap.add_argument("--measured", type=Path, default=None, help="step 2.4: measured RIRs instead of simulated ones")
    ap.add_argument("--band-edges", type=float, nargs="*", default=[], help="Hz; SI-SDR per band between them")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    no_power_throttling()

    scorer = Scorer(args)
    ds, methods, band_keys, f_solver = scorer.ds, scorer.methods, scorer.band_keys, scorer.f_solver
    fs, f_hi = ds.fs, f_solver
    keys = ("si_sdr", "stoi_band", "stoi") + (("si_sdr_low", "si_sdr_high") if args.full_band else ()) + band_keys
    print(
        f"{args.measured or args.split}: {len(set(scorer.rirs.room))} rooms, {len(scorer.rirs.rirs)} RIRs, "
        f"{len({u.speaker for u in scorer.utterances})} speakers, {len(scorer.utterances)} utterances, {len(ds)} items"
    )
    for path, n in scorer.parameters.items():
        print(f"{path}: {n} parameters")

    rows, seconds = [], {m: 0.0 for m in methods}
    t0 = time.time()
    pool = None
    if args.jobs > 1:
        # one BLAS thread per worker, read when a worker imports numpy
        os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
        pool = ProcessPoolExecutor(args.jobs, initializer=_init_worker, initargs=(args,))
    for i, (r, s) in enumerate(pool.map(_score, range(len(ds)), chunksize=5) if pool else map(scorer, range(len(ds)))):
        rows += r
        for name in methods:
            seconds[name] += s[name]
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(ds)} items, {time.time() - t0:.0f} s", flush=True)
    if pool:
        pool.shutdown()

    summary = {}
    for name in methods:
        r = [row for row in rows if row["method"] == name]
        base = [row for row in rows if row["method"] == "unprocessed"]
        s = {"seconds_per_item": seconds[name] / len(ds)}
        for key in keys:
            by_room, gain_by_room = {}, {}
            for row, b in zip(r, base):
                by_room.setdefault(row["room"], []).append(row[key])
                gain_by_room.setdefault(row["room"], []).append(row[key] - b[key])
            s[key] = interval(by_room)
            s[key + "_gain"] = interval(gain_by_room)
        s["si_sdr_by_rt60"] = {
            f"{lo}-{hi}": float(np.mean([row["si_sdr"] for row in r if lo <= row["rt60"] < hi] or [np.nan]))
            for lo, hi in RT60_BINS
        }
        s["items_worse_than_input"] = int(sum(row["si_sdr"] < b["si_sdr"] for row, b in zip(r, base)))
        summary[name] = s

    print(f"\n| Method | SI-SDR [dB] | gain [dB] | STOI <= {f_hi:.0f} Hz | STOI (15 bands) | worse than input |")
    print("|---|---|---|---|---|---|")
    for name, s in summary.items():
        print(
            f"| {name} | {s['si_sdr'][0]:.2f} +- {s['si_sdr'][1]:.2f} | {s['si_sdr_gain'][0]:+.2f} +- {s['si_sdr_gain'][1]:.2f} "
            f"| {s['stoi_band'][0]:.3f} +- {s['stoi_band'][1]:.3f} | {s['stoi'][0]:.3f} | {s['items_worse_than_input']}/{len(ds)} |"
        )
    if args.full_band:
        print(f"\nSI-SDR [dB] below and above {f_solver:.0f} Hz (gain over unprocessed):")
        for name, s in summary.items():
            print(
                f"  {name}: below {s['si_sdr_low'][0]:.2f} ({s['si_sdr_low_gain'][0]:+.2f} +- {s['si_sdr_low_gain'][1]:.2f}), "
                f"above {s['si_sdr_high'][0]:.2f} ({s['si_sdr_high_gain'][0]:+.2f} +- {s['si_sdr_high_gain'][1]:.2f})"
            )
    if band_keys:
        edges = [0, *args.band_edges, fs / 2]
        print("\nSI-SDR [dB] in " + ", ".join(f"{lo:.0f}-{hi:.0f}" for lo, hi in zip(edges, edges[1:])) + " Hz (gain):")
        for name, s in summary.items():
            print(f"  {name}: " + ", ".join(f"{s[k][0]:.2f} ({s[k + '_gain'][0]:+.2f} +- {s[k + '_gain'][1]:.2f})"
                                               for k in band_keys))
    print("\nSI-SDR [dB] by RT60: " + ", ".join(f"{lo}-{hi} s" for lo, hi in RT60_BINS))
    for name, s in summary.items():
        print(f"  {name}: " + ", ".join(f"{v:.2f}" for v in s["si_sdr_by_rt60"].values()))
    print("\nseconds per 3 s item: " + ", ".join(f"{n}: {s['seconds_per_item']:.3f}" for n, s in summary.items()))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        env = {"python": platform.python_version(), "cpu": platform.processor()}
        env.update({p: version(p) for p in ("numpy", "scipy", "pystoi", "nara_wpe")})
        if args.model:
            env["engine"] = args.engine
            if args.engine == "torch":
                env["torch"] = version("torch")
        def plain(v):
            return [plain(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v

        meta = {k: plain(v) for k, v in vars(args).items()}
        args.out.write_text(json.dumps({"args": meta, "env": env, "summary": summary, "rows": rows}, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
