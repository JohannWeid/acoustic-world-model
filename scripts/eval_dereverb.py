"""Score dereverberation methods on held-out rooms and held-out speakers (milestone 2).

    python scripts/eval_dereverb.py --split test --n-items 300

WPE defaults (40 taps, delay 6) were chosen on the validation split.

Step 2.1, band-limited pipeline: LibriSpeech speech low-passed to the solver band (about 1.1 kHz),
convolved with simulated RIRs, target = direct path + first 50 ms. Prints a markdown table and
writes per-item scores to --out. Means and 95 % intervals are over rooms (items from one room are
not independent): per-room means first, then their mean +- 1.96 * std / sqrt(n_rooms).
"""
import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.audio import si_sdr  # noqa: E402
from awm.dereverb import late_reverb_subtraction, wpe  # noqa: E402
from awm.metrics import stoi  # noqa: E402
from awm.speech import ReverbSpeechDataset, list_librispeech, load_rirs, split_by_speaker  # noqa: E402

RT60_BINS = [(0.0, 0.4), (0.4, 0.7), (0.7, 10.0)]


def interval(values_by_room: dict) -> tuple[float, float]:
    means = np.array([np.mean(v) for v in values_by_room.values()])
    half = 1.96 * means.std(ddof=1) / np.sqrt(len(means)) if len(means) > 1 else float("nan")
    return float(means.mean()), float(half)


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
    ap.add_argument("--model", type=Path, nargs="*", default=[], help="checkpoints from train_dereverb.py")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rirs = load_rirs(args.rirs, args.split)
    utterances = split_by_speaker(list_librispeech(args.speech))[args.split]
    ds = ReverbSpeechDataset(utterances, rirs, n_items=args.n_items, crop_s=args.crop, seed=args.seed)
    fs, f_hi = ds.fs, ds.f_hi
    print(
        f"{args.split}: {len(set(rirs.room))} rooms, {len(rirs.rirs)} RIRs, "
        f"{len({u.speaker for u in utterances})} speakers, {len(utterances)} utterances, {len(ds)} items"
    )

    methods = {"unprocessed": lambda x, d: x}
    for taps in args.wpe_taps:
        methods[f"WPE (taps {taps}, delay {args.wpe_delay})"] = (
            lambda x, d, taps=taps: wpe(x, taps=taps, delay=args.wpe_delay)
        )
    methods["late-reverb subtraction, true RT60"] = lambda x, d: late_reverb_subtraction(x, fs, d["rt60"])
    for path in args.model:
        from awm.models import enhance_numpy, load_model, n_parameters

        net = load_model(path)
        print(f"{path}: {n_parameters(net)} parameters")
        methods[f"CRN mask ({path.stem})"] = lambda x, d, net=net: enhance_numpy(net, x)

    rows, seconds = [], {m: 0.0 for m in methods}
    t0 = time.time()
    for i in range(len(ds)):
        x, y = (s.astype(np.float64) for s in ds[i])
        d = ds.draw(i)
        for name, method in methods.items():
            t = time.perf_counter()
            est = method(x, d)
            seconds[name] += time.perf_counter() - t
            rows.append({
                "item": i, "method": name, "room": d["room"], "rt60": d["rt60"],
                "utterance": utterances[d["utterance"]].path.stem,
                "si_sdr": si_sdr(est, y),
                "stoi_band": stoi(y, est, fs, f_max=f_hi),
                "stoi": stoi(y, est, fs),
            })
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(ds)} items, {time.time() - t0:.0f} s", flush=True)

    summary = {}
    for name in methods:
        r = [row for row in rows if row["method"] == name]
        base = [row for row in rows if row["method"] == "unprocessed"]
        s = {"seconds_per_item": seconds[name] / len(ds)}
        for key in ("si_sdr", "stoi_band", "stoi"):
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
    print("\nSI-SDR [dB] by RT60: " + ", ".join(f"{lo}-{hi} s" for lo, hi in RT60_BINS))
    for name, s in summary.items():
        print(f"  {name}: " + ", ".join(f"{v:.2f}" for v in s["si_sdr_by_rt60"].values()))
    print("\nseconds per 3 s item: " + ", ".join(f"{n}: {s['seconds_per_item']:.3f}" for n, s in summary.items()))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        env = {"python": platform.python_version(), "cpu": platform.processor()}
        env.update({p: version(p) for p in ("numpy", "scipy", "pystoi", "nara_wpe")})
        if args.model:
            env["torch"] = version("torch")
        def plain(v):
            return [plain(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v

        meta = {k: plain(v) for k, v in vars(args).items()}
        args.out.write_text(json.dumps({"args": meta, "env": env, "summary": summary, "rows": rows}, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
