"""Choose the settings of the online WPE on the validation rooms (step 2.5).

    python scripts/tune_online_wpe.py --context 10 --out results/online_wpe_val_context.json

Scores every combination of taps, forgetting factor, power average and regularisation by the mean SI-SDR gain over
rooms, on the band-limited pipeline or with --full-band. `--context` seconds of the same speaker in the same room
come before each crop (0: the filter starts from nothing at the start of the crop); only the crop is scored. To save time, the
filter runs only on the bins that carry signal: in the band-limited pipeline those up to 1.25 times the solver band.
"""
import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.audio import si_sdr  # noqa: E402
from awm.dereverb import causal_power, rls_filter, wpe  # noqa: E402
from awm.hybrid import hybrid_rirs  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.speech import ReverbSpeechDataset, list_librispeech, load_rirs, split_by_speaker  # noqa: E402

N_FFT, HOP = 512, 128
_state = None


def settings(args):
    return list(itertools.product(args.taps, args.delay, args.alpha, args.power_frames, args.regularisation))


def _init(args):
    global _state
    no_power_throttling()
    rirs = load_rirs(args.rirs, "val")
    f_solver = rirs.f_solver
    if args.full_band:
        rirs = hybrid_rirs(rirs, f_cross=f_solver)
    ds = ReverbSpeechDataset(split_by_speaker(list_librispeech(args.speech))["val"], rirs, n_items=args.n_items,
                             seed=0, f_hi=None if args.full_band else "solver")
    bins = N_FFT // 2 + 1 if args.full_band else int(np.ceil(1.25 * f_solver * N_FFT / ds.fs)) + 1
    _state = args, ds, bins


def _score(i):
    from nara_wpe.utils import istft, stft

    args, ds, bins = _state
    x, y, n = ds.with_context(i, args.context)
    x, y = x.astype(float), y.astype(float)
    base = si_sdr(x[n:], y)
    Y = stft(x, size=N_FFT, shift=HOP)
    power = {k: causal_power(Y[:, :bins], k) for k in args.power_frames}
    gains = [si_sdr(wpe(x, psd_context=c)[n:], y) - base for c in args.offline_psd_context]
    for taps, delay, alpha, frames, regularisation in settings(args):
        Z = Y.copy()
        Z[:, :bins], _ = rls_filter(Y[:, :bins], power[frames], taps, delay, alpha, regularisation)
        z = istft(Z, size=N_FFT, shift=HOP)[: len(x)]
        gains.append(si_sdr(z[n:], y) - base)
    return ds.draw(i)["room"], gains


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rirs", type=Path, default=Path("data/rirs.npz"))
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--n-items", type=int, default=200)
    ap.add_argument("--context", type=float, default=0.0, help="seconds of speech before the crop")
    ap.add_argument("--full-band", action="store_true")
    ap.add_argument("--taps", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--delay", type=int, nargs="+", default=[6])
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.99, 0.999, 0.9999])
    ap.add_argument("--power-frames", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--regularisation", type=float, nargs="+", default=[1, 10, 100, 1000])
    ap.add_argument("--offline-psd-context", type=int, nargs="+", default=[0], help="same question for the offline WPE")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    by_room = {}
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args,)) as pool:
        for room, gains in pool.map(_score, range(args.n_items)):
            by_room.setdefault(room, []).append(gains)
    means = np.array([np.mean(g, axis=0) for g in by_room.values()])  # (rooms, settings)
    mean, half = means.mean(axis=0), 1.96 * means.std(axis=0, ddof=1) / np.sqrt(len(means))
    print(f"{args.n_items} items, {len(means)} rooms, context {args.context} s, {time.time() - t0:.0f} s")
    k = len(args.offline_psd_context)
    offline = [{"psd_context": c, "gain": float(m), "half": float(h)}
               for c, m, h in zip(args.offline_psd_context, mean, half)]
    for r in offline:
        print(f"offline WPE (40 taps, delay 6, psd_context {r['psd_context']}): {r['gain']:+.2f} +- {r['half']:.2f} dB")
    names = ("taps", "delay", "alpha", "power_frames", "regularisation")
    rows = [dict(zip(names, s), gain=float(m), half=float(h)) for s, m, h in zip(settings(args), mean[k:], half[k:])]
    for r in sorted(rows, key=lambda r: -r["gain"])[:12]:
        print("  " + ", ".join(f"{k} {r[k]}" for k in names) + f": {r['gain']:+.2f} +- {r['half']:.2f} dB")
    library = [r for r in rows if r["regularisation"] == 1]
    if library:
        best = max(library, key=lambda r: r["gain"])
        print(f"best with the library's regularisation of 1: {best['gain']:+.2f} dB ({best['taps']} taps)")
    if args.out:
        meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        args.out.write_text(json.dumps({"args": meta, "offline_wpe": offline, "settings": rows}, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
