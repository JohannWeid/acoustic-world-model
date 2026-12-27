"""Does the estimated target of step 2.12 lead to the same comparison as the true one? On the measured rooms of step 2.11, where both are known.

    python scripts/check_reference.py --jobs 5 --out results/reference_check_2_12.json       # 1.2 h
    python scripts/check_reference.py --summarise results/reference_check_2_12.json

RealMAN publishes the direct sound at the microphone but not the target of this project, the direct sound with the first 50 ms after it.
`awm.reference.early_target` estimates it. Here 20 s of speech are sent through measured impulse responses (`walking_speaker.MeasuredWalkers`) at 0, 0.1 and
0.3 m/s, so the true target is known, and network, online WPE and DNN-WPE are scored against three references: the true target, the estimated one and the direct
sound alone. Five cases:

    clean         as in step 2.11
    high-pass     100 Hz high-pass on everything, as in step 2.12
    noise         also rumble 10 dB and pink noise 25 dB below the speech; the direct sound has a delay, level and colour that are slightly wrong
    gaps closed   also 0.5 s missing in every 4.5 s, the rest joined
    gaps silent   the same, but with silence in the gaps

Also: how many right and wrong pairs of recording and direct sound pass the checks of step 2.12 (`checks`), and with --grid the choice of the settings
of the estimate (first 7 recordings, no noise).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import time_course as tc  # noqa: E402
import walking_speaker as ws  # noqa: E402
from awm.audio import si_sdr_windows  # noqa: E402
from awm.crn_numpy import apply_mask, load_model, mask_numpy  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.reference import delays, early_target, high_pass, quietest  # noqa: E402

FS, SPEEDS, DIRECT = ws.FS, (0.0, 0.1, 0.3), 0.0025  # Hz; m/s; s of an impulse response that count as direct sound
METHODS = ("input", ws.NETWORK, ws.WPE, ws.DNN_WPE)
CASES = ("clean", "high-pass", "noise", "gaps closed", "gaps silent")
REFERENCES = ("true", "estimated", "estimated, 0.25 s", "direct sound")
GRID = [(taps, memory, r) for taps in (12, 16, 24) for memory in (0.15, 0.25, 0.4, 0.8) for r in (1e-3, 1e-2)]
WITHIN, AT_LEAST, QUIET = 1e-3, 0.5, -15.0  # s; share of the seconds; dB: the checks of step 2.12
_state = None


def checks(x, direct):
    """(share of the seconds in which the direct sound is within 1 ms of its place, level of the quietest 2 % of the frames in dB)."""
    return float(np.mean(np.abs(delays(x, direct, FS)) <= WITHIN)), quietest(x, FS)


def passes(place, quiet):
    return place >= AT_LEAST, quiet <= QUIET


def published(direct, rng, jitter=2e-4, offset=3e-4):
    """The direct sound as a data set would give it: delay (sd 0.2 ms, and 0.3 ms too late) and level (sd 1 dB) vary from half second to half second, and
    it is brighter by up to 7 dB, because the loudspeaker is taken to point at the microphone."""
    n, fine = len(direct), 8
    knots = np.arange(0, n + FS // 2, FS // 2)
    drift = lambda sd: np.interp(np.arange(n), knots, rng.normal(0, sd, len(knots)))
    many = resample_poly(direct, fine, 1)
    out = np.interp((np.arange(n) - drift(jitter * FS) - offset * FS) * fine, np.arange(len(many)), many) * 10 ** (drift(1.0) / 20)
    return out - 0.4 * np.r_[0, out[:-1]]


def present(direct, every=4.5, gap=0.5):
    """False for a gap of `gap` s in every `every` s, where the speech is quietest."""
    power, keep, a, half = np.convolve(direct**2, np.ones(FS // 2), "same"), np.ones(len(direct), dtype=bool), 0, int(gap * FS) // 2
    while a + int(every * FS) < len(direct):
        middle = a + FS + int(np.argmin(power[a + FS : a + int(every * FS)]))
        keep[max(0, middle - half) : middle + half] = False
        a = middle + half
    return keep


def cases(x, y, d, rng):
    """{case: (recording, true target, direct sound)}"""
    n, level = len(x), np.sqrt(np.mean(x**2))
    rumble = sosfilt(butter(2, 60, fs=FS, output="sos"), rng.standard_normal(n))
    f = np.fft.rfft(rng.standard_normal(n))
    f[1:] /= np.sqrt(np.arange(1, len(f)))
    pink = high_pass(np.fft.irfft(f, n), FS)
    noise = level * (rumble / rumble.std() * 10 ** (-10 / 20) + pink / pink.std() * 10 ** (-25 / 20))
    d2, keep = published(d, rng), present(d)
    out = {"clean": (x, y, d), "high-pass": (x, y, d), "noise": (x + noise, y, d2), "gaps closed": tuple(s[keep] for s in (x + noise, y, d2)),
           "gaps silent": tuple(s * keep for s in (x + noise, y, d2))}
    return {k: v if k == "clean" else tuple(high_pass(s, FS) for s in v) for k, v in out.items()}


def _init(args, level, chosen):
    global _state
    no_power_throttling()
    walkers = ws.MeasuredWalkers(args.measured, args.speech, "test", args.seed, 140)
    _state = walkers, load_model(args.model), level, chosen


def three(walkers, i):
    """[(recording, true target, direct sound)] at each of SPEEDS."""
    return [(x, y, d) for (x, y), (_, d) in zip(walkers(i, SPEEDS), walkers(i, SPEEDS, DIRECT))]


def _score(i):
    walkers, net, level, chosen = _state
    out, rng = [], np.random.default_rng([77, i])
    clean = lambda v: [None if np.isnan(q) else round(float(q), 4) for q in v]
    for k, signals in enumerate(three(walkers, i)):
        for case, (x, y, d) in cases(*signals, rng).items():
            mask = (level * mask_numpy(net, x)).astype(np.float32)
            estimates = [x, apply_mask(mask, x)] + [tc.FILTERS[f](x, mask, **chosen[f][k]) for f in (ws.WPE, ws.DNN_WPE)]
            references = (y, early_target(x, d, FS), early_target(x, d, FS, memory=0.25), d)
            row = {"case": case, "speed": SPEEDS[k], "scores": {name: [clean(si_sdr_windows(e, r, FS)) for e in estimates] for name, r in zip(REFERENCES, references)},
                   "target": clean(si_sdr_windows(references[1], y, FS))}
            if case in ("high-pass", "noise"):
                row["right pair"] = checks(x, d)
            if case == "high-pass":
                row["direct sound 5 ms late"], row["direct sound of 7 s earlier"] = checks(x, np.roll(d, 80)), checks(x, np.roll(d, 7 * FS))
            out.append(row)
    return out


def _grid(i):
    out = {}
    for v, (x, y, d) in zip(SPEEDS, three(_state[0], i)):
        for taps, memory, r in GRID:
            e = early_target(x, d, FS, taps=taps, memory=memory, regularisation=r)
            out[f"{taps} frames, {memory} s, {r}"] = out.get(f"{taps} frames, {memory} s, {r}", []) + [float(np.nanmean(si_sdr_windows(e, y, FS)[10:]))]
    return out


def summarise(items):
    late = lambda v: np.nanmean(np.array(v, dtype=float)[..., 10:], axis=-1)
    s = {"target against the true one (dB)": {}, "input": {}, "lead": {}, "gain over the input": {}, "checks": {}}
    for case in CASES:
        rows = [[next(q for q in item if q["case"] == case and q["speed"] == v) for item in items] for v in SPEEDS]
        s["target against the true one (dB)"][case] = [float(np.mean([late(q["target"]) for q in r])) for r in rows]
        score = {ref: np.array([[late(q["scores"][ref]) for q in r] for r in rows]) for ref in REFERENCES}  # (speed, item, method)
        s["input"][case] = {ref: v[..., 0].mean(1).tolist() for ref, v in score.items()}
        s["gain over the input"][case] = {ref: {m: (v[..., k] - v[..., 0]).mean(1).tolist() for k, m in enumerate(METHODS) if k} for ref, v in score.items()}
        s["lead"][case] = {}
        for k, m in enumerate(METHODS[2:], start=2):
            lead = {ref: v[..., 1] - v[..., k] for ref, v in score.items()}
            s["lead"][case][m] = {ref: {"mean": v.mean(1).tolist(), "minus true": (v - lead["true"]).mean(1).tolist(), "sd of that": (v - lead["true"]).std(1, ddof=1).tolist(),
                                        "correlation": [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(v, lead["true"])]} for ref, v in lead.items()}
    for kind, case in (("right pair", "high-pass"), ("right pair", "noise"), ("direct sound 5 ms late", "high-pass"), ("direct sound of 7 s earlier", "high-pass")):
        q = np.array([row[kind] for item in items for row in item if row["case"] == case])
        s["checks"][f"{kind}, {case}"] = {"pairs": len(q), "pass by place": int(np.sum(q[:, 0] >= AT_LEAST)), "lowest share of seconds in place": float(q[:, 0].min()),
                                          "highest": float(q[:, 0].max()), "pass by noise": int(np.sum(q[:, 1] <= QUIET)), "loudest quiet frames (dB)": float(q[:, 1].max())}
    return s


def show(s):
    row = lambda v: " ".join(f"{q:+.2f}" for q in v)
    print("estimated target against the true one, SI-SDR at " + ", ".join(f"{v} m/s" for v in SPEEDS))
    for case in CASES:
        print(f"  {case}: {row(s['target against the true one (dB)'][case])}")
    for m in METHODS[2:]:
        print(f"network minus {m} by reference")
        for case in CASES:
            print(f"  {case}: " + "; ".join(f"{ref} {row(v['mean'])}" for ref, v in s["lead"][case][m].items()))
    for ref in REFERENCES[1:]:
        d = [abs(v) for case in CASES for m in METHODS[2:] for v in s["lead"][case][m][ref]["minus true"]]
        c = [v for case in CASES for m in METHODS[2:] for v in s["lead"][case][m][ref]["correlation"]]
        print(f"lead with '{ref}' against the true one: at most {max(d):.2f} dB off on average, correlation over the recordings at least {min(c):.2f}")
    for case in CASES:
        print(f"gain over the input, {case}: " + "; ".join(f"{m} {row(v)}" for m, v in s["gain over the input"][case]["true"].items()))
    for k, v in s["checks"].items():
        print(f"{k}: {v}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measured", type=Path, default=Path("data/measured/tau.npz"))
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--seed", type=int, default=4, help="as in step 2.11")
    ap.add_argument("--n-items", type=int, default=21, help="recordings, taken from the rooms in turn")
    ap.add_argument("--model", type=Path, default=Path("runs/crn_2_3.pt"))
    ap.add_argument("--levels-from", type=Path, default=Path("results/position_change_2_8_test.json"))
    ap.add_argument("--settings", type=Path, default=Path("results/walking_2_10_settings.json"))
    ap.add_argument("--grid", action="store_true", help="also try other settings of the estimate")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summarise", type=Path, default=None)
    args = ap.parse_args()
    if args.summarise:
        r = json.loads(args.summarise.read_text(encoding="utf-8"))
        r["summary"] = summarise(r["items"])
        show(r["summary"])
        args.summarise.write_text(json.dumps(r), encoding="utf-8")
        return
    if not args.out:
        ap.error("needs --out")
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    stored = json.loads(args.levels_from.read_text(encoding="utf-8"))["args"]
    level = {Path(m.replace("\\", "/")).name: v for m, v in zip(stored["model"], stored["levels"])}[args.model.name]
    chosen = json.loads(args.settings.read_text(encoding="utf-8"))["chosen"]
    chosen = {f: [v[ws.SPEEDS.index(q)] for q in SPEEDS] for f, v in chosen.items()}
    t0, result = time.time(), {"args": tc.to_json(args)}
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args, level, chosen)) as pool:
        if args.grid:
            tried = list(pool.map(_grid, range(7)))
            result["grid"] = {k: np.mean([t[k] for t in tried], axis=0).tolist() for k in tried[0]}
            for k, v in sorted(result["grid"].items(), key=lambda q: -np.mean(q[1])):
                print(f"{k}: " + " ".join(f"{q:.2f}" for q in v), flush=True)
        items = []
        for item in pool.map(_score, range(args.n_items)):
            items.append(item)
            print(f"{len(items)}/{args.n_items} recordings, {time.time() - t0:.0f} s", flush=True)
    result["items"] = items
    args.out.write_text(json.dumps(result), encoding="utf-8")
    result["summary"] = summarise(items)
    show(result["summary"])
    args.out.write_text(json.dumps(result), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
