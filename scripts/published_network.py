"""Do networks that other people trained and published remove enough reverberation to meet the filters? (step 2.16)

    python scripts/fetch_published.py --out data/published
    python scripts/published_network.py --jobs 5 --out results/published_2_16.json    # 4 min

The rules are in PLAN.md, step 2.16: on the 40 validation recordings of step 2.15 (10 s from the start) a candidate has to gain at least 1.0 dB and to wait for at most 64 ms. Only the best of those
would have met the filters on the test sets. None does, so no test set is touched here. The candidates and how they are run: `awm.published`.

Checked for each of them: how long it waits for the input, a constant delay of the output, the difference to the authors' own output of their example, the level.
Reported next to the gain: that against a target with 100 ms of early reflections instead of 50. Added after a trial on three recordings, in which one network made things worse: targets with
shorter reflections, STOI, and dry speech with noise, which shows whether the networks are run as they should be.
"""
import argparse
import copy
import functools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import first_seconds as fs  # noqa: E402
import position_change as pc  # noqa: E402
import real_recordings as rr  # noqa: E402
import time_course as tc  # noqa: E402
from awm.audio import si_sdr, si_sdr_windows  # noqa: E402
from awm.crn_numpy import apply_mask, mask_numpy  # noqa: E402
from awm.metrics import stoi  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.published import FS, SPECS, delay, istft, load, lookahead, stft  # noqa: E402

OURS = "our network"
LEAST_GAIN, MOST_AHEAD = 1.0, 64  # dB on the validation rooms; ms
EARLY_MS = (50, 100, 20, 5, 1)  # early reflections in the target; the first one decides
SNR = 5.0  # dB, of the check with noise


@functools.lru_cache(maxsize=None)
def network(name, folder, shift=0):
    return load(name, folder, shift=shift)


def _score(i):
    """Of validation recording i, for every candidate and our network: delay, factor to the level of the target, gains per second against targets with `EARLY_MS` of early reflections, STOI gain."""
    (folder, spec), nets, _, shifts = rr._state
    ds, targets = fs.dataset(spec), []
    for ms in EARLY_MS:
        here = copy.copy(ds)
        here.early_ms = float(ms)
        x, y = tc.recording(here, i, 10)
        targets.append(y)
    y = targets[0]
    estimates = {n: network(n, folder, s).enhance(x) for n, s in shifts.items()} | {OURS: apply_mask(mask_numpy(nets[0], x), x)}
    gain = lambda e, t: [None if np.isnan(v) else round(float(v), 4) for v in si_sdr_windows(e, t, ds.fs) - si_sdr_windows(x, t, ds.fs)]
    return {n: {"delay": delay(e, y), "level": float(np.dot(e, y) / np.dot(e, e)), "gains": [gain(e, t) for t in targets], "stoi": float(stoi(y, e, ds.fs) - stoi(y, x, ds.fs))}
            for n, e in estimates.items()}


def with_noise(ds, folder, n=10):
    """SI-SDR (dB) of dry speech with white noise at `SNR`, after each network. Mean over n validation utterances of up to 8 s."""
    rng, out = np.random.default_rng(0), {name: [] for name in SPECS}
    for i in range(n):
        s = ds.clean(ds.draw(i)["utterance"])[: 8 * FS]
        w = rng.standard_normal(len(s))
        x = s + w * np.sqrt(np.mean(s**2) / np.mean(w**2)) * 10 ** (-SNR / 20)
        x *= ds.level / np.sqrt(np.mean(x**2))
        for name in SPECS:
            out[name].append(si_sdr(network(name, folder).enhance(x), s))
    return {name: float(np.mean(v)) for name, v in out.items()}


def example_error(name, folder):
    """dB of the difference to the authors' own output of their example, relative to that output. 16 bits leave about -70 dB."""
    import soundfile as sf

    net = network(name, folder)
    if not net.spec.example:
        return None
    x, y = (sf.read(Path(folder) / f)[0] for f in net.spec.example)
    e = istft(net.frames(stft(x, net.spec))[0], net.spec)  # framed as in their code, without samples added at the end
    n = min(len(e), len(y))
    return float(10 * np.log10(np.mean((e[:n] - y[:n]) ** 2) / np.mean(y[:n] ** 2)))


def suitable(rows):
    """The best mean gain among the candidates that wait for at most 64 ms and gain at least 1.0 dB. None if there is none."""
    fit = [r for r in rows if r["look-ahead ms"] <= MOST_AHEAD and r["gain"][0] >= LEAST_GAIN]
    return max(fit, key=lambda r: r["gain"][0])["name"] if fit else None


def choose(args):
    folder, n = str(args.published), args.n_items or 40
    spec = json.dumps({**fs.VALIDATION[fs.START], "n_items": 40})
    ds = fs.dataset(spec)
    rooms = np.array([ds.draw(i)["room"] for i in range(n)])
    run = lambda shifts: rr.run(_score, list(range(n)), args, ((folder, spec), args.model, [1.0], shifts))
    scores = run({name: 0 for name in SPECS})
    delays = {name: [s[name]["delay"] for s in scores] for name in SPECS}
    shifts = {name: int(np.median(d)) for name, d in delays.items()}
    if any(shifts.values()):
        scores = run(shifts)
    noise, x, rows = with_noise(ds, folder), tc.recording(ds, 0, 10)[0][: 3 * FS], []
    for name in (*SPECS, OURS):
        curves = {ms: tc.curve(np.array([s[name]["gains"][k] for s in scores], dtype=float), rooms, pc.few(rooms)) for k, ms in enumerate(EARLY_MS)}
        first, better = curves[EARLY_MS[0]], tc.interval(tc.by_room(np.array([[s[name]["stoi"]] for s in scores]), rooms), pc.few(rooms))
        row = {"name": name, "gain": first["all"], "by_second": first["mean"], "gain by early ms": {ms: c["all"] for ms, c in curves.items()},
               "STOI gain": [float(v[0]) for v in better], "level": float(np.median([s[name]["level"] for s in scores]))}
        if name in SPECS:
            net, t0 = network(name, folder, shifts[name]), time.time()
            net.enhance(x)
            factor = (time.time() - t0) / (len(x) / FS)
            row |= {"look-ahead ms": 1000 * lookahead(net.enhance, x, net.spec.hop) / FS, "real-time factor": factor, "shift": shifts[name],
                    "delays": sorted(set(delays[name])), "example error dB": example_error(name, folder), "SI-SDR with noise": noise[name]}
        rows.append(row)
    return {"args": tc.to_json(args), "rooms": rooms.tolist(), "candidates": rows, "chosen": suitable(rows[:-1]), "scores": scores}


def show(result):
    cell = lambda c, d=2: f"{c[0]:+.{d}f} +- {c[1]:.{d}f}"
    print(f"{len(result['rooms'])} recordings in {len(set(result['rooms']))} rooms")
    print("| network | waits for (ms) | delay removed (samples) | difference to the authors' example (dB) | real-time factor | dry speech with noise, " + f"{SNR:g} dB before |\n" + "|---" * 6 + "|")
    for r in result["candidates"][:-1]:
        example = "none" if r["example error dB"] is None else f"{r['example error dB']:.0f}"
        print(f"| {r['name']} | {r['look-ahead ms']:.1f} | {r['shift']} (found {r['delays']}) | {example} | {r['real-time factor']:.2f} | {r['SI-SDR with noise']:.1f} dB |")
    print("\n| network | gain (dB) | second 1 | second 2 | STOI gain | " + " | ".join(f"gain, {ms} ms" for ms in EARLY_MS[1:]) + " |\n" + "|---" * (len(EARLY_MS) + 4) + "|")
    for r in result["candidates"]:
        print(f"| {r['name']} | {cell(r['gain'])} | " + " | ".join(f"{v:+.2f}" for v in r["by_second"][:2]) + f" | {cell(r['STOI gain'], 3)} | " + " | ".join(cell(r["gain by early ms"][ms]) for ms in EARLY_MS[1:]) + " |")
    print(f"at least {LEAST_GAIN} dB and at most {MOST_AHEAD} ms: {result['chosen'] or 'none of them'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--published", type=Path, default=Path("data/published"), help="folder of the weight files")
    ap.add_argument("--model", type=Path, nargs=1, default=[Path("runs/crn_2_3.pt")], help="our network, for comparison")
    ap.add_argument("--n-items", type=int, default=None, help="fewer recordings, for a trial")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    no_power_throttling()
    result = choose(args)
    show(result)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
