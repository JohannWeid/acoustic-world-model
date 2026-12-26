"""Two checks of the walking speaker on simulated rooms, before measured ones are used.

    python scripts/check_walking.py --jobs 4 --out results/walking_2_10_check.json   # validation rooms, about 5 min
    python scripts/check_walking.py --faded --n-items 20 --jobs 3 --out results/walking_2_11_check.json   # 24 min
    python scripts/check_walking.py --show results/walking_2_11_check.json                    # tables again

Without --faded: is the simulation of step 2.10 comparable to the hybrid impulse responses of step 2.3?
The speaker stands still, on the validation recordings of `scripts/walking_speaker.py`. Every recording is made twice from the same solver
response, speech and place: once with `awm.walking`, once with `hybrid_rir` (noise tail from the direct sound on, target 50 ms after it).
Compared are the input and the gain of the first network and of online WPE with
the setting of step 2.6 in the seconds 11 to 20.

With --faded: would impulse responses like those of the TAU-SRIR DB (step 2.11) give the same answer as the continuous simulation? They
exist only every few centimetres and are 300 ms long. The recordings of step 2.10 at 0 and 1.0 m/s are made again by `walking.talk_between` from single
responses of the same simulated room every 3, 6 and 10 cm, whole and, every 3 cm, cut to 300 ms. At 0 m/s the speaker stands on the nearest of these places.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import time_course as tc  # noqa: E402
import walking_speaker as ws  # noqa: E402
from awm.audio import si_sdr_windows  # noqa: E402
from awm.crn_numpy import apply_mask, load_model, mask_numpy  # noqa: E402
from awm.hybrid import hybrid_rir  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.walking import WalkingRoom, along_path, sample_path, talk_between  # noqa: E402
from position_change import paired  # noqa: E402

GRID, CUT_CM, CUT_SECONDS, STANDING, FAST = (3, 6, 10), 3, 0.3, 0, len(ws.SPEEDS) - 1  # cm; --faded
_state = None


def _init(args):
    global _state
    no_power_throttling()
    stored = json.loads(args.levels_from.read_text(encoding="utf-8"))["args"]
    level = dict(zip((Path(m.replace("\\", "/")).name for m in stored["model"]), stored["levels"]))[args.model.name]
    chosen = json.loads(args.settings.read_text(encoding="utf-8"))["chosen"]
    _state = ws.Walkers(args.speech, "val", 0, 200, args.n_items), load_model(args.model), level, chosen


def _faded(i):
    """{variant: {speed index: gains of input, network, online WPE, DNN-WPE in every second}}, and the decay time of the room."""
    walkers, net, level, chosen = _state
    _, spec = walkers.room(i)
    rng, fs = np.random.default_rng([0, i, 2]), ws.FS
    path = sample_path(rng, spec.room, spec.source, ws.LENGTH)
    start, forward = rng.uniform(0, ws.LENGTH), bool(rng.integers(2))
    room = WalkingRoom(spec.room, spec.source, path, np.random.default_rng([0, i, 3]), duration=ws.RIR_SECONDS, engine=walkers.engine)
    n = int((ws.SECONDS + ws.RIR_SECONDS) * fs)
    speech = walkers.speech._speech(i, ws.SECONDS + ws.RIR_SECONDS - walkers.speech.crop / fs)[0][-n:]
    walk = lambda k: along_path(np.arange(n) / fs - ws.RIR_SECONDS, ws.SPEEDS[k], start, forward, ws.LENGTH)
    recordings = {"continuous": room.talk(speech, [walk(STANDING), walk(FAST)])}
    click = np.zeros(int(ws.RIR_SECONDS * fs) + 100)
    click[100] = 1.0  # not at 0, where half of it would be cut off
    for cm in GRID:
        nodes = np.linspace(0, ws.LENGTH, int(round(100 * ws.LENGTH / cm)) + 1)
        h = np.stack([x[100:] for x, _ in room.talk(click, [np.full(len(click), u) for u in nodes])])
        early = np.round(np.interp(nodes, room.nodes, room.arrival) + 0.05 * fs).astype(int)
        places = [np.full(n, nodes[np.argmin(np.abs(nodes - start))]), walk(FAST)]
        recordings[f"every {cm} cm"] = talk_between(speech, places, nodes, h, early)
        if cm == CUT_CM:
            recordings[f"every {cm} cm, {1e3 * CUT_SECONDS:.0f} ms"] = talk_between(speech, places, nodes, h[:, : int(CUT_SECONDS * fs)], early)
    out = {}
    for name, both in recordings.items():
        out[name] = {}
        for k, (x, y) in zip((STANDING, FAST), both):
            g = 0.05 / np.sqrt(np.mean(x[-walkers.speech.crop :] ** 2))
            x, y = (g * v[-ws.SECONDS * fs :] for v in (x, y))
            base, mask = si_sdr_windows(x, y, fs), (level * mask_numpy(net, x)).astype(np.float32)
            estimates = (apply_mask(mask, x), *(tc.FILTERS[f](x, m, **chosen[f][k]) for f, m in ((ws.WPE, None), (ws.DNN_WPE, mask))))
            out[name][k] = [base, *(si_sdr_windows(e, y, fs) - base for e in estimates)]
    return out, spec.room.rt60


def show_faded(result):
    print(f"SI-SDR gain in dB, seconds 11 to 20, {len(result['rt60'])} simulated rooms, first network")
    for v, table in result["speeds"].items():
        print(f"{v} m/s\n| impulse responses | input | network | online WPE | DNN-WPE | network minus online WPE, change | network minus DNN-WPE, change |\n|---|---|---|---|---|---|---|")
        for name, r in table.items():
            print(f"| {name} | " + " | ".join("{:+.2f}".format(r[c][0]) for c in ("input", ws.NETWORK, ws.WPE, ws.DNN_WPE)) + " | "
                  + " | ".join("{:+.2f} +- {:.2f}, {:+.2f} +- {:.2f}".format(*r["lead"][f], *r["change"][f]) for f in (ws.WPE, ws.DNN_WPE)) + " |")
        print("change of the lead over online WPE by the cut, by decay time: " + ", ".join(f"{a:.2f} s {b:+.2f}" for a, b in zip(result["rt60"], result["change by the cut"][v])))


def faded(items, rooms):
    """Tables of --faded: gains, the lead of the network over both filters, and its change against the continuous simulation."""
    order = np.argsort([rt60 for _, rt60 in items])
    result = {"rt60": [float(items[i][1]) for i in order], "speeds": {}, "change by the cut": {}}
    for k in (STANDING, FAST):
        gains = {name: np.array([variants[name][k] for variants, _ in items], dtype=float) for name in items[0][0]}  # room, method, second
        lead = {name: {f: g[:, 1] - g[:, j] for j, f in ((2, ws.WPE), (3, ws.DNN_WPE))} for name, g in gains.items()}
        mean = lambda x: paired(x, 0 * x, rooms, ws.LATE)
        result["speeds"][str(ws.SPEEDS[k])] = {
            name: {**{c: mean(g[:, j]) for j, c in enumerate(("input", ws.NETWORK, ws.WPE, ws.DNN_WPE))},
                   "lead": {f: mean(x) for f, x in lead[name].items()},
                   "change": {f: paired(x, lead["continuous"][f], rooms, ws.LATE) for f, x in lead[name].items()}} for name, g in gains.items()}
        cut, whole = (np.nanmean(lead[name][ws.WPE][:, ws.LATE], axis=1) for name in (f"every {CUT_CM} cm, {1e3 * CUT_SECONDS:.0f} ms", f"every {CUT_CM} cm"))
        result["change by the cut"][str(ws.SPEEDS[k])] = (cut - whole)[order].tolist()
    return result


def _item(i):
    walkers, net, *_ = _state
    _, spec = walkers.room(i)
    n = int((ws.SECONDS + ws.RIR_SECONDS) * ws.FS)
    speech = walkers.speech._speech(i, ws.SECONDS + ws.RIR_SECONDS - walkers.speech.crop / ws.FS)[0][-n:]
    rng = np.random.default_rng([0, i, 2])
    path = sample_path(rng, spec.room, spec.source, ws.LENGTH)
    room = WalkingRoom(spec.room, spec.source, path, np.random.default_rng([0, i, 3]), duration=ws.RIR_SECONDS, engine=walkers.engine)
    k = int(rng.integers(len(room.nodes)))  # the speaker stands on a grid point of the path
    d = int(round(room.arrival[k]))
    pairs, gains = {"new": room.talk(speech, [np.full(n, room.nodes[k])])[0]}, {}
    h = hybrid_rir(room.low[k], spec.room.rt60, ws.FS, room.f_cross, np.random.default_rng([0, i, 4]), direct=d)
    pairs["old"] = tuple(fftconvolve(speech, x)[:n] for x in (h, h[: d + int(0.05 * ws.FS)]))
    for name, (x, y) in pairs.items():
        g = 0.05 / np.sqrt(np.mean(x[-walkers.speech.crop :] ** 2))
        x, y = (g * v[-ws.SECONDS * ws.FS :] for v in (x, y))
        base = si_sdr_windows(x, y, ws.FS)
        gains[name] = [base, si_sdr_windows(apply_mask(mask_numpy(net, x), x), y, ws.FS) - base,
                       si_sdr_windows(tc.FILTERS[tc.WPE](x, None, **tc.SETTINGS[tc.WPE]), y, ws.FS) - base]
    return gains, (room.tail_start - room.arrival[k]) / ws.FS * 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--model", type=Path, default=Path("runs/crn_2_3.pt"))
    ap.add_argument("--n-items", type=int, default=40)
    ap.add_argument("--levels-from", type=Path, default=Path("results/position_change_2_8_test.json"), help="--faded: level factor of the network")
    ap.add_argument("--settings", type=Path, default=Path("results/walking_2_10_settings.json"), help="--faded: settings of the filters")
    ap.add_argument("--faded", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--show", type=Path, help="print the tables of an earlier --faded")
    args = ap.parse_args()
    if args.show:
        return show_faded(json.loads(args.show.read_text(encoding="utf-8")))
    if not args.out:
        ap.error("needs --out")
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args,)) as pool:
        items = []
        for item in pool.map(_faded if args.faded else _item, range(args.n_items)):
            items.append(item)
            print(f"{len(items)}/{args.n_items}", end=" ", flush=True)
    print()
    room_ids = [i for i, _ in ws.rooms_of(0, 200, "val")]
    rooms = np.array([room_ids[i % len(room_ids)] for i in range(args.n_items)])
    if args.faded:
        result = {"args": tc.to_json(args), **faded(items, rooms)}
        show_faded(result)
        args.out.write_text(json.dumps(result), encoding="utf-8")
        return print(f"wrote {args.out}")
    result = {"args": tc.to_json(args), "tail_after_direct_ms": [float(f([t for _, t in items])) for f in (np.min, np.median, np.max)]}
    print("tail starts after the direct sound (ms): {:.1f}, median {:.1f}, at most {:.1f}".format(*result["tail_after_direct_ms"]))
    for k, name in enumerate(("input SI-SDR", ws.NETWORK, ws.WPE)):
        new, old = (np.array([g[which][k] for g, _ in items]) for which in ("new", "old"))
        result[name] = {"new": paired(new, 0 * new, rooms, ws.LATE), "old": paired(old, 0 * old, rooms, ws.LATE), "new minus old": paired(new, old, rooms, ws.LATE)}
        print(f"{name}: " + ", ".join("{} {:+.2f} +- {:.2f}".format(a, *b) for a, b in result[name].items()))
    new, old = (np.array([g[which][1] - g[which][2] for g, _ in items]) for which in ("new", "old"))
    result["network minus online WPE"] = {"new": paired(new, 0 * new, rooms, ws.LATE), "old": paired(old, 0 * old, rooms, ws.LATE), "new minus old": paired(new, old, rooms, ws.LATE)}
    print("network minus online WPE: " + ", ".join("{} {:+.2f} +- {:.2f}".format(a, *b) for a, b in result["network minus online WPE"].items()))
    args.out.write_text(json.dumps(result), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
