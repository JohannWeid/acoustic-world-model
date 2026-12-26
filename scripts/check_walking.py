"""Is the simulation of the walking speaker (step 2.10) comparable to the hybrid impulse responses of step 2.3?

    python scripts/check_walking.py --jobs 4 --out results/walking_2_10_check.json   # validation rooms, about 5 min

The speaker stands still, on the validation recordings of `scripts/walking_speaker.py`. Every recording is made twice from the same solver
response, speech and place: once with `awm.walking`, once with `hybrid_rir` (noise tail from the direct sound on, target 50 ms after it).
Compared are the input and the gain of the first network and of online WPE with
the setting of step 2.6 in the seconds 11 to 20.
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
from awm.walking import WalkingRoom, sample_path  # noqa: E402
from position_change import paired  # noqa: E402

_state = None


def _init(args):
    global _state
    no_power_throttling()
    _state = ws.Walkers(args.speech, "val", 0, 200, args.n_items), load_model(args.model)


def _item(i):
    walkers, net = _state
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
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args,)) as pool:
        items = list(pool.map(_item, range(args.n_items)))
    room_ids = [i for i, _ in ws.rooms_of(0, 200, "val")]
    rooms = np.array([room_ids[i % len(room_ids)] for i in range(args.n_items)])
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
