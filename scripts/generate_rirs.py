"""Simulate room impulse responses for random rooms.

    python scripts/generate_rirs.py --n-rooms 200 --mics-per-room 4 --out data/rirs.npz

One simulation per room gives all of its microphones. Rooms are split into train/val/test by room,
not by microphone, so that no room appears in two splits.

Step 5.4, the same rooms with the solver at 48 kHz (valid to 3.4 kHz instead of 1.1), stored at 16 kHz:

    python scripts/generate_rirs.py --oversample 3 --engine cpu --only-split test --out data/rirs_48k.npz

--only-split simulates one split only; the other rooms keep their index and are marked "none".
--jobs runs rooms in parallel processes (numpy engine; the kernels use threads themselves). The file also
stores the arrival time of the direct sound at every microphone, from the geometry (`arrival`, in s), and since step
2.8 the positions of the microphones (`mics`, in m).
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.process import no_power_throttling  # noqa: E402
from awm.rooms import arrival_times, room_rirs, sample_room_spec  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rooms", type=int, default=200)
    ap.add_argument("--mics-per-room", type=int, default=4)
    ap.add_argument("--duration", type=float, default=1.2, help="RIR length in seconds")
    ap.add_argument("--fs", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--oversample", type=int, default=1, help="solver rate = this times --fs, on a finer grid")
    ap.add_argument("--engine", default="numpy", choices=["numpy", "cpu", "cuda"], help="cpu, cuda: fast kernels")
    ap.add_argument("--only-split", choices=["train", "val", "test"], default=None)
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes")
    ap.add_argument("--out", type=Path, default=Path("data/rirs.npz"))
    args = ap.parse_args()
    no_power_throttling()

    rng = np.random.default_rng(args.seed)
    n_samples = int(args.duration * args.fs)
    rirs = np.zeros((args.n_rooms, args.mics_per_room, n_samples), dtype=np.float32)
    meta = np.zeros((args.n_rooms, 4))  # width, height, rt60, valid_bandwidth
    arrival = np.zeros((args.n_rooms, args.mics_per_room))
    mics = np.zeros((args.n_rooms, args.mics_per_room, 2))
    split = np.array(["train"] * args.n_rooms, dtype="<U5")
    order = rng.permutation(args.n_rooms)
    split[order[int(0.8 * args.n_rooms) : int(0.9 * args.n_rooms)]] = "val"
    split[order[int(0.9 * args.n_rooms) :]] = "test"

    todo = []
    for i in range(args.n_rooms):
        spec = sample_room_spec(rng, n_mics=args.mics_per_room, fs=args.fs)
        meta[i] = (spec.room.width, spec.room.height, spec.room.rt60, args.oversample * spec.room.valid_bandwidth)
        arrival[i], mics[i] = arrival_times(spec), spec.mics
        if args.only_split and split[i] != args.only_split:
            split[i] = "none"
        else:
            todo.append((i, spec))

    t0 = time.time()
    run = partial(room_rirs, duration=args.duration, oversample=args.oversample, engine=args.engine)
    with ProcessPoolExecutor(args.jobs, initializer=no_power_throttling) if args.jobs > 1 else nullcontext() as pool:
        results = (pool.map if pool else map)(run, [spec for _, spec in todo])
        for done, ((i, _), h) in enumerate(zip(todo, results), start=1):
            rirs[i] = h
            if done % 10 == 0:
                print(f"{done} rooms, {time.time() - t0:.0f} s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, rirs=rirs, meta=meta, split=split, fs=args.fs, arrival=arrival, mics=mics,
                        sim_fs=args.oversample * args.fs, engine=args.engine)
    print(f"saved {args.out}: {rirs.shape}, splits: " + ", ".join(f"{s}={(split == s).sum()}" for s in ("train", "val", "test")))


if __name__ == "__main__":
    main()
