"""Reward of every tile in held-out rooms (milestone 4), the table behind the placement results.

    python scripts/placement_table.py --out results/placement_table_4.json
    python scripts/placement_table.py --model runs/step_3_1.pt --n-rooms 10 --fields 1 --out results/placement_table_4_surrogate.json
    python scripts/placement_table.py --single-source --n-rooms 10 --fields 2 --out results/placement_table_4_single_source.json

For each of `--n-rooms` test rooms (seed 30 000, never used in training) and each of `--fields` fields
drawn in it, the reward of all 64 tiles, computed with the solver (PyTorch, float32) or, with `--model`,
with the one-step surrogate and both of its corrections. Field 0 of a room is the *search* field: what a
search method may evaluate. The others are *test* fields, on which every method's choice is scored, so
that no method is scored on the field it searched with. Field k of room i is the same in every run.
`--single-source` draws fields of one bump instead, the variant set aside because the tile under the
bump's peak is the best one; the script counts how often.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.placement import N_STEPS, TILE, held_out_rooms, n_actions, rewards, tile_air_fraction  # noqa: E402

def peak_tile(f: np.ndarray) -> int:
    r, c = np.unravel_index(np.argmax(np.abs(f)), f.shape)
    return int((r // TILE) * (f.shape[1] // TILE) + c // TILE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rooms", type=int, default=20)
    ap.add_argument("--fields", type=int, default=5, help="field 0 is for searching, the rest for scoring")
    ap.add_argument("--n-steps", type=int, default=N_STEPS)
    ap.add_argument("--model", type=Path, default=None, help="surrogate instead of the solver")
    ap.add_argument("--single-source", action="store_true", help="one bump per field instead of many")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    model = None
    if args.model:
        from awm.surrogate import load_step_model

        model = load_step_model(args.model)

    rooms = held_out_rooms(args.n_rooms, args.fields, single_source=args.single_source)
    t0 = time.time()
    table, base, info = [], [], []
    for i, (world, fields) in enumerate(rooms):
        r, b = rewards([(world, f) for f in fields], [np.arange(n_actions())] * len(fields), args.n_steps, model)
        table.append(r.tolist())
        base.append(b.tolist())
        source = [peak_tile(f) for f in fields]
        info.append({"rt60": world.rt60, "solid_fraction": float(1 - world.air.mean()),
                     "tile_air_fraction": tile_air_fraction(world.air).round(4).tolist(),
                     "tile_of_field_peak": source, "best_tile": np.argmax(r, axis=1).tolist()})
        print(f"room {i:2d}: RT60 {world.rt60:.2f} s, energy left without patch {np.mean(b):.3f}, "
              f"best tile {np.mean(r, axis=0).max():.2f} dB, median {np.median(np.mean(r, axis=0)):.2f} dB "
              f"({time.time() - t0:.0f} s)")
    if args.single_source:
        hits = sum(b == s for room in info for b, s in zip(room["best_tile"], room["tile_of_field_peak"]))
        print(f"best tile = tile of the field's peak in {hits} of {args.n_rooms * args.fields} fields")
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    env = {"python": platform.python_version(), "cpu": platform.processor(), "torch": torch.__version__,
           "threads": torch.get_num_threads(), "seconds": round(time.time() - t0, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"args": meta, "env": env, "simulator": "surrogate" if model else "solver",
                                    "rewards_db": table, "energy_left_without_patch": base, "rooms": info}))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
