"""Step 2.7: how far back does the network's state matter? Added after the test result was known, on validation rooms.

    python scripts/check_memory.py --threads 4 --out results/memory_check_2_7.json

Every network runs over recordings of 21 s twice: once in one go, once with a fresh state every 3 s. Scored is what the
fresh state costs (SI-SDR in one go minus with resets) in the first, second and third second after each reset. The first piece
is left out: there both ways differ only by the STFT frames at its end, which the reset cuts off.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import time_course as tc  # also makes awm importable
from awm.audio import si_sdr_windows
from awm.process import no_power_throttling

PIECE = 3  # seconds, as in the training of the control


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rirs", type=Path, default=Path("data/rirs.npz"))
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--groups", nargs="+", default=["long", "control"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--n-items", type=int, default=40)
    ap.add_argument("--seconds", type=int, default=21)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import torch

    from awm.long_training import enhance
    from awm.models import load_model

    no_power_throttling()
    torch.set_num_threads(args.threads)
    nets = {(g, s): load_model(args.runs / f"crn_2_7_{g}_seed{s}.pt") for g in args.groups for s in args.seeds}
    ds = tc.dataset(argparse.Namespace(**vars(args), measured=None, new_rooms=None, split="val", seed=0))
    rooms = np.array([ds.draw(i)["room"] for i in range(args.n_items)])
    cost, t0 = {k: [] for k in nets}, time.time()
    for i in range(args.n_items):
        x, y = tc.recording(ds, i, args.seconds)
        x = torch.tensor(x[None], dtype=torch.float32)
        for k, net in nets.items():
            with torch.inference_mode():
                kept, reset = (enhance(net, x, PIECE * ds.fs, forget)[0].double().numpy() for forget in (False, True))
            cost[k].append(si_sdr_windows(kept, y, ds.fs) - si_sdr_windows(reset, y, ds.fs))
        if (i + 1) % 5 == 0:
            print(f"{i + 1}/{args.n_items} items, {time.time() - t0:.0f} s", flush=True)

    result = {}
    for g in args.groups:
        mean = np.mean([cost[g, s] for s in args.seeds], axis=0)
        first = np.nanmax(np.abs(mean[:, :PIECE]))
        after = np.nanmean(mean[:, PIECE:].reshape(args.n_items, -1, PIECE), axis=1)  # (items, second after the reset)
        m, h = tc.interval(tc.by_room(after, rooms))
        result[g] = {"mean": m.tolist(), "half": h.tolist(), "largest_difference_in_first_piece": float(first)}
        print(f"{g}: cost of a fresh state in second 1, 2, 3 after it: " + ", ".join(f"{a:+.3f} +- {b:.3f} dB" for a, b in zip(m, h))
              + f" (first piece: at most {first:.1e} dB)")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"args": tc.to_json(args), "n_rooms": len(set(rooms.tolist())), "cost_of_a_fresh_state": result}, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
