"""Is the network of step 2.3 short of rooms and speakers, or is its design the limit? (looked at before step 2.17)

    python scripts/check_data_limit.py --jobs 4 --out results/data_limit_2_17.json    # 17 min

New draws of 3 s from the training and the validation speakers, each in the training and in the validation rooms. A network that is short of data does better on what it was trained on. Two groups of four
trainings: step 2.3 (33 h of audio) and the control of step 2.7 (117 h, same rooms and speakers). The test rooms are not touched.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.audio import si_sdr  # noqa: E402
from awm.hybrid import hybrid_rirs  # noqa: E402
from awm.models import load_model  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.speech import ReverbSpeechDataset, list_librispeech, load_rirs, split_by_speaker  # noqa: E402

GROUPS = {"step 2.3, 33 h": [f"runs/crn_2_3{s}.pt" for s in ("", "_seed2", "_seed3", "_seed4")],
          "control of step 2.7, 117 h": [f"runs/crn_2_7_control_seed{s}.pt" for s in (1, 2, 3, 4)]}


def _start(speakers, rooms, n_items):
    global ds, nets
    no_power_throttling()
    torch.set_num_threads(1)  # several processes with one thread each are faster than one with many
    speech = split_by_speaker(list_librispeech(Path("data/LibriSpeech/dev-clean")))[speakers]
    ds = ReverbSpeechDataset(speech, hybrid_rirs(load_rirs(Path("data/rirs.npz"), rooms)), n_items=n_items, crop_s=3.0, seed=777, f_hi=None)
    nets = {name: [load_model(Path(f)).eval() for f in files] for name, files in GROUPS.items()}


@torch.no_grad()
def _score(i):
    """SI-SDR of the input and, for each group, the gain, mean of its trainings."""
    x, y = ds[i]
    before = si_sdr(x, y)
    return [before] + [float(np.mean([si_sdr(net.enhance(torch.tensor(x[None]))[0].numpy(), y) for net in group])) - before for group in nets.values()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-items", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    rows = []
    for speakers, rooms in (("train", "train"), ("train", "val"), ("val", "train"), ("val", "val")):
        with ProcessPoolExecutor(args.jobs, initializer=_start, initargs=(speakers, rooms, args.n_items)) as pool:
            before, *groups = np.array(list(pool.map(_score, range(args.n_items), chunksize=5))).T
        row = {"speakers": speakers, "rooms": rooms, "input": float(before.mean())}
        row |= {name: [float(g.mean()), float(1.96 * g.std(ddof=1) / len(g) ** 0.5)] for name, g in zip(GROUPS, groups)}  # over items
        rows.append(row)
        print(f"{speakers} speakers, {rooms} rooms, input {row['input']:.2f} dB: " + ", ".join(f"{n} {row[n][0]:+.2f} +- {row[n][1]:.2f}" for n in GROUPS), flush=True)
    args.out.write_text(json.dumps({"n_items": args.n_items, "rows": rows}, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
