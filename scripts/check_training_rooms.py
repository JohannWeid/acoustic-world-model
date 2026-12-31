"""Do the networks of step 2.17 do better in the rooms they were trained in than in the validation rooms?

    python scripts/check_training_rooms.py --jobs 4 --out results/training_rooms_2_17.json    # 1 h 55 min
    python scripts/check_training_rooms.py --summarise results/training_rooms_2_17.json               # the summary again from the stored gains

New draws of 4 s with the validation speakers, once in the 1000 training rooms of step 2.17 and once in the validation rooms. A network that remembers its rooms is better in the first than in the second. Our
network of step 2.3 was trained in other rooms: its two numbers show whether one group of rooms is simply harder. First training of each. The training speakers (`train-clean-100`) are only in Colab, so this
says nothing about them. The test rooms are not touched.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import time_course as tc  # noqa: E402
from awm.audio import si_sdr  # noqa: E402
from awm.hybrid import hybrid_rirs  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.speech import ReverbSpeechDataset, list_librispeech, load_rirs, split_by_speaker  # noqa: E402

ROOMS = {"training rooms": ("data/rirs_many.npz", "train"), "validation rooms": ("data/rirs.npz", "val")}
NETWORKS = {"online SpatialNet": "runs/step_2_17/runs/spatialnet_2_17_seed1.pt", "our network after the same training": "runs/step_2_17/runs/ours_2_17_seed1.pt",
            "our network of step 2.3 (trained in other rooms)": "runs/crn_2_3.pt"}


def _start(group, n_items):
    global ds, nets
    import torch

    from awm.models import load_model
    from awm.spatialnet import load_spatialnet

    no_power_throttling()
    torch.set_num_threads(1)
    file, split = ROOMS[group]
    speech = split_by_speaker(list_librispeech(Path("data/LibriSpeech/dev-clean")))["val"]
    ds = ReverbSpeechDataset(speech, hybrid_rirs(load_rirs(Path(file), split)), n_items=n_items, crop_s=4.0, seed=2170, f_hi=None)
    nets = [(load_spatialnet if "SpatialNet" in name else load_model)(Path(f)).eval() for name, f in NETWORKS.items()]


def _score(i):
    """The room, the SI-SDR of the input and the gain of each network."""
    import torch

    x, y = ds[i]
    before = si_sdr(x, y)
    with torch.no_grad():
        return [ds.draw(i)["room"], before] + [si_sdr(net.enhance(torch.tensor(x[None]))[0].numpy(), y) - before for net in nets]


def summary(rows) -> dict:
    """Mean over rooms and 95 % half width of the input's SI-SDR and of each gain."""
    rows = np.array(rows, dtype=float)
    rooms, values = rows[:, 0], rows[:, 1:]
    means = np.array([values[rooms == r].mean(axis=0) for r in np.unique(rooms)])
    mean, half = tc.interval(means, len(means) < 20)
    return {"rooms": len(means), **{name: [float(m), float(h)] for name, m, h in zip(("input", *NETWORKS), mean, half)}}


def remembered(items) -> dict:
    """How much more each network of step 2.17 is ahead of our network of step 2.3 in its training rooms than in the validation rooms, with the 95 % half width (two separate groups of rooms)."""
    out = {}
    for k, name in enumerate(list(NETWORKS)[:2]):
        leads = []
        for group in ROOMS:
            rows = np.array(items[group], dtype=float)
            leads.append(np.array([(rows[rows[:, 0] == r, 2 + k] - rows[rows[:, 0] == r, 4]).mean() for r in np.unique(rows[:, 0])]))
        a, b = leads
        out[name] = [float(a.mean() - b.mean()), float(1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))]
    return out


def finish(result, path):
    result["summary"] = {group: summary(rows) for group, rows in result["items"].items()}
    result["remembered"] = remembered(result["items"])
    for name, (m, h) in result["remembered"].items():
        print(f"{name}, lead over our network of step 2.3, training rooms minus validation rooms: {m:+.2f} +- {h:.2f} dB")
    path.write_text(json.dumps(result), encoding="utf-8")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--summarise", type=Path)
    ap.add_argument("--n-items", type=int, default=150)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    if args.summarise:
        return finish(json.loads(args.summarise.read_text(encoding="utf-8")), args.summarise)
    if not args.out:
        ap.error("--out or --summarise is needed")
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    result = {"n_items": args.n_items, "summary": {}, "items": {}}
    for group in ROOMS:
        with ProcessPoolExecutor(args.jobs, initializer=_start, initargs=(group, args.n_items)) as pool:
            rows = [[float(v) for v in r] for r in pool.map(_score, range(args.n_items))]
        result["items"][group], result["summary"][group] = rows, summary(rows)
        s = result["summary"][group]
        print(f"{group} ({s['rooms']}), input {s['input'][0]:.2f} dB: " + ", ".join(f"{n} {s[n][0]:+.2f} +- {s[n][1]:.2f}" for n in NETWORKS), flush=True)
    finish(result, args.out)


if __name__ == "__main__":
    main()
