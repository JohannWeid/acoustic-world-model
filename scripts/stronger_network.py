"""Step 2.17: is online SpatialNet stronger than our network, and does it keep the lead over the filters for longer?

    python scripts/stronger_network.py --enhance --sets val_start val_change --seeds 1 --device cuda --keep DIR    # where the networks were trained, a minute
    python scripts/stronger_network.py --choose --keep DIR --jobs 4 --out results/stronger_2_17_choice.json        # on the laptop

The rules are in PLAN.md, step 2.17. SpatialNet is too slow for the laptop's CPU, so its outputs are computed next to the training and stored (DIR/estimates, 16 bit, one scale for each recording); every score is
computed from them here. --choose is the decision on the 40 validation recordings of step 2.15, with the first training of each network. SpatialNet goes on to the test sets only if it gains at least 0.5 dB more
than our network after the same training and than the four networks of step 2.3; our network after the longer training only if it gains at least 0.2 dB more than those.
"""
import argparse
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
import walking_speaker as ws  # noqa: E402
from awm.audio import si_sdr_windows  # noqa: E402
from awm.crn_numpy import enhance_numpy  # noqa: E402

NETWORKS = {"spatialnet": "online SpatialNet", "ours": "our network, trained for longer"}
OLD = "our network of step 2.3, four trainings"
STRONGER, WORTH_IT = 0.5, 0.2  # dB on the validation rooms
VALIDATION = {"val_start": (fs.START, 40, fs.VALIDATION[fs.START]), "val_change": (fs.CHANGE, 40, fs.VALIDATION[fs.CHANGE])}
SETS = VALIDATION | {name: s[:3] for name, s in fs.SETS.items()}  # {name: (kind, recordings, dataset)}


def recording(name: str, i: int):
    """(reverberant, target) of recording i of a set of step 2.15."""
    kind, n, spec = SETS[name]
    ds = fs.dataset(json.dumps({**spec, "n_items": n}))
    return tc.recording(ds, i, 10) if kind == fs.START else pc.recordings(ds, i)[pc.MOVED]


def pack(estimates: np.ndarray) -> dict:
    """16 bit with one scale for each recording: the rounding is about 90 dB below the loudest sample."""
    scale = np.abs(estimates).max(axis=1) / 32767
    return {"estimates": np.round(estimates / scale[:, None]).astype(np.int16), "scale": scale}


def unpack(stored) -> np.ndarray:
    return stored["estimates"].astype(np.float64) * stored["scale"][:, None]


def enhance(args):
    import torch

    from awm.models import load_model
    from awm.spatialnet import load_spatialnet

    folder = args.keep / "estimates"
    folder.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        n, inputs = args.n_items or SETS[name][1], None
        for network in args.networks:
            for seed in args.seeds:
                out = folder / f"{name}_{network}_seed{seed}.npz"
                if out.exists():
                    print(f"{out.name} is there already")
                    continue
                if inputs is None:
                    inputs = np.stack([recording(name, i)[0] for i in range(n)]).astype(np.float32)
                model, t0 = {"ours": load_model, "spatialnet": load_spatialnet}[network](args.keep / "runs" / f"{network}_2_17_seed{seed}.pt", args.device), time.time()
                with torch.no_grad():
                    y = np.concatenate([model.enhance(torch.tensor(inputs[i : i + 2], device=args.device)).cpu().numpy() for i in range(0, n, 2)])
                np.savez(out, **pack(y), inputs=inputs[:, ::1600])
                print(f"{out.name}: {n} recordings, {time.time() - t0:.0f} s", flush=True)


def estimates_of(keep: Path, name: str, network: str, seed: int) -> np.ndarray:
    return unpack(np.load(keep / "estimates" / f"{name}_{network}_seed{seed}.npz"))


def _old(i):
    """Input, target and the outputs of the networks of step 2.3 for validation recording i, as gains per second."""
    _, nets, *_ = rr._state
    x, y = recording("val_start", i)
    base = si_sdr_windows(x, y, 16000)
    return [(si_sdr_windows(enhance_numpy(net, x), y, 16000) - base).tolist() for net in nets]


def same_inputs(stored: np.ndarray, name: str, i: int) -> bool:
    """Were the outputs computed from the recordings that are scored here? The rooms are simulated on both machines and differ by rounding."""
    x = recording(name, i)[0][::1600]
    return np.linalg.norm(stored[i] - x) < 1e-3 * np.linalg.norm(x)


def decide(gain: dict[str, float]) -> dict[str, bool]:
    """Mean gains over the ten seconds -> which networks go on to the test sets."""
    ours, new, old = gain[NETWORKS["ours"]], gain[NETWORKS["spatialnet"]], gain[OLD]
    return {NETWORKS["spatialnet"]: new >= max(ours, old) + STRONGER, NETWORKS["ours"]: ours >= old + WORTH_IT}


def choose(args):
    n, name = SETS["val_start"][1], "val_start"
    ds = fs.dataset(json.dumps({**SETS[name][2], "n_items": n}))
    rooms, gains = np.array([ds.draw(i)["room"] for i in range(n)]), {}
    for network, title in NETWORKS.items():
        stored = np.load(args.keep / "estimates" / f"{name}_{network}_seed1.npz")
        if not all(same_inputs(stored["inputs"], name, i) for i in range(n)):
            sys.exit(f"{title}: the outputs belong to other recordings")
        rows = []
        for i, e in enumerate(unpack(stored)):
            x, y = recording(name, i)
            rows.append(si_sdr_windows(e, y, 16000) - si_sdr_windows(x, y, 16000))
        gains[title] = np.array(rows)
    old = np.array(rr.run(_old, list(range(n)), args, ((), args.model, [1.0] * len(args.model), {})), dtype=float)  # (recordings, networks, seconds)
    gains[OLD] = old.mean(axis=1)
    curves = {title: tc.curve(g, rooms, pc.few(rooms)) for title, g in gains.items()}
    minus = {title: tc.curve(gains[NETWORKS["spatialnet"]] - g, rooms, pc.few(rooms)) for title, g in gains.items() if title != NETWORKS["spatialnet"]}
    return {"args": tc.to_json(args), "rooms": rooms.tolist(), "gain": curves, "online SpatialNet minus": minus,
            "each old network": [tc.curve(old[:, k], rooms, pc.few(rooms))["all"] for k in range(old.shape[1])],
            "goes on to the test sets": decide({title: c["all"][0] for title, c in curves.items()}), "gains": {title: g.tolist() for title, g in gains.items()}}


def show(result):
    cell = lambda c: f"{c[0]:+.2f} +- {c[1]:.2f}"
    print("| network | gain over 10 s (dB) | second 1 | second 2 | goes on |\n|---|---|---|---|---|")
    for title, c in result["gain"].items():
        go = result["goes on to the test sets"].get(title)
        print(f"| {title} | {cell(c['all'])} | {c['mean'][0]:+.2f} | {c['mean'][1]:+.2f} | {'' if go is None else 'yes' if go else 'no'} |")
    for title, c in result["online SpatialNet minus"].items():
        print(f"online SpatialNet minus {title}: {cell(c['all'])}")


def verdict(minus: dict) -> dict:
    """The four questions of the plan. minus: {set: {filter: {"1", "2", ..., "3 to 10": (mean, half width)}}}, the network minus each of its five filters."""
    ahead = lambda sets, when: ws.both(ws.answer(c[when]) for s in sets for c in minus[s].values())
    start, change = ("new", "mit"), ("move", "ace")
    return {"1. the first second of a recording belongs to it": ahead(start, "1"),
            "2. the first second after a change of position belongs to it": ahead(change, "1"),
            "3. it keeps the lead for longer": ws.both((ahead(start, "1"), ahead(start, "2"))),
            "seconds in the lead, without a gap": next((s for s in range(10) if ahead(start, str(s + 1)) != "confirmed"), 10),
            "4. it does not need the filter at all": ahead(start, "3 to 10")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--enhance", action="store_true")
    what.add_argument("--choose", action="store_true")
    ap.add_argument("--keep", type=Path, required=True, help="the folder of train_stronger.py")
    ap.add_argument("--sets", nargs="+", default=list(VALIDATION), choices=list(SETS))
    ap.add_argument("--networks", nargs="+", default=list(NETWORKS), choices=list(NETWORKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--model", type=Path, nargs="+", default=[Path(f"runs/crn_2_3{s}.pt") for s in ("", "_seed2", "_seed3", "_seed4")], help="the networks of step 2.3")
    ap.add_argument("--n-items", type=int, default=None, help="fewer recordings, for a rehearsal")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.enhance:
        return enhance(args)
    if args.out is None:
        ap.error("--out is needed")
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    result = choose(args)
    show(result)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
