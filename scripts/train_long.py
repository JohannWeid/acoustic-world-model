"""Step 2.7: train the full-band network on long recordings, with and without memory across its pieces.

    python scripts/train_long.py --seeds 1 2 3 4 --device cuda --workers 2 --keep /content/drive/MyDrive/awm_long

For every seed: a common start (--start-epochs, the state is reset every 3 s as in step 2.3), then two branches of
--epochs each on the same recordings, "long" (the network runs through all 21 s) and "control" (reset every 3 s).
See awm.long_training. The start keeps the learning rate --lr, the branches let it fall to 0. Network, rooms,
speakers and RIRs are those of step 2.3; only the training differs. The test rooms are never touched here.

Everything lands in --keep: results/train_2_7_*.json and runs/crn_2_7_*.pt per finished branch, and the state of the
current training after every epoch. After an interruption the same command goes on after the last finished epoch.
"""
import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.hybrid import hybrid_rirs  # noqa: E402
from awm.long_training import DryRecordings, Reverberator, train  # noqa: E402
from awm.models import CrnConfig, MaskCRN, n_parameters, save_model  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.speech import ReverbSpeechDataset, list_librispeech, load_rirs, split_by_speaker  # noqa: E402

BRANCHES = {"long": False, "control": True}  # name: is the state reset at every piece?
SETTINGS = ("seconds", "piece", "start_epochs", "epochs", "recordings", "batch", "lr", "val_recordings", "channels", "hidden")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--branches", nargs="+", default=list(BRANCHES), choices=list(BRANCHES))
    ap.add_argument("--rirs", type=Path, default=Path("data/rirs.npz"))
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--seconds", type=float, default=21.0, help="length of a recording, a multiple of --piece")
    ap.add_argument("--piece", type=float, default=3.0, help="the loss is the SI-SDR of pieces of this length")
    ap.add_argument("--start-epochs", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=12, help="of every branch, after the start")
    ap.add_argument("--recordings", type=int, default=1000, help="per epoch")
    ap.add_argument("--batch", type=int, default=4, help="recordings per batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-recordings", type=int, default=60)
    ap.add_argument("--channels", type=int, nargs="+", default=[16, 32, 32, 32, 32], help="as in step 2.3")
    ap.add_argument("--hidden", type=int, default=224)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0, help="torch threads, 0 = torch default")
    ap.add_argument("--keep", type=Path, default=Path("runs/long"))
    args = ap.parse_args()
    no_power_throttling()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.seconds % args.piece:
        ap.error("--seconds must be a multiple of --piece")
    settings = {k: getattr(args, k) for k in SETTINGS}

    mark = args.keep / "state" / "settings.json"  # a state only fits a training with the same settings
    if mark.exists() and json.loads(mark.read_text()) != settings:
        sys.exit(f"{mark.parent} holds unfinished trainings with other settings: {mark.read_text()}")
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.write_text(json.dumps(settings))

    speech = split_by_speaker(list_librispeech(args.speech))
    rirs = {s: hybrid_rirs(load_rirs(args.rirs, s)) for s in ("train", "val")}
    val = ReverbSpeechDataset(speech["val"], rirs["val"], n_items=args.val_recordings, crop_s=args.piece, seed=0, f_hi=None)
    pairs = [val.recording(i, args.seconds - args.piece) for i in range(len(val))]
    x_val, y_val = (torch.tensor(np.stack(s)) for s in zip(*pairs))

    config = CrnConfig(n_bins=257, channels=tuple(args.channels), hidden=args.hidden)
    env = {"python": platform.python_version(), "cpu": platform.processor(), "device": args.device, "torch": version("torch"),
           "threads": torch.get_num_threads(), "workers": args.workers}
    if args.device.startswith("cuda"):
        env["gpu"] = torch.cuda.get_device_name()
    model = MaskCRN(config)
    print(f"{n_parameters(model)} parameters; {args.recordings * args.seconds / 3600:.1f} h of audio per epoch; {env}", flush=True)

    def files(seed, branch):
        name = f"2_7_{branch}_seed{seed}"
        return args.keep / "runs" / f"crn_{name}.pt", args.keep / "results" / f"train_{name}.json"

    def finished(seed, branch):
        """A log is written last, so it means the branch is complete. One with other settings is never overwritten."""
        log = files(seed, branch)[1]
        if not log.exists():
            return False
        there = json.loads(log.read_text())["settings"]
        if there != settings:
            sys.exit(f"{log} comes from another training: {there}")
        return True

    todo = [(seed, branch) for seed in args.seeds for branch in args.branches if not finished(seed, branch)]
    print(f"{len(args.seeds) * len(args.branches) - len(todo)} trainings are finished, {len(todo)} are left", flush=True)

    def remaining(seed, branch, epoch):
        """Epochs left, this training included; `branch` None is the common start."""
        later = [t for t in todo if t[0] != seed and args.seeds.index(t[0]) > args.seeds.index(seed)]
        here = [b for s, b in todo if s == seed]
        n = len(later) * args.epochs + len({s for s, _ in later}) * args.start_epochs
        if branch is None:
            return n + args.start_epochs - epoch + len(here) * args.epochs
        return n + args.start_epochs + args.epochs - epoch + (len(here) - here.index(branch) - 1) * args.epochs

    for seed in dict.fromkeys(s for s, _ in todo):
        data = ReverbSpeechDataset(
            speech["train"], rirs["train"], n_items=(args.start_epochs + args.epochs) * args.recordings,
            crop_s=args.piece, seed=seed, f_hi=None)
        data.set_epoch(1)  # other draws than the training of 2.3 with the same seed
        recordings, reverb = DryRecordings(data, args.seconds), Reverberator(data, args.device)

        def fit(branch, epochs, start=None):
            torch.manual_seed(seed)
            model = MaskCRN(config).to(args.device)
            if start is not None:
                model.load_state_dict(start["model"])
            clock = {"t": time.time()}

            def report(line):
                now, line = time.time(), f"  {line}"
                if "epoch " in line and "goes on" not in line:
                    left = remaining(seed, branch, int(line.split("epoch ")[1].split(":")[0]))
                    line += f"; about {left * (now - clock['t']) / 60:.0f} min left for everything"
                clock["t"] = now
                print(line, flush=True)

            return model, train(
                model, recordings, reverb, (x_val, y_val), epochs, args.recordings, BRANCHES.get(branch, True),
                args.keep / "state" / f"{branch or 'start'}_seed{seed}.pt", start and start["optimizer"],
                args.batch, args.lr, decay=branch is not None, workers=args.workers, report=report)

        print(f"\n=== seed {seed}: common start", flush=True)
        _, start = fit(None, range(args.start_epochs))
        for branch in [b for s, b in todo if s == seed]:
            print(f"\n=== seed {seed}: {branch}", flush=True)
            model, state = fit(branch, range(args.start_epochs, args.start_epochs + args.epochs), start)
            model.load_state_dict(state["best_model"])
            path, log = files(seed, branch)
            path.parent.mkdir(parents=True, exist_ok=True)
            log.parent.mkdir(parents=True, exist_ok=True)
            save_model(model, path, epoch=state["best_epoch"], val_gain=state["best"])
            log.write_text(json.dumps({
                "settings": settings, "seed": seed, "branch": branch, "env": env, "parameters": n_parameters(model),
                "best_epoch": state["best_epoch"], "best_val_gain": state["best"],
                "history_start": start["history"], "history": state["history"]}, indent=1))
            print(f"  kept in {args.keep}", flush=True)

    print("\nvalidation gain [dB] of the best epoch, per piece of the recording:")
    for branch in args.branches:
        for seed in args.seeds:
            d = json.loads(files(seed, branch)[1].read_text())
            best = next(h for h in d["history"] if h["epoch"] == d["best_epoch"])
            print(f"  {branch:8s} seed {seed}: {best['val_gain']:+.2f}  (" + " ".join(f"{g:+.2f}" for g in best["val_gain_per_piece"]) + ")")


if __name__ == "__main__":
    main()
