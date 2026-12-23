"""Train the reported models of steps 2.2 and 2.3 again with other seeds.

    python scripts/train_seeds.py --seeds 2 3 4 --device cuda --workers 2 --keep /content/drive/MyDrive/awm_seeds

Every setting is read from the training log of the reported model (results/train_2_2.json and
train_2_3.json, both seed 1), so only the seed differs. The seed sets the initial weights and the draw of
all training items; rooms, split, RIRs and validation items stay the same.

Each finished model and its log are copied to --keep at once. A run whose log is already there is
skipped, so after an interruption the same command goes on where it stopped. The seeds are the outer
loop: an interrupted run leaves both models of a seed rather than all seeds of one model.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# what may differ between two runs of the same training
FREE = ("seed", "out", "log", "device", "workers", "threads", "rirs", "speech")


def reported_settings(step: str) -> dict:
    args = json.loads((ROOT / "results" / f"train_{step}.json").read_text())["args"]
    return {k: v for k, v in args.items() if k not in FREE}


def as_flags(settings: dict) -> list[str]:
    flags = []
    for key, value in settings.items():
        name = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            flags += [name] if value else []
        else:
            flags += [name, *map(str, value if isinstance(value, list) else [value])]
    return flags


def finished(log: Path, wanted: dict) -> bool:
    """True if `log` belongs to this run. A log with other settings is an error, never overwritten."""
    if not log.exists():
        return False
    args = json.loads(log.read_text())["args"]
    other = {k: (args.get(k), v) for k, v in wanted.items() if args.get(k) != v}
    if other:
        sys.exit(f"{log} comes from another training (there, wanted): {other}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--steps", nargs="+", default=["2_2", "2_3"], choices=["2_2", "2_3"])
    ap.add_argument("--keep", type=Path, default=Path("runs/seeds"), help="gets runs/*.pt and results/*.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=None, help="only for a quick check")
    ap.add_argument("--items-per-epoch", type=int, default=None, help="only for a quick check")
    ap.add_argument("--val-items", type=int, default=None, help="only for a quick check")
    args = ap.parse_args()

    plan = [(step, seed) for seed in args.seeds for step in args.steps]
    for k, (step, seed) in enumerate(plan, start=1):
        name = f"{step}_seed{seed}"
        wanted = reported_settings(step) | {"seed": seed}
        wanted |= {key: v for key in ("epochs", "items_per_epoch", "val_items") if (v := getattr(args, key)) is not None}
        model, log = Path(f"runs/crn_{name}.pt"), Path(f"results/train_{name}.json")
        print(f"\n=== {k}/{len(plan)}: step {step.replace('_', '.')}, seed {seed}", flush=True)
        if finished(args.keep / log, wanted):
            print(f"already in {args.keep}", flush=True)
            continue
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "train_dereverb.py"), *as_flags(wanted),
             "--device", args.device, "--workers", str(args.workers), "--out", str(model), "--log", str(log)],
            check=True,
        )
        finished(log, wanted)  # stops here if the training did not get the settings it should have
        for path in (model, log):  # the log last: its presence means the run is complete
            (args.keep / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, args.keep / path)
        print(f"kept in {args.keep}", flush=True)

    print("\nbest validation SI-SDR [dB], seed 1 is the reported model:")
    for step in args.steps:
        logs = {1: ROOT / "results" / f"train_{step}.json"}
        logs |= {seed: args.keep / "results" / f"train_{step}_seed{seed}.json" for seed in args.seeds}
        print(f"  {step.replace('_', '.')}: " + ", ".join(
            f"seed {s}: {json.loads(p.read_text())['best_val']:.2f}" for s, p in logs.items()))


if __name__ == "__main__":
    main()
