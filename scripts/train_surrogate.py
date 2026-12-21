"""Train the one-step surrogate of the solver (milestone 3.1).

    python scripts/train_surrogate.py --steps 4000 --out runs/step_3_1.pt --log results/train_3_1.json

Data come from `awm.worlds.FieldStream`: random 64 x 64 worlds (rigid walls, obstacles, damping
patches), states at random ages, fresh at every step and generated in worker processes. Loss: mean
squared error of the update (the part of the step beyond 2 p[n] - p[n-1]) in units of the field's RMS,
over air cells. Validation: a fixed stream with another seed; the score is the relative error of the
update, ||predicted - true|| / ||true||, where 1 is what carrying the field on without propagation gives.

With `--jump K` (step 3.3) the model predicts the states K - 1 and K steps ahead from the same inputs
(two output channels, `jump_targets`); `--dilations` sets dilated hidden layers so that the receptive
field covers the distance a wave travels in K steps.

    python scripts/train_surrogate.py --jump 20 --dilations 1 2 4 8 --steps 4000 --out runs/jump20_3_3.pt --log results/train_3_3_jump20.json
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
from awm.surrogate import StepCNN, StepConfig, inputs, jump_targets, save_step_model, target_update  # noqa: E402
from awm.worlds import FieldStream  # noqa: E402


class StreamData(torch.utils.data.IterableDataset):
    def __init__(self, batch, seed, horizon=1):
        self.batch, self.seed, self.horizon = batch, seed, horizon

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        stream = FieldStream(self.batch, seed=self.seed + (info.id if info else 0) * 7919)
        while True:
            yield {k: torch.from_numpy(v) for k, v in stream.next(self.horizon).items()}


def targets(b, jump):
    """Network inputs, targets and the air mask shaped like the targets."""
    x, scale = inputs(b["p_prev"], b["p"], b["s"], b["air"])
    if jump == 1:
        return x, target_update(b["p_prev"], b["p"], b["p_next"], scale), b["air"]
    return x, jump_targets(b["p_prev"], b["p"], b["p_next_prev"], b["p_next"], scale, jump), b["air"][:, None]


def relative_update_error(model, batches, jump=1) -> float:
    num = den = 0.0
    with torch.no_grad():
        for b in batches:
            x, y, air = targets(b, jump)
            num += float(((model(x) - y) * air).pow(2).sum())
            den += float((y * air).pow(2).sum())
    return (num / den) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dilations", type=int, nargs="*", default=[])
    ap.add_argument("--jump", type=int, default=1, help="steps per model call (1: the one-step model of 3.1)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--val-batches", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("runs/step_3_1.pt"))
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    config = StepConfig(args.channels, args.layers, tuple(args.dilations), 1 if args.jump == 1 else 2)
    model = StepCNN(config).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    val_stream = FieldStream(args.batch, seed=10_000)
    val = [{k: torch.from_numpy(v).to(dev) for k, v in val_stream.next(args.jump).items()}
           for _ in range(args.val_batches)]
    loader = torch.utils.data.DataLoader(
        StreamData(args.batch, args.seed * 100, args.jump), batch_size=None, num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params} parameters, receptive radius {config.receptive_radius()} cells, jump {args.jump}, "
          f"{torch.get_num_threads()} threads, {args.workers} data workers", flush=True)
    history, best, t0 = [], float("inf"), time.time()
    model.train()
    for k, b in enumerate(loader, start=1):
        b = {key: v.to(dev) for key, v in b.items()}
        x, y, air = targets(b, args.jump)
        loss = ((model(x) - y) * air).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if k % args.val_every == 0 or k == args.steps:
            model.eval()
            err = relative_update_error(model, val, args.jump)
            model.train()
            saved = err < best
            if saved:
                best = err
                save_step_model(model, args.out, {"step": k, "val_relative_update_error": err, "jump": args.jump})
            history.append({"step": k, "train_loss": float(loss.detach()), "val_relative_update_error": err,
                            "minutes": (time.time() - t0) / 60})
            print(f"step {k}: loss {float(loss.detach()):.2e}, val relative update error {err:.4f}, "
                  f"{(time.time() - t0) / 60:.1f} min{' (saved)' if saved else ''}", flush=True)
        if k == args.steps:
            break

    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        meta = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}
        env = {"python": platform.python_version(), "cpu": platform.processor(), "torch": torch.__version__,
               "threads": torch.get_num_threads()}
        args.log.write_text(json.dumps({"args": meta, "env": env, "parameters": n_params,
                                        "best_val_relative_update_error": best, "history": history}, indent=1))
        print(f"wrote {args.log}")


if __name__ == "__main__":
    main()
