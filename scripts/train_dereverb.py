"""Train the mask CRN for dereverberation (milestones 2.2 and 2.3).

    python scripts/train_dereverb.py --epochs 20 --items-per-epoch 2000 --device cpu --out runs/crn_2_2.pt
    python scripts/train_dereverb.py --full-band --channels 16 32 32 32 32 --out runs/crn_2_3.pt

--full-band (step 2.3): hybrid RIRs (awm.hybrid) and speech that is not low-passed; the network then
models all 257 STFT bins unless --f-max says otherwise.

Training pairs are drawn on the fly from the train rooms and train speakers; every item is a new
draw. After each epoch the model is scored on the 200 fixed validation items (seed 0, the same ones the
WPE settings were chosen on) and the best checkpoint is kept. Test rooms are never touched here.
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
from awm.models import N_FFT, CrnConfig, MaskCRN, n_bins_below, n_parameters, save_model, si_sdr_loss  # noqa: E402
from awm.speech import ReverbSpeechDataset, list_librispeech, load_rirs, split_by_speaker  # noqa: E402


@torch.no_grad()
def validate(model, x_val, y_val, device, batch=25) -> float:
    model.eval()
    scores = []
    for i in range(0, len(x_val), batch):
        est = model.enhance(x_val[i : i + batch].to(device))
        for e, y in zip(est, y_val[i : i + batch].to(device)):
            scores.append(-si_sdr_loss(e[None], y[None]).item())
    model.train()
    return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rirs", type=Path, default=Path("data/rirs.npz"))
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--items-per-epoch", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--f-max", type=float, default=None, help="highest modelled frequency in Hz (default 1500, full band 8000)")
    ap.add_argument("--hidden", type=int, default=224)
    ap.add_argument("--channels", type=int, nargs="+", default=[16, 32, 64], help="encoder channels")
    ap.add_argument("--full-band", action="store_true", help="step 2.3: hybrid RIRs, speech not low-passed")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0, help="torch threads, 0 = torch default")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--val-items", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("runs/crn_2_2.pt"))
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    utterances = split_by_speaker(list_librispeech(args.speech))
    rirs = {s: load_rirs(args.rirs, s) for s in ("train", "val")}
    if args.full_band:
        rirs = {s: hybrid_rirs(r) for s, r in rirs.items()}
    f_hi = None if args.full_band else "solver"
    if args.f_max is None:
        args.f_max = 8000.0 if args.full_band else 1500.0
    train = ReverbSpeechDataset(
        utterances["train"], rirs["train"],
        n_items=args.epochs * args.items_per_epoch, crop_s=args.crop, seed=args.seed, f_hi=f_hi,
    )
    val = ReverbSpeechDataset(utterances["val"], rirs["val"], n_items=args.val_items, crop_s=args.crop, seed=0, f_hi=f_hi)
    pairs = [val[i] for i in range(len(val))]
    x_val = torch.tensor(np.stack([p[0] for p in pairs]))
    y_val = torch.tensor(np.stack([p[1] for p in pairs]))

    n_bins = min(n_bins_below(args.f_max, train.fs), N_FFT // 2 + 1)
    config = CrnConfig(n_bins=n_bins, channels=tuple(args.channels), hidden=args.hidden)
    model = MaskCRN(config).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    loader = torch.utils.data.DataLoader(
        train, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        persistent_workers=args.workers > 0, drop_last=True,
    )
    print(
        f"{n_parameters(model)} parameters, {model.config.n_bins} bins, {len(train)} training items "
        f"({len(utterances['train'])} utterances, {len(train.rirs.rirs)} RIRs), threads {torch.get_num_threads()}",
        flush=True,
    )

    base = validate(model, x_val, y_val, args.device)
    unprocessed = float(np.mean([-si_sdr_loss(x[None], y[None]).item() for x, y in zip(x_val, y_val)]))
    print(f"validation SI-SDR: unprocessed {unprocessed:.2f} dB, untrained model {base:.2f} dB", flush=True)
    history, best, losses = [], -np.inf, []
    batches_per_epoch = args.items_per_epoch // args.batch_size
    t0 = time.time()
    model.train()
    for step, (x, y) in enumerate(loader, start=1):
        loss = si_sdr_loss(model.enhance(x.to(args.device)), y.to(args.device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(loss.item())
        if step % batches_per_epoch == 0:
            epoch = step // batches_per_epoch
            score = validate(model, x_val, y_val, args.device)
            sched.step(score)
            entry = {
                "epoch": epoch, "train_si_sdr": -float(np.mean(losses)), "val_si_sdr": score,
                "lr": opt.param_groups[0]["lr"], "minutes": (time.time() - t0) / 60,
            }
            history.append(entry)
            losses = []
            mark = ""
            if score > best:
                best = score
                args.out.parent.mkdir(parents=True, exist_ok=True)
                save_model(model, args.out, epoch=epoch, val_si_sdr=score)
                mark = " (saved)"
            print(
                f"epoch {epoch}: train {entry['train_si_sdr']:.2f} dB, val {score:.2f} dB, "
                f"lr {entry['lr']:.1e}, {entry['minutes']:.1f} min{mark}",
                flush=True,
            )

    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        env = {"python": platform.python_version(), "cpu": platform.processor(), "device": args.device,
               "torch": version("torch"), "threads": torch.get_num_threads(), "workers": args.workers}
        if args.device.startswith("cuda"):
            env["gpu"] = torch.cuda.get_device_name()
        meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        args.log.write_text(json.dumps({
            "args": meta, "env": env, "parameters": n_parameters(model),
            "val_unprocessed": unprocessed, "val_untrained": base, "best_val": best, "history": history,
        }, indent=1))
        print(f"wrote {args.log}")


if __name__ == "__main__":
    main()
