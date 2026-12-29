"""Step 2.17: online SpatialNet and our own network, trained on the same recordings for the same time.

    python scripts/fetch_spatialnet.py --out data/spatialnet
    python scripts/fetch_librispeech.py --subset train-clean-100 --out data                                       # 6.4 GB
    python scripts/generate_rirs.py --n-rooms 1250 --seed 7 --only-split train --engine cpu --out data/rirs_many.npz   # 1000 rooms
    python scripts/train_stronger.py --trial --device cuda --workers 2 --keep DIR      # how fast is this GPU? sets the hours of audio
    python scripts/train_stronger.py --seeds 1 --device cuda --workers 2 --keep DIR    # both networks

The rules are in PLAN.md, step 2.17. Three quarters of the audio are pieces of 4 s, the last quarter recordings of 20 s with the state kept and the loss (SI-SDR) taken every 4 s. The learning rate falls from
0.001 to 0 along one cosine over all of it. Both networks see the same recordings in the same order. A step has 20 s of audio for SpatialNet (16 s in its paper) and 80 s for ours (48 and 84 s in 2.3 and 2.7).
After each of the 40 epochs (30 with short pieces, 10 with long recordings) the network is scored on 40 recordings from the validation rooms and speakers of 2.3, and the best one is kept. The test rooms are never touched.

--trial measures the speed only and shows no loss and no score. It tries SpatialNet in float32 and, if the card has it, in bfloat16 (taken only if at least 1.3 times as fast), with and without the authors' own
advice to compile, keeps the fastest way that fits into the memory, and runs it with the real recordings. The hours of audio are what fits into 5 h at that speed, at least 33 and at most 330. All of it is
written to DIR/speed.json, and every later training uses it, also on another card.

Everything lands in --keep: runs/<network>_2_17_seed<n>.pt and results/train_2_17_<network>_seed<n>.json for each finished training, and the state after every epoch. After an interruption the same command goes on.
"""
import argparse
import gc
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
from awm.long_training import DryRecordings, Reverberator, piece_loss, train  # noqa: E402
from awm.models import CrnConfig, MaskCRN, n_parameters, save_model  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.spatialnet import SpatialNet, save_spatialnet  # noqa: E402
from awm.speech import ReverbSpeechDataset, list_librispeech, load_rirs, split_by_speaker  # noqa: E402

PIECE, LONG = 4.0, 20.0  # s
SECONDS = {"short": PIECE, "long": LONG}  # the two phases of a training
AUDIO_PER_STEP = {"spatialnet": 20, "ours": 80}  # s
CLIP = {"spatialnet": 1.0, "ours": 5.0}
HOURS, GPU_HOURS, TOO_LONG = (33, 330), 5.0, 10.0
OURS = CrnConfig(n_bins=257, channels=(16, 32, 32, 32, 32), hidden=224)  # step 2.3
WAYS = [(precision, compiled, lean) for precision in ("float32", "bfloat16") for compiled in (False, True) for lean in (False, True)]


def hours_of(speed: float) -> int | None:
    """Whole hours of audio for a training, from the audio seconds per second of the trial. None: 33 h would take more than 10 h, so nothing is trained."""
    if HOURS[0] / speed > TOO_LONG:
        return None
    return int(min(HOURS[1], max(HOURS[0], np.floor(speed * GPU_HOURS))))


def per_epoch(hours: float, phase: str, epochs: int = 40) -> int:
    """Recordings per epoch, with the same audio in every epoch and a whole number of steps for both networks."""
    n, step = hours * 3600 / epochs / SECONDS[phase], int(max(AUDIO_PER_STEP.values()) / SECONDS[phase])
    return max(1, int(n // step)) * step


def make(name: str, way: dict, code: Path, device) -> torch.nn.Module:
    if name == "ours":
        return MaskCRN(OURS).to(device)
    net = SpatialNet(code, precision=torch.bfloat16 if way["precision"] == "bfloat16" else None, lean=way["lean"], compiled=way["compiled"])
    return net.to(device)


def recordings_of(speech, rirs, seed: int, phase: str, n: int) -> ReverbSpeechDataset:
    data = ReverbSpeechDataset(speech, rirs, n_items=n, crop_s=PIECE, seed=seed, f_hi=None)
    data.set_epoch(1 + list(SECONDS).index(phase))  # so that the long recordings are other draws than the short ones
    return data


def steps_per_second(model, batches, name: str, warm_up: int = 3) -> float:
    """Audio seconds per second of whole training steps, after some to warm up."""
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    seconds, t0 = 0.0, None
    for i, (x, y) in enumerate(batches):
        if i == warm_up:
            if x.is_cuda:
                torch.cuda.synchronize()
            seconds, t0 = 0.0, time.time()
        loss = piece_loss(model.enhance(x), y, int(PIECE * 16000))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP[name])
        opt.step()
        seconds += x.numel() / 16000
    loss.item()  # waits for the GPU
    return seconds / (time.time() - t0)


def together(short: float, long: float) -> float:
    """Speed over a training of which three quarters are short pieces."""
    return 1 / (0.75 / short + 0.25 / long)


def trial(args, speech, rirs):
    """The fastest way to run SpatialNet on this card, and its speed with the real recordings."""
    native = args.device.startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)
    data = {phase: recordings_of(speech, rirs, 99, phase, 4000) for phase in SECONDS}
    reverb, batch = Reverberator(data["short"], args.device), {phase: int(AUDIO_PER_STEP["spatialnet"] / SECONDS[phase]) for phase in SECONDS}

    def batches(phase, n, workers):
        loader = torch.utils.data.DataLoader(DryRecordings(data[phase], SECONDS[phase]), batch_size=batch[phase], sampler=range(n * batch[phase]), num_workers=workers)
        return (reverb(*b) for b in loader)

    ready, tried = {phase: list(batches(phase, 3, 0)) for phase in SECONDS}, []
    for precision, compiled, lean in WAYS:
        way = {"precision": precision, "compiled": compiled, "lean": lean}
        if precision == "bfloat16" and not native:
            continue
        model = None
        try:
            model, t0 = make("spatialnet", way, args.code, args.device), time.time()
            speeds = {phase: steps_per_second(model, [ready[phase][k % 3] for k in range(args.trial_steps)], "spatialnet") for phase in SECONDS}
            tried.append(way | {"speeds": speeds, "speed": together(**speeds)})
            print(f"  {precision}{', compiled' if compiled else ''}{', lean' if lean else ''}: {tried[-1]['speed']:.1f} s of audio per second ({time.time() - t0:.0f} s)", flush=True)
        except Exception as error:  # out of memory, or this version of PyTorch cannot compile it
            print(f"  {precision}{', compiled' if compiled else ''}{', lean' if lean else ''}: {type(error).__name__}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if not tried:
        sys.exit("SpatialNet does not run on this card")
    way = fastest(tried)
    model = make("spatialnet", way, args.code, args.device)
    speeds = {phase: steps_per_second(model, batches(phase, args.trial_steps * k, args.workers), "spatialnet") for phase, k in (("short", 5), ("long", 2))}
    speed = together(**speeds)
    return {"way": {k: way[k] for k in ("precision", "compiled", "lean")}, "speeds": speeds, "speed": speed, "hours": hours_of(speed), "tried": tried}


def fastest(tried: list[dict]) -> dict:
    """bfloat16 only if it is at least 1.3 times as fast as float32."""
    best = {p: max((t for t in tried if t["precision"] == p), key=lambda t: t["speed"], default=None) for p in ("float32", "bfloat16")}
    if best["float32"] and best["bfloat16"]:
        return best["bfloat16"] if best["bfloat16"]["speed"] >= 1.3 * best["float32"]["speed"] else best["float32"]
    return best["float32"] or best["bfloat16"]


def with_time_left(total: int):
    """A report for `train` that adds the minutes left, from the time of the last epoch."""
    clock = {"t": time.time()}

    def report(line):
        now = time.time()
        if "epoch " in line and "goes on" not in line:
            left = total - int(line.split("epoch ")[1].split(":")[0])
            line += f"; about {left * (now - clock['t']) / 60:.0f} min left for this network"
        clock["t"] = now
        print("  " + line, flush=True)

    return report


def with_a_second_try(once, lr: float, states: Path):
    """The rule of the plan: a training whose loss breaks down starts once more from the beginning with a third of the learning rate. once(lr, name of its states) -> what it returns, and the rate."""
    broken = Path(f"{states}_broke_down.txt")  # remembered, so that an interrupted second try goes on
    if not broken.exists():
        try:
            return *once(lr, states), lr
        except FloatingPointError as error:
            broken.write_text(str(error))
            print(f"  {error}: once more with a third of the learning rate", flush=True)
    return *once(lr / 3, Path(f"{states}_second_try")), lr / 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--trial-steps", type=int, default=12)
    ap.add_argument("--networks", nargs="+", default=["spatialnet", "ours"], choices=["spatialnet", "ours"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--code", type=Path, default=Path("data/spatialnet"))
    ap.add_argument("--speech", type=Path, default=Path("data/LibriSpeech/train-clean-100"))
    ap.add_argument("--rirs", type=Path, default=Path("data/rirs_many.npz"))
    ap.add_argument("--val-speech", type=Path, default=Path("data/LibriSpeech/dev-clean"))
    ap.add_argument("--val-rirs", type=Path, default=Path("data/rirs.npz"))
    ap.add_argument("--val-recordings", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hours", type=float, default=None, help="only for a rehearsal: hours of audio instead of those of the trial")
    ap.add_argument("--epochs", type=int, nargs=2, default=[30, 10], metavar=("SHORT", "LONG"), help="the plan has 30 and 10, three quarters and one quarter; fewer only for a rehearsal")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0, help="torch threads, 0 = torch default")
    ap.add_argument("--keep", type=Path, required=True)
    args = ap.parse_args()
    no_power_throttling()
    torch.set_float32_matmul_precision("high")
    if args.threads:
        torch.set_num_threads(args.threads)

    env = {"python": platform.python_version(), "device": args.device, "torch": version("torch"), "workers": args.workers}
    if args.device.startswith("cuda"):
        env["gpu"] = torch.cuda.get_device_name()
    speed_file = args.keep / "speed.json"
    speech, rirs = list_librispeech(args.speech), hybrid_rirs(load_rirs(args.rirs, "train"), seed=7)
    print(f"{len(speech)} utterances of {len({u.speaker for u in speech})} speakers, {len(rirs.rirs)} RIRs of {len(set(rirs.room.tolist()))} rooms; {env}", flush=True)

    if args.trial:
        if speed_file.exists():
            print(f"the hours of audio are fixed already: {speed_file.read_text()}")
            return
        result = trial(args, speech, rirs) | {"env": env}
        args.keep.mkdir(parents=True, exist_ok=True)
        speed_file.write_text(json.dumps(result, indent=1))
        if result["hours"] is None:
            sys.exit(f"{result['speed']:.1f} s of audio per second: {HOURS[0]} h would take more than {TOO_LONG:.0f} h. By the rule nothing is trained on this card.")
        print(f"{result['speed']:.1f} s of audio per second with {result['way']}: {result['hours']} h of audio for each training, about {result['hours'] / result['speed']:.1f} h of GPU for one of SpatialNet")
        return

    if not speed_file.exists() and args.hours is None:
        sys.exit("run --trial first, it fixes the hours of audio")
    speed = json.loads(speed_file.read_text()) if speed_file.exists() else {"way": {"precision": "float32", "compiled": False, "lean": True}, "hours": None}
    hours = args.hours or speed["hours"]
    if hours is None:
        sys.exit("by the rule nothing is trained on this card, see the trial")
    way = speed["way"]
    if speed_file.exists() and env.get("gpu") != speed["env"].get("gpu"):  # another card than in the trial: perhaps with less memory
        native = args.device.startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)
        way = way | {"lean": True} | ({} if native else {"precision": "float32"})

    val_data = ReverbSpeechDataset(split_by_speaker(list_librispeech(args.val_speech))["val"], hybrid_rirs(load_rirs(args.val_rirs, "val")), n_items=args.val_recordings, crop_s=PIECE, seed=0, f_hi=None)
    val = tuple(torch.tensor(np.stack(s)) for s in zip(*(val_data.recording(i, LONG - PIECE) for i in range(len(val_data)))))
    parts, total = {"short": range(args.epochs[0]), "long": range(args.epochs[0], sum(args.epochs))}, sum(args.epochs)
    counts = {phase: per_epoch(hours, phase, total) for phase in parts}
    settings = {"hours": hours, "recordings per epoch": counts, "epochs": {p: len(e) for p, e in parts.items()}, "seconds": SECONDS, "piece": PIECE, "lr": args.lr,
                "audio per step": AUDIO_PER_STEP, "clip": CLIP, "val_recordings": args.val_recordings}

    for seed in args.seeds:
        for name in args.networks:
            log = args.keep / "results" / f"train_2_17_{name}_seed{seed}.json"
            if log.exists():
                if json.loads(log.read_text())["settings"] != settings:
                    sys.exit(f"{log} comes from another training")
                print(f"{name}, seed {seed}: finished before", flush=True)
                continue
            mark = args.keep / "state" / f"{name}_seed{seed}.json"  # a state only fits a training with the same settings
            if mark.exists() and json.loads(mark.read_text()) != settings:
                sys.exit(f"{mark} belongs to an unfinished training with other settings")
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.write_text(json.dumps(settings))

            def once(lr, states):
                torch.manual_seed(seed)
                model, state, history = make(name, way, args.code, args.device), None, []
                print(f"\n=== {name}, seed {seed}: {n_parameters(model)} parameters, {hours} h of audio, learning rate {lr:.2g}", flush=True)
                for phase, epochs in parts.items():
                    data = recordings_of(speech, rirs, seed, phase, epochs.stop * counts[phase])
                    if state is not None:
                        model.load_state_dict(state["model"])
                    before = state
                    state = train(model, DryRecordings(data, SECONDS[phase]), Reverberator(data, args.device), val, epochs, counts[phase], False, Path(f"{states}_{phase}.pt"),
                                  before and before["optimizer"], int(AUDIO_PER_STEP[name] / SECONDS[phase]), lr, workers=args.workers, report=with_time_left(total), clip=CLIP[name],
                                  fall=range(total), val_batch=2 if name == "spatialnet" else 8)
                    history += state["history"]
                    if before is not None and before["best"] > state["best"]:
                        state |= {k: before[k] for k in ("best", "best_epoch", "best_model")}
                model.load_state_dict(state["best_model"])
                return model, state, history

            model, state, history, lr = with_a_second_try(once, args.lr, args.keep / "state" / f"{name}_seed{seed}")
            path = args.keep / "runs" / f"{name}_2_17_seed{seed}.pt"
            for folder in (path.parent, log.parent):
                folder.mkdir(parents=True, exist_ok=True)
            (save_model if name == "ours" else save_spatialnet)(model, path, epoch=state["best_epoch"], val_gain=state["best"])
            log.write_text(json.dumps({"settings": settings, "seed": seed, "network": name, "lr": lr, "way": way if name == "spatialnet" else None, "env": env, "parameters": n_parameters(model),
                                       "best_epoch": state["best_epoch"], "best_val_gain": state["best"], "history": history}, indent=1))
            print(f"  best epoch {state['best_epoch']}: {state['best']:+.2f} dB on the validation rooms; kept in {args.keep}", flush=True)


if __name__ == "__main__":
    main()
