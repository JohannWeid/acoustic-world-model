"""Train the placement policy with PPO (milestone 4), on the solver or on the surrogate.

    python scripts/train_placement.py --sim solver --iterations 100 --out runs/ppo_solver_4.pt --log results/train_4_solver.json
    python scripts/train_placement.py --sim surrogate --model runs/step_3_1.pt --iterations 20 --out runs/ppo_surrogate_4.pt --log results/train_4_surrogate.json

Each iteration draws `--rooms` fresh training rooms with one field each, samples `--actions` tiles per
room from the policy, computes their rewards (one extra run per room without a patch) and makes one PPO
update. The test rooms of `placement_table.py` use another seed and are never seen. Checkpoints are kept
at the iterations in `--save-at`, for a learning curve on the test rooms; none is selected on them.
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
from awm.placement import N_STEPS, observation, rewards, sample_task  # noqa: E402
from awm.rl import PlacementPolicy, PolicyConfig, PPOConfig, ppo_update, sample_actions, save_policy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", choices=["solver", "surrogate"], default="solver")
    ap.add_argument("--model", type=Path, default=Path("runs/step_3_1.pt"), help="surrogate, for --sim surrogate")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--rooms", type=int, default=16)
    ap.add_argument("--actions", type=int, default=4, help="tiles sampled per room")
    ap.add_argument("--n-steps", type=int, default=N_STEPS)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-at", type=int, nargs="*", default=[5, 10, 20, 50])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    rng = np.random.default_rng([args.seed, 4])
    model = None
    if args.sim == "surrogate":
        from awm.surrogate import load_step_model

        model = load_step_model(args.model)

    policy = PlacementPolicy(PolicyConfig(channels=args.channels))
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    ppo = PPOConfig(lr=args.lr, entropy_coef=args.entropy)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    history, t_sim, t_update, t0 = [], 0.0, 0.0, time.time()
    for it in range(1, args.iterations + 1):
        task_list = [sample_task(rng) for _ in range(args.rooms)]
        obs = torch.from_numpy(np.stack([observation(w) for w, _ in task_list]))
        actions, logp = sample_actions(policy, obs, args.actions, generator=gen)
        t = time.time()
        r, _ = rewards(task_list, actions.numpy(), args.n_steps, model)
        t_sim += time.time() - t
        t = time.time()
        stats = ppo_update(policy, opt, obs.repeat_interleave(args.actions, dim=0), actions.reshape(-1),
                           logp.reshape(-1), torch.from_numpy(r.reshape(-1).astype(np.float32)), ppo, generator=gen)
        t_update += time.time() - t
        row = {"iteration": it, "episodes": it * args.rooms * args.actions, "mean_reward_db": float(r.mean()),
               "minutes": (time.time() - t0) / 60, **stats}
        history.append(row)
        print(f"it {it:3d}: reward {r.mean():.3f} dB, entropy {stats['entropy']:.2f}, "
              f"{row['minutes']:.1f} min (simulation {t_sim / 60:.1f})", flush=True)
        if it in args.save_at:
            save_policy(policy, args.out.with_name(f"{args.out.stem}_it{it}.pt"),
                        {"iteration": it, "episodes": row["episodes"], "sim": args.sim})
    save_policy(policy, args.out, {"iteration": args.iterations, "episodes": history[-1]["episodes"], "sim": args.sim})
    print(f"wrote {args.out}")
    if args.log:
        meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        env = {"python": platform.python_version(), "cpu": platform.processor(), "torch": torch.__version__,
               "threads": torch.get_num_threads()}
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(json.dumps({"args": meta, "env": env, "simulation_minutes": t_sim / 60,
                                        "update_minutes": t_update / 60, "history": history}, indent=1))
        print(f"wrote {args.log}")


if __name__ == "__main__":
    main()
