"""A small PPO for one-step placement tasks (milestone 4).

The policy is fully convolutional: it reads the room (air mask, damping) plus two coordinate channels,
downsamples to one value per tile and turns those into a distribution over tiles. Tiles without air are
masked out, since a patch there cannot act. A value head on the pooled features predicts the expected
reward of the room and serves as the baseline.

Episodes have one step, so PPO reduces to a clipped policy-gradient update with a learned baseline:
advantage = reward - value, normalised over the batch, a few epochs of minibatch updates per batch of
rooms, an entropy bonus. Several actions are drawn per room, which shares the costly run without a patch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class PolicyConfig:
    in_channels: int = 2
    channels: int = 32
    n: int = 64
    tile: int = 8


class PlacementPolicy(nn.Module):
    def __init__(self, config: PolicyConfig = PolicyConfig()):
        super().__init__()
        self.config = config
        c = config.channels
        layers, size, cin = [], config.n, config.in_channels + 2
        layers += [nn.Conv2d(cin, c // 2, 3, padding=1), nn.ReLU()]
        cin = c // 2
        while size > config.n // config.tile:
            layers += [nn.Conv2d(cin, c, 3, stride=2, padding=1), nn.ReLU()]
            cin, size = c, size // 2
        layers += [nn.Conv2d(c, c, 3, padding=2, dilation=2), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.ReLU()]
        self.body = nn.Sequential(*layers)
        self.logit = nn.Conv2d(c, 1, 1)
        self.value = nn.Linear(c, 1)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, config.n), torch.linspace(-1, 1, config.n), indexing="ij")
        self.register_buffer("coords", torch.stack([yy, xx])[None])

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Masked logits (B, n_tiles) and values (B,) for observations (B, C, n, n); channel 0 is air."""
        b = obs.shape[0]
        h = self.body(torch.cat([obs, self.coords.expand(b, -1, -1, -1)], dim=1))
        logits = self.logit(h).flatten(1)
        t = self.config.tile
        air_tiles = nn.functional.avg_pool2d(obs[:, :1], t).flatten(1)
        logits = logits.masked_fill(air_tiles <= 0, float("-inf"))
        return logits, self.value(h.mean(dim=(2, 3))).squeeze(1)

    def dist(self, obs):
        logits, value = self(obs)
        return torch.distributions.Categorical(logits=logits), value


@dataclass
class PPOConfig:
    lr: float = 1e-3
    epochs: int = 4
    minibatch: int = 64
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01


def ppo_update(policy: PlacementPolicy, opt, obs, actions, logp_old, rewards, cfg: PPOConfig = PPOConfig(),
               generator: torch.Generator | None = None) -> dict:
    """One PPO update on a batch of one-step episodes. All tensors have the batch as first dimension."""
    with torch.no_grad():
        _, values = policy(obs)
        adv = rewards - values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = len(actions)
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clip_fraction": 0.0}
    count = 0
    for _ in range(cfg.epochs):
        order = torch.randperm(n, generator=generator)
        for i in range(0, n, cfg.minibatch):
            idx = order[i : i + cfg.minibatch]
            dist, value = policy.dist(obs[idx])
            ratio = torch.exp(dist.log_prob(actions[idx]) - logp_old[idx])
            a = adv[idx]
            policy_loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a).mean()
            value_loss = ((value - rewards[idx]) ** 2).mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += entropy.item()
            stats["clip_fraction"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
            count += 1
    return {k: v / count for k, v in stats.items()}


def sample_actions(policy: PlacementPolicy, obs: torch.Tensor, per_obs: int, generator=None):
    """`per_obs` actions per observation, drawn from the policy, with their log-probabilities.
    Returns actions and logp of shape (B, per_obs)."""
    with torch.no_grad():
        logits, _ = policy(obs)
        probs = torch.softmax(logits, dim=1)
        actions = torch.multinomial(probs, per_obs, replacement=True, generator=generator)
        logp = torch.log(torch.gather(probs, 1, actions))
    return actions, logp


def greedy(policy: PlacementPolicy, obs: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        logits, _ = policy(obs)
    return logits.argmax(dim=1).numpy()


def save_policy(policy: PlacementPolicy, path, extra: dict | None = None) -> None:
    torch.save({"config": policy.config.__dict__, "state": policy.state_dict(), "extra": extra or {}}, path)


def load_policy(path) -> PlacementPolicy:
    d = torch.load(path, map_location="cpu", weights_only=True)
    policy = PlacementPolicy(PolicyConfig(**d["config"]))
    policy.load_state_dict(d["state"])
    return policy.eval()
