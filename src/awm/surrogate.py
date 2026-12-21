"""Neural one-step surrogate of the solver (milestone 3.1), PyTorch.

The solver's step is p[n+1] = 2 p[n] - p[n-1] + (lam^2 L p[n] - s (p[n] - p[n-1])) / (1 + s) - ...
(exactly: `fdtd.step`). Its first part, 2 p[n] - p[n-1], is the field carried on without any
propagation. The network predicts the rest, the update u = p[n+1] - (2 p[n] - p[n-1]), from p[n],
p[n] - p[n-1], the damping map and the air mask. Inputs are divided by the RMS of p[n] and the output is
multiplied by it, so a field scaled by k > 0 gives an update scaled by k, as in the solver. Solid
cells are set to zero afterwards.

The solver's own update is a 3 x 3 stencil whose weights depend on the mask; the network has to find
that, including the rigid boundary, from examples. At the same grid and time step it cannot be faster
than the stencil; that is the point of step 3.3.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

S_SCALE = 100.0  # damping values are 3e-4 (RT60 1 s) to 2e-2 (RT60 20 ms); times 100 they are O(0.03 to 2)


@dataclass(frozen=True)
class StepConfig:
    channels: int = 32
    layers: int = 5


class StepCNN(nn.Module):
    def __init__(self, config: StepConfig = StepConfig()):
        super().__init__()
        self.config = config
        blocks, c_in = [], 4
        for _ in range(config.layers - 1):
            blocks += [nn.Conv2d(c_in, config.channels, 3, padding=1), nn.GELU()]
            c_in = config.channels
        self.body = nn.Sequential(*blocks)
        self.head = nn.Conv2d(c_in, 1, 3, padding=1)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x)).squeeze(1)


def field_scale(p: torch.Tensor) -> torch.Tensor:
    """RMS over the grid, per sample, shaped (B, 1, 1)."""
    return p.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt() + 1e-12


def inputs(p_prev, p, s, air) -> tuple[torch.Tensor, torch.Tensor]:
    scale = field_scale(p)
    x = torch.stack([p / scale, (p - p_prev) / scale, s * S_SCALE, air], dim=1)
    return x, scale


def target_update(p_prev, p, p_next, scale) -> torch.Tensor:
    """The part of the solver step the network learns, in units of the field's RMS."""
    return (p_next - (2 * p - p_prev)) / scale


def predict(model: StepCNN, p_prev, p, s, air) -> torch.Tensor:
    """p[n+1] from p[n-1] and p[n]; all tensors (B, n, n)."""
    x, scale = inputs(p_prev, p, s, air)
    return (2 * p - p_prev + model(x) * scale) * air


def save_step_model(model: StepCNN, path, extra: dict | None = None) -> None:
    torch.save({"config": asdict(model.config), "state": model.state_dict(), "extra": extra or {}}, path)


def load_step_model(path) -> StepCNN:
    d = torch.load(path, map_location="cpu", weights_only=True)
    model = StepCNN(StepConfig(**d["config"]))
    model.load_state_dict(d["state"])
    return model.eval()
