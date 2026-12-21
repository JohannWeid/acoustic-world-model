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

LAM2 = 0.5  # (c dt / dx)^2 of the solver: it runs at the 2D CFL limit for every sample rate
S_SCALE = 100.0  # damping values are 3e-4 (RT60 1 s) to 2e-2 (RT60 20 ms); times 100 they are O(0.03 to 2)


@dataclass(frozen=True)
class StepConfig:
    channels: int = 32
    layers: int = 5  # used when `dilations` is empty: layers - 1 plain 3 x 3 layers and the head
    dilations: tuple = ()  # one hidden 3 x 3 layer per entry, with that dilation
    outputs: int = 1  # 2 for a jump model: the states K - 1 and K steps ahead

    def receptive_radius(self) -> int:
        return (sum(self.dilations) if self.dilations else self.layers - 1) + 1


class StepCNN(nn.Module):
    def __init__(self, config: StepConfig = StepConfig()):
        super().__init__()
        self.config = config
        blocks, c_in = [], 4
        for d in config.dilations or (1,) * (config.layers - 1):
            blocks += [nn.Conv2d(c_in, config.channels, 3, padding=d, dilation=d), nn.GELU()]
            c_in = config.channels
        self.body = nn.Sequential(*blocks)
        self.head = nn.Conv2d(c_in, config.outputs, 3, padding=1)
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


def conserve_mean(u, p_prev, p, s, air) -> torch.Tensor:
    """Shift an update u by a constant over the air cells so that the step keeps the quantity the solver
    conserves in a room with rigid walls,

        A[n] = sum over air of (p[n+1] - p[n]) + s (p[n+1] + p[n]).

    Summing the solver's step over the air cells, the Laplacian drops out (it is symmetric and has no
    flux through rigid boundaries), so A[n] = A[n-1], which holds exactly when
    sum (1 + s) u = -2 sum s (p[n] - p[n-1]). Without it the room's uniform mode, which the solver keeps
    still, is free to drift."""
    w = (1 + s) * air
    excess = (w * u).sum(dim=(-2, -1), keepdim=True) + 2 * (s * air * (p - p_prev)).sum(dim=(-2, -1), keepdim=True)
    return u - excess / w.sum(dim=(-2, -1), keepdim=True) * air


def conserved_quantity(p_next, p, s, air) -> torch.Tensor:
    """A[n] of `conserve_mean`, per sample."""
    return (((p_next - p) + s * (p_next + p)) * air).sum(dim=(-2, -1))


def laplacian_rigid(p, air) -> torch.Tensor:
    """`fdtd.laplacian(p, air, "rigid")` in PyTorch: solid neighbours and the outside are left out."""
    lap = torch.zeros_like(p)
    lap[..., 1:, :] += air[..., :-1, :] * (p[..., :-1, :] - p[..., 1:, :])
    lap[..., :-1, :] += air[..., 1:, :] * (p[..., 1:, :] - p[..., :-1, :])
    lap[..., :, 1:] += air[..., :, :-1] * (p[..., :, :-1] - p[..., :, 1:])
    lap[..., :, :-1] += air[..., :, 1:] * (p[..., :, 1:] - p[..., :, :-1])
    return lap * air


def solver_step(p, p_prev, s, air, lam2: float = LAM2) -> torch.Tensor:
    """`fdtd.step(p, p_prev, s, lam2, air, "rigid")` in PyTorch, for timing the solver in the same framework
    as the networks."""
    return (2 * p - (1 - s) * p_prev + lam2 * laplacian_rigid(p, air)) / (1 + s) * air


def solver_energy(p_next, p, air, lam2: float = LAM2) -> torch.Tensor:
    """The solver's discrete energy E[n] = sum (p[n+1] - p[n])^2 - lam^2 sum p[n+1] L p[n], per sample."""
    return ((p_next - p) ** 2 * air).sum(dim=(-2, -1)) - lam2 * (p_next * laplacian_rigid(p, air)).sum(dim=(-2, -1))


def conserve_energy(q, p_prev, p, s, air, lam2: float = LAM2) -> torch.Tensor:
    """Correct a prediction q of p[n+1] so that the step has the solver's energy balance

        E[n] - E[n-1] = -sum s (p[n+1] - p[n-1])^2,

    which follows from multiplying the solver's step by p[n+1] - p[n-1] and summing (L is symmetric).
    As a condition on q it says that q lies on an ellipsoid, sum (1 + s) (q - m)^2 = R, around
    m = p + d with d = (s (p[n-1] - p) + lam^2/2 L p) / (1 + s), and
    R = E[n-1] - sum s (p - p[n-1])^2 + lam^2 sum p L p + sum (1 + s) d^2 (all terms of the size of the
    energy, so no cancellation of large numbers). The part of q - m that is constant over the air cells
    is what `conserve_mean` fixes; it is kept, and the rest is scaled onto the ellipsoid. Where that is
    impossible (R smaller than the constant part alone), the rest is set to zero. Computed in float64."""
    dims = (-2, -1)
    q64, pp, pn, s64, a = (x.double() for x in (q, p_prev, p, s, air))
    w = (1 + s64) * a
    big_w = w.sum(dim=dims, keepdim=True)
    lap = laplacian_rigid(pn, a)
    d = (s64 * (pp - pn) + 0.5 * lam2 * lap) / (1 + s64) * a
    e_prev = solver_energy(pn, pp, a, lam2)
    r = (e_prev - (s64 * a * (pn - pp) ** 2).sum(dim=dims) + lam2 * (pn * lap).sum(dim=dims)
         + (w * d**2).sum(dim=dims))[..., None, None]
    dev = ((q64 - pn) - d) * a  # q - m
    c = (w * dev).sum(dim=dims, keepdim=True) / big_w
    rest = dev - c * a
    need = (r - c**2 * big_w).clamp(min=0.0)
    have = (w * rest**2).sum(dim=dims, keepdim=True)
    beta = torch.sqrt(need / have.clamp(min=1e-300))
    return ((pn + d + c * a + beta * rest) * a).to(q.dtype)


def predict(model: StepCNN, p_prev, p, s, air, conserve: bool = False, energy: bool = False) -> torch.Tensor:
    """p[n+1] from p[n-1] and p[n]; all tensors (B, n, n). With `conserve`, the update is corrected by
    `conserve_mean`; with `energy` as well, the result then by `conserve_energy` (rigid walls only)."""
    x, scale = inputs(p_prev, p, s, air)
    u = model(x) * scale
    if conserve or energy:
        u = conserve_mean(u, p_prev, p, s, air)
    q = (2 * p - p_prev + u) * air
    if energy:
        q = conserve_energy(q, p_prev, p, s, air)
    return q


def rollout(model: StepCNN, p_prev, p, s, air, n_steps: int, conserve: bool = False, energy: bool = False):
    """Run the surrogate on its own output: yield p[n+1], ..., p[n+n_steps] from p[n-1] and p[n]."""
    with torch.no_grad():
        for _ in range(n_steps):
            p_prev, p = p, predict(model, p_prev, p, s, air, conserve, energy)
            yield p


def jump_targets(p_prev, p, q1, q2, scale, k: int) -> torch.Tensor:
    """What a jump model learns: the states K - 1 and K steps ahead minus carrying the field on for that
    many steps, in units of the field's RMS. Shape (B, 2, n, n)."""
    v = p - p_prev
    return torch.stack([q1 - (p + (k - 1) * v), q2 - (p + k * v)], dim=1) / scale[:, None]


def conserve_mean_jump(q1, q2, p_prev, p, s, air) -> torch.Tensor:
    """Shift q2 (the state K steps ahead) by a constant over the air cells so that the pair (q1, q2) has
    the same conserved quantity A as (p[n-1], p[n]): the solver keeps A at every step."""
    dims = (-2, -1)
    w = (1 + s) * air
    a_prev = (((p - p_prev) + s * (p + p_prev)) * air).sum(dim=dims, keepdim=True)
    excess = (w * q2).sum(dim=dims, keepdim=True) - ((1 - s) * air * q1).sum(dim=dims, keepdim=True) - a_prev
    return q2 - excess / w.sum(dim=dims, keepdim=True) * air


def cap_energy_jump(q1, q2, p_prev, p, air, lam2: float = LAM2):
    """Scale the part of (q1, q2) that varies over the air cells so that the pair's discrete energy does
    not exceed that of (p[n-1], p[n]): over K steps the solver's energy can only fall. Only an upper bound,
    since the dissipation over K steps is not known without the steps in between. The air means are
    kept: the Laplacian of a constant is zero, so their energy share N (m2 - m1)^2 is separate."""
    dims = (-2, -1)
    a = air.double()
    n_air = a.sum(dim=dims)
    q1d, q2d = q1.double(), q2.double()
    e_in = solver_energy(p.double(), p_prev.double(), a, lam2)
    e_out = solver_energy(q2d, q1d, a, lam2)
    m1, m2 = (q1d * a).sum(dim=dims) / n_air, (q2d * a).sum(dim=dims) / n_air
    e_mean = n_air * (m2 - m1) ** 2
    r1, r2 = (q1d - m1[:, None, None]) * a, (q2d - m2[:, None, None]) * a
    e_rest = e_out - e_mean
    f = torch.sqrt(torch.clamp(e_in - e_mean, min=0) / torch.clamp(e_rest, min=1e-300))
    f = torch.where(e_out > e_in, torch.clamp(f, max=1.0), torch.ones_like(f))[:, None, None]
    out1 = (m1[:, None, None] + f * r1) * a
    out2 = (m2[:, None, None] + f * r2) * a
    return out1.to(q1.dtype), out2.to(q2.dtype)


def predict_jump(model: StepCNN, p_prev, p, s, air, k: int, conserve: bool = False, cap_energy: bool = False):
    """(p[n+K-1], p[n+K]) from (p[n-1], p[n]) with a jump model (`outputs` = 2). `cap_energy` (which
    implies `conserve`) shifts, caps the energy, then shifts again so that A holds exactly. The cap keeps
    the air means, so without damping the second shift is zero and the cap is exact; with damping it
    moves the mean of q2 by the change in the s-weighted sums."""
    x, scale = inputs(p_prev, p, s, air)
    out = model(x) * scale[:, None]
    v = p - p_prev
    q1 = (p + (k - 1) * v + out[:, 0]) * air
    q2 = (p + k * v + out[:, 1]) * air
    if conserve or cap_energy:
        q2 = conserve_mean_jump(q1, q2, p_prev, p, s, air)
    if cap_energy:
        q1, q2 = cap_energy_jump(q1, q2, p_prev, p, air)
        q2 = conserve_mean_jump(q1, q2, p_prev, p, s, air)
    return q1, q2


def save_step_model(model: StepCNN, path, extra: dict | None = None) -> None:
    torch.save({"config": asdict(model.config), "state": model.state_dict(), "extra": extra or {}}, path)


def load_step_model(path) -> StepCNN:
    d = torch.load(path, map_location="cpu", weights_only=True)
    cfg = dict(d["config"])
    cfg["dilations"] = tuple(cfg.get("dilations", ()))
    model = StepCNN(StepConfig(**cfg))
    model.load_state_dict(d["state"])
    return model.eval()
