"""Rollouts of the surrogate (milestone 3.2). A network that computed the solver's update exactly must,
through `predict` and `rollout`, reproduce the solver's trajectory: this checks the bookkeeping of the
two time levels, the field scaling and the solid cells, independently of any trained model."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from awm.surrogate import S_SCALE, rollout  # noqa: E402
from awm.worlds import random_field, random_world, solver_constants, trajectory  # noqa: E402


class ExactStep(torch.nn.Module):
    """The solver's update from the surrogate's inputs: (lam^2 L p - 2 s (p - p_prev)) / (1 + s), in units
    of the field's RMS, with the rigid-boundary Laplacian of `fdtd.laplacian`."""

    def __init__(self, lam2: float):
        super().__init__()
        self.lam2 = lam2

    def forward(self, x):
        p, dp, s, a = x[:, 0], x[:, 1], x[:, 2] / S_SCALE, x[:, 3]
        lap = torch.zeros_like(p)
        lap[:, 1:, :] += a[:, :-1, :] * (p[:, :-1, :] - p[:, 1:, :])
        lap[:, :-1, :] += a[:, 1:, :] * (p[:, 1:, :] - p[:, :-1, :])
        lap[:, :, 1:] += a[:, :, :-1] * (p[:, :, :-1] - p[:, :, 1:])
        lap[:, :, :-1] += a[:, :, 1:] * (p[:, :, 1:] - p[:, :, :-1])
        return (self.lam2 * lap * a - 2 * s * dp) / (1 + s)


def test_exact_update_reproduces_the_solver_trajectory():
    lam2, _ = solver_constants()
    rng = np.random.default_rng(11)
    worlds = [random_world(rng) for _ in range(3)]
    fields = [random_field(rng, w) for w in worlds]
    trajs = np.stack([trajectory(w, p0, 300) for w, p0 in zip(worlds, fields)], axis=1)  # (301, 3, n, n)
    s = torch.from_numpy(np.stack([w.s for w in worlds]))
    air = torch.from_numpy(np.stack([w.air for w in worlds]).astype(np.float64))
    out = list(rollout(ExactStep(lam2), torch.from_numpy(trajs[0]), torch.from_numpy(trajs[1]), s, air, 299))
    got = torch.stack(out).numpy()
    assert got.shape == trajs[2:].shape
    np.testing.assert_allclose(got, trajs[2:], atol=1e-10 * np.abs(trajs).max())


def test_rollout_order_matters():
    """Swapping the two time levels gives a different (time-reversed) step: the check above would catch a
    rollout that mixed them up."""
    lam2, _ = solver_constants()
    rng = np.random.default_rng(12)
    w = random_world(rng)
    traj = trajectory(w, random_field(rng, w), 20)
    s = torch.from_numpy(w.s[None])
    air = torch.from_numpy(w.air[None].astype(np.float64))
    swapped = next(rollout(ExactStep(lam2), torch.from_numpy(traj[10][None]), torch.from_numpy(traj[9][None]), s,
                           air, 1))[0].numpy()
    assert np.abs(swapped - traj[11]).max() > 0.1 * np.abs(traj[11] - traj[10]).max()


def test_solver_keeps_the_conserved_quantity_and_the_correction_leaves_it_alone():
    """The quantity `conserve_mean` enforces is the solver's: the exact update already satisfies it, so
    the correction changes nothing, and A[n] stays constant along the solver's trajectory."""
    from awm.surrogate import conserve_mean, conserved_quantity, inputs

    lam2, _ = solver_constants()
    rng = np.random.default_rng(13)
    worlds = [random_world(rng) for _ in range(3)]
    traj = np.stack([trajectory(w, random_field(rng, w), 200) for w in worlds], axis=1)
    s = torch.from_numpy(np.stack([w.s for w in worlds]))
    air = torch.from_numpy(np.stack([w.air for w in worlds]).astype(np.float64))
    t = torch.from_numpy(traj)
    a = torch.stack([conserved_quantity(t[k + 1], t[k], s, air) for k in range(200)])
    assert torch.all((a - a[0]).abs() <= 1e-10 * t.abs().max() * air.sum((-2, -1)))
    x, scale = inputs(t[99], t[100], s, air)
    u = ExactStep(lam2)(x) * scale
    torch.testing.assert_close(conserve_mean(u, t[99], t[100], s, air), u, rtol=0, atol=1e-12)


def test_correction_makes_any_model_conserve():
    """A random untrained network drifts in A[n]; with the correction its rollout keeps A[n] to rounding."""
    from awm.surrogate import StepCNN, StepConfig, conserved_quantity

    torch.manual_seed(1)
    model = StepCNN(StepConfig(channels=8, layers=3)).double().eval()
    for prm in model.head.parameters():
        torch.nn.init.normal_(prm, std=0.05)
    rng = np.random.default_rng(14)
    worlds = [random_world(rng) for _ in range(2)]
    traj = np.stack([trajectory(w, random_field(rng, w), 1) for w in worlds], axis=1)
    s = torch.from_numpy(np.stack([w.s for w in worlds]))
    air = torch.from_numpy(np.stack([w.air for w in worlds]).astype(np.float64))
    p_prev, p = torch.from_numpy(traj[0]), torch.from_numpy(traj[1])
    a0 = conserved_quantity(p, p_prev, s, air)
    for conserve, check in ((True, lambda d: d < 1e-10), (False, lambda d: d > 1e-3)):
        states = [p] + list(rollout(model, p_prev, p, s, air, 50, conserve=conserve))
        drift = max(float((conserved_quantity(states[k + 1], states[k], s, air) - a0).abs().max()) for k in range(50))
        assert check(drift / float(a0.abs().max() + p.abs().sum((-2, -1)).max())), (conserve, drift)
