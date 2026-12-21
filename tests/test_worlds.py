"""Random worlds and the field stream for the surrogate (milestone 3): the stream's states obey the
solver, fields start inside the valid band, and the surrogate's wrapper keeps the solver's symmetries."""
import numpy as np
import pytest

from awm.fdtd import energy, step
from awm.worlds import FieldStream, damping_for, random_field, random_world, solver_constants, trajectory


def test_stream_states_obey_the_solver():
    stream = FieldStream(4, seed=3, max_age=50)
    lam2, _ = solver_constants()
    for _ in range(30):  # long enough for runs to be replaced
        b = stream.next()
        expected = step(b["p"].astype(np.float64), b["p_prev"].astype(np.float64), b["s"].astype(np.float64),
                        lam2, b["air"].astype(np.float64), "rigid")
        np.testing.assert_allclose(b["p_next"], expected, atol=1e-6 * np.abs(expected).max())
        assert np.all(b["p_next"][b["air"] == 0] == 0)


def test_worlds_respect_their_limits():
    rng = np.random.default_rng(0)
    base = []
    for _ in range(50):
        w = random_world(rng)
        assert 1 - w.air.mean() <= 0.3
        assert w.s.min() == pytest.approx(damping_for(w.rt60))
        assert w.s.max() <= damping_for(0.02) * (1 + 1e-12)
        assert 0.2 <= w.rt60 <= 1.0
        base.append(w.rt60)
    w1, w2 = random_world(np.random.default_rng(5)), random_world(np.random.default_rng(5))
    np.testing.assert_array_equal(w1.air, w2.air)


def test_initial_fields_lie_in_the_valid_band():
    """Waves shorter than 10 cells travel at the wrong speed on this grid; a field with no obstacle to
    cut it should carry almost no energy there. The field is mirrored at the edges before the FFT,
    as the rigid walls mirror it, so a bump next to a wall is not cut off."""
    rng = np.random.default_rng(1)
    fractions = []
    for _ in range(20):
        w = random_world(rng, max_boxes=0)
        p = random_field(rng, w)
        assert np.abs(p).max() == pytest.approx(1.0)
        p = np.pad(p, ((0, p.shape[0]), (0, p.shape[1])), mode="symmetric")
        spec = np.abs(np.fft.fft2(p)) ** 2
        k = np.hypot(*np.meshgrid(np.fft.fftfreq(p.shape[0]), np.fft.fftfreq(p.shape[1]), indexing="ij"))
        fractions.append(spec[k > 0.1].sum() / spec.sum())  # 0.1 cycles per cell = 10 cells per wavelength
    assert max(fractions) < 0.05 and np.median(fractions) < 0.01


def test_trajectory_energy_never_grows():
    rng = np.random.default_rng(2)
    w = random_world(rng)
    traj = trajectory(w, random_field(rng, w), 400)
    lam2, _ = solver_constants()
    air = w.air.astype(float)
    e = np.array([energy(traj[k + 1], traj[k], lam2, air, "rigid") for k in range(400)])
    assert np.all(np.diff(e) <= 1e-12 * e[0])
    assert np.all(traj[:, ~w.air] == 0)


torch = pytest.importorskip("torch")


def test_surrogate_wrapper_is_scale_equivariant_and_respects_solids():
    from awm.surrogate import StepCNN, StepConfig, predict

    torch.manual_seed(0)
    model = StepCNN(StepConfig(channels=8, layers=3)).eval()
    for prm in model.head.parameters():
        torch.nn.init.normal_(prm, std=0.1)  # a model whose output is not almost zero
    b = {k: torch.from_numpy(v) for k, v in FieldStream(3, seed=4).next().items()}
    with torch.no_grad():
        out = predict(model, b["p_prev"], b["p"], b["s"], b["air"])
        out_scaled = predict(model, 7.5 * b["p_prev"], 7.5 * b["p"], b["s"], b["air"])
    assert torch.all(out[b["air"] == 0] == 0)
    torch.testing.assert_close(out_scaled, 7.5 * out, rtol=1e-5, atol=1e-6)


def test_a_few_training_steps_beat_carrying_the_field_on():
    """At the start the network predicts no update, which is carrying the field on (relative update
    error 1). Fifty steps must already do better."""
    from awm.surrogate import StepCNN, StepConfig, inputs, target_update

    torch.manual_seed(0)
    model = StepCNN(StepConfig(channels=16, layers=3))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    stream = FieldStream(8, seed=6, n=32)
    val = {k: torch.from_numpy(v) for k, v in FieldStream(8, seed=7, n=32).next().items()}

    def rel_error():
        with torch.no_grad():
            x, scale = inputs(val["p_prev"], val["p"], val["s"], val["air"])
            y = target_update(val["p_prev"], val["p"], val["p_next"], scale)
            return float(((model(x) - y) * val["air"]).norm() / (y * val["air"]).norm())

    before = rel_error()
    for _ in range(50):
        b = {k: torch.from_numpy(v) for k, v in stream.next().items()}
        x, scale = inputs(b["p_prev"], b["p"], b["s"], b["air"])
        loss = ((model(x) - target_update(b["p_prev"], b["p"], b["p_next"], scale)) * b["air"]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert before == pytest.approx(1.0, abs=0.05)
    assert rel_error() < 0.8


def test_stream_horizon_gives_the_solver_state_k_steps_ahead():
    stream = FieldStream(3, seed=8, max_age=200)
    lam2, _ = solver_constants()
    for _ in range(5):
        b = stream.next(horizon=7)
        p_prev, p = b["p_prev"].astype(np.float64), b["p"].astype(np.float64)
        s, air = b["s"].astype(np.float64), b["air"].astype(np.float64)
        for _ in range(7):
            p_prev, p = p, step(p, p_prev, s, lam2, air, "rigid")
        np.testing.assert_allclose(b["p_next"], p, atol=1e-5 * np.abs(p).max())
        np.testing.assert_allclose(b["p_next_prev"], p_prev, atol=1e-5 * np.abs(p).max())
