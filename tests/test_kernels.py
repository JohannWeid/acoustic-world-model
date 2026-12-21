"""The fast kernels (milestone 5) against the numpy solver, and the physics they must keep.

Skipped when the modules are not built, unless AWM_REQUIRE_KERNELS=1 (set in CI), which makes a missing
build an error. The CUDA tests run only where a GPU and the CUDA module are present.
"""
import os

import numpy as np
import pytest

from awm import fdtd, kernels

if not kernels.available("cpu"):
    if os.environ.get("AWM_REQUIRE_KERNELS") == "1":
        raise RuntimeError("AWM_REQUIRE_KERNELS=1, but the C++ kernels are not built (scripts/build_kernels.py)")
    pytest.skip("C++ kernels not built (scripts/build_kernels.py)", allow_module_level=True)

LAM2 = fdtd.Room().lam ** 2
needs_cuda = pytest.mark.skipif(not kernels.available("cuda"), reason="no CUDA kernels or no GPU")


def rel_error(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - b) / np.linalg.norm(b))


def obstacle_mask(shape, rng) -> np.ndarray:
    solid = np.zeros(shape, dtype=bool)
    ny, nx = shape
    for _ in range(3):
        r, c = rng.integers(2, ny - 8), rng.integers(2, nx - 8)
        solid[r : r + rng.integers(2, 6), c : c + rng.integers(2, 6)] = True
    return solid


@pytest.mark.parametrize("wall", ["soft", "rigid"])
@pytest.mark.parametrize("with_air", [False, True])
@pytest.mark.parametrize("damping", ["uniform", "map"])
def test_one_step_equals_numpy(wall, with_air, damping):
    rng = np.random.default_rng(0)
    shape = (37, 52)
    p = rng.standard_normal(shape).astype(np.float32)
    q = rng.standard_normal(shape).astype(np.float32)
    s = 0.02 if damping == "uniform" else rng.uniform(0.0, 0.1, shape)
    air = (rng.random(shape) > 0.15) if with_air else None
    expected = fdtd.step(p.astype(float), q.astype(float), s, LAM2, None if air is None else air.astype(float), wall)
    pk, qk = p.copy(), q.copy()
    kernels.run(pk, qk, 1, s, LAM2, air, wall)
    assert np.abs(pk - expected).max() < 1e-6 * np.abs(expected).max()
    np.testing.assert_array_equal(qk, p)  # p_prev now holds the old p[n]


def room_and_obstacles(wall: str, with_obstacles: bool):
    room = fdtd.Room(width=1.2, height=0.9, rt60=0.3, wall=wall)
    if not with_obstacles:
        return room, None
    obstacles = obstacle_mask(room.shape, np.random.default_rng(1))
    for pos in [SOURCE, *RECEIVERS]:
        obstacles[room.to_cell(*pos)] = False
    return room, obstacles


SOURCE, RECEIVERS = (0.3, 0.3), [(0.9, 0.6), (0.5, 0.7)]


def test_simulation_within_1e5_of_numpy():
    """Receiver traces in float32 against the float64 numpy solver over 3000 steps (190 ms): the plan's 1e-5
    relative, with the walls of the RIR solver (pressure-release). Over 20 runs with the RT60 nudged by
    1e-7 the error stays between 1.5e-6 and 1.8e-6 (scripts/check_kernels.py)."""
    room, _ = room_and_obstacles("soft", False)
    expected = fdtd.simulate(room, SOURCE, RECEIVERS, 3000)
    got = kernels.simulate(room, SOURCE, RECEIVERS, 3000)
    assert got.dtype == np.float32
    assert rel_error(got, expected) < 1e-5


def traces_and_room_mean(room, obstacles, n_steps, use_kernel):
    """Receiver traces and the mean pressure over the air cells after every step: the float64 solver step,
    or the kernel one step per call."""
    solid = np.zeros(room.shape, bool) if obstacles is None else obstacles
    src, rcv = room.to_cell(*SOURCE), [room.to_cell(*r) for r in RECEIVERS]
    signal = fdtd.gaussian_pulse(n_steps, room.fs, f_max=room.valid_bandwidth)
    s, lam2 = fdtd.damping_value(room), room.lam**2
    dtype = np.float32 if use_kernel else float
    p, q = np.zeros(room.shape, dtype), np.zeros(room.shape, dtype)
    out, mean = np.zeros((len(rcv), n_steps)), np.zeros(n_steps)
    for n in range(n_steps):
        if use_kernel:
            out[:, n] = kernels.run(p, q, 1, s, lam2, None if obstacles is None else ~solid, room.wall, src,
                                    signal[n : n + 1], rcv, threads=1)[:, 0]
        else:
            p_next = fdtd.step(p, q, s, lam2, None if obstacles is None else (~solid).astype(float), room.wall)
            p_next[src] += signal[n]
            q, p = p, p_next
            out[:, n] = [p[r] for r in rcv]
        mean[n] = p[~solid].astype(float).mean()
    return out, mean


@pytest.mark.parametrize("with_obstacles", [False, True])
def test_rigid_walls_within_1e5_apart_from_the_room_mean(with_obstacles):
    """With rigid walls the room's mean pressure is not damped (a uniform field has no Laplacian, and the
    damping acts only on its change), so rounding errors in it add up in any float32 form. How far they get
    depends on the last bits of the inputs: over 20 runs with the RT60 nudged by 1e-7 the kernel's error
    after 3000 steps spread from 4e-6 to 7e-5, and a Linux build in CI hit 1.3e-5 where Windows had 6.8e-6.
    Without the mean the error is 1.5e-6 to 2.0e-6 in every run. So: 1e-5 for the traces minus the room
    mean, and a loose bound on the rest, which still catches the kernel's first form (1e-2 here)."""
    room, obstacles = room_and_obstacles("rigid", with_obstacles)
    n = 3000
    ref, ref_mean = traces_and_room_mean(room, obstacles, n, use_kernel=False)
    np.testing.assert_allclose(ref, fdtd.simulate(room, SOURCE, RECEIVERS, n, obstacles=obstacles), rtol=0,
                               atol=1e-12 * np.abs(ref).max())  # the loop above is the solver
    got, got_mean = traces_and_room_mean(room, obstacles, n, use_kernel=True)
    assert rel_error(got - got_mean, ref - ref_mean) < 1e-5
    assert rel_error(got, ref) < 2e-4


def test_threads_do_not_change_the_result():
    rng = np.random.default_rng(2)
    shape = (201, 157)
    p0 = rng.standard_normal(shape).astype(np.float32)
    runs = []
    for threads in (1, 3, 0):
        p, q = p0.copy(), p0.copy()
        tr = kernels.run(p, q, 50, 0.01, LAM2, receivers=[(100, 80), (5, 5)], threads=threads)
        runs.append((p, q, tr))
    for p, q, tr in runs[1:]:
        np.testing.assert_array_equal(p, runs[0][0])
        np.testing.assert_array_equal(q, runs[0][1])
        np.testing.assert_array_equal(tr, runs[0][2])


@pytest.mark.parametrize("air", [False, True])
def test_split_run_equals_one_run(air):
    """Odd and even step counts leave the newest field in `p` (the buffers swap every step)."""
    rng = np.random.default_rng(3)
    shape = (40, 33)
    mask = ~obstacle_mask(shape, rng) if air else None
    p0, q0 = rng.standard_normal(shape).astype(np.float32), rng.standard_normal(shape).astype(np.float32)
    sig = rng.standard_normal(7)
    p1, q1 = p0.copy(), q0.copy()
    tr1 = kernels.run(p1, q1, 7, 0.01, LAM2, mask, "rigid" if air else "soft", (20, 10), sig, [(3, 4)])
    p2, q2 = p0.copy(), q0.copy()
    tr2a = kernels.run(p2, q2, 3, 0.01, LAM2, mask, "rigid" if air else "soft", (20, 10), sig[:3], [(3, 4)])
    tr2b = kernels.run(p2, q2, 4, 0.01, LAM2, mask, "rigid" if air else "soft", (20, 10), sig[3:], [(3, 4)])
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(q1, q2)
    np.testing.assert_array_equal(tr1, np.concatenate([tr2a, tr2b], axis=1))


def test_energy_conserved_without_damping():
    """Rigid walls, obstacles, s = 0: the discrete energy of awm.fdtd.energy stays constant in float32."""
    rng = np.random.default_rng(4)
    shape = (60, 70)
    solid = obstacle_mask(shape, rng)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    p = (np.exp(-((yy - 30) ** 2 + (xx - 20) ** 2) / 18.0) * ~solid).astype(np.float32)
    q = p.copy()
    air = (~solid).astype(float)
    energies = []
    for _ in range(8):
        kernels.run(p, q, 500, 0.0, LAM2, ~solid, "rigid")
        energies.append(fdtd.energy(p.astype(float), q.astype(float), LAM2, air, "rigid"))
    e = np.array(energies)
    assert np.abs(e / e[0] - 1).max() < 1e-5


def test_damping_removes_energy_at_the_solver_rate():
    """With uniform damping s and no source the amplitude falls as exp(-s n): energy as exp(-2 s n)."""
    shape = (64, 64)
    yy, xx = np.mgrid[:64, :64]
    p = np.exp(-((yy - 32.0) ** 2 + (xx - 30.0) ** 2) / 12.0).astype(np.float32)
    q = p.copy()
    s = 0.002
    kernels.run(p, q, 100, s, LAM2, wall="rigid")
    e0 = fdtd.energy(p.astype(float), q.astype(float), LAM2, None, "rigid")
    kernels.run(p, q, 1000, s, LAM2, wall="rigid")
    e1 = fdtd.energy(p.astype(float), q.astype(float), LAM2, None, "rigid")
    assert abs(np.log(e1 / e0) / (-2 * s * 1000) - 1) < 0.05


def test_impulse_responses_equal_numpy():
    room = fdtd.Room(width=1.0, height=0.8, rt60=0.25)
    mics = [(0.7, 0.5), (0.3, 0.6)]
    expected = fdtd.impulse_responses(room, (0.25, 0.3), mics, duration=0.2)
    got = kernels.impulse_responses(room, (0.25, 0.3), mics, duration=0.2)
    assert rel_error(got, expected) < 1e-5


def test_state_must_be_float32():
    p = np.zeros((10, 10))
    with pytest.raises(TypeError):
        kernels.run(p, p.copy(), 1, 0.0, LAM2)


@needs_cuda
@pytest.mark.parametrize("kernel", kernels.CUDA_KERNELS)
def test_cuda_equals_cpu(kernel):
    """A grid that is not a multiple of the 32 x 8 blocks, 2000 steps with source and receivers."""
    rng = np.random.default_rng(5)
    shape = (67, 45)
    p0 = np.zeros(shape, np.float32)
    sig = rng.standard_normal(2000)
    rec = [(10, 10), (60, 40), (33, 1)]
    pc, qc = p0.copy(), p0.copy()
    tc = kernels.run(pc, qc, 2000, 0.003, LAM2, source=(30, 20), signal=sig, receivers=rec)
    pg, qg = p0.copy(), p0.copy()
    tg = kernels.run(pg, qg, 2000, 0.003, LAM2, source=(30, 20), signal=sig, receivers=rec, device="cuda",
                     kernel=kernel)
    assert rel_error(tg, tc) < 1e-5
    assert rel_error(pg, pc) < 1e-5
    assert rel_error(qg, qc) < 1e-5
