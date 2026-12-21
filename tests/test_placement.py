"""The absorber placement task (milestone 4): rewards from the PyTorch solver agree with the numpy
reference, follow the room's symmetry, ignore solid cells, and the surrogate path reproduces the solver
when the network computes the solver's update exactly."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from awm.fdtd import energy, step  # noqa: E402
from awm.placement import (  # noqa: E402
    TILE,
    energy_left,
    n_actions,
    rewards,
    sample_field,
    tasks,
    tile_air_fraction,
    with_patch,
)
from awm.worlds import World, damping_for, solver_constants  # noqa: E402


def _room(air=None, rt60=0.5, n=64):
    air = np.ones((n, n), dtype=bool) if air is None else air
    return World(air=air, s=np.full((n, n), damping_for(rt60)), rt60=rt60)


def test_energy_left_matches_the_numpy_solver():
    """float32 PyTorch solver against the float64 numpy solver, with a patch, 300 steps."""
    lam2, _ = solver_constants()
    world, p0 = tasks(seed=5, count=1)[0]
    s = with_patch(world.s, 19)
    air = world.air.astype(float)
    p_prev, p = p0.copy(), p0.copy()
    e0 = energy(p0, p0, lam2, air, "rigid")
    for _ in range(300):
        p_prev, p = p, step(p, p_prev, s, lam2, air, "rigid")
    ref = energy(p, p_prev, lam2, air, "rigid") / e0
    got = energy_left(p0[None], s[None], air[None], 300)[0]
    assert 0.05 < ref < 0.95
    assert abs(got - ref) < 1e-4 * ref


def test_patch_on_a_solid_tile_changes_nothing_and_patches_stay_in_their_tile():
    air = np.ones((64, 64), dtype=bool)
    air[:TILE, :TILE] = False  # tile 0 is solid
    world = _room(air)
    rng = np.random.default_rng(2)
    p0 = sample_field(rng, world)
    r, _ = rewards([(world, p0)], [[0, 9]], n_steps=200)
    assert r[0, 0] == 0.0
    assert r[0, 1] > 0.0
    s = with_patch(world.s, 9)
    changed = np.argwhere(s != world.s)
    assert changed.min(axis=0).tolist() == [TILE, TILE] and changed.max(axis=0).tolist() == [2 * TILE - 1, 2 * TILE - 1]
    assert tile_air_fraction(air)[0] == 0 and tile_air_fraction(air)[1:].min() == 1
    assert n_actions() == 64


def test_a_mirror_symmetric_room_gives_mirrored_rewards():
    """Empty square room, field symmetric under x -> n - 1 - x: tile (r, c) and tile (r, 7 - c) must give
    the same reward, while tiles at different distances from the walls do not."""
    world = _room()
    rng = np.random.default_rng(4)
    f = sample_field(rng, world)
    f = f + f[:, ::-1]
    left = [0, 9, 18, 27, 33, 42, 51, 60]
    mirror = [8 * (a // 8) + 7 - a % 8 for a in left]
    r, _ = rewards([(world, f)], [left + mirror], n_steps=300)
    a, b = r[0, :8], r[0, 8:]
    np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-5)
    assert a.max() - a.min() > 0.05


def test_surrogate_path_with_an_exact_update_reproduces_the_solver():
    from test_rollout import ExactStep

    lam2, _ = solver_constants()
    task_list = tasks(seed=8, count=2)
    r_solver, base_solver = rewards(task_list, [[3, 40], [12, 63]], n_steps=150)
    r_model, base_model = rewards(task_list, [[3, 40], [12, 63]], n_steps=150, model=ExactStep(lam2))
    np.testing.assert_allclose(base_model, base_solver, rtol=1e-3)
    np.testing.assert_allclose(r_model, r_solver, rtol=1e-2, atol=1e-3)


def test_environment_follows_the_gymnasium_api():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env

    from awm.placement import PlacementEnv

    env = PlacementEnv(seed=1, n_steps=20)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=3)
    _, reward, terminated, truncated, info = env.step(10)
    assert terminated and not truncated and np.isfinite(reward)
    assert 0 < info["energy_left_without_patch"] <= 1
