"""The PPO agent of milestone 4 on synthetic tasks: it never chooses a tile without air, and it learns a
bandit whose best tile depends on what it sees."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from awm.rl import PlacementPolicy, PolicyConfig, PPOConfig, greedy, load_policy, ppo_update, sample_actions, save_policy  # noqa: E402,E501


def _marked_rooms(rng, count, n=64, tile=8):
    """Observations whose second channel marks one tile; that tile is the only one with reward 1."""
    obs = np.zeros((count, 2, n, n), dtype=np.float32)
    obs[:, 0] = 1.0
    best = rng.integers(0, (n // tile) ** 2, size=count)
    for i, a in enumerate(best):
        r, c = divmod(int(a), n // tile)
        obs[i, 1, r * tile : (r + 1) * tile, c * tile : (c + 1) * tile] = 1.0
    return torch.from_numpy(obs), best


def test_tiles_without_air_are_never_chosen():
    torch.manual_seed(0)
    policy = PlacementPolicy()
    obs = torch.zeros(3, 2, 64, 64)
    obs[:, 0] = 1.0
    obs[:, 0, :, :32] = 0.0  # left half solid: tiles with column < 4 have no air
    logits, value = policy(obs)
    probs = torch.softmax(logits, dim=1).reshape(3, 8, 8)
    assert float(probs.detach()[:, :, :4].abs().max()) == 0.0
    assert torch.allclose(probs.sum(dim=(1, 2)), torch.ones(3))
    assert value.shape == (3,)
    assert (greedy(policy, obs) % 8 >= 4).all()


def test_ppo_learns_a_room_dependent_bandit(tmp_path):
    """Reward 1 for the marked tile, 0 elsewhere (16 tiles): chance is 1/16. After 25 batches of 32 rooms
    the greedy choice must hit the marked tile in most new rooms. With this seed it hits all of them from
    batch 10 on, as with 10 of 11 other seeds. With 64 tiles the outcome hung on which tiles were tried
    early: this seed stalled at 0.88, and at 0.795 on another machine."""
    n = 32
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    gen = torch.Generator().manual_seed(1)
    policy = PlacementPolicy(PolicyConfig(channels=16, n=n))
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    for _ in range(25):
        obs, best = _marked_rooms(rng, 32, n)
        actions, logp = sample_actions(policy, obs, 4, generator=gen)
        reward = (actions.numpy() == best[:, None]).astype(np.float32)
        ppo_update(policy, opt, obs.repeat_interleave(4, dim=0), actions.reshape(-1), logp.reshape(-1),
                   torch.from_numpy(reward.reshape(-1)), PPOConfig(entropy_coef=0.0), generator=gen)
    obs, best = _marked_rooms(np.random.default_rng(99), 200, n)
    hit = (greedy(policy, obs) == best).mean()
    assert hit > 0.8
    save_policy(policy, tmp_path / "p.pt")
    assert (greedy(load_policy(tmp_path / "p.pt"), obs) == greedy(policy, obs)).all()
