import torch

from so101_stacking.policy import ActorCritic, Normalizer


def observation(n=16):
    return {"robot": torch.randn(n, 24), "cubes": torch.randn(n, 3, 11), "hidden": torch.randn(n, 9)}


def relabel(obs, order):
    hidden = obs["hidden"].clone()
    hidden[:, :3], hidden[:, 3:6] = obs["hidden"][:, :3][:, order], obs["hidden"][:, 3:6][:, order]
    return obs | {"cubes": obs["cubes"][:, order], "hidden": hidden}


def test_only_the_pooled_network_ignores_cube_order():
    obs = observation()
    for encoder, same in (("pool", True), ("flat", False)):
        torch.manual_seed(0)
        policy = ActorCritic({"robot": 24, "cubes": 11, "hidden": 9}, 6, encoder)
        other = relabel(obs, [2, 0, 1])
        assert torch.allclose(policy.act(obs), policy.act(other), atol=1e-6) == same
        assert torch.allclose(policy.value(obs), policy.value(other), atol=1e-5) == same


def test_actor_cannot_see_hidden_state():
    policy, obs = ActorCritic({"robot": 24, "cubes": 11, "hidden": 9}, 6), observation()
    assert torch.equal(policy.act(obs), policy.act(obs | {"hidden": torch.zeros(16, 9)}))


def test_normalizer_matches_whole_data():
    data, norm = torch.randn(1000, 4) * 3 + 2, Normalizer(4)
    for part in data.split(100):
        norm.update(part)
    assert torch.allclose(norm.mean, data.mean(0), atol=1e-2)
    assert torch.allclose(norm.var, data.var(0), rtol=2e-2)
