from pathlib import Path

import torch

from so101_stacking.train import load, train

SMALL = ["env.worlds=32", "env.threads=4", "env.bank=32", "env.seconds=2", "eval.scenes=16", "eval.every=1000000",
         "ppo.rollout=8", "ppo.minibatches=2", "ppo.epochs=2"]
CONFIG = Path(__file__).parents[1] / "configs" / "train" / "stack.yaml"


def test_critic_warm_up_leaves_the_actor_alone_and_its_first_update_is_small(tmp_path):
    def run(steps, start=None, name="a"):
        folder = tmp_path / name
        folder.mkdir()
        config = load(CONFIG, [*SMALL, f"ppo.steps={steps}", "ppo.critic_first=20", "ppo.rate=0.00003", "ppo.max_rate=0.00003"])
        train(config, 0, folder, start)
        return torch.load(folder / "last.pt", weights_only=False)["policy"]
    first = run(256)
    start = tmp_path / "a" / "last.pt"
    warm = run(20 * 256, start, "warm")
    after = run(21 * 256, start, "after")
    weights = [k for k in first if k.startswith("actor") and k.endswith("weight")]
    assert all(torch.equal(first[k], warm[k]) for k in weights)
    assert any(not torch.equal(first[k], warm[k]) for k in first if k.startswith("critic"))
    moved = max((first[k] - after[k]).abs().max().item() for k in weights)
    assert 0 < moved < 2 * 3e-5 * 4                     # four optimizer steps at the set rate
