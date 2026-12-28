import numpy as np
import torch

from so101_stacking.demo import ENTER, LEFT, PAGE_UP, RIGHT, Demo
from so101_stacking.env import EnvConfig, StackEnv
from so101_stacking.train import load, make_policy


def test_scenes_repeat_exactly_and_keys_change_them(tmp_path):
    config = load("configs/train/stack.yaml")
    env = StackEnv(EnvConfig(worlds=1, threads=1, bank=8))
    torch.save({"config": config, "policy": make_policy(config, env).state_dict()}, tmp_path / "p.pt")
    demo = Demo(tmp_path / "p.pt", scenes=8)

    def play():
        for _ in range(20):
            demo.step()
        return demo.after.copy()
    first = play()
    demo.press(ENTER)
    assert np.array_equal(play(), first)
    demo.press(RIGHT)
    assert not np.allclose(demo.after[6:], first[6:])
    demo.press(LEFT)
    assert np.array_equal(play(), first)
    demo.press(PAGE_UP)
    assert demo.env.cfg.randomize == "wide"
