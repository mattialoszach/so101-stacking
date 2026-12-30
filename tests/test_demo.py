import numpy as np
import torch

from so101_stacking.demo import END, ENTER, FIRST, HOME, LEFT, PAGE_UP, RIGHT, Demo, SwitchDemo, load_demo
from so101_stacking.env import EnvConfig, StackEnv
from so101_stacking.student import make_student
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


def test_student_scenes_repeat_and_looks_change(tmp_path):
    config = load("configs/train/student.yaml")
    config["student"]["eye"] = "small"
    torch.save({"config": config, "student": make_student(config, 24, 24).state_dict(), "sizes": [24, 24]}, tmp_path / "s.pt")
    demo = load_demo(tmp_path / "s.pt", scenes=4)
    try:
        def play():
            demo.press(ENTER)
            for _ in range(5):
                demo.step()
            return demo.after.copy(), demo.pictures().astype(int)
        (pose, picture), (again, same) = play(), play()
        assert np.allclose(pose, again, atol=1e-5) and np.abs(picture - same).max() <= 1
        demo.press(HOME)
        assert np.abs(play()[1] - picture).mean() > 2
        demo.press(HOME)
        steady = [play()[1] for _ in range(2)]
        books = [demo.model.geom(f"around_{i}") for i in range(4)]
        assert demo.caption()[1].count("real setup") and np.abs(steady[0] - steady[1]).max() <= 1
        assert all(b.rgba[3] == 1 and (b.pos[0] > 0.45 or abs(b.pos[1]) > 0.27) for b in books)
        demo.press(END)
        assert demo.act()[0, :5].abs().max() <= 0.75 and demo.env.horizon == 600
        demo.press(RIGHT)
        assert not np.allclose(demo.after[6:], pose[6:])
    finally:
        demo.close()


def test_policies_take_turns_on_the_same_scene(tmp_path):
    config, plain = load("configs/train/student.yaml"), load("configs/train/stack.yaml")
    config["student"]["eye"] = "small"
    env = StackEnv(EnvConfig(worlds=1, threads=1, bank=4))
    for name, saved in (("a", {"config": config, "student": make_student(config, 24, 24).state_dict(), "sizes": [24, 24]}),
                        ("b", {"config": plain, "policy": make_policy(plain, env).state_dict()})):
        (tmp_path / name).mkdir()
        torch.save(saved, tmp_path / name / "best.pt")
    demo = SwitchDemo([tmp_path / "a/best.pt", tmp_path / "b/best.pt"], scenes=4)
    try:
        demo.press(RIGHT)
        cubes = demo.after[6:].copy()
        demo.step()
        demo.press(FIRST + 1)
        assert np.allclose(demo.after[6:], cubes) and demo.env.cfg.speed == 1.0 and "b (exact" in demo.caption()[1]
        demo.step()
        demo.press(FIRST)
        assert np.allclose(demo.after[6:], cubes) and demo.env.cfg.speed == 0.36
    finally:
        demo.close()
