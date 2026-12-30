import numpy as np
import pytest
import torch

from so101_stacking.env import EnvConfig, StackEnv
from so101_stacking.eyes import Student, augment
from so101_stacking.render import load_visuals
from so101_stacking.student import Cameras, centre_maps, hopeless, load_start, millimetres
from so101_stacking.twin.views import HEIGHT, WIDTH

LAG = {"base": [0.045, 0.085], "frame": 0.033}


@pytest.fixture(scope="module")
def world():
    env = StackEnv(EnvConfig(worlds=8, threads=2, bank=16, randomize="measured"), seed=0)
    cameras = Cameras(env, load_visuals("train"), LAG, 2, 0)
    yield env, cameras
    cameras.studio.close()


def test_pictures_are_late_by_the_configured_time(world):
    env, cameras = world
    env.reset()
    cameras.shoot()
    cameras.develop()
    before = env.state[:, 1:28].copy()
    for _ in range(3):
        env.step(torch.tensor([[1.0, 0, 0, 0, 0, 1]]).repeat(8, 1))
        cameras.shoot()
        cameras.develop()
    assert np.allclose(cameras.path[:, -1], env.state[:, 1:28])
    behind = np.abs(cameras.path - cameras.shown[:, :1]).sum(-1).argmin(1)
    lag = (cameras.path.shape[1] - 1 - behind) / 240
    assert (lag >= LAG["base"][0] - 0.005).all() and (lag <= LAG["base"][1] + LAG["frame"] + 0.005).all()
    assert np.abs(before - env.state[:, 1:28]).max() > 0.01


def test_cube_labels_match_the_pictures_cameras(world):
    env, cameras = world
    env.reset()
    cameras.shoot()
    _, pixels = cameras.develop()
    maps = centre_maps(pixels)
    inside = (pixels[..., 0] > 8) & (pixels[..., 0] < WIDTH - 8) & (pixels[..., 1] > 8) & (pixels[..., 1] < HEIGHT - 8)
    assert maps.shape == (8, 2, HEIGHT // 8, WIDTH // 8)
    assert (maps.flatten(2).amax(-1)[inside.any(-1)] > 0.75).all()


@pytest.mark.parametrize("route,memory", [("positions", 0), ("latent", 0), ("both", 32)])
def test_student_shapes_and_memory(route, memory):
    torch.manual_seed(0)
    student = Student(24, 24, 6, route=route, eye="small", memory=memory, width=64).eval()
    pictures = augment(torch.randint(0, 255, (6, 2, HEIGHT, WIDTH, 3), dtype=torch.uint8), None)
    robot, when, fresh = torch.randn(6, 24), torch.randn(6, 24), torch.zeros(6, dtype=torch.bool)
    out = student(pictures, robot, when, student.start(6, "cpu"), fresh)
    assert out["action"].shape == (6, 6) and out["cubes"].shape == (6, 3, 11)
    together = student(pictures.unflatten(0, (3, 2)), robot.unflatten(0, (3, 2)), when.unflatten(0, (3, 2)), student.start(2, "cpu"), fresh.unflatten(0, (3, 2)))
    state, steps = student.start(2, "cpu"), []
    for t in range(3):
        part = slice(2 * t, 2 * t + 2)
        step = student(pictures[part], robot[part], when[part], state, fresh[part])
        state = step["state"]
        steps.append(step["action"])
    assert torch.allclose(torch.stack(steps), together["action"], atol=1e-5)


def test_millimetres():
    truth = torch.zeros(1, 3, 11)
    guess = truth.clone()
    guess[..., 0], guess[..., 4] = 0.02, 0.03                    # the observation is in tenths of a metre
    error = millimetres(guess, truth)
    assert torch.allclose(error["gripper"], torch.tensor(2.0)) and torch.allclose(error["robot"], torch.tensor(3.0))


def test_a_student_with_memory_starts_as_the_one_without():
    torch.manual_seed(0)
    plain, remembering = (Student(24, 24, 6, eye="small", memory=memory, width=64).eval() for memory in (0, 16))
    load_start(remembering, plain.state_dict())
    pictures = augment(torch.randint(0, 255, (4, 2, HEIGHT, WIDTH, 3), dtype=torch.uint8), None)
    robot, when, fresh = torch.randn(4, 24), torch.randn(4, 24), torch.zeros(4, dtype=torch.bool)
    before, after = (s(pictures, robot, when, s.start(4, "cpu"), fresh) for s in (plain, remembering))
    assert torch.allclose(before["action"], after["action"], atol=1e-6) and after["state"].abs().sum() > 0
    with pytest.raises(RuntimeError):
        load_start(Student(24, 24, 6, route="latent", eye="small", width=64), plain.state_dict())


def test_only_runs_without_progress_are_given_up():
    rule = {"least": 0.2, "below": 0.9, "rise": 0.02}
    assert hopeless([0.0, 0.1], rule) and hopeless([0.5, 0.49, 0.51], rule)
    assert not any(hopeless(s, rule) for s in ([0.0], [0.1, 0.4], [0.5, 0.49, 0.6], [0.95, 0.94, 0.94]))
    assert not hopeless([0.0, 0.0, 0.0], None)
