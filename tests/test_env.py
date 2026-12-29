import mujoco
import numpy as np
import pytest
import torch

from so101_stacking.env import JAW_CLOSED, KINDS, EnvConfig, Physics, StackEnv, sort_cubes
from so101_stacking.kinematics import BatchArm
from so101_stacking.rewards import RewardConfig, StackState
from so101_stacking.twin.scene import HOME, build_model

ALL = {"scatter": 1, "held": 1, "pair": 1, "held_pair": 1, "over": 1, "over_pair": 1}


@pytest.fixture(scope="module")
def physics():
    return Physics(4)


def make(physics, **options):
    return StackEnv(EnvConfig(**({"worlds": 64, "bank": 64, "threads": 4, "starts": ALL} | options)), physics=physics)


def test_batched_kinematics_matches_mujoco():
    model = build_model()
    arm, data = BatchArm(model), mujoco.MjData(model)
    q = np.random.default_rng(0).uniform(model.jnt_range[:5, 0], model.jnt_range[:5, 1], (50, 5))
    position, rotation, _, _ = arm.forward(torch.as_tensor(q).float())
    for row, p, r in zip(q, position, rotation, strict=True):
        data.qpos[:5] = row
        mujoco.mj_kinematics(model, data)
        assert np.allclose(p, data.site("pinch").xpos, atol=1e-5)
        assert np.allclose(r, data.body("gripper").xmat.reshape(3, 3), atol=1e-5)


def test_task_space_moves_go_where_asked(physics):
    start = torch.as_tensor(HOME[:5]).float()[None]
    pose = physics.arm.pose(start)
    for axis, amount in enumerate((0.01, 0.01, 0.01, 0.08, 0.1)):
        target = pose.clone()
        target[0, axis] += amount
        assert torch.allclose(physics.arm.pose(physics.arm.solve(target, start, 6)), target, atol=2e-4)
    assert torch.allclose(physics.arm.solve(pose, start, 100), start, atol=1e-4)       # no creep at zero action


def test_starts_are_what_they_claim(physics):
    env = make(physics)
    held = torch.tensor([KINDS[k].startswith(("held", "over")) for k in env.kind])
    pair = torch.tensor(["pair" in KINDS[k] for k in env.kind])
    stay = torch.zeros(64, 6)
    stay[:, 5] = 2 * (env.goal[:, 5] - JAW_CLOSED) / 0.72 - 1
    _, _, _, _, info = env.step(stay)
    assert (env.task.gripped.any(1) == held).all()
    assert (info["height"] == 1 + pair.long()).all()


def test_same_seed_gives_same_rollout(physics):
    actions = torch.rand(20, 64, 6, generator=torch.Generator().manual_seed(1)) * 2 - 1
    runs = []
    for _ in range(2):
        env = make(physics)
        runs.append(torch.stack([env.step(a)[1] for a in actions]))
    assert torch.equal(*runs)


def test_rule_order_ignores_cube_labels():
    generator = torch.Generator().manual_seed(0)
    n = 500
    position = torch.rand(n, 3, 3, generator=generator) * torch.tensor([0.13, 0.26, 0]) + torch.tensor([0.17, -0.13, 0.0125])
    pinch = torch.rand(n, 3, generator=generator) * 0.1 + torch.tensor([0.2, 0, 0.1])
    none, eye = torch.zeros(n, 3, dtype=torch.bool), torch.eye(3).expand(n, 3, 3, 3)
    unset = torch.full((n, 3), -1)

    def ordered(p):
        order = sort_cubes(StackState(p, eye, torch.zeros(n, 3), pinch, none, 0.0), unset, RewardConfig())
        return torch.take_along_dim(p, order[..., None], 1)
    assert torch.equal(ordered(position), ordered(position[:, [2, 0, 1]]))


def test_play_moves_the_link_but_not_the_encoder(physics):
    env = make(physics, randomize="measured")
    assert (env.slack.abs() <= env.half_play + 1e-6).all()
    push = torch.zeros(64, 6)
    push[:, 0] = 1
    for _ in range(5):
        env.step(push)
    assert (env.slack.abs().amax(0)[:4] > 0).all()


def test_observations_have_no_index_and_are_finite(physics):
    env = make(physics)
    seen = env.observe()
    assert seen["robot"].shape == (64, 24)
    assert seen["cubes"].shape == (64, 3, 11)
    assert all(torch.isfinite(v).all() for v in seen.values())


def test_fingertips_are_where_mujoco_puts_them(physics):
    model, data = physics.model, mujoco.MjData(physics.model)
    q = np.random.default_rng(1).uniform(model.jnt_range[:6, 0], model.jnt_range[:6, 1], (20, 6))
    pinch, rotation = physics.arm.forward(torch.as_tensor(q[:, :5]).float())[:2]
    tips = physics.fingertips(pinch, rotation, torch.as_tensor(q[:, 5]).float())
    for row, seen in zip(q, tips, strict=True):
        data.qpos[:6] = row
        mujoco.mj_kinematics(model, data)
        assert np.allclose(seen, [data.geom(f"{jaw}_jaw_sph_tip1").xpos for jaw in ("fixed", "moving")], atol=1e-5)


def test_cube_errors_reach_only_the_observation(physics):
    wrong, right = make(physics, cube_error=0.004), make(physics)
    assert torch.equal(wrong.task.cube_pos, right.task.cube_pos)
    apart = (wrong.observe()["cubes"] - right.observe()["cubes"])[..., 3:6].norm(dim=-1) / 10
    held = right.task.gripped[torch.arange(64)[:, None], right.order]
    assert (apart[held] < 1e-6).all() and apart.max() <= 0.00401 and apart[~held].median() > 0.001
