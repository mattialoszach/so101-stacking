import numpy as np
import pytest
import torch

from so101_stacking.env import EnvConfig, Physics, Ranges, StackEnv
from so101_stacking.expert import Expert, score


@pytest.fixture(scope="module")
def physics():
    return Physics(6)


def test_reactive_script_stacks_three_under_measured_randomization(physics):
    env = StackEnv(EnvConfig(worlds=128, bank=128, seconds=20, randomize="measured"), seed=7, physics=physics)
    assert score(env, Expert(env).act)["success"] > 0.85


def test_robots_differ_and_none_leaves_them_alone(physics):
    models = physics.variants(Ranges("measured"), 20, np.random.default_rng(0))
    assert len({m.actuator_gainprm[1, 0] for m in models}) == 20
    assert all(0.010 <= m.actuator_delay[0] <= 0.035 for m in models)
    assert physics.model.actuator_delay[0] == pytest.approx(0.02)          # the shared model is untouched
    same = physics.variants(Ranges("none"), 2, np.random.default_rng(0))[0]
    for name in ("actuator_gainprm", "actuator_biasprm", "body_mass", "geom_size", "geom_friction", "geom_pos", "dof_frictionloss"):
        assert np.allclose(getattr(same, name), getattr(physics.model, name)), name
    assert np.allclose(same.body_inertia, physics.model.body_inertia, rtol=1e-6)


def test_wrong_joint_zeros_are_invisible_to_the_encoders(physics):
    env = StackEnv(EnvConfig(worlds=64, bank=64, randomize="measured"), seed=3, physics=physics)
    assert env.bias.abs().max() > np.deg2rad(0.5)
    still = torch.zeros(64, 6)
    for _ in range(15):
        env.step(still)
    encoder = env.joints[:, :5] + env.slack + env.bias
    assert (env.goal[:, :5] - encoder).abs().median() < np.deg2rad(0.6)     # the arm goes where its encoders say
