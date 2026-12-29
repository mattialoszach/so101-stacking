import json

import mujoco
import numpy as np
import pytest

from so101_stacking.kinematics import ArmIK, target_axes
from so101_stacking.twin.cameras import CALIBRATION, Lens, invert, load_extrinsics, to_table, transform
from so101_stacking.twin.joints import JointMap
from so101_stacking.twin.scene import HOME, build_model, reset

LENS = Lens.load(CALIBRATION / "wristcam_intrinsics.json")
LIVE_PIXELS = [[785.7000122070312, 70.19999694824219], [1357.699951171875, 96.19999694824219], [777.2999877929688, 147.6999969482422], [1391.0, 255.5]]


def camera_pose(model, joints, name):
    data = mujoco.MjData(model)
    data.qpos[:6] = joints
    mujoco.mj_forward(model, data)
    pose, camera = np.eye(4), model.camera(name).id
    pose[:3, :3] = data.cam_xmat[camera].reshape(3, 3) @ np.diag([1, -1, -1])
    pose[:3, 3] = data.cam_xpos[camera]
    return pose


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.mark.parametrize("name", ["topdown", "wristcam"])
def test_pixels_round_trip_through_the_lens(name):
    lens, pose = Lens.load(CALIBRATION / f"{name}_intrinsics.json"), load_extrinsics()[name]
    points = np.array([[0.05, 0.03, 0], [0.2, 0.1, 0], [0.12, 0.08, 0.0]])
    pixels = lens.project(transform(invert(pose), points))
    assert np.allclose(to_table(lens, pose, pixels), points, atol=1e-5)


def test_topdown_camera_sits_at_its_measured_board_pose(model):
    geometry = json.loads((CALIBRATION / "twin_geometry.json").read_text())
    measured = json.loads((CALIBRATION / "topdown_extrinsics.json").read_text())["cameras"]["topdown"]["T_board_camera"]
    assert np.allclose(np.array(geometry["T_board_base"]) @ camera_pose(model, HOME, "topdown"), measured, atol=2e-4)


def test_encoders_predict_the_wrist_view(model):
    """A live pose recorded on 2026-12-28 and used by no fit: board points within 3 mm RMS."""
    ticks = [2037, 1208, 2326, 3162, 2905, 2058]
    points = np.array([[0.056, 0.056, 0], [0.224, 0.056, 0], [0.056, 0.084, 0], [0.224, 0.112, 0]])
    board_from_base = np.array(json.loads((CALIBRATION / "robot_transforms.json").read_text())["T_board_base"])     # where the board lay then
    predicted = board_from_base @ camera_pose(model, JointMap().to_angles(ticks), "wristcam")
    seen = to_table(LENS, predicted, np.array(LIVE_PIXELS))
    assert np.sqrt(((seen - points)[:, :2] ** 2).sum(1).mean()) < 0.003


def test_joint_map_round_trips():
    ticks = np.array([2037, 1208, 2326, 3162, 2905, 2058])
    assert (JointMap().to_ticks(JointMap().to_angles(ticks)) == ticks).all()


def test_cubes_rest_and_arm_holds(model):
    data = mujoco.MjData(model)
    reset(model, data)
    mujoco.mj_step(model, data, 480)
    height = data.qpos[6:].reshape(3, 7)[:, 2] - model.geom("table").pos[2]
    assert np.allclose(height, 0.0125, atol=2e-4)
    assert np.abs(data.qpos[:6] - HOME).max() < np.deg2rad(1)


def test_servos_react_after_the_measured_delay(model):
    data = mujoco.MjData(model)
    reset(model, data)
    mujoco.mj_step(model, data, 240)
    before = data.qpos[4]
    data.ctrl[4] += 0.1
    mujoco.mj_step(model, data, 4)                  # 17 ms
    assert abs(data.qpos[4] - before) < 1e-4
    mujoco.mj_step(model, data, 36)
    assert data.qpos[4] - before > 0.08


def test_ik_reaches_requested_pose(model):
    ik = ArmIK(model)
    position, tilt, yaw = np.array([0.22, 0.05, 0.03]), np.deg2rad(20), np.pi / 2
    _, ok = ik.solve(position, tilt, yaw, HOME)
    approach, _ = target_axes(position, tilt, yaw)
    assert ok
    assert np.allclose(ik.data.site_xpos[ik.site], position, atol=5e-4)
    assert -ik.data.xmat[ik.body].reshape(3, 3)[:, 2] @ approach > 0.999
