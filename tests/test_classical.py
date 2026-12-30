import json

import numpy as np

from so101_stacking.classical import HALF, ORDER, SIZE, Classical, Finder
from so101_stacking.kinematics import BatchArm
from so101_stacking.render import Painter, load_visuals
from so101_stacking.twin.cameras import CALIBRATION
from so101_stacking.twin.scene import HOME, build_model
from so101_stacking.twin.views import HEIGHT, WIDTH

TABLE = json.loads((CALIBRATION / "twin_geometry.json").read_text())["table_z_in_base_m"]
POSE = np.array(json.loads((CALIBRATION / "twin_geometry.json").read_text())["T_base_topdown"])


def test_finds_cubes_on_the_table_to_two_millimetres():
    places = np.array([[0.22, -0.08, 0.3], [0.27, 0.01, 1.0], [0.21, 0.09, 0.0]])
    qpos = np.zeros(27)
    qpos[:6] = HOME
    for i, (x, y, turn) in enumerate(places):
        qpos[6 + 7 * i:13 + 7 * i] = [x, y, TABLE + HALF, np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
    out = np.zeros((2, HEIGHT, WIDTH, 3), np.uint8)
    Painter(load_visuals("none")).paint(qpos, 0, TABLE, np.full(3, SIZE), out)
    found = np.array(Finder(POSE, TABLE)(out[0]))
    assert len(found) == 3
    assert np.linalg.norm(found[:, None, :2] - places[None, :, :2], axis=-1).min(0).max() < 0.002


def test_a_released_cube_stands_on_the_one_below_and_the_tower_comes_first():
    tracker = Classical(None, BatchArm(build_model()), TABLE)
    cubes = np.array([[0.28, 0.0, TABLE + HALF, 0, 1], [0.24, 0.05, TABLE + 0.04, 0, 1], [0.20, -0.09, TABLE + HALF, 0, 1]])
    cubes[1, :2] = cubes[0, :2] + 0.003
    empty, gripper = np.zeros((HEIGHT, WIDTH, 3), np.uint8), np.array([0.28, 0.0, TABLE + 0.05, 0, 0])
    assert tracker.track(cubes, 1, np.zeros(2), empty, gripper, 0.4, False) == -1
    assert abs(cubes[1, 2] - (TABLE + HALF + SIZE)) < 1e-9
    assert ORDER[tracker.choose(cubes, -1, -1)].tolist() == [0, 1, 2]
