import json

import numpy as np
import pytest

from so101_stacking.render import Painter, load_visuals
from so101_stacking.twin.cameras import CALIBRATION, invert, transform
from so101_stacking.twin.scene import HOME
from so101_stacking.twin.views import HEIGHT, VIEWS, WIDTH


@pytest.fixture(scope="module")
def plain():
    return Painter(load_visuals("none"))


def scene():
    qpos = np.zeros(27)
    qpos[:6] = HOME
    for i in range(3):
        qpos[6 + 7 * i:13 + 7 * i] = [0.2 + 0.03 * i, -0.09 + 0.08 * i, 0.0102, 1, 0, 0, 0]
    return qpos


def paint(painter, qpos, seed=0):
    out = np.zeros((2, HEIGHT, WIDTH, 3), np.uint8)
    return out, painter.paint(qpos, seed, -0.002355, np.full(3, 0.025), out)


def test_rendered_cubes_are_where_the_calibration_says(plain):
    """Blue pixels of a lone cube, against the projection of its corners through the calibrated camera."""
    qpos = scene()
    qpos[13:15], qpos[20:22] = [0.9, 0.5], [0.9, -0.5]
    image = paint(plain, qpos)[0][0].astype(int)
    rows, columns = np.nonzero(image[..., 2] - image[..., 0] > 0.35 * image[..., 2])      # also its shaded sides
    geometry = json.loads((CALIBRATION / "twin_geometry.json").read_text())
    corners = qpos[6:9] + 0.0125 * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    pixels = VIEWS["topdown"].project(transform(invert(np.array(geometry["T_base_topdown"])), corners))
    assert np.allclose([columns.min(), rows.min()], pixels.min(0), atol=1.2)
    assert np.allclose([columns.max(), rows.max()], pixels.max(0), atol=1.2)


@pytest.mark.parametrize("name", ["topdown", "wristcam"])
def test_real_frames_are_cut_like_rendered_ones(name):
    """A dot drawn through the full lens model must land where the view projects it."""
    view = VIEWS[name]
    point = np.array([[0.02, 0.03, 0.4]])
    x, y = view.lens.project(point)[0]
    frame = np.zeros((1080, 1920), np.float32)
    rows, columns = np.mgrid[:1080, :1920]
    frame[:] = np.exp(-((columns - x) ** 2 + (rows - y) ** 2) / 200)
    seen = view.rectify(frame)
    rows, columns = np.mgrid[:HEIGHT, :WIDTH]
    assert np.allclose([(seen * columns).sum() / seen.sum(), (seen * rows).sum() / seen.sum()], view.project(point)[0], atol=0.1)


def test_a_look_repeats_and_differs_between_episodes():
    painter = Painter(load_visuals("train"))
    first, second, other = (paint(painter, scene(), seed) for seed in (1, 1, 2))
    assert (first[0] == second[0]).all() and np.allclose(first[1], second[1])
    assert np.abs(first[0].astype(int) - other[0]).mean() > 5 and not np.allclose(first[1], other[1])


def test_training_lamps_stand_on_every_side_and_near_the_real_one():
    painter, around = Painter(load_visuals("train")), []
    lamp, real = painter.model.light("lamp").id, np.array(load_visuals("train")["lamp"]["real"]["at"])
    for seed in range(300):
        around.append(painter.look(seed)["fields"]["light_pos"][lamp])
    around = np.array(around)
    assert (np.abs(around - real).max(1) <= 0.3).mean() > 0.15
    assert (around[:, 1] > 0.3).mean() > 0.05 and (around[:, 0] > 0.8).mean() > 0.03
    assert around[:, 2].min() > 0.9
