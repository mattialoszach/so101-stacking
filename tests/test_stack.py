"""The program for the real arm, run against the simulated servos with an untrained student."""
import numpy as np
import pytest
import torch

from so101_stacking.eyes import Student
from so101_stacking.hardware.arm import Arm, Stop
from so101_stacking.hardware.stack import START, Pilot, RealEyes, SceneBus, fly, table_edge
from so101_stacking.train import load
from so101_stacking.twin.scene import HOME
from so101_stacking.twin.views import HEIGHT, WIDTH


class NoEyes:
    """Grey pictures, late like the real ones."""

    def look(self, now):
        return np.full((2, HEIGHT, WIDTH, 3), 128, np.uint8), np.full(2, now - 0.01)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    config = load("configs/train/student.yaml", ["student.eye=small"])
    student = Student(24, 24, 6, **config["student"])
    path = tmp_path_factory.mktemp("student") / "student.pt"
    torch.save({"student": student.state_dict(), "config": config, "sizes": [24, 24]}, path)
    return path


def pilot(checkpoint, **kind):
    bus = SceneBus(HOME, 0)
    for name, value in kind.items():
        setattr(bus, name, value)
    out = Pilot(Arm(bus), NoEyes(), checkpoint, 1.0, lag=0.02)
    bus.sleep(0.5)
    return out


def test_a_run_reaches_the_start_pose_drives_and_releases(checkpoint):
    p = pilot(checkpoint)
    assert fly(p, 1.0, rehearsal=True) == "time is up"
    assert len(p.log) in (15, 16)
    first = p.map.to_angles(p.log[0]["ticks"])
    assert np.abs(first - START)[:5].max() < 0.03
    assert not any(p.arm.powered())


def test_a_runaway_joint_ends_the_run_and_torque_goes_off(checkpoint):
    p = pilot(checkpoint, jam="elbow_flex", jam_after=4.5)
    assert fly(p, 6.0, rehearsal=True).startswith("stopped: elbow_flex")
    assert not any(p.arm.powered())


def test_nothing_is_written_before_torque_is_asked_for(checkpoint):
    p = pilot(checkpoint)
    before = [dict(r) for r in p.bus.registers]
    p.feel()
    p.think(*(np.zeros((2, HEIGHT, WIDTH, 3), np.uint8), np.tile(START, (2, 1)), START, START, np.zeros(6)))
    assert p.bus.registers == before


def test_goals_stay_inside_the_servo_range(checkpoint):
    p = pilot(checkpoint)
    p.arm.enable()
    p.send(np.full(6, 10.0))
    assert (p.arm.goal <= p.arm.high - 5).all()


def test_small_or_missing_pictures_are_refused():
    eyes = RealEyes.__new__(RealEyes)
    full, small = np.zeros((1080, 1920, 3), np.uint8), np.zeros((480, 640, 3), np.uint8)
    for latest, words in (([(1.0, full), None], "no fresh"), ([(1.0, full), (0.5, full)], "no fresh"), ([(1.0, full), (1.0, small)], "640 x 480")):
        eyes.latest = latest
        with pytest.raises(Stop, match=words):
            eyes.look(1.05)
    eyes.latest = [(1.0, full), (1.0, full)]
    assert eyes.look(1.05)[0].shape == (2, HEIGHT, WIDTH, 3)


def test_table_edge_is_found_to_a_fraction_of_a_pixel():
    rows, columns = np.mgrid[:1080, :1920]
    height = 90 + 0.005 * (columns - 1150)
    frame = (40 + 150 / (1 + np.exp(-(rows + 0.5 - height) / 1.2))).astype(np.uint8)
    assert np.allclose(table_edge(np.repeat(frame[..., None], 3, 2)), [90, 92.5], atol=0.6)
    with pytest.raises(Stop):
        table_edge(np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), dtype=np.uint8))


def test_a_small_camera_shift_is_reported_and_a_large_one_refused(monkeypatch):
    from so101_stacking.hardware import stack

    eyes = RealEyes.__new__(RealEyes)
    eyes.latest = [(1.0, None), (1.0, None)]
    at_calibration = np.array([93.79, 97.64])
    for shift, words in ((0.5, "px from its place"), (-7, "moved a little")):
        monkeypatch.setattr(stack, "table_edge", lambda _, shift=shift: at_calibration + shift)
        assert words in eyes.check()
    monkeypatch.setattr(stack, "table_edge", lambda _: at_calibration + 20)
    with pytest.raises(Stop, match="too far"):
        eyes.check()
