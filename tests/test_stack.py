"""The program for the real arm, run against the simulated servos with an untrained student."""
import json

import numpy as np
import pytest
import torch

from so101_stacking.eyes import Student
from so101_stacking.hardware.arm import Arm, Stop
from so101_stacking.hardware.stack import (
    OVER,
    REST,
    START,
    Halted,
    Leg,
    Pilot,
    RealEyes,
    SceneBus,
    check_trained_camera,
    fly,
    table_edge,
)
from so101_stacking.train import load
from so101_stacking.twin.cameras import CALIBRATION
from so101_stacking.twin.scene import HOME
from so101_stacking.twin.views import HEIGHT, WIDTH


class NoEyes:
    """Grey pictures, late like the real ones."""

    def look(self, now):
        return np.full((2, HEIGHT, WIDTH, 3), 128, np.uint8), np.full(2, now - 0.01)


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


@pytest.mark.parametrize("p", [32, 64])
def test_stiffness_reaches_the_servos_and_is_undone_afterwards(p):
    bus = SceneBus(HOME, 0)
    gain, before = bus.model.actuator_gainprm[:, 0].copy(), [r["p_coefficient"] for r in bus.registers]
    arm = Arm(bus, p)
    bus.sleep(0.5)
    arm.enable()
    assert [r["p_coefficient"] for r in bus.registers] == [p] * 5 + [16]
    assert np.allclose(bus.model.actuator_gainprm[:, 0], np.r_[gain[:5] * p / 32, gain[5]])      # the model is fitted for 32
    assert arm.release()
    assert [r["p_coefficient"] for r in bus.registers] == before


def test_smoothing_keeps_part_of_the_previous_movement(checkpoint):
    p = pilot(checkpoint)
    p.smooth, p.speed, wishes = 0.5, 0.8, iter([1.0, -1.0] * 50)
    p.think = lambda *_: (np.full(6, next(wishes)), np.zeros((3, 3)), None)
    p.arm.enable()
    p.approach()
    p.drive(0.25)
    actions = np.array([r["action"] for r in p.log])
    assert np.allclose(actions[:3, 0], [0.4, -0.2, 0.3])
    assert np.allclose(actions[:3, 5], [1, -1, 1])                   # the jaw is never smoothed


def test_a_leg_asks_for_the_goal_on_average_and_has_no_jumps():
    goal, moves, legs = np.zeros(5), [1.0, 2.0, 2.0, 0.5, 0.0, 0.0], []
    for number, size in enumerate(moves):
        move = np.full(5, size)
        goal = goal + move
        legs.append(Leg(goal, move, number, 1.0, legs[-1].at(number) if legs else goal - move))
    shares = np.linspace(0, 1, 201)
    even = [np.mean([leg.at(leg.since + s)[0] for s in shares]) for leg in legs]
    assert np.allclose(np.array(even)[2:3], legs[2].goal[0], atol=0.01)          # at constant speed exactly the goal, nothing later
    assert np.abs(np.array(even) - [leg.goal[0] for leg in legs]).max() < 0.2     # a tenth of the largest movement when the speed changes
    way = np.array([leg.at(leg.since + s)[0] for leg in legs for s in shares])
    assert np.abs(np.diff(way)).max() < 0.03
    assert legs[-1].at(99.0)[0] == pytest.approx(goal[0])                         # a late decision does not let it run on


def test_a_leg_does_not_run_past_a_goal_that_is_close_to_the_table_or_a_tower(checkpoint):
    p = pilot(checkpoint)
    down, up = (p.advance(START, np.array([0, 0, z, 0, 0, 1.0]), START) for z in (-0.3, 0.3))
    assert p.leg(down, START, START, START, closed=False).ahead == 0.5
    p.press = 0.0001                                                 # the arm holds a cube and may hardly push down
    assert p.leg(down, START, START, START, closed=True).ahead == 0
    assert p.leg(up, START, START, START, closed=True).ahead == 0.5


def test_even_motion_takes_the_same_decisions_in_smaller_steps(checkpoint):
    jumps, goals = {}, {}
    for flow in (True, False):
        p = pilot(checkpoint)
        p.flow, p.think = flow, lambda *_: (np.array([0, 0.8, 0, 0, 0, 1.0]), np.zeros((3, 3)), None)
        p.arm.enable()
        p.approach()
        p.drive(1.0)
        sent = np.array(p.trace)[:, 7]
        jumps[flow], goals[flow] = np.abs(np.diff(sent)).max(), np.array([r["goal"] for r in p.log])
    assert np.array_equal(goals[True], goals[False])
    assert jumps[True] < 0.6 * jumps[False]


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
    at_calibration = np.array(json.loads((CALIBRATION / "topdown_edge.json").read_text())["edge_px"])
    for shift, words in ((0.5, "px from its place"), (-7, "moved a little")):
        monkeypatch.setattr(stack, "table_edge", lambda _, shift=shift: at_calibration + shift)
        assert words in eyes.check()
    monkeypatch.setattr(stack, "table_edge", lambda _: at_calibration + 20)
    with pytest.raises(Stop, match="too far"):
        eyes.check()


def test_a_student_for_another_camera_position_is_refused():
    now = np.array(json.loads((CALIBRATION / "twin_geometry.json").read_text())["T_base_topdown"])
    check_trained_camera(now.tolist())
    moved = now.copy()
    moved[0, 3] += 0.02
    for camera in (None, moved.tolist()):
        with pytest.raises(Stop, match="student"):
            check_trained_camera(camera)


def test_speed_and_smoothing_come_from_training(checkpoint, tmp_path):
    saved = torch.load(checkpoint, weights_only=False)
    saved["config"]["env"] |= {"speed": 0.5, "smooth": 0.3}
    torch.save(saved, tmp_path / "calm.pt")
    p = Pilot(Arm(SceneBus(HOME, 0)), NoEyes(), tmp_path / "calm.pt", 0.8)
    assert (p.speed, p.smooth) == (pytest.approx(0.4), 0.3)
    assert Pilot(Arm(SceneBus(HOME, 0)), NoEyes(), tmp_path / "calm.pt", 1.0, smooth=0.0).smooth == 0


def test_memory_lasts_through_a_run_and_starts_empty(tmp_path):
    config = load("configs/train/student.yaml", ["student.eye=small", "student.memory=16"])
    student = Student(24, 24, 6, **config["student"])
    torch.save({"student": student.state_dict(), "config": config, "sizes": [24, 24]}, tmp_path / "memory.pt")
    p = pilot(tmp_path / "memory.pt")
    assert not p.state.any()                                         # the warm-up call left nothing behind
    p.arm.enable()
    p.approach()
    states, think = [], p.think
    p.think = lambda *a: (states.append(p.state.clone()), think(*a))[1]
    p.drive(0.25)
    assert not states[0].any() and states[1].any() and not torch.equal(states[1], states[2])


def test_the_arm_does_not_press_hard_on_a_tower(checkpoint):
    p = pilot(checkpoint)
    blocked, down = START.copy(), np.array([0, 0, -0.36, 0, 0, -1.0])
    held = goal = blocked
    for _ in range(20):                                       # the arm stands on something while the student wants to go down
        goal = p.advance(goal, down, blocked)
    assert 0.004 < p.tip(blocked) - p.tip(goal) < 0.0075
    p.press = 1.0
    for _ in range(20):
        held = p.advance(held, down, blocked)
    assert p.tip(blocked) - p.tip(held) > 0.03
    p.press = 0.006
    up = p.advance(goal, -down * [1, 1, 1, 1, 1, -1], blocked)
    assert p.tip(up) > p.tip(goal)                            # lifting is not held back


def test_the_way_to_rest_goes_up_first_and_stays_above_a_tower(checkpoint):
    p = pilot(checkpoint)
    p.arm.enable()
    p.approach()
    heights, sent = [], p.send
    p.send = lambda angles: (heights.append(p.outline.lowest(angles)), sent(angles))[1]
    p.rest()
    assert p.resting() and np.abs(p.map.to_angles(p.arm.goal) - REST).max() < 0.01
    top = next(i for i, height in enumerate(heights) if height > OVER)
    assert min(heights) > heights[0] - 0.005 and min(heights[top:]) > OVER - 0.002
    assert p.arm.release()
    p.bus.sleep(1.0)                                                 # without torque it does not come down
    assert p.outline.lowest(p.map.to_angles(p.arm.ticks())) > OVER


def test_rest_is_refused_when_no_way_is_safe(checkpoint):
    p = pilot(checkpoint)
    p.arm.enable()
    p.approach()
    p.outline.lowest, before = lambda _: 0.05, p.arm.goal.copy()
    with pytest.raises(Stop, match="no safe way"):
        p.rest()
    assert (p.arm.goal == before).all()


def test_stop_ends_a_motion_within_a_few_centiseconds(checkpoint):
    p = pilot(checkpoint)
    p.arm.enable()
    p.approach()
    began = p.bus.now()
    p.beat = lambda: p.halt.set() if p.bus.now() - began > 0.5 else None
    with pytest.raises(Halted):
        p.drive(None)
    assert 0.5 < p.bus.now() - began < 0.6
