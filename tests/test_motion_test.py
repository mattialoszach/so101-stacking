"""Rehearses the powered session, including the ways it can go wrong. Opens no device."""
import numpy as np
import pytest

from so101_stacking.hardware import motion_test as mt
from so101_stacking.hardware.arm import JOINTS, Arm, SimBus, Stop


class Recorder(SimBus):
    """Also remembers every goal written and can break on request."""

    def __init__(self, pose=mt.REST, jam=None, jam_after=0.0):
        self.peak = np.zeros(6)
        self.goals, self.fail_after, self.interrupt_after, self.writes = [], None, None, 0
        super().__init__(pose, jam, jam_after)
        self.start = self.data.qpos[:6].copy()

    def _advance(self, seconds):
        super()._advance(seconds)
        if hasattr(self, "start"):
            self.peak = np.maximum(self.peak, np.rad2deg(np.abs(self.data.qpos[:6] - self.start)))

    def write(self, motor, register, value):
        self.writes += 1
        if register == "goal_position":
            self.goals.append((motor, value))
            if self.interrupt_after and len(self.goals) > self.interrupt_after:
                self.interrupt_after = None
                raise KeyboardInterrupt
            if self.fail_after and len(self.goals) > self.fail_after:
                self.fail_after = None
                raise RuntimeError("bus timeout")
        super().write(motor, register, value)


def session(bus):
    log = []
    test = mt.Test(Arm(bus), mt.SimCamera(bus), log)
    bus.sleep(0.5)
    before = [dict(r) for r in bus.registers]
    assert test.ready() == []
    outcome = mt.run(test, True, lambda: setattr(bus, "block", np.deg2rad(7.6)))
    for old, new in zip(before, bus.registers, strict=True):
        assert new["torque_enable"] == 0
        assert {k: new[k] for k in ("torque_limit", "p_coefficient", "acceleration", "goal_speed", "lock")} == \
            {k: old[k] for k in ("torque_limit", "p_coefficient", "acceleration", "goal_speed", "lock")}
    return test, outcome


def test_full_session_recovers_hidden_values():
    bus = Recorder()
    start = bus.map.to_ticks(mt.REST)
    test, outcome = session(bus)
    assert outcome == "complete"
    result = test.analyse()
    assert np.allclose(list(result["play_deg"].values()), np.rad2deg(SimBus.PLAY), atol=0.12)     # one encoder tick is 0.088 degrees
    assert result["camera_delay_ms"] == pytest.approx(100, abs=20)
    assert result["gripper"]["cube_angle_deg"] == pytest.approx(7.6, abs=0.3)
    for motor, goal in bus.goals:
        if motor <= 5:
            assert abs(goal - start[motor - 1]) <= mt.REACH + 1


@pytest.mark.parametrize("joint", JOINTS[:5])
def test_runaway_at_power_up_is_cut_within_a_few_degrees(joint):
    bus = Recorder(jam=joint)
    test, outcome = session(bus)
    assert "power-up" in outcome
    assert not test.stills
    assert bus.peak[:5].max() < 5


@pytest.mark.parametrize("joint", JOINTS[:5])
def test_runaway_later_is_cut(joint):
    bus = Recorder(jam=joint, jam_after=20.0)
    _, outcome = session(bus)
    assert outcome.startswith("stopped")
    assert bus.peak[:5].max() < 20


def test_grip_stays_below_the_overload_limit():
    test, _ = session(Recorder())
    assert max(r["load"] for r in test.log if r["phase"] in ("squeeze", "grip_hold")) < 250


def test_ctrl_c_and_bus_dropout_hold_then_release():
    for attribute, words in (("interrupt_after", "operator"), ("fail_after", "bus timeout")):
        bus = Recorder()
        setattr(bus, attribute, 200)
        assert words in session(bus)[1]


def test_dead_camera_stops():
    bus = Recorder()
    log = []
    test = mt.Test(Arm(bus), mt.SimCamera(bus), log)
    bus.sleep(0.5)
    frozen = test.camera.latest

    class Frozen:
        latest = frozen
    test.camera = Frozen()
    assert "camera" in mt.run(test, True)


def test_refuses_poses_near_a_limit():
    folded = mt.REST.copy()
    folded[3] = np.deg2rad(100.7)                   # how the arm rests today
    test = mt.Test(Arm(bus := Recorder(folded)), mt.SimCamera(bus), [])
    bus.sleep(0.5)
    assert any("wrist_flex" in problem for problem in test.ready())
    assert not any(r["torque_enable"] for r in bus.registers)


def test_refuses_foreign_calibration():
    bus = Recorder()
    bus.registers[4]["homing_offset"] = 0
    with pytest.raises(Stop):
        Arm(bus)


@pytest.mark.parametrize(("dead", "words"), [(range(1, 7), "12 V"), ([4, 5, 6], "wrist_flex, wrist_roll, gripper")])
def test_silent_servos_are_explained(dead, words):
    class Silent(SimBus):
        def read(self, motor, register):
            if motor in dead:
                raise RuntimeError("Operation timed out")
            return super().read(motor, register)
    with pytest.raises(Stop, match=words):
        Arm(Silent(mt.REST))


@pytest.mark.parametrize("register, wrong", [("present_temperature", 58), ("present_voltage", 95)])
def test_single_false_readings_do_not_stop_the_arm(register, wrong):
    class Noisy(SimBus):
        odd = frozenset()                                 # which readings of the elbow are wrong
        count = 0

        def read(self, motor, name):
            value = super().read(motor, name)
            if motor == 3 and name == register:
                self.count += 1
                return wrong if self.count in self.odd else value
            return value

    bus = Noisy(mt.REST)
    arm = Arm(bus)
    bus.odd = {1, 3}
    assert arm.health()[2] == 31
    bus.count, bus.odd = 0, set(range(1, 100))            # truly too hot, or a sagging supply
    with pytest.raises(Stop, match="elbow_flex"):
        arm.health()
