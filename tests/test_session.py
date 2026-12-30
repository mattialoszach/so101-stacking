"""Whole sittings with the simulated arm. The student is replaced by a script, because an untrained one never builds a tower."""
import json
import threading
import time

import numpy as np
import pytest
from test_stack import pilot

from so101_stacking.hardware import session as sitting
from so101_stacking.hardware.arm import Arm, Stop
from so101_stacking.hardware.session import HOLDING, OFF, STACKING, Session, tower_stands
from so101_stacking.hardware.stack import SceneBus
from so101_stacking.hardware.video import Recorder
from so101_stacking.twin.scene import HOME
from so101_stacking.twin.views import HEIGHT, WIDTH

TOWER = np.array([[220, -30, 10], [222, -33, 35], [219, -31, 60.0]])
OPEN, SHUT = np.array([0, 0, 0, 0, 0, 1.0]), np.array([0, 0, 0, 0, 0, -1.0])


class GreyEyes:
    def look(self, now):
        return np.full((2, HEIGHT, WIDTH, 3), 128, np.uint8), np.full(2, now - 0.01)

    def film(self):
        return (np.full((1080, 1920, 3), 90, np.uint8),) * 2

    def check(self):
        return ""

    def close(self):
        pass


def test_a_tower_counts_only_when_it_stands_free():
    away = np.array([200, -90, 110])
    assert tower_stands(TOWER, OPEN, away) and tower_stands(TOWER[[2, 0, 1]], OPEN, away)
    assert not tower_stands(TOWER, SHUT, away)                       # still holding
    assert not tower_stands(TOWER, OPEN, TOWER[2])                   # the gripper is still around the top cube
    for change in ([0, 0, 0], [40, 0, 0], [0, 0, -40]):
        fallen = TOWER.copy()
        fallen[2] += change
        assert tower_stands(fallen, OPEN, away) == (change == [0, 0, 0])


@pytest.fixture
def seat(checkpoint, tmp_path, monkeypatch):
    """A session in its thread, faster than real time. `see` is what the student reports."""
    seen = {"cubes": TOWER + [0, 0, 100]}
    real = sitting.Pilot

    def scripted(*args, **kind):
        out = real(*args, **kind)
        out.think = lambda *_: (OPEN.copy(), seen["cubes"], None)
        return out
    monkeypatch.setattr(sitting, "Pilot", scripted)
    s = Session(checkpoint, None, output=tmp_path, bus=SceneBus(HOME, 0))
    s.eyes, s.seen, wait = GreyEyes(), seen, threading.Event()

    def until(condition, seconds=20):
        end = time.time() + seconds
        while not condition():
            assert time.time() < end, (s.state, s.message)
            wait.wait(0.002)
    s.until = until
    s.start()
    until(lambda: s.state == OFF)
    yield s
    s.stop()
    until(lambda: s.state in (OFF, HOLDING))
    s.ask("off")
    s.ask("quit")
    s.join(10)
    assert not s.is_alive() and not any(s.arm.powered())


def test_one_round_ends_in_the_rest_pose_and_is_saved(seat, tmp_path):
    seat.ask("on")
    seat.ask("start")
    seat.until(lambda: seat.state == STACKING)
    seat.seen["cubes"] = TOWER
    seat.until(lambda: seat.towers == 1 and seat.state == HOLDING and seat.folded)
    seat.until(lambda: list(tmp_path.glob("stack/*/summary.json")))
    summary = json.loads(next(tmp_path.glob("stack/*/summary.json")).read_text())
    assert summary["tower_seen"] and summary["outcome"] == "tower" and seat.rounds == 1
    assert not list(tmp_path.glob("stack/*/seen.npz"))


def test_stop_holds_the_arm_and_forgets_what_was_asked(seat):
    seat.ask("on")
    seat.ask("start")
    seat.until(lambda: seat.state == STACKING)
    seat.stop()
    seat.until(lambda: seat.state == HOLDING)
    assert all(seat.arm.powered()) and not seat.problem and not seat.folded
    seat.ask("start")
    seat.stop()
    time.sleep(0.3)
    assert seat.state == HOLDING and seat.rounds == 1


def test_closing_is_refused_while_the_arm_has_torque_and_a_silent_window_stops_it(seat):
    seat.ask("on")
    seat.until(lambda: seat.powered and seat.state == HOLDING)
    seat.ask("quit")
    time.sleep(0.2)
    assert seat.is_alive()
    seat.alive = time.perf_counter() - 10
    seat.ask("start")
    seat.until(lambda: seat.problem)
    assert "window" in seat.message and all(seat.arm.powered())
    seat.alive = None


def test_the_next_round_waits_for_three_still_cubes(checkpoint, tmp_path):
    p = pilot(checkpoint)
    s = Session(checkpoint, GreyEyes(), output=tmp_path, bus=p.bus)
    s.pilot, s.arm, s.again, s.checked = p, p.arm, True, p.bus.now()
    p.arm.enable()
    began, notes = p.bus.now(), []

    class Hands(GreyEyes):                                           # they are in the picture for two seconds
        def look(self, now):
            pictures, times = super().look(now)
            if now - began < 2:
                pictures[0, 40:80, int(60 * (now - began)):][:, :40] = 220
            return pictures, times
    s.eyes, say = Hands(), s.say
    s.say = lambda state, message, problem=False: (notes.append(message), say(state, message, problem))
    cubes = [(0.2, -0.1, 0), (0.25, 0.0, 0), (0.2, 0.1, 0)]
    s.find = lambda _: cubes if p.bus.now() - began > 4 else cubes[:2]
    s.wait_for_cubes()
    assert 4 + sitting.CALM < p.bus.now() - began < 5.5 + sitting.CALM
    assert any("moving" in n for n in notes) and any("I see 2" in n for n in notes) and "Starting in 1" in notes[-1]


def test_the_reason_is_kept_when_a_round_ends_after_its_tower(seat, tmp_path):
    seat.ask("on")
    seat.ask("start")
    seat.until(lambda: seat.state == STACKING)
    seat.seen["cubes"] = TOWER
    seat.until(lambda: seat.towers == 1)
    seat.stop()
    seat.until(lambda: list(tmp_path.glob("stack/*/summary.json")))
    summary = json.loads(next(tmp_path.glob("stack/*/summary.json")).read_text())
    assert summary["tower_seen"] and summary["outcome"].startswith("tower, then stopped by operator")


def test_the_arm_is_looked_after_when_switching_on_fails(checkpoint, tmp_path):
    p = pilot(checkpoint)
    s = Session(checkpoint, GreyEyes(), output=tmp_path, bus=p.bus)
    s.pilot, s.arm, s.recorder = p, Arm(p.bus), Recorder(lambda: None)
    p.bus.write(2, "torque_enable", 1)                               # left on by a program that crashed
    with pytest.raises(Stop, match="already has torque"):
        s._on()
    s.hold("failed", True)
    assert s.powered and s.state == HOLDING
    s._off()
    assert not any(s.arm.powered()) and s.state == OFF
