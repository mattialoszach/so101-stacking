"""One sitting at the arm, without any window: switch on, stack once or again and again, rest, switch off. `panel.py` puts buttons on it.

A session runs in its own thread, because the control loop must not wait for a window. Other threads only use `ask`, `stop`, the plain
attributes at the top of `Session`, and `film`.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ..classical import Finder
from ..twin.cameras import CALIBRATION
from ..twin.scene import HOME
from .arm import Arm, ServoBus, Stop, session_folder
from .stack import Halted, Pilot, SceneBus, SimEyes, check_trained_camera, save
from .video import Recorder

AREA = ((0.14, 0.33), (-0.15, 0.15))     # metres in the robot frame where a cube counts as within reach
CALM, STIR = 3.0, 8.0                    # seconds the scene must be still before a round starts by itself, and the change (of 255) that counts as motion
STANDS = 12                              # decisions in a row that must see a finished tower, 0.8 s
ALIVE = 2.0                              # seconds without a sign of life from the window until the arm stops

# what the arm is doing
LOADING, OFF, HOLDING, MOVING, WAITING, STACKING, CLOSED = "loading", "off", "holding", "moving", "waiting", "stacking", "closed"
BUSY = (MOVING, WAITING, STACKING)


def tower_stands(cubes: np.ndarray, action: np.ndarray, tip: np.ndarray) -> bool:
    """Whether the student sees three cubes on each other with the open gripper away from them. All in mm, robot frame."""
    cubes = cubes[np.argsort(cubes[:, 2])]
    gap = np.diff(cubes, axis=0)
    return bool(action[5] > 0 and np.hypot(gap[:, 0], gap[:, 1]).max() < 16 and gap[:, 2].min() > 15 and gap[:, 2].max() < 35
                and np.linalg.norm(tip - cubes[2]) > 40)


class PacedBus(SceneBus):
    """The simulated arm at the speed of a real one, for people to watch."""

    def _advance(self, seconds: float) -> None:
        super()._advance(seconds)
        if not hasattr(self, "origin") or time.perf_counter() - self.origin - self.time > 0.2:      # first call, or the computer was too slow
            self.origin = time.perf_counter() - self.time
        ahead = self.time + self.origin - time.perf_counter()
        if ahead > 0.003:
            time.sleep(ahead)


class Session(threading.Thread):
    """`eyes` is opened by the caller for the real cameras, because macOS wants that in the main thread. Without it, everything is simulated."""

    def __init__(self, checkpoint: Path, eyes=None, seed: int = 0, output: Path = Path("outputs"), bus=None):
        super().__init__(daemon=False)
        self.checkpoint, self.eyes, self.bus, self.rehearsal, self.seed, self.output = checkpoint, eyes, bus, eyes is None, seed, output
        # for the window: read by it, written here
        self.state, self.message, self.problem = LOADING, "Loading the policy", False
        self.rounds = self.towers = 0
        self.temperature, self.since, self.cubes, self.folded, self.last_tower = None, None, None, False, None
        # written by the window, read here
        self.again, self.record, self.flow = False, False, True      # flow: the goals move evenly between two decisions
        self.alive = None                                            # time of the window's last sign of life; None when there is no window
        self.wishes: queue.Queue = queue.Queue()
        self.halt, self.powered, self.pilot, self.recorder = threading.Event(), False, None, None
        geometry = json.loads((CALIBRATION / "twin_geometry.json").read_text())
        self.find = Finder(np.array(geometry["T_base_topdown"]), geometry["table_z_in_base_m"])

    # --- from other threads

    def ask(self, wish: str, value=None) -> None:
        """on, start, rest, off, policy (with a checkpoint) or quit."""
        self.halt.clear()
        self.wishes.put((wish, value))

    def stop(self) -> None:
        """Ends any motion at once, and forgets wishes that have not started. The arm then holds itself."""
        self.halt.set()
        while not self.wishes.empty():
            try:
                self.wishes.get_nowait()
            except queue.Empty:
                break

    def film(self):
        return self.eyes.film() if self.eyes else None

    # --- in this thread

    def say(self, state: str, message: str, problem: bool = False) -> None:
        self.state, self.message, self.problem = state, message, problem

    def run(self) -> None:
        try:
            self.prepare()
        except Exception as error:  # noqa: BLE001 - the window must be able to show it
            self.say(CLOSED, str(error), True)
            return self.close()
        while True:
            try:
                wish, value = self.wishes.get(timeout=0.05)
            except queue.Empty:
                self.idle()
                continue
            if wish == "quit":
                if not self.powered:
                    self.close()
                    return self.say(CLOSED, "Closed")
                continue
            try:
                getattr(self, f"_{wish}")(*([] if value is None else [value]))
            except Halted:
                self.hold("Stopped. The arm holds itself")
            except Exception as error:  # noqa: BLE001 - hold still whatever happened
                self.hold(str(error), True)

    def prepare(self) -> None:
        if self.bus is None:
            self.bus = PacedBus(HOME, self.seed) if self.rehearsal else ServoBus()
        self.arm = Arm(self.bus)
        if self.eyes is None:
            self.eyes = SimEyes(self.bus, "home", self.seed)
        self.recorder = Recorder(self.film)
        self._policy(self.checkpoint)

    def close(self) -> None:
        for part in (self.recorder, self.eyes, self.bus):
            if part is not None:
                (part.stop if part is self.recorder else part.close)()

    def _policy(self, checkpoint: Path) -> None:
        state = OFF if not self.powered else HOLDING
        self.say(LOADING, f"Loading {checkpoint.parent.name}")
        pilot = Pilot(self.arm, self.eyes, checkpoint, lag=0.02 if self.rehearsal else 0.0)
        if not self.rehearsal:
            check_trained_camera(pilot.trained_camera)
        pilot.halt, pilot.beat = self.halt, self.beat
        self.pilot, self.checkpoint = pilot, checkpoint
        self.checked = self.bus.now()
        self.folded = pilot.resting()
        self.say(state, "Ready" if state == HOLDING else "Torque is off")

    def beat(self) -> None:
        """Called all the time while the arm moves."""
        if self.alive is not None and time.perf_counter() - self.alive > ALIVE:
            raise Stop("the window did not respond, so the arm stopped")
        if self.rehearsal and self.state != STACKING and self.bus.now() - getattr(self, "drawn", -1) > 1 / 15:
            self.drawn = self.bus.now()                              # nobody else looks at the simulated scene now
            self.eyes.look(self.drawn)

    def look_after(self) -> None:
        if self.bus.now() - self.checked > 2:
            self.checked = self.bus.now()
            self.temperature = max(self.arm.health())

    def idle(self) -> None:
        """Between two wishes. A problem is reported once and leaves the arm as it is."""
        try:
            if self.rehearsal:
                self.bus.sleep(0.05)
                self.drawn = self.bus.now()
                self.eyes.look(self.drawn)
            if self.powered:
                self.look_after()
            elif self.bus.now() - self.checked > 0.5:
                self.checked, self.folded = self.bus.now(), self.pilot.resting()
        except Exception as error:  # noqa: BLE001 - keep serving the buttons
            self.checked = self.bus.now()
            if not self.problem:
                self.say(self.state, str(error), True)

    def hold(self, message: str, problem: bool = False, video: str = "stopped") -> None:
        """After any end of a motion that was not planned. `video` is added to the name of a running recording."""
        self.since = self.cubes = None
        if self.powered:
            try:
                self.arm.freeze()
                self.powered = any(self.arm.powered())
                self.folded = self.pilot.resting()
            except Exception as error:  # noqa: BLE001 - the operator can still switch off
                message, problem = f"{message}. Could not check the arm: {error}", True
        film = self.recorder.stop(video)
        if video == "tower":
            self.last_tower = film or self.last_tower
        self.say(HOLDING if self.powered else OFF, message, problem)

    def _on(self) -> None:
        if self.powered:
            return
        self.say(MOVING, "Switching torque on")
        if not self.rehearsal:
            self.eyes.check()                                        # raises when the camera has moved too far
        self.powered = True                                          # from here on `hold` looks after the arm, also when this fails halfway
        self.arm.enable()
        self.pilot.late_since = None
        self.folded = self.pilot.resting()
        self.say(HOLDING, "Torque is on and the arm holds itself. Take your hands away")

    def _off(self) -> None:
        if not self.powered:
            return
        self.say(MOVING, "Switching torque off")
        clean = self.arm.release()
        self.powered = not clean
        if not clean:
            raise Stop("torque-off is NOT confirmed. Support the arm and cut its power")
        self.folded = self.pilot.resting()
        self.say(OFF, "Torque is off")

    def _rest(self, state: str = MOVING, message: str = "Going to the rest pose") -> None:
        if not self.powered:
            return
        self.say(state, message)
        self.pilot.late_since = None
        self.pilot.rest()
        self.folded = True
        self.say(HOLDING, "In the rest pose")

    def _start(self) -> None:
        """One tower, or one after the other until someone presses stop."""
        if not self.powered:
            return
        self._rest()
        first = True
        while first or self.again:
            if self.again and not first:
                self.wait_for_cubes()
            first = False
            if not self.round():
                return

    def round(self) -> bool:
        """From the rest pose to a tower and back. False when it ended early; the arm then holds itself."""
        pilot, folder = self.pilot, session_folder(self.output / "stack", "rehearsal" if self.rehearsal else "arm")
        if self.record:
            self.recorder.start(self.output / "videos" / f"{folder.name}.mp4")
        pilot.fresh()
        pilot.flow = self.flow
        self.rounds += 1
        tower, self.folded = False, False
        self.say(MOVING, "Going to the start pose")
        try:
            pilot.approach()
            self.say(STACKING, "Stacking")
            self.since, seen = time.perf_counter(), 0

            def finished() -> bool:
                nonlocal seen
                row, encoder = pilot.log[-1], pilot.past[-1][1]
                self.cubes = np.array(row["cubes_mm"])
                if "temperatures" in row:
                    self.temperature = max(row["temperatures"])
                tip = 1000 * pilot.pinch(encoder)
                seen = seen + 1 if tower_stands(self.cubes, np.array(row["action"]), tip) else 0
                return seen >= STANDS
            tower = pilot.drive(None, finished)
            outcome = "tower"
            self.towers += 1
            took = time.perf_counter() - self.since
            self.since = self.cubes = None
            self._rest(message=f"Tower standing after {took:.0f} s. Going to the rest pose")
            self.last_tower = self.recorder.stop("tower") or self.last_tower
            self.say(HOLDING, f"Tower built in {took:.0f} s")
            complete = True
        except Exception as error:  # noqa: BLE001 - first of all the arm has to hold still
            asked, complete = isinstance(error, Halted), False
            self.hold("Stopped. The arm holds itself" if asked else str(error), not asked, "tower" if tower else "stopped")
            reason = "stopped by operator" if asked else f"stopped: {error}"
            outcome = f"tower, then {reason} on the way to the rest pose" if tower else reason
        if pilot.log:                                                # pictures only of rounds that need explaining
            save(pilot, folder, {"mode": "rehearsal" if self.rehearsal else "arm", "outcome": outcome, "checkpoint": str(self.checkpoint),
                                 "speed": 1.0, "tower_seen": tower, "seconds": round(pilot.log[-1]["t"], 1)}, pictures=not tower)
        else:
            folder.rmdir()
        return complete

    def wait_for_cubes(self) -> None:
        """Until three separate cubes lie within reach and nothing has moved for a while. The operator's hands are what moves."""
        pilot, calm, before, seen, tidy = self.pilot, None, None, [], self.bus.now() + 2
        while True:
            pilot.pause(0.1)
            self.look_after()
            if not self.again:
                raise Halted
            if self.rehearsal and self.bus.now() > tidy:             # nobody can reach into the simulation
                self.seed, tidy = self.seed + 1, np.inf
                self.bus.scatter(self.seed)
            picture, now = self.eyes.look(self.bus.now())[0][0], self.bus.now()
            small = cv2.resize(picture.mean(-1).astype(np.float32), (64, 40), interpolation=cv2.INTER_AREA)
            near = [all(low < v < high for v, (low, high) in zip(cube, AREA, strict=False)) for cube in self.find(picture)]
            seen = [*seen[-9:], sum(near)]
            cubes = int(np.median(seen)) if len(seen) > 4 else 0
            if before is None or np.abs(small - before).max() > STIR:
                calm, before, note = now, small, "Something is moving"
            elif cubes != 3:
                calm, note = now, f"Spread out the three cubes in front of the arm. I see {cubes} within reach"
            else:
                left = CALM - (now - calm)
                if left <= 0:
                    return
                note = f"Hands away! Starting in {np.ceil(left):.0f}"
            self.say(WAITING, note)
