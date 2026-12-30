"""Guarded access to the six follower servos, and a simulated stand-in with the same interface."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..twin.cameras import CALIBRATION
from ..twin.joints import JointMap

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ADAPTER = "5B91045130"
GRIPPER = 5
# Written while torque is off and put back afterwards. The EEPROM lock stays at 1, so nothing is stored.
# P = 64 made the arm ring on 2026-12-29.
ARM_SETTINGS = {"torque_limit": 700, "p_coefficient": 32, "acceleration": 254, "goal_speed": 1000}
# Above 25 % load for two seconds the gripper servo trips (fault 0x20), so its torque stays just below.
GRIPPER_SETTINGS = {"torque_limit": 240, "p_coefficient": 16, "acceleration": 254, "goal_speed": 1000}
WAKE_TORQUE, WAKE_TICKS = 200, 12         # power-up: 20 % torque, and 1 degree of unexpected motion ends it
MAX_TEMPERATURE, MIN_VOLTAGE = 55, 105      # degrees C, tenths of a volt


class Stop(RuntimeError):
    """The test must end. The servos keep holding their last goal until the operator releases them."""


class ServoBus:
    """Real servos over USB."""

    def __init__(self, serial: str = ADAPTER):
        import rustypot
        from serial.tools.list_ports import comports

        ports = [port.device for port in comports() if (port.vid, port.pid, port.serial_number) == (0x1A86, 0x55D3, serial)]
        if len(ports) != 1:
            raise Stop("follower adapter not found; check its USB cable")
        _, definition = rustypot.find_model("sts3215")
        self.bus = rustypot.Bus(ports[0], 1_000_000, 0.12, {motor: definition for motor in range(1, 7)})
        self.bus.__enter__()

    def read(self, motor: int, register: str) -> int:
        value, status = self.bus.read_register_with_error(motor, register, retries=1)
        if status:
            raise Stop(f"{JOINTS[motor - 1]} reports fault 0x{status:02x} on {register}")
        return value

    def write(self, motor: int, register: str, value: int) -> None:
        self.bus.write_register_with_error(motor, register, value, retries=1)

    def now(self) -> float:
        return time.perf_counter()

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, seconds))

    def close(self) -> None:
        self.bus.__exit__(None, None, None)


class Arm:
    """All motor writes go through here: limits, readback and release live in one place."""

    def __init__(self, bus, p: int = ARM_SETTINGS["p_coefficient"]):
        """`p` is the stiffness of the five arm joints. The gripper keeps its own."""
        self.bus, self.original = bus, []
        self.settings = [ARM_SETTINGS | {"p_coefficient": p}] * 5 + [GRIPPER_SETTINGS]
        raw = json.loads((CALIBRATION / "my_awesome_follower_arm.json").read_text())
        self.low, self.high = np.array([[raw[j]["range_min"], raw[j]["range_max"]] for j in JOINTS]).T
        self.goal = np.zeros(6, int)
        silent = [joint for motor, joint in enumerate(JOINTS, 1) if not self._answers(motor)]
        if len(silent) == 6:
            raise Stop("no servo answers although USB is connected. Switch on the 12 V motor power. "
                       "If it is on, check the three-pin cable from the controller board to the first servo")
        if silent:
            raise Stop(f"no answer from {', '.join(silent)}; check the three-pin cables between the servos")
        for motor, joint in enumerate(JOINTS, 1):
            expected = {"model_number": 777, "operating_mode": 0, "lock": 1, "homing_offset": raw[joint]["homing_offset"],
                        "min_position_limit": raw[joint]["range_min"], "max_position_limit": raw[joint]["range_max"]}
            for register, value in expected.items():
                if (actual := bus.read(motor, register)) != value:
                    raise Stop(f"{joint} {register} is {actual}, expected {value}")

    def _answers(self, motor: int) -> bool:
        try:
            self.bus.read(motor, "present_position")
        except Stop:
            raise
        except RuntimeError:
            return False
        return True

    def ticks(self) -> np.ndarray:
        return np.array([self.bus.read(motor, "present_position") for motor in range(1, 7)])

    def powered(self) -> list[bool]:
        return [bool(self.bus.read(motor, "torque_enable")) for motor in range(1, 7)]

    def health(self) -> list[int]:
        """Raises when a servo is too hot or its voltage too low. Returns the temperatures.

        Single readings are sometimes far off (50 C from a resting servo at 34 C), so a bad one only counts
        when most of five readings agree.
        """
        temperatures = []
        for motor, joint in enumerate(JOINTS, 1):
            temperature, voltage = self._condition(motor)
            if temperature > MAX_TEMPERATURE or voltage < MIN_VOLTAGE:
                readings = [(temperature, voltage)]
                for _ in range(4):
                    self.bus.sleep(0.003)
                    readings.append(self._condition(motor))
                temperature, voltage = (sorted(values)[2] for values in zip(*readings))
                if temperature > MAX_TEMPERATURE or voltage < MIN_VOLTAGE:
                    raise Stop(f"{joint}: {temperature} C, {voltage / 10} V")
            temperatures.append(temperature)
        return temperatures

    def _condition(self, motor: int) -> tuple[int, int]:
        return self.bus.read(motor, "present_temperature"), self.bus.read(motor, "present_voltage")

    def _set(self, motor: int, register: str, value: int) -> None:
        self.bus.write(motor, register, value)
        if (actual := self.bus.read(motor, register)) != value:
            raise Stop(f"{JOINTS[motor - 1]} {register}: wrote {value}, reads {actual}")

    def enable(self) -> None:
        """Hold the present pose. Raises before any torque if the arm is moving."""
        if any(self.powered()):
            raise Stop("a servo already has torque; power-cycle the arm first")
        self.health()
        first = self.ticks()
        self.bus.sleep(0.3)
        start = self.ticks()
        if np.abs(start - first).max() > 12:
            raise Stop("the arm was still moving")
        self.original = []
        for motor in range(1, 7):
            settings = self.settings[motor - 1]
            self.original.append({register: self.bus.read(motor, register) for register in settings})
            for register, value in settings.items():
                self._set(motor, register, value)
            self._set(motor, "torque_limit", WAKE_TORQUE)
        for motor in range(1, 7):
            here = self.bus.read(motor, "present_position")
            self.goal[motor - 1] = np.clip(here, self.low[motor - 1], self.high[motor - 1])
            self._set(motor, "goal_position", int(self.goal[motor - 1]))
        # The operator still carries the arm here, so any surprise is answered by switching everything off.
        start = self.goal.copy()
        for motor in range(1, 7):
            self.bus.write(motor, "torque_enable", 1)
            self._watch(start, 0.15)
        for motor in range(1, 7):
            self._set(motor, "torque_limit", self.settings[motor - 1]["torque_limit"])
            self._watch(start, 0.1)

    def _watch(self, start: np.ndarray, seconds: float) -> None:
        end = self.bus.now() + seconds
        while self.bus.now() < end:
            moved = np.abs(self.ticks() - start)
            if moved.max() > WAKE_TICKS:
                for motor in range(1, 7):
                    self.bus.write(motor, "torque_enable", 0)
                raise Stop(f"{JOINTS[int(moved.argmax())]} moved during power-up; torque was switched off at once")

    def freeze(self, seconds: float = 1.0) -> None:
        """After a stop: ease off joints that press on something, and switch off one that keeps running away."""
        here = self.ticks()
        for index in np.flatnonzero(np.abs(here - self.goal) > 20):
            self.goal[index] = np.clip(here[index], self.low[index], self.high[index])
            self.bus.write(int(index) + 1, "goal_position", int(self.goal[index]))
        end, cut = self.bus.now() + seconds, set()
        while self.bus.now() < end:
            for index in np.flatnonzero(np.abs(self.ticks() - here)[:5] > 30):
                if index not in cut:
                    cut.add(index)
                    self.bus.write(int(index) + 1, "torque_enable", 0)
                    print(f"  {JOINTS[index]} kept moving, so its torque was switched off. SUPPORT THE ARM.")

    def send(self, index: int, goal: int) -> None:
        if not self.low[index] + 5 <= goal <= self.high[index] - 5:
            raise Stop(f"{JOINTS[index]}: goal {goal} is outside its range")
        self.bus.write(index + 1, "goal_position", int(goal))
        self.goal[index] = goal

    def release(self) -> bool:
        """Torque off on every servo, then the original settings. True when all of it was read back."""
        clean = True
        for motor in range(1, 7):
            for _ in range(3):
                try:
                    self.bus.write(motor, "torque_enable", 0)
                    if self.bus.read(motor, "torque_enable") == 0:
                        break
                except Exception:  # noqa: BLE001, S112 - keep trying the other motors
                    continue
            else:
                clean = False
                print(f"  {JOINTS[motor - 1]}: torque-off NOT confirmed")
        for motor, settings in enumerate(self.original, 1):
            for register, value in settings.items():
                try:
                    self._set(motor, register, value)
                except Exception as error:  # noqa: BLE001 - restore the rest
                    clean = False
                    print(f"  not restored: {error}")
        return clean


class SimBus:
    """MuJoCo arm behind the same register interface, with virtual time and hidden joint play."""

    PLAY = np.deg2rad([0.6, 0.4, 0.5, 0.3, 0.7])         # what the camera should reveal and encoders cannot

    def __init__(self, pose: np.ndarray, jam: str | None = None, jam_after: float = 0.0):
        import mujoco

        from ..twin.scene import build_model, load_config

        self.mujoco, self.model = mujoco, build_model()
        self.stiffness = load_config()["servo"]["p"]             # the P register that the model's servo gains stand for
        self.model.actuator_delay[:] = 0          # _advance switches torque on and off instantly
        self.data, self.map, self.time, self.jam = mujoco.MjData(self.model), JointMap(), 0.0, jam
        self.jam_after = jam_after
        self.data.qpos[:6] = pose
        self.data.qpos[6:27] = [0.6, 0, 0.01, 1, 0, 0, 0, 0.7, 0, 0.01, 1, 0, 0, 0, 0.8, 0, 0.01, 1, 0, 0, 0]
        self.block = None                                 # jaw angle at which a cube stops the gripper
        self.link, self.history = np.array(pose[:5], float), []       # link angles now, and at each 30 Hz camera exposure
        raw = json.loads((CALIBRATION / "my_awesome_follower_arm.json").read_text())
        self.registers = [{"model_number": 777, "operating_mode": 0, "lock": 1, "homing_offset": raw[j]["homing_offset"],
                           "min_position_limit": raw[j]["range_min"], "max_position_limit": raw[j]["range_max"],
                           "torque_enable": 0, "torque_limit": 1000, "p_coefficient": 16, "acceleration": 0, "goal_speed": 0,
                           "present_temperature": 31, "present_voltage": 122, "goal_position": 0, "present_current": 0}
                          for j in JOINTS]

    def read(self, motor: int, register: str) -> int:
        self._advance(0.0003)
        if register == "present_position":
            return int(self.map.to_ticks(self.data.qpos[:6])[motor - 1])
        if register == "present_load":
            return int(abs(self.data.actuator_force[motor - 1]) / 2.94 * 1000)
        return self.registers[motor - 1][register]

    def write(self, motor: int, register: str, value: int) -> None:
        self._advance(0.0003)
        self.registers[motor - 1][register] = value
        if register == "p_coefficient" and motor == 1 and value != self.stiffness:      # the arm joints always share one P
            self.model.actuator_gainprm[:5, 0] *= value / self.stiffness
            self.model.actuator_biasprm[:5, 1] *= value / self.stiffness
            self.stiffness = value

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self._advance(max(0.0, seconds))

    def _advance(self, seconds: float) -> None:
        self.time += seconds
        while self.data.time < self.time:
            goals = self.map.to_angles([r["goal_position"] for r in self.registers])
            on = np.array([r["torque_enable"] for r in self.registers], bool)
            held = self.data.qpos[:6].copy()
            self.data.ctrl[:] = np.where(on, goals, held)
            limit = np.array([r["torque_limit"] for r in self.registers]) * 2.94 / 1000
            self.model.actuator_forcerange[:] = np.column_stack([-limit, limit])
            if self.jam and self.time >= self.jam_after and on[JOINTS.index(self.jam)]:
                self.data.ctrl[JOINTS.index(self.jam)] = held[JOINTS.index(self.jam)] + 0.5
            self.mujoco.mj_step(self.model, self.data)
            self.data.qpos[:6] = np.where(on, self.data.qpos[:6], held)          # a supported arm stays put
            if self.block is not None and self.data.qpos[5] < self.block:
                self.data.qpos[5], self.data.qvel[5] = self.block, 0
            self.link = np.clip(self.link, self.data.qpos[:5] - self.PLAY / 2, self.data.qpos[:5] + self.PLAY / 2)      # pushed along only at the ends of the play
            if len(self.history) <= self.data.time * 30:
                self.history.append(self.linkage().copy())

    def linkage(self) -> np.ndarray:
        """Joint angles of the links themselves, which lag the encoders by up to half the play."""
        return self.link

    def close(self) -> None:
        pass


def session_folder(root: Path, mode: str) -> Path:
    folder = root / f"{time.strftime('%Y%m%d-%H%M%S')}-{mode}"
    folder.mkdir(parents=True)
    return folder
