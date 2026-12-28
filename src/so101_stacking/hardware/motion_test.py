"""Attended movement test: joint play, step response, camera delay and gripper force.

    uv run python -m so101_stacking.hardware.motion_test sim      # rehearsal, opens no device
    uv run python -m so101_stacking.hardware.motion_test arm      # real arm, operator present
    uv run python -m so101_stacking.hardware.motion_test arm --skip-play       # about 40 seconds of motion
    uv run python -m so101_stacking.hardware.motion_test analyse --session outputs/hardware/<folder>

Arm joints move at most 3 degrees from the pose you choose, one at a time. The gripper opens and
closes. On any problem or Ctrl+C the servos hold still until you support the arm and release it.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..twin.cameras import CALIBRATION, Lens, invert, transform
from ..twin.fit_geometry import ARM_XML
from ..twin.joints import JointMap
from .arm import GRIPPER, JOINTS, Arm, ServoBus, SimBus, Stop, session_folder

SWEEP = np.array([0, 1, 2, 3, 2, 1, 0, -1, -2, -3, -2, -1, 0, 1, 2, 3, 2, 1, 0]) * 11      # ticks; 11 is 0.97 degrees
REACH = 34                       # largest commanded offset of an arm joint, ticks
MARGIN = 150                     # ticks each arm joint must stay from its range ends at the start
FOLLOW = 45                      # allowed distance between goal and encoder, ticks
RAMP = 180                       # ticks per second between sweep points
JAW_OPEN, JAW_MID = 2560, 2420   # gripper ticks: about 35 and 23 degrees
SQUEEZE = 110                    # gripper goal this far past contact, ticks
CORNERS = np.array([[(i % 8 + 1) * 0.028, (i // 8 + 1) * 0.028, 0.0] for i in range(40)])
REST = np.array([0.0, -0.75, 0.75, 1.0, np.pi / 2, 0.0])


class WristCamera:
    """Newest frame with its arrival time. Frames are kept in memory and analysed after release."""

    def __init__(self, index: int):
        import cv2

        self.prepare(cv2)
        self.capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self.latest, self.running = None, self.capture.isOpened()
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def prepare(self, cv2) -> None:
        self.cv2 = cv2
        board = cv2.aruco.CharucoBoard((9, 6), 0.028, 0.021, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
        self.detector = cv2.aruco.CharucoDetector(board)

    def _pump(self) -> None:
        while self.running:
            ok, frame = self.capture.read()
            if ok:
                self.latest = (time.perf_counter(), frame)

    def corners(self, frame) -> tuple[np.ndarray, np.ndarray]:
        pixels, ids, _, _ = self.detector.detectBoard(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY))
        return (np.zeros(0, int), np.zeros((0, 2))) if ids is None else (ids.ravel(), pixels.reshape(-1, 2).astype(float))

    def close(self) -> None:
        self.running = False
        self.thread.join(2)
        self.capture.release()


class SimCamera:
    """Projects the board through the simulated linkage, 100 ms late, at 30 frames a second."""

    DELAY = 0.100

    def __init__(self, bus: SimBus):
        self.bus, self.kinematics, self.rng = bus, Kinematics(), np.random.default_rng(0)

    @property
    def latest(self):
        exposed = max(0, int((self.bus.time - self.DELAY) * 30))
        return exposed / 30 + self.DELAY, self.bus.history[min(exposed, len(self.bus.history) - 1)]

    def corners(self, linkage) -> tuple[np.ndarray, np.ndarray]:
        camera = self.kinematics.board_from_camera(linkage)
        pixels = self.kinematics.lens.project(transform(invert(camera), CORNERS))
        inside = ((pixels > 5) & (pixels < [1915, 1075])).all(1)
        return np.flatnonzero(inside), (pixels + self.rng.normal(0, 0.15, pixels.shape))[inside]

    def close(self) -> None:
        pass


class Kinematics:
    def __init__(self) -> None:
        geometry = json.loads((CALIBRATION / "twin_geometry.json").read_text())
        self.model = mujoco.MjModel.from_xml_path(str(ARM_XML))
        self.data = mujoco.MjData(self.model)
        self.board_from_base, self.gripper_from_camera = (np.array(geometry[k]) for k in ("T_board_base", "T_gripper_wristcam"))
        self.lens = Lens.load(CALIBRATION / "wristcam_intrinsics.json")
        self.table = geometry["table_z_in_base_m"]

    def _gripper(self, angles) -> np.ndarray:
        self.data.qpos[:5] = angles[:5]
        mujoco.mj_kinematics(self.model, self.data)
        pose, body = np.eye(4), self.model.body("gripper").id
        pose[:3, :3], pose[:3, 3] = self.data.xmat[body].reshape(3, 3), self.data.xpos[body]
        return pose

    def board_from_camera(self, angles) -> np.ndarray:
        return self.board_from_base @ self._gripper(angles) @ self.gripper_from_camera

    def tip_height(self, angles) -> float:
        return float((self._gripper(angles) @ [-0.008, 0, -0.104, 1])[2] - self.table)

    def axis_in_camera(self, angles, joint: int) -> np.ndarray:
        pose = self._gripper(angles) @ self.gripper_from_camera
        return pose[:3, :3].T @ self.data.xaxis[joint]

    def camera_pose(self, ids: np.ndarray, pixels: np.ndarray, guess: np.ndarray) -> np.ndarray:
        """Board pose from corners, refined from the encoder prediction. Returns T_board_camera."""
        from scipy.optimize import least_squares

        start = invert(guess)

        def pose(p):
            out = np.eye(4)
            out[:3, :3] = Rotation.from_rotvec(p[:3]).as_matrix() @ start[:3, :3]
            out[:3, 3] = start[:3, 3] + p[3:]
            return out
        fit = least_squares(lambda p: (self.lens.project(transform(pose(p), CORNERS[ids])) - pixels).ravel(), np.zeros(6),
                            x_scale=[0.01] * 3 + [0.002] * 3)
        return invert(pose(fit.x))


class Test:
    def __init__(self, arm: Arm, camera, log):
        self.arm, self.bus, self.camera, self.log = arm, arm.bus, camera, log
        self.map, self.kinematics, self.stills, self.stream = JointMap(), Kinematics(), [], []

    def ready(self) -> list[str]:
        """What still has to change before torque may come on."""
        ticks = self.arm.ticks()
        problems = []
        for index, joint in enumerate(JOINTS[:5]):
            low, high = ticks[index] - self.arm.low[index], self.arm.high[index] - ticks[index]
            if min(low, high) < MARGIN:
                problems.append(f"{joint} is {min(low, high)} ticks from its end stop (needs {MARGIN})")
        height = self.kinematics.tip_height(self.map.to_angles(ticks))
        if height < 0.08:
            problems.append(f"gripper tip is {100 * height:.0f} cm above the table (needs 8)")
        seen = 0 if self.camera.latest is None else len(self.camera.corners(self.camera.latest[1])[0])
        if seen < 16:
            problems.append(f"wrist camera sees {seen} of 40 board corners (needs 16)")
        return problems

    def sample(self, phase: str, watch: int, slack: int = FOLLOW, **extra) -> np.ndarray:
        """Read every encoder, log it and stop on any joint that is not where it should be."""
        at, ticks = self.bus.now(), self.arm.ticks()
        self.log.append({"phase": phase, "joint": JOINTS[watch], "t": at, "ticks": ticks.tolist(),
                         "goal": self.arm.goal.tolist()} | extra)
        error = np.abs(ticks - self.arm.goal)
        for index in range(5):
            if error[index] > (slack if index == watch else FOLLOW):
                raise Stop(f"{JOINTS[index]} is {error[index]} ticks from its goal")
        return ticks

    def ramp(self, phase: str, joint: int, goal: int, speed: float = RAMP) -> None:
        start, began = int(self.arm.goal[joint]), self.bus.now()
        while self.arm.goal[joint] != goal:
            travelled = speed * (self.bus.now() - began)
            self.arm.send(joint, goal if travelled >= abs(goal - start) else int(start + np.sign(goal - start) * travelled))
            self.sample(phase, joint)
            self.bus.sleep(0.01)

    def dwell(self, phase: str, joint: int, seconds: float, slack: int = FOLLOW, frames: bool = False) -> None:
        end = self.bus.now() + seconds
        while self.bus.now() < end:
            self.sample(phase, joint, slack)
            if frames and (not self.stream or self.camera.latest[0] != self.stream[-1][0]):
                self.stream.append(self.camera.latest)
            self.bus.sleep(0.002)

    def play(self) -> None:
        for joint in range(5):
            print(f"  {JOINTS[joint]}")
            home = int(self.arm.goal[joint])
            for offset in SWEEP:
                self.ramp("play", joint, home + int(offset))
                self.dwell("play", joint, 0.45)
                settled = self.bus.now()
                while self.camera.latest[0] < settled:              # a frame that arrived after settling plus the camera delay
                    if self.bus.now() - settled > 1:
                        raise Stop("wrist camera stopped delivering frames")
                    self.bus.sleep(0.005)
                self.stills.append((joint, int(offset), self.sample("still", joint), self.camera.latest[1]))
            self.arm.health()

    def steps(self) -> None:
        for joint in (4, 3, 0, 2, 1):
            home = int(self.arm.goal[joint])
            for offset in (REACH, 0, -REACH, 0):
                self.arm.send(joint, home + offset)
                self.dwell("step", joint, 0.6, slack=2 * REACH, frames=joint == 4)

    def gripper_free(self) -> None:
        self.ramp("jaw", GRIPPER, JAW_MID, 500)
        for goal in (JAW_OPEN, JAW_MID, JAW_MID - 60, JAW_MID, JAW_OPEN):
            self.arm.send(GRIPPER, goal)
            self.dwell("jaw_step", GRIPPER, 0.8)

    def gripper_squeeze(self) -> None:
        """Close slowly on the cube, press a little further, hold, then open."""
        contact, deadline = None, self.bus.now() + 20
        while contact is None or self.arm.goal[GRIPPER] > contact - SQUEEZE:
            goal = int(self.arm.goal[GRIPPER]) - 4
            if goal < 2045 or self.bus.now() > deadline:
                raise Stop("no cube felt between the jaws")
            self.arm.send(GRIPPER, goal)
            self.bus.sleep(0.04)
            ticks = self.sample("squeeze", GRIPPER, load=self.bus.read(6, "present_load"), current=self.bus.read(6, "present_current"))
            if contact is None and ticks[GRIPPER] - goal > 30:
                contact = int(ticks[GRIPPER])
        end = self.bus.now() + 6                  # three times the servo's overload delay
        while self.bus.now() < end:
            self.sample("grip_hold", GRIPPER, load=self.bus.read(6, "present_load"), current=self.bus.read(6, "present_current"))
            self.bus.sleep(0.02)

    # ---- analysis, after the arm is released ----
    def analyse(self) -> dict:
        result = {"play_deg": {}, "steps": {}}
        kin = self.kinematics
        for joint in range(5):
            rows, reference = [], None
            for which, offset, ticks, frame in self.stills:
                if which != joint:
                    continue
                angles = self.map.to_angles(ticks)
                ids, pixels = self.camera.corners(frame)
                if len(ids) < 12:
                    continue
                pose = kin.camera_pose(ids, pixels, kin.board_from_camera(angles))
                reference = reference or (pose, angles)
                turn = Rotation.from_matrix(reference[0][:3, :3].T @ pose[:3, :3]).as_rotvec()
                seen = turn @ kin.axis_in_camera(reference[1], joint)
                rows.append((offset, seen - (angles[joint] - reference[1][joint])))
            # Stills 4-9 were reached moving down, 10-15 moving up; the same offsets occur in both.
            if len(rows) < len(SWEEP):
                result["play_deg"][JOINTS[joint]] = None
                continue
            # Positive: the link lags the encoder. Negative: it coasts ahead when the joint stops.
            slack = np.array([r[1] for r in rows])
            result["play_deg"][JOINTS[joint]] = round(float(np.rad2deg(np.mean(slack[4:9]) - np.mean(slack[10:15]))), 3)
        for joint in range(5):
            rows = [r for r in self.log if r["phase"] == "step" and r["joint"] == JOINTS[joint]]
            if rows:
                goals, ticks = (np.array([r[k][joint] for r in rows]) for k in ("goal", "ticks"))
                edges = np.flatnonzero(np.diff(goals)) + 1
                ends = np.r_[edges[1:], len(rows)] - 1
                result["steps"][JOINTS[joint]] = {"final_error_ticks": np.abs(ticks[ends] - goals[ends]).tolist()}
        result["camera_delay_ms"] = self.delay()
        squeeze = [r for r in self.log if r["phase"] in ("squeeze", "grip_hold")]
        if squeeze:
            gap = np.array([r["ticks"][GRIPPER] - r["goal"][GRIPPER] for r in squeeze]) * 360 / 4096
            load = np.array([r["load"] % 1024 for r in squeeze])
            pressing = np.array([r["phase"] == "squeeze" for r in squeeze]) & (gap > 2) & (load < 220)       # below the torque cap
            held = load[[r["phase"] == "grip_hold" for r in squeeze]]
            result["gripper"] = {
                "cube_angle_deg": round(float(np.rad2deg(self.map.to_angles(squeeze[-1]["ticks"])[GRIPPER])), 2),
                "load_permille_per_deg": round(float(np.polyfit(gap[pressing], load[pressing], 1)[0]), 2) if pressing.sum() > 5 else None,
                "load_start_and_end_of_hold": [int(held[0]), int(held[-1])] if len(held) else None}
        return result

    def delay(self) -> float | None:
        """Lag between wrist-roll encoder motion and the same motion in the images, command latency excluded."""
        rows = [r for r in self.log if r["phase"] == "step" and r["joint"] == JOINTS[4]]
        points = [(at, *self.camera.corners(frame)) for at, frame in self.stream]
        common = set.intersection(*(set(ids.tolist()) for _, ids, _ in points)) if points else set()
        if len(common) < 8 or not rows:
            return None
        tracks = np.array([[pixels[list(ids).index(c)] for c in sorted(common)] for _, ids, pixels in points]).reshape(len(points), -1)
        tracks -= tracks.mean(0)
        motion = tracks @ np.linalg.svd(tracks, full_matrices=False)[2][0]
        times = np.array([p[0] for p in points])
        encoder_t, encoder = np.array([r["t"] for r in rows]), np.array([r["ticks"][4] for r in rows], float)
        shifts = np.arange(0, 0.3, 0.002)
        scores = [abs(np.corrcoef(motion, np.interp(times - s, encoder_t, encoder))[0, 1]) for s in shifts]
        return round(1000 * float(shifts[int(np.argmax(scores))]), 1)


def ask(text: str, rehearsal: bool) -> str:
    print(text)
    return "GO" if rehearsal else input("> ").strip().upper()


def run(test: Test, rehearsal: bool, on_cube=lambda: None, play: bool = True) -> str:
    """The powered part. Always ends with the operator supporting the arm before torque goes off."""
    arm = test.arm
    outcome = "complete"
    try:
        arm.enable()
        ask("Torque is on and the arm holds itself. Take your hands away, then press Enter.", rehearsal)
        test.dwell("hold", 0, 1.0)
        if play:
            print("Joint play (about 1.5 minutes)")
            test.play()
        print("Small steps")
        test.steps()
        print("Gripper, empty. Keep fingers clear")
        test.gripper_free()
        if ask("Hold a cube from below, between the open jaw tips, then type GO. "
               "Press Enter alone to skip.", rehearsal) == "GO":
            on_cube()
            print("Closing slowly. Keep fingertips below the jaws and let go once it is held")
            test.gripper_squeeze()
            ask("Put a hand under the cube, then press Enter to open the jaws.", rehearsal)
            test.ramp("jaw", GRIPPER, JAW_OPEN, 300)
    except KeyboardInterrupt:
        outcome = "stopped by operator"
    except Exception as error:  # noqa: BLE001 - hold still whatever happened, then let the operator release
        outcome = f"stopped: {error}"
    if outcome != "complete":
        try:
            arm.freeze()
        except Exception as error:  # noqa: BLE001 - the operator prompt below must still appear
            print(f"  could not check the arm after stopping: {error}")
    print(f"\n{outcome}.")
    while True:
        try:
            ask("SUPPORT THE ARM with one hand, then press Enter to switch torque off.", rehearsal)
            break
        except (KeyboardInterrupt, EOFError):
            print("Torque is still on. If the terminal cannot take input, support the arm and cut its power.")
            if rehearsal:
                break
            time.sleep(1)
    print("Torque off, settings restored." if arm.release() else "RELEASE NOT CONFIRMED: support the arm and cut its power.")
    return outcome


def save(folder: Path, test: Test, rehearsal: bool) -> None:
    (folder / "log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in test.log))
    if rehearsal:
        return
    import cv2
    quality = [cv2.IMWRITE_JPEG_QUALITY, 95]
    for number, (joint, offset, _, frame) in enumerate(test.stills):
        cv2.imwrite(str(folder / f"still-{number:03}-{JOINTS[joint]}{offset:+d}.jpg"), frame, quality)
    for number, (_, frame) in enumerate(test.stream):
        cv2.imwrite(str(folder / f"stream-{number:03}.jpg"), frame, quality)
    (folder / "stream.json").write_text(json.dumps([at for at, _ in test.stream]))


def load(folder: Path) -> Test:
    """A saved session, ready for analyse(). Opens no device."""
    import cv2

    test, camera = Test.__new__(Test), WristCamera.__new__(WristCamera)
    camera.prepare(cv2)
    test.camera, test.map, test.kinematics = camera, JointMap(), Kinematics()
    test.log = [json.loads(line) for line in (folder / "log.jsonl").open()]
    rows, files = [r for r in test.log if r["phase"] == "still"], sorted(folder.glob("still-*.jpg"))
    test.stills = [(JOINTS.index(row["joint"]), int(file.stem[len(f"still-000-{row['joint']}"):]), np.array(row["ticks"]),
                    cv2.imread(str(file))) for row, file in zip(rows, files, strict=True)]
    times = json.loads((folder / "stream.json").read_text()) if (folder / "stream.json").exists() else []
    test.stream = [(at, cv2.imread(str(folder / f"stream-{number:03}.jpg"))) for number, at in enumerate(times)]
    return test


def report(folder: Path, test: Test, mode: str, outcome: str) -> None:
    print("Analysing")
    summary = {"mode": mode, "outcome": outcome} | test.analyse()
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["sim", "arm", "analyse"])
    parser.add_argument("--session", type=Path, help="saved folder to analyse again")
    parser.add_argument("--skip-play", action="store_true", help="leave out the joint-play sweep")
    parser.add_argument("--camera", type=int, default=0, help="wrist camera index")
    parser.add_argument("--jam", choices=JOINTS[:5], help="rehearse a joint that runs away (sim only)")
    parser.add_argument("--output", type=Path, default=Path("outputs/hardware"))
    args = parser.parse_args()
    if args.mode == "analyse":
        if args.session is None:
            parser.error("analyse needs --session")
        old = json.loads((args.session / "summary.json").read_text())
        report(args.session, load(args.session), old["mode"], old["outcome"])
        return
    rehearsal = args.mode == "sim"
    bus = SimBus(REST, args.jam) if rehearsal else ServoBus()
    camera = SimCamera(bus) if rehearsal else WristCamera(args.camera)
    log: list[dict] = []
    where = "before any torque"
    try:
        test = Test(Arm(bus), camera, log)
        bus.sleep(0.5 if rehearsal else 2.0)
        if not rehearsal:
            print("Have the arm's power switch within reach, and nothing but the board within 20 cm of the gripper.\n"
                  "Torque is off. Lift the arm by hand: elbow bent, gripper pointing down at the board, tip 10-15 cm up.")
        while problems := test.ready():
            if rehearsal:
                raise Stop("; ".join(problems))
            print("Not ready:\n  " + "\n  ".join(problems))
            input("Adjust the arm and press Enter to check again (Ctrl+C to quit) ")
        if ask("Pose is good. KEEP HOLDING THE ARM and type GO to switch torque on.", rehearsal) != "GO":
            print("Nothing was switched on.")
            return

        def block():
            if rehearsal:
                bus.block = np.deg2rad(7.6)
        where = "after the powered part"
        outcome = run(test, rehearsal, block, not args.skip_play)
        folder = session_folder(args.output, args.mode)
        save(folder, test, rehearsal)
        report(folder, test, args.mode, outcome)
        if rehearsal and outcome == "complete":
            print("hidden play in the simulation:", dict(zip(JOINTS, np.rad2deg(SimBus.PLAY).round(2).tolist(), strict=False)),
                  f"\nhidden camera delay: {1000 * SimCamera.DELAY:.0f} ms")
        print(f"saved {folder}")
    except (RuntimeError, KeyboardInterrupt) as stop:       # Stop, or a servo that timed out while torque was off
        print(f"Ended {where}: {stop or 'operator'}")
    finally:
        camera.close()
        bus.close()


if __name__ == "__main__":
    main()
