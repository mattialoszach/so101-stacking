"""Run a camera student on the arm, or rehearse the same program against a simulated arm.

    uv run python -m so101_stacking.hardware.stack sim  runs/<name>/best.pt        # rehearsal, opens no device
    uv run python -m so101_stacking.hardware.stack look runs/<name>/best.pt        # cameras and encoders only, no torque
    uv run python -m so101_stacking.hardware.stack arm  runs/<name>/best.pt --seconds 10   # operator present

The arm joints run at P = 32. Speed and smoothing are as the student was trained; `--speed 0.75` makes it slower still.
Between two decisions the goals move on evenly, about 100 times a second; `--steps` sends each decision as one jump instead, which trembles.
While the arm holds a cube its goal stays at most `--press` mm below it, so it cannot push a tower over.
`look` never writes to a servo: it shows what the student sees and what it would do. In `arm`, any problem or
Ctrl+C makes the servos hold still until you support the arm and release it. `hardware/panel.py` does the same in a window with buttons.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from itertools import pairwise
from pathlib import Path

import mujoco
import numpy as np
import torch

from ..env import MOVE, next_goal, robot_reading
from ..eyes import augment
from ..kinematics import BatchArm
from ..student import BELIEVED_LAG, make_student, picture_moments
from ..train import pick_device
from ..twin.cameras import CALIBRATION
from ..twin.joints import JointMap
from ..twin.scene import HOME, build_model, load_config
from ..twin.views import HEIGHT, VIEWS, WIDTH
from .arm import ARM_SETTINGS, JOINTS, Arm, ServoBus, SimBus, Stop, session_folder

START = np.array([0.0, -0.95, 0.85, 1.25, np.pi / 2, 0.5])    # gripper above the middle of the work area, jaws open
REST = np.array([0.0, -1.72, 1.5, 0.2, np.pi / 2, 0.5])       # folded back, above any tower. Without torque the arm stays there or sinks further into its fold
APPROACH = 0.35                  # rad/s on the way to START or REST
OVER = 0.09                      # metres every part of the arm keeps above the table on the way to REST; a tower is 0.075 high
FOLLOW, PATIENCE = 200, 0.4      # ticks a joint may lag behind its goal, and seconds before that ends the run
CLEARANCE = 0.03                 # metres the fingertips keep above the table on the way to START
SMOOTH = 0.5                     # share of the previous movement kept in each new one, for students that were trained without
PRESS = 0.006                    # metres the goal may be below the arm while it holds a cube
STALE = 0.2                      # seconds without a new picture before the run ends
# Where the table edge is checked, and how many pixels it may move. Students train with up to 0.8 degrees of camera tilt,
# which is 28 pixels, so half of that is still familiar. A new board calibration does not change a trained student.
EDGE_COLUMNS, EDGE_WARN, EDGE_LIMIT = (1150, 1650), 5.0, 14.0
CAMERA_LIMIT = (0.006, 0.8)      # metres and degrees between the calibrated top-down camera and the one a student was trained with
FLOOR = 0.008                    # metres above the table that no goal goes below, as in `next_goal`
PACE = 0.003                     # seconds of rest between two small steps; reading and writing the servos takes about 7 ms more
APART = 0.007                    # seconds between two small steps while the student thinks
KEPT = 60                        # seconds of pictures and dense joint readings that a run remembers


class Halted(Exception):
    """The operator pressed stop."""


def check_trained_camera(trained: list | None) -> None:
    """The table edge only shows whether the camera moved since its calibration. A student may be older than that calibration."""
    if trained is None:
        raise Stop("this student does not say which top-down camera position it was trained for, so it is from before 30 December 2026. "
                   "The camera has moved since; do not use it on the arm")
    then, now = np.array(trained), np.array(json.loads((CALIBRATION / "twin_geometry.json").read_text())["T_base_topdown"])
    shift = np.linalg.norm(then[:3, 3] - now[:3, 3])
    turn = np.degrees(np.arccos(np.clip((np.trace(then[:3, :3].T @ now[:3, :3]) - 1) / 2, -1, 1)))
    if shift > CAMERA_LIMIT[0] or turn > CAMERA_LIMIT[1]:
        raise Stop(f"this student was trained for a top-down camera {1000 * shift:.0f} mm and {turn:.1f} degrees from the calibrated one. Train it again")


def table_edge(frame: np.ndarray) -> np.ndarray:
    """Height of the far table edge in a full top-down frame, at two columns. It shows whether the camera moved."""
    import cv2

    grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    step, columns = np.diff(grey[:200], axis=0), np.arange(1080, 1720, 3)
    rows = []
    for x in columns:
        i = int(step[20:180, x].argmax()) + 20
        a, b, c = step[i - 1:i + 2, x]
        rows.append(i + 0.5 + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0))
    rows, keep = np.array(rows), np.ones(len(columns), bool)
    for _ in range(8):
        line = np.polyfit(columns[keep], rows[keep], 1)
        off = np.abs(rows - np.polyval(line, columns))
        keep = off < max(1.0, 2 * np.median(off[keep]))
    if (np.abs(rows - np.polyval(line, columns)) < 1.0).mean() < 0.6:
        raise Stop("cannot see the far table edge in the top-down picture; is this the right camera?")
    return np.polyval(line, EDGE_COLUMNS)


class RealEyes:
    """Newest full frame of each camera with its arrival time."""

    def __init__(self, topdown: int, wrist: int):
        import cv2

        self.captures, self.latest, self.running = [], [None, None], True
        for index in (topdown, wrist):
            capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            self.captures.append(capture)
        self.threads = [threading.Thread(target=self._pump, args=(i,), daemon=True) for i in range(2)]
        for thread in self.threads:
            thread.start()

    def _pump(self, which: int) -> None:
        while self.running:
            ok, frame = self.captures[which].read()
            if ok:
                self.latest[which] = (time.perf_counter(), frame)

    def look(self, now: float) -> tuple[np.ndarray, np.ndarray]:
        """Both views (2, H, W, 3) in RGB and their arrival times."""
        frames = list(self.latest)
        for (name, view), item in zip(VIEWS.items(), frames, strict=True):
            if item is None or now - item[0] > STALE:
                raise Stop(f"no fresh picture from the {name} camera")
            if item[1].shape[:2] != (1080, 1920):
                raise Stop(f"the {name} camera sends {item[1].shape[1]} x {item[1].shape[0]} instead of 1920 x 1080. Is another program using it?")
        pictures = np.stack([view.rectify(item[1])[..., ::-1] for view, item in zip(VIEWS.values(), frames, strict=True)])
        return pictures, np.array([item[0] for item in frames])

    def film(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The newest full frames in BGR, for people to look at."""
        return None if any(item is None for item in self.latest) else (self.latest[0][1], self.latest[1][1])

    def check(self) -> str:
        """Compares the table edge with the calibration photo's."""
        seen = table_edge(self.latest[0][1])
        path = CALIBRATION / "topdown_edge.json"
        moved = seen - np.array(json.loads(path.read_text())["edge_px"])
        text = f"table edge is {moved[0]:+.1f} and {moved[1]:+.1f} px from its place at calibration"
        if np.abs(moved).max() > EDGE_LIMIT:
            raise Stop(f"the top-down camera has moved too far: {text}. Turn it back until the edge fits")
        return text + (". It has moved a little, within what the student trained for" if np.abs(moved).max() > EDGE_WARN else "")

    def close(self) -> None:
        self.running = False
        for thread, capture in zip(self.threads, self.captures, strict=True):
            thread.join(2)
            capture.release()


class SceneBus(SimBus):
    """The simulated servos, with three cubes on the table and a memory of what cameras would have seen."""

    def __init__(self, pose: np.ndarray, seed: int):
        super().__init__(pose)
        self.scatter(seed)

    def scatter(self, seed: int) -> None:
        """Three cubes at new places on the table."""
        rng, table = np.random.default_rng(seed), self.model.geom("table").pos[2]
        while True:
            xy = rng.uniform([0.18, -0.12], [0.29, 0.12], (3, 2))
            if min(np.linalg.norm(xy[a] - xy[b]) for a, b in ((0, 1), (0, 2), (1, 2))) > 0.06:
                break
        for i, turn in enumerate(rng.uniform(-np.pi, np.pi, 3)):
            self.data.qpos[6 + 7 * i:13 + 7 * i] = [*xy[i], table + 0.0126, np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
        self.data.qvel[6:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.exposures = deque([(self.time, self.data.qpos[:27].copy())], maxlen=12)

    def write(self, motor: int, register: str, value: int) -> None:
        super().write(motor, register, value)
        if register == "torque_enable":                       # as slow to react as the real servos, once all of them hold
            self.model.actuator_delay[:] = load_config()["servo"]["delay_s"] * all(r["torque_enable"] for r in self.registers)

    def _advance(self, seconds: float) -> None:
        end = self.time + seconds
        while self.time < end:
            super()._advance(min(end - self.time, 1 / 120))
            if hasattr(self, "exposures") and self.time - self.exposures[-1][0] >= 1 / 30:
                self.exposures.append((self.time, self.data.qpos[:27].copy()))

    def tower(self) -> int:
        """Cubes standing on each other, for the rehearsal's verdict."""
        cubes = self.data.qpos[6:27].reshape(3, 7)[:, :3]
        order = np.argsort(cubes[:, 2])
        height = 1
        for low, high in pairwise(order):
            gap = cubes[high] - cubes[low]
            height += int(np.linalg.norm(gap[:2]) < 0.0125 and abs(gap[2] - 0.025) < 0.004)
        return height


class SimEyes:
    def __init__(self, bus: SceneBus, visuals: str = "train", seed: int = 0):
        from ..render import Painter, load_visuals

        self.bus, self.painter, self.seed = bus, Painter(load_visuals(visuals)), seed
        self.table, self.last = float(bus.model.geom("table").pos[2]), None

    def look(self, now: float) -> tuple[np.ndarray, np.ndarray]:
        ready = [e for e in self.bus.exposures if e[0] <= now - BELIEVED_LAG] or [self.bus.exposures[0]]
        exposed, qpos = ready[-1]
        pictures = np.empty((2, HEIGHT, WIDTH, 3), np.uint8)
        self.painter.paint(qpos, self.seed, self.table, np.full(3, 0.025), pictures)
        self.last = pictures
        return pictures, np.full(2, exposed + BELIEVED_LAG)

    def film(self) -> tuple[np.ndarray, np.ndarray] | None:
        return None if self.last is None else (self.last[0][..., ::-1], self.last[1][..., ::-1])

    def check(self) -> str:
        return "simulated cameras"

    def close(self) -> None:
        """Must run in the thread that has looked: a graphics context left to another thread hangs Python at its end."""
        if self.painter.renderer is not None:
            self.painter.renderer.close()


class Outline:
    """How low the arm reaches in a pose, from the meshes of all parts that can be above the work area."""

    def __init__(self, model):
        self.model, self.data, self.table = model, mujoco.MjData(model), float(model.geom("table").pos[2])
        parts = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                 and model.body(model.geom_bodyid[g]).name not in ("world", "base", "shoulder")]
        self.meshes = [(g, model.mesh_vert[model.mesh_vertadr[i]:model.mesh_vertadr[i] + model.mesh_vertnum[i]])
                       for g, i in ((g, model.geom_dataid[g]) for g in parts)]

    def lowest(self, angles: np.ndarray) -> float:
        """Metres above the table of the lowest point that is at least 10 cm in front of the base."""
        self.data.qpos[:6] = angles
        mujoco.mj_kinematics(self.model, self.data)
        low = 1.0
        for geom, vertices in self.meshes:
            points = vertices @ self.data.geom_xmat[geom].reshape(3, 3).T + self.data.geom_xpos[geom]
            low = min(low, points[points[:, 0] > 0.10, 2].min(initial=1.0 + self.table) - self.table)
        return float(low)


class Leg:
    """The way of the arm joints during one decision, from half a movement before its goal to half a movement after it.

    On average the arm is asked for exactly the goal, as when the goal is sent at once, so nothing gets later and the student
    finds the arm where it expects it. A way that only ends at the goal would be half a decision late.
    """

    def __init__(self, goal: np.ndarray, move: np.ndarray, since: float, period: float, last: np.ndarray | None = None, ahead: float = 0.5):
        """`last` is what was sent before. The small gap to it closes during the first half. `ahead` is how far past the goal it ends."""
        self.goal, self.move, self.since, self.period, self.ahead = goal[:5], move[:5], since, period, ahead
        self.gap = np.zeros(5) if last is None else last[:5] - self._even(0.0)

    def _even(self, share: float) -> np.ndarray:
        return self.goal + (share - 1 + self.ahead) * self.move

    def at(self, now: float) -> np.ndarray:
        """Joint angles to send now. After the end it stands still, should a decision come late."""
        share = min(max((now - self.since) / self.period, 0.0), 1.0)
        left = max(1 - 2 * share, 0.0)
        return self._even(share) + left * left * (3 - 2 * left) * self.gap


class Pilot:
    """The control loop: pictures and encoders in, joint goals out, 15 times a second."""

    def __init__(self, arm: Arm, eyes, checkpoint: Path, speed: float = 1.0, lag: float = 0.0, smooth: float | None = None,
                 press: float = PRESS, flow: bool = True):
        """`speed` is relative to the speed the student was trained at. `smooth` is as trained unless given. `flow` moves the goals evenly
        between two decisions instead of in one jump."""
        saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
        self.device = pick_device()
        self.student = make_student(saved["config"], *saved["sizes"]).to(self.device).eval()
        self.student.load_state_dict(saved["student"])
        self.trained_camera = saved.get("T_base_topdown")
        trained = saved["config"]["env"]
        self.arm, self.bus, self.eyes, self.lag = arm, arm.bus, eyes, lag
        self.speed = speed * trained.get("speed", 1.0)
        self.smooth = smooth if smooth is not None else trained.get("smooth") or SMOOTH
        control, model = load_config()["control"], build_model()
        self.period, self.joint_step = 1 / control["hz"], control["joint_speed"] / control["hz"]
        self.kinematics, self.map, self.table = BatchArm(model), JointMap(), float(model.geom("table").pos[2])
        self.outline = Outline(model)
        self.halt, self.beat = threading.Event(), lambda: None        # stops any motion within milliseconds; called all the time while the arm has torque
        self.past: deque = deque(maxlen=200)
        self.log: list[dict] = []
        self.seen: deque[dict] = deque(maxlen=round(KEPT / self.period))      # everything `think` was given, to repeat its decisions later
        self.trace: deque[tuple] = deque(maxlen=125 * KEPT)   # every encoder reading of the run with the goal of that moment, to measure trembling
        self.press, self.late_since, self.flow = press, None, flow
        self.began, self.jaw = 0.0, START[5]                  # when the student took over, and its last goal for the jaw
        self.thinker = ThreadPoolExecutor(1)                  # thinks while this thread keeps the arm moving; one at a time, so nothing overlaps
        self.forget()
        self.think(np.zeros((2, HEIGHT, WIDTH, 3), np.uint8), np.tile(START, (2, 1)), START, START, np.zeros(6))      # warm up the GPU
        self.forget()

    def forget(self) -> None:
        """A new episode: whatever a student with memory has seen before does not count."""
        self.state = self.student.start(1, self.device)

    def feel(self) -> np.ndarray:
        """Joint angles now. Every reading is remembered, to know the pose at each picture's exposure."""
        ticks = self.arm.ticks()
        self.past.append((self.bus.now(), self.map.to_angles(ticks)))
        return ticks

    def pose_at(self, moment: float) -> np.ndarray:
        times, angles = np.array([p[0] for p in self.past]), np.array([p[1] for p in self.past])
        return np.array([np.interp(moment, times, column) for column in angles.T])

    @torch.no_grad()
    def think(self, pictures, then, encoder, goal, action) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One look at the scene: action, estimated cubes in the robot frame (mm), and cube-centre maps."""
        def row(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32)[None]
        robot = robot_reading(self.kinematics, row(encoder), row(goal), row(action), self.table)
        when = picture_moments(self.kinematics, row(then), row(encoder))
        seen = augment(torch.as_tensor(pictures[None].copy()).to(self.device), None)
        out = self.student(seen, robot.to(self.device), when.to(self.device), self.state,
                           torch.zeros(1, dtype=torch.bool, device=self.device))
        self.state = out["state"]
        cubes = out["cubes"][0, :, 3:6].cpu().numpy() * 100 + np.array([235, 0, 1000 * self.table + 50])
        return out["action"][0].clamp(-1, 1).cpu().numpy(), cubes, out["maps"][0].sigmoid().cpu().numpy()

    def watch(self, ticks: np.ndarray, limit: int = FOLLOW) -> None:
        """Ends the run when an arm joint stays far from its goal: it is blocked or pushing on something. Also when the operator asks."""
        self.beat()
        if self.halt.is_set():
            raise Halted
        gap, now = np.abs(ticks - self.arm.goal)[:5], self.bus.now()
        if gap.max() <= limit:
            self.late_since = None
        elif self.late_since is None:
            self.late_since = now
        elif now - self.late_since > PATIENCE:
            raise Stop(f"{JOINTS[int(gap.argmax())]} stayed {gap.max()} ticks from its goal")

    def send(self, angles: np.ndarray) -> None:
        ticks = np.clip(self.map.to_ticks(angles), self.arm.low + 5, self.arm.high - 5)
        for index in range(6):
            if ticks[index] != self.arm.goal[index]:
                self.arm.send(index, int(ticks[index]))

    def advance(self, goal: np.ndarray, action: np.ndarray, encoder: np.ndarray) -> np.ndarray:
        """The next goal. While the jaw is closed it stays at most `press` below the arm, because the servos push harder the further it is away."""
        def after(action):
            return next_goal(self.kinematics, torch.as_tensor(goal[None]).float(), torch.as_tensor(action[None]).float(), self.table,
                             self.joint_step)[0].numpy().astype(float)

        wanted = after(action)
        excess = self.tip(encoder) - self.tip(wanted) - self.press
        if action[5] < 0 and excess > 0:
            wanted = after(action + np.array([0, 0, excess / float(MOVE[2]), 0, 0, 0]))
        return wanted

    def leg(self, goal: np.ndarray, before: np.ndarray, last: np.ndarray, encoder: np.ndarray, closed: bool) -> Leg:
        """The way to a new goal. It does not run past the goal where that would press on the table or on a tower."""
        move, now = goal - before, self.bus.now()
        floor = max(FLOOR, self.tip(encoder) - self.press) if closed else FLOOR
        end = self.tip(goal + move / 2)
        return Leg(goal, move, now, self.period, last, 0.0 if end < min(floor, self.tip(goal)) - 1e-4 else 0.5)

    def follow(self, leg: Leg | None) -> None:
        """One small step along the way, and one look at the encoders."""
        if leg is not None:
            self.send(np.r_[leg.at(self.bus.now()), self.jaw])
        ticks = self.feel()
        self.trace.append((self.bus.now() - self.began, *ticks, *self.arm.goal))
        self.watch(ticks)

    def tip(self, angles: np.ndarray) -> float:
        """Height of the pinch point above the table."""
        return float(self.pinch(angles)[2]) - self.table

    def pinch(self, angles: np.ndarray) -> np.ndarray:
        """The point between the fingertips in the robot frame."""
        return self.kinematics.pose(torch.as_tensor(angles[None, :5]).float())[0, :3].numpy()

    def approach(self) -> None:
        """Slow straight joint motion to START, refused when it would come close to the table."""
        begin = self.map.to_angles(self.arm.goal)
        path = np.linspace(begin, START, 50)
        lowest = min(self.tip(p) for p in path)
        if lowest < CLEARANCE:
            raise Stop(f"the way to the start pose passes {1000 * lowest:.0f} mm above the table; hold the arm higher and try again")
        self.glide([begin, START])

    def glide(self, path: list[np.ndarray]) -> None:
        """Slow motion through joint poses without stopping in between."""
        path = np.array(path)
        along = np.r_[0, np.cumsum(np.abs(np.diff(path, axis=0)).max(1))]
        seconds, since = max(along[-1] / APPROACH, 0.5), self.bus.now()
        while (share := (self.bus.now() - since) / seconds) < 1:
            smooth = share * share * (3 - 2 * share)
            self.send(np.array([np.interp(smooth * along[-1], along, joint) for joint in path.T]))
            self.watch(self.feel(), 90)
            self.bus.sleep(0.02)
        self.send(path[-1])
        self.pause(0.4)

    def pause(self, seconds: float) -> None:
        """Hold still, but keep watching."""
        end = self.bus.now() + seconds
        while self.bus.now() < end:
            self.watch(self.feel())
            self.bus.sleep(0.02)

    def resting(self) -> bool:
        """Whether the arm is folded, so that it needs no hand when torque goes off."""
        return bool(np.abs(self.map.to_angles(self.arm.ticks()) - REST)[:4].max() < 0.12)

    def rest(self) -> None:
        """Straight up, then fold back above whatever stands on the table. Refused when there is no such way."""
        begin = self.map.to_angles(self.arm.goal)
        if np.abs(begin - REST)[:4].max() < 0.02:
            return
        up, pose, low = [begin], self.kinematics.pose(torch.as_tensor(begin[None, :5]).float()), self.outline.lowest(begin)
        while self.outline.lowest(up[-1]) < OVER + 0.04 and len(up) < 120:
            pose[0, 2] += 0.003
            if pose[0, 0] > 0.24 and self.tip(up[-1]) > 0.03:         # a stretched arm can only go up by coming closer
                pose[0, 0] -= 0.0015
            up.append(np.r_[self.kinematics.solve(pose, torch.as_tensor(up[-1][None, :5]).float())[0].numpy(), begin[5]])
        back = list(np.linspace(up[-1], np.r_[REST[:5], begin[5]], 40))
        # both parts are checked before anything moves
        between = [a + (b - a) * share for a, b in pairwise(up) for share in np.arange(0, 1, 0.05 / max(np.abs(b - a).max(), 0.05))]
        if min((self.outline.lowest(q) for q in between), default=low) < min(low, OVER) - 0.004 or min(self.outline.lowest(q) for q in back) < OVER:
            raise Stop("there is no safe way to the rest pose from here. Hold the arm, switch torque off and fold it by hand")
        self.glide(up + back[1:])
        self.glide([back[-1], REST])                                  # opens the jaw, if it still holds something

    def fresh(self) -> None:
        """Forget the recordings of the last run."""
        for record in (self.log, self.seen, self.trace):
            record.clear()

    def drive(self, seconds: float | None, finished=lambda: False) -> bool:
        """The student moves the arm until `finished` says so (True) or time is up (False). None means no time limit."""
        self.feel()
        self.thinker.submit(self.forget).result()                 # after whatever a stopped run was still thinking about
        goal, action, leg = self.map.to_angles(self.arm.goal), np.zeros(6), None
        self.began = checked = tick = self.bus.now()
        while seconds is None or self.bus.now() - self.began < seconds:
            while self.bus.now() < tick:
                self.follow(leg)
                self.bus.sleep(min(PACE, max(tick - self.bus.now(), 0)))
            start = self.bus.now()
            pictures, arrived = self.eyes.look(start)
            ticks = self.feel()
            encoder = self.past[-1][1]
            then = np.stack([self.pose_at(t - BELIEVED_LAG) for t in arrived])
            self.seen.append({"pictures": pictures.copy(), "then": then, "encoder": encoder, "goal": goal, "action": action})
            before, old = action, goal
            thought = self.thinker.submit(self.think, pictures, then, encoder, goal, before)
            if self.lag:                                          # simulated time stands still meanwhile, so the rehearsal has a stand-in for it
                wait([thought])
            while not thought.done() or self.bus.now() < start + self.lag:      # goals only: reading encoders as well would double the thinking time
                if leg is not None:
                    self.send(np.r_[leg.at(self.bus.now()), self.jaw])
                if self.lag:
                    self.bus.sleep(min(APART, max(start + self.lag - self.bus.now(), 0)))
                else:
                    wait([thought], APART)
            action, cubes, _ = thought.result()
            action[:5] = (1 - self.smooth) * self.speed * action[:5] + self.smooth * before[:5]
            goal = self.advance(goal, action, encoder)
            if self.flow:
                last = old if leg is None else leg.at(self.bus.now())
                leg, self.jaw = self.leg(goal, old, last, encoder, action[5] < 0), goal[5]
                self.send(np.r_[leg.at(self.bus.now()), self.jaw])
            else:
                self.send(goal)
            self.log.append({"t": start - self.began, "thinking_ms": 1000 * (self.bus.now() - start), "picture_age_ms": (1000 * (start - arrived)).tolist(),
                             "ticks": ticks.tolist(), "goal": self.map.to_ticks(goal).tolist(), "action": action.tolist(), "cubes_mm": cubes.tolist()})
            if start - checked > 2:
                self.log[-1]["temperatures"] = self.arm.health()
                checked = start
            tick += self.period
            if self.bus.now() > tick + self.period:
                raise Stop("the control loop fell behind")
            if finished():
                return True
        return False


def save(pilot: Pilot, folder: Path, summary: dict, pictures: bool = True) -> dict:
    """Writes the last run: every decision, the settings, and the last minute of pictures and dense joint readings."""
    (folder / "log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in pilot.log))
    summary = summary | {"applied_speed": pilot.speed, "smooth": pilot.smooth, "press_mm": 1000 * pilot.press, "flow": pilot.flow, "decisions": len(pilot.log)}
    if pilot.log:
        if pictures:
            np.savez_compressed(folder / "seen.npz", **{name: np.stack([step[name] for step in pilot.seen]) for name in pilot.seen[0]})
        np.savez_compressed(folder / "trace.npz", trace=np.array(pilot.trace))             # seconds, six encoders, six goals
        gaps = np.abs(np.array([r["ticks"] for r in pilot.log]) - np.array([r["goal"] for r in pilot.log]))[:, :5]
        summary |= {"thinking_ms_max": round(max(r["thinking_ms"] for r in pilot.log), 1), "largest_gap_ticks": int(gaps.max())}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def show(pilot: Pilot, rounds: int, folder: Path) -> None:
    """Without torque: where the student sees cubes and what it would do."""
    import cv2

    for number in range(rounds):
        pilot.feel()
        pilot.bus.sleep(0.1)
        pilot.feel()
        now = pilot.bus.now()
        pictures, arrived = pilot.eyes.look(now)
        encoder = pilot.past[-1][1]
        began = time.perf_counter()
        action, cubes, maps = pilot.think(pictures, np.stack([pilot.pose_at(t - BELIEVED_LAG) for t in arrived]), encoder, encoder, np.zeros(6))
        thinking = 1000 * (time.perf_counter() - began)
        print(f"  cubes at (mm) {', '.join(str(tuple(int(v) for v in c.round())) for c in cubes)}   would move "
              f"({', '.join(f'{15 * a:+.0f}' for a in action[:3])}) mm, jaw {'open' if action[5] > 0 else 'close'}   {thinking:.0f} ms")
        tiles = []
        for picture, heat in zip(pictures, maps, strict=True):
            glow = cv2.resize(heat, (WIDTH, HEIGHT))[..., None]
            tiles.append((picture * (1 - 0.6 * glow) + 0.6 * glow * np.array([255, 0, 0])).astype(np.uint8))
        cv2.imwrite(str(folder / f"look-{number:02}.png"), cv2.resize(np.hstack(tiles), None, fx=3, fy=3)[..., ::-1])
        pilot.bus.sleep(0.4)


def fly(pilot: Pilot, seconds: float, rehearsal: bool) -> str:
    """The powered part. Always ends with the operator supporting the arm before torque goes off."""
    arm, outcome = pilot.arm, "time is up"

    def ask(text: str) -> None:
        print(text)
        if not rehearsal:
            input("> ")

    try:
        arm.enable()
        ask("Torque is on and the arm holds itself. Take your hands away, then press Enter: it moves slowly to its start pose.")
        pilot.approach()
        ask(f"Press Enter and the student drives for {seconds:.0f} s. Ctrl+C stops it at once.")
        pilot.drive(seconds)
    except KeyboardInterrupt:
        outcome = "stopped by operator"
    except Exception as error:  # noqa: BLE001 - hold still whatever happened, then let the operator release
        outcome = f"stopped: {error}"
    try:
        arm.freeze()
    except Exception as error:  # noqa: BLE001 - the operator prompt below must still appear
        print(f"  could not check the arm after stopping: {error}")
    print(f"\n{outcome}.")
    while True:
        try:
            ask("SUPPORT THE ARM with one hand, then press Enter to switch torque off.")
            break
        except (KeyboardInterrupt, EOFError):
            print("Torque is still on. If the terminal cannot take input, support the arm and cut its power.")
            time.sleep(1)
    print("Torque off, settings restored." if arm.release() else "RELEASE NOT CONFIRMED: support the arm and cut its power.")
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["sim", "look", "arm"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--speed", type=float, default=1.0, help="share of the speed the student was trained at, 0.2 to 1")
    parser.add_argument("--p", type=int, default=ARM_SETTINGS["p_coefficient"], help="stiffness of the arm joints, 32 (soft) to 64 (stiff)")
    parser.add_argument("--smooth", type=float, help="share of the previous movement kept in each new one, 0 (off) to 0.7; as trained if not given")
    parser.add_argument("--press", type=float, default=1000 * PRESS, help="how far below the arm its goal may be while it holds a cube, in mm")
    parser.add_argument("--steps", action="store_true", help="send every decision as one jump, as before 30 December 2026; for comparison")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--topdown", type=int, default=1, help="camera index")
    parser.add_argument("--wrist", type=int, default=0, help="camera index")
    parser.add_argument("--seed", type=int, default=0, help="scene of the rehearsal")
    parser.add_argument("--output", type=Path, default=Path("outputs/stack"))
    args = parser.parse_args()
    if not 0.2 <= args.speed <= 1:
        parser.error("--speed must be between 0.2 and 1")
    if not 32 <= args.p <= 64:
        parser.error("--p must be between 32 and 64")
    if args.smooth is not None and not 0 <= args.smooth <= 0.7:
        parser.error("--smooth must be between 0 and 0.7")
    rehearsal = args.mode == "sim"
    bus = SceneBus(HOME, args.seed) if rehearsal else ServoBus()
    eyes, pilot = None, None
    try:
        eyes = SimEyes(bus, seed=args.seed) if rehearsal else RealEyes(args.topdown, args.wrist)
        pilot = Pilot(Arm(bus, args.p), eyes, args.checkpoint, args.speed, lag=0.02 if rehearsal else 0.0, smooth=args.smooth,
                      press=args.press / 1000, flow=not args.steps)
        bus.sleep(0.5 if rehearsal else 2.0)
        folder = session_folder(args.output, args.mode)
        if args.mode == "look":
            for check in (lambda: print(eyes.check()), lambda: check_trained_camera(pilot.trained_camera)):
                try:
                    check()
                except Stop as problem:
                    print(f"WARNING: {problem}")
            show(pilot, 5, folder)
            print(f"pictures in {folder}")
            return
        print(eyes.check())
        if not rehearsal:
            check_trained_camera(pilot.trained_camera)
            print("Have the arm's power switch within reach and keep people and objects 40 cm away.\n"
                  "Torque is off. Lift the arm by hand: elbow bent, gripper pointing down, tip about 10 cm above the table.")
            if input("KEEP HOLDING THE ARM and type GO to switch torque on: ").strip().upper() != "GO":
                print("Nothing was switched on.")
                return
        outcome = fly(pilot, args.seconds, rehearsal)
        summary = {"mode": args.mode, "outcome": outcome, "checkpoint": str(args.checkpoint), "speed": args.speed, "p": args.p}
        summary = save(pilot, folder, summary | ({"tower": bus.tower()} if rehearsal else {}))
        print(json.dumps(summary))
    except (RuntimeError, KeyboardInterrupt) as stop:
        print(f"Ended with torque off: {stop or 'operator'}")
    finally:
        if eyes:
            eyes.close()
        bus.close()


if __name__ == "__main__":
    main()
