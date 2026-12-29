"""Measure where the top-down camera stands, relative to the robot. The arm never gets power: you move it by hand.

    uv run python scripts/calibrate_topdown.py

Tape the ChArUco board flat inside the work area; its exact place does not matter. A window shows what the cameras see. The wrist
camera finds the board from several arm poses, which ties the board to the robot. A pose is taken by itself once the arm is held
still for a second and differs from the poses before. Then the top-down camera looks at the same board.
Single poses are off by 1-7 mm, at random, because a hand bends the arm a little. Many different poses average that out.
Writes a new session next to the old ones and prints the command that imports it.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from so101_stacking.hardware.arm import Arm, ServoBus, Stop
from so101_stacking.hardware.motion_test import CORNERS, Kinematics
from so101_stacking.hardware.stack import EDGE_COLUMNS, RealEyes, table_edge
from so101_stacking.twin.cameras import CALIBRATION, Lens, invert, transform
from so101_stacking.twin.joints import JointMap

SESSIONS = Path("~/Desktop/SO-101_Calibration_2026/extrinsics").expanduser()
BOARD = cv2.aruco.CharucoBoard((9, 6), 0.028, 0.021, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
POSES, ENOUGH = 16, 12                                 # arm poses, and corners a picture must show
STILL, APART = 1.0, (0.03, 10)                         # seconds without motion; metres or degrees between two poses
HINTS = ("centre, looking straight down", "centre, higher", "to the left", "to the right", "low, close to the board",
         "tilted, looking back or ahead", "wrist turned one way", "wrist turned the other way")      # each one twice
FLAT = 0.3                                             # pixels of error on the wrist picture; 0.2 with a flat board, 0.4 with a bent one
WHITE, GREY, GREEN, ORANGE, RED = (240, 240, 240), (150, 150, 150), (110, 210, 90), (60, 170, 250), (80, 80, 240)


def corners(picture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pixels, ids, _, _ = cv2.aruco.CharucoDetector(BOARD).detectBoard(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    if ids is None or len(ids) < ENOUGH:
        raise Stop(f"only {0 if ids is None else len(ids)} board corners visible, {ENOUGH} are needed")
    return ids.ravel(), pixels.reshape(-1, 2).astype(float)


def flat_pose(p: np.ndarray, table: float) -> np.ndarray:
    """T_base_board of a board lying on the table, face up: x, y and turn."""
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([[c, s, 0, p[0]], [s, -c, 0, p[1]], [0, 0, -1, table], [0, 0, 0, 1.0]])


def find_board(kin: Kinematics, views: list) -> tuple[np.ndarray, np.ndarray]:
    """Best board pose for all wrist pictures (ticks, ids, pixels), and each picture's own error in mm on the table."""
    cameras = [kin._gripper(JointMap().to_angles(np.r_[t[:5], 2058])) @ kin.gripper_from_camera for t, _, _ in views]
    seen = []
    for camera, (_, _, pixels) in zip(cameras, views, strict=True):        # board corners as points on the table
        rays = kin.lens.rays(pixels) @ camera[:3, :3].T
        seen.append(camera[:3, 3] + rays * ((kin.table - camera[2, 3]) / rays[:, 2])[:, None])

    def off(p, i):
        return (transform(flat_pose(p, kin.table), CORNERS[views[i][1]]) - seen[i])[:, :2]
    # every picture counts the same, however many corners it shows
    fits = [least_squares(lambda p: np.concatenate([(off(p, i) / np.sqrt(len(seen[i]))).ravel() for i in range(len(views))]) * 1000,
                          [*seen[0].mean(0)[:2], turn], x_scale=[0.01, 0.01, 0.1], loss="soft_l1", f_scale=3.0) for turn in (-3, -1.5, 0, 1.5)]
    best = min(fits, key=lambda fit: fit.cost).x
    return flat_pose(best, kin.table), np.array([np.sqrt((off(best, i) ** 2).sum(1).mean()) for i in range(len(views))]) * 1000


def uncertainty(kin: Kinematics, views: list, to_camera: np.ndarray) -> tuple[float, float]:
    """How far the top-down camera's place (mm) and direction (degrees) scatter if other poses had been taken (bootstrap)."""
    rng, poses = np.random.default_rng(0), []
    for _ in range(40):
        poses.append(find_board(kin, [views[i] for i in rng.integers(0, len(views), len(views))])[0] @ to_camera)
    places = np.array([pose[:3, 3] for pose in poses]) * 1000
    turns = np.array([cv2.Rodrigues(poses[0][:3, :3].T @ pose[:3, :3])[0].ravel() for pose in poses])
    return float(np.linalg.norm(places.std(0))), float(np.degrees(np.linalg.norm(turns.std(0))))


def find_camera(lens: Lens, ids: np.ndarray, pixels: np.ndarray) -> tuple[np.ndarray, float, int]:
    for _ in range(2):                                   # the second time without corners that a shadow's edge has pulled away
        _, turn, shift = cv2.solvePnP(CORNERS[ids], pixels, lens.K, lens.dist, flags=cv2.SOLVEPNP_IPPE)
        turn, shift = cv2.solvePnPRefineLM(CORNERS[ids], pixels, lens.K, lens.dist, turn, shift)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(turn)[0], shift.ravel()
        off = np.linalg.norm(lens.project(transform(pose, CORNERS[ids])) - pixels, axis=1)
        good = off < max(1.0, 3 * np.median(off))
        if good.all() or good.sum() < ENOUGH:
            break
        ids, pixels = ids[good], pixels[good]
    return pose, float(np.sqrt((off ** 2).mean())), len(ids)


def write(folder: Path, kin: Kinematics, views: list, picture: np.ndarray) -> list[tuple[str, bool]]:
    """Saves the session. Returns the result as lines of text, each with whether it looks right."""
    board, spread = find_board(kin, views)
    pose, rms, count = find_camera(Lens.load(CALIBRATION / "topdown_intrinsics.json"), *corners(picture))
    base = board @ invert(pose)
    place, direction = uncertainty(kin, views, invert(pose))
    old = np.array(json.loads((CALIBRATION / "twin_geometry.json").read_text())["T_base_topdown"])
    turned = np.degrees(np.arccos(np.clip((np.trace(old[:3, :3].T @ base[:3, :3]) - 1) / 2, -1, 1)))
    result = {"units": "metres", "convention": "T_destination_source maps homogeneous points from source to destination.",
              "captured_at": datetime.now().astimezone().isoformat(),
              "cameras": {"topdown": {"T_camera_board": pose.tolist(), "T_board_camera": invert(pose).tolist(), "rms_px": rms, "unique_corners": count}},
              "T_base_board": board.tolist(), "T_board_base": invert(board).tolist(), "T_base_topdown": base.tolist(),
              "wrist_pictures_error_mm": spread.round(2).tolist(), "uncertainty_mm_deg": [round(place, 2), round(direction, 3)], "edge_px": table_edge(picture).round(2).tolist()}
    (folder / "extrinsics.json").write_text(json.dumps(result, indent=2) + "\n")
    cv2.imwrite(str(folder / "topdown.png"), picture)
    moved = np.linalg.norm(base[:3, 3] - old[:3, 3]) * 1000
    return [(f"top-down picture: {count} corners, {rms:.2f} px error (last time 0.18, good below 0.4)", rms < 0.4),
            (f"wrist pictures: {np.median(spread):.1f} mm median, {spread.max():.1f} worst (first calibration 1.6 and 5.3)", bool(np.median(spread) < 3.5)),
            (f"the camera's place is known to {place:.1f} mm and {direction:.2f} deg (good below 1.5 and 0.25)", place < 1.5 and direction < 0.25),
            (f"the camera is {moved:.1f} mm and {turned:.2f} deg from the pose in use now", True)]


class Window:
    """Everything the person sees and presses."""
    NAME, SIZE = "Calibrate the top-down camera", (1440, 810)

    def __init__(self):
        cv2.namedWindow(self.NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setWindowProperty(self.NAME, cv2.WND_PROP_TOPMOST, 1)
        self.canvas = np.zeros((self.SIZE[1], self.SIZE[0], 3), np.uint8)

    def clear(self, title: str, keys: str) -> None:
        self.canvas[:] = 32
        self.text(title, 20, 40, WHITE, 1.0)
        self.text(keys, 20, 795, GREY, 0.6)

    def text(self, words: str, x: int, y: int, colour=WHITE, size: float = 0.6) -> None:
        cv2.putText(self.canvas, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1 + (size > 0.8), cv2.LINE_AA)

    def picture(self, frame: np.ndarray, x: int, y: int, width: int, pixels=None, edge=None, colour=GREEN) -> None:
        scale = width / frame.shape[1]
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for u, v in (() if pixels is None else pixels * scale):
            cv2.circle(small, (int(u), int(v)), 5, colour, 2, cv2.LINE_AA)
        if edge is not None:
            ends = [(int(u * scale), int(v * scale)) for u, v in zip(EDGE_COLUMNS, edge, strict=True)]
            cv2.line(small, ends[0], ends[-1], ORANGE, 2, cv2.LINE_AA)
        self.canvas[y:y + small.shape[0], x:x + width] = small

    def key(self) -> str:
        cv2.imshow(self.NAME, self.canvas)
        code = cv2.waitKey(1) & 0xFF
        if code == 27 or cv2.getWindowProperty(self.NAME, cv2.WND_PROP_VISIBLE) < 1:
            raise Stop("closed before the end; nothing has been imported")
        return {32: "space", 13: "space", 8: "back", 127: "back", ord("r"): "again"}.get(code, "")


def fresh(eyes, which: int) -> tuple[float, np.ndarray]:
    item = eyes.latest[which]
    if item is None or time.perf_counter() - item[0] > 1.0:
        raise Stop(f"no fresh picture from the {('top-down', 'wrist')[which]} camera. Is another program using it?")
    if item[1].shape[:2] != (1080, 1920):
        raise Stop("a camera does not send 1920 x 1080. Is another program using it?")
    return item


def seen_corners(picture: np.ndarray) -> tuple:
    try:
        return corners(picture)
    except Stop:
        return None, None


def collect(window: Window, eyes, read_ticks, kin: Kinematics, folder: Path) -> list:
    """Step 1: wrist pictures of the board from different arm poses, each with its encoder ticks."""
    views, cameras, history, flash, errors = [], [], deque(), 0.0, []
    while len(views) < POSES:
        when, frame = fresh(eyes, 1)
        ids, pixels = seen_corners(frame)
        ticks, now = read_ticks(), time.perf_counter()
        history.append((now, ticks))
        while now - history[0][0] > STILL + 0.2:
            history.popleft()
        bend = 0.0 if ids is None else find_camera(kin.lens, ids, pixels)[1]
        moving = [t for t, old in history if np.abs(old - ticks)[:5].max() > 3]
        held = now - (moving[-1] if moving else history[0][0])
        camera = kin._gripper(JointMap().to_angles(np.r_[ticks[:5], 2058])) @ kin.gripper_from_camera
        new = all(np.linalg.norm(camera[:3, 3] - c[:3, 3]) > APART[0]
                  or np.degrees(np.arccos(np.clip((np.trace(camera[:3, :3].T @ c[:3, :3]) - 1) / 2, -1, 1))) > APART[1] for c in cameras)
        if now - flash < 0.8:
            status, colour = f"Pose {len(views)} taken", GREEN
        elif ids is None:
            status, colour = "Point the wrist camera at the board", RED
        elif not new:
            status, colour = "Good. Now move to a different pose", ORANGE
        elif held < 0.3:
            status, colour = "Board seen. Hold still", ORANGE
        else:
            status, colour = f"Holding still {min(held / STILL, 1):.0%}", GREEN

        window.clear(f"Step 1 of 2: hold the arm over the board   {len(views)} of {POSES} poses",
                     "The arm has no power: support it at the forearm, lightly, hand off the gripper.    Space: take now    Backspace: drop the last    Esc: stop")
        window.picture(frame, 20, 65, 960, pixels)
        window.picture(fresh(eyes, 0)[1], 1000, 65, 420)
        window.text(status, 20, 650, colour, 1.2)
        window.text(f"{0 if ids is None else len(ids)} of 40 corners, camera {100 * (camera[2, 3] - kin.table):.0f} cm above the table", 20, 690)
        cv2.rectangle(window.canvas, (20, 715), (20 + int(960 * min(held / STILL, 1) * (ids is not None and new)), 730), GREEN, -1)
        cv2.rectangle(window.canvas, (20, 715), (980, 730), GREY, 1)
        if bend > FLAT:
            window.text(f"The board fits badly ({bend:.2f} px, 0.2 when flat). Tape it down flatter if this stays", 480, 690, ORANGE)
        window.text("Any order, each one twice:", 1000, 345, GREY)
        for i, hint in enumerate(HINTS):
            times = (len(views) + len(HINTS) - 1 - i) // len(HINTS)
            window.text(f"{times}/2  {hint}", 1000, 380 + 32 * i, GREEN if times == 2 else WHITE)
        if len(views) > 3:
            window.text("error of each pose in mm:", 1000, 665, GREY)
            for row in range(0, len(errors), 8):
                window.text("  ".join(f"{e:.1f}" for e in errors[row:row + 8]), 1000, 695 + 4 * row, WHITE)

        key = window.key()
        if key == "back" and views:
            views.pop(), cameras.pop()                            # its files are overwritten by the next pose
            errors = find_board(kin, views)[1] if len(views) > 3 else []
        # the picture is older than the encoder values, so the arm must have been still for a while either way
        if ids is not None and held >= STILL and (new or key == "space") and now - when < 0.3:
            folder.mkdir(parents=True, exist_ok=True)
            views.append((ticks, ids, pixels))
            cameras.append(camera)
            name = folder / f"pose-{len(views):02d}"
            cv2.imwrite(f"{name}.png", frame)
            Path(f"{name}.json").write_text(json.dumps({"ticks_before": ticks.tolist(), "corner_ids": ids.tolist(), "pixels": pixels.tolist()}) + "\n")
            errors = find_board(kin, views)[1] if len(views) > 3 else []
            flash = time.perf_counter()
    return views


def finish(window: Window, eyes, kin: Kinematics, views: list, folder: Path) -> list[tuple[str, bool]]:
    """Step 2: the top-down picture, then the result."""
    lens = Lens.load(CALIBRATION / "topdown_intrinsics.json")
    while True:
        problem, pressed = "", False
        while not pressed:
            frame = fresh(eyes, 0)[1]
            ids, pixels = seen_corners(frame)
            try:
                edge = table_edge(frame)
            except Stop:
                edge = None
            ready = ids is not None and edge is not None
            window.clear("Step 2 of 2: fold the arm back, then step away", "Space: take the picture    Esc: stop")
            window.picture(frame, 20, 65, 1160, pixels, edge)
            window.text("board", 1200, 100, GREEN if ids is not None else RED, 0.8)
            window.text(f"{0 if ids is None else len(ids)} of 40 corners", 1200, 130)
            if ids is not None:
                window.text(f"{find_camera(lens, ids, pixels)[1]:.2f} px error", 1200, 160)
            window.text("table edge", 1200, 220, ORANGE if edge is not None else RED, 0.8)
            window.text("visible" if edge is not None else "not found", 1200, 250)
            window.text(problem or ("Ready: press Space" if ready else "Uncover the board and the far table edge"), 20, 760,
                        RED if problem else GREEN if ready else ORANGE, 0.9)
            pressed = window.key() == "space" and ready
        frames, last = [], 0.0
        while len(frames) < 7:                                    # the mean of seven pictures has less noise
            when, frame = fresh(eyes, 0)
            if when > last:
                frames.append(frame)
                last = when
            window.key()
        picture = np.mean(frames, 0).round().astype(np.uint8)
        try:
            lines = write(folder, kin, views, picture)
        except Stop as reason:
            problem = str(reason)
            continue
        good = all(ok for _, ok in lines)
        window.clear("Result: looks good" if good else "Result: check the red line", "Space: close    R: take the top-down picture again    Esc: close")
        window.picture(picture, 20, 65, 1000, corners(picture)[1], table_edge(picture))
        for i, (line, ok) in enumerate(lines):
            window.text(line, 20, 665 + 32 * i, GREEN if ok else RED, 0.65)
        window.text(f"saved in {folder.name}", 1040, 100)
        try:
            while not (key := window.key()):
                time.sleep(0.02)
        except Stop:                                              # everything is saved already
            return lines
        if key != "again":
            return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topdown", type=int, default=1, help="camera index")
    parser.add_argument("--wrist", type=int, default=0, help="camera index")
    args = parser.parse_args()
    bus = eyes = None
    try:
        bus = ServoBus()
        arm = Arm(bus)
        if any(arm.powered()):
            raise Stop("a servo has torque. Hold the arm, switch the motor power off and on, and start again")
        eyes = RealEyes(args.topdown, args.wrist)
        time.sleep(3)
        kin, window = Kinematics(), Window()
        folder = SESSIONS / f"topdown_{datetime.now():%Y%m%d-%H%M%S}"
        views = collect(window, eyes, arm.ticks, kin, folder)
        lines = finish(window, eyes, kin, views, folder)
    except Stop as problem:
        raise SystemExit(f"stopped: {problem}") from None
    finally:
        cv2.destroyAllWindows()
        if eyes:
            eyes.close()
        if bus:
            bus.close()
    print("\n".join(line for line, _ in lines))
    print("\nIf the errors look right, import it with:\n  uv run python -m so101_stacking.twin.import_session "
          f"~/Desktop/SO-101_Calibration_2026 --hand-eye hand_eye_20261227-235813 --topdown {folder.name}")


if __name__ == "__main__":
    main()
