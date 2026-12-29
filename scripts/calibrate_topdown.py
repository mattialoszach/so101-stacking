"""Measure where the top-down camera stands, relative to the robot. The arm never gets power: you move it by hand.

    uv run python scripts/calibrate_topdown.py

Tape the ChArUco board flat inside the work area; its exact place does not matter. The wrist camera finds the board from
several arm poses, which ties the board to the robot. Then the top-down camera looks at the same board.
Writes a new session next to the old ones and prints the command that imports it.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from so101_stacking.hardware.arm import Arm, ServoBus, Stop
from so101_stacking.hardware.motion_test import CORNERS, Kinematics
from so101_stacking.hardware.stack import table_edge
from so101_stacking.twin.cameras import CALIBRATION, Lens, invert, transform
from so101_stacking.twin.joints import JointMap

SESSIONS = Path("~/Desktop/SO-101_Calibration_2026/extrinsics").expanduser()
BOARD = cv2.aruco.CharucoBoard((9, 6), 0.028, 0.021, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
POSES, ENOUGH = 8, 12                                  # arm poses, and corners a picture must show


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


def find_camera(lens: Lens, picture: np.ndarray) -> tuple[np.ndarray, float, int]:
    ids, pixels = corners(picture)
    _, turn, shift = cv2.solvePnP(CORNERS[ids], pixels, lens.K, lens.dist, flags=cv2.SOLVEPNP_IPPE)
    turn, shift = cv2.solvePnPRefineLM(CORNERS[ids], pixels, lens.K, lens.dist, turn, shift)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(turn)[0], shift.ravel()
    return pose, float(np.sqrt(((lens.project(transform(pose, CORNERS[ids])) - pixels) ** 2).sum(1).mean())), len(ids)


def grab(index: int, average: int = 1) -> np.ndarray:
    capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    try:
        frames = [capture.read()[1] for _ in range(15 + average)][15:]
    finally:
        capture.release()
    if frames[-1] is None or frames[-1].shape[:2] != (1080, 1920):
        raise Stop(f"camera {index} gives no 1920 x 1080 picture. Is another program using it?")
    return np.mean(frames, 0).round().astype(np.uint8)


def write(folder: Path, board: np.ndarray, spread: np.ndarray, picture: np.ndarray) -> None:
    pose, rms, count = find_camera(Lens.load(CALIBRATION / "topdown_intrinsics.json"), picture)
    base = board @ invert(pose)
    old = np.array(json.loads((CALIBRATION / "twin_geometry.json").read_text())["T_base_topdown"])
    turned = np.degrees(np.arccos(np.clip((np.trace(old[:3, :3].T @ base[:3, :3]) - 1) / 2, -1, 1)))
    result = {"units": "metres", "convention": "T_destination_source maps homogeneous points from source to destination.",
              "captured_at": datetime.now().astimezone().isoformat(),
              "cameras": {"topdown": {"T_camera_board": pose.tolist(), "T_board_camera": invert(pose).tolist(), "rms_px": rms, "unique_corners": count}},
              "T_base_board": board.tolist(), "T_board_base": invert(board).tolist(), "T_base_topdown": base.tolist(),
              "wrist_pictures_error_mm": spread.round(2).tolist(), "edge_px": table_edge(picture).round(2).tolist()}
    (folder / "extrinsics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"\ntop-down picture: {count} corners, {rms:.2f} px error (last time 0.17)")
    print("wrist pictures: " + " ".join(f"{e:.1f}" for e in spread) + " mm error (usual 2 to 3; above 6 is suspicious)")
    print(f"the camera is {np.linalg.norm(base[:3, 3] - old[:3, 3]) * 1000:.1f} mm and {turned:.2f} deg from its old pose")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topdown", type=int, default=1, help="camera index")
    parser.add_argument("--wrist", type=int, default=0, help="camera index")
    args = parser.parse_args()
    bus = ServoBus()
    try:
        arm = Arm(bus)
        if any(arm.powered()):
            raise Stop("a servo has torque. Hold the arm, switch the motor power off and on, and start again")
        folder = SESSIONS / f"topdown_{datetime.now():%Y%m%d-%H%M%S}"
        folder.mkdir(parents=True)
        views = []
        print(f"The arm has no power. Hold it by hand so that the wrist camera sees the board, {POSES} times: vary the height\n"
              "(15 to 30 cm), the side and the tilt. Keep still for two seconds after pressing Enter. Do not touch the board.")
        while len(views) < POSES:
            input(f"pose {len(views) + 1} of {POSES}: Enter ")
            time.sleep(0.5)
            before, picture = arm.ticks(), grab(args.wrist)
            after = arm.ticks()
            try:
                if np.abs(after - before)[:5].max() > 3:
                    raise Stop("the arm moved")
                ids, pixels = corners(picture)
            except Stop as problem:
                print(f"  not used: {problem}")
                continue
            views.append((before, ids, pixels))
            name = folder / f"pose-{len(views):02d}"
            cv2.imwrite(f"{name}.png", picture)
            Path(f"{name}.json").write_text(json.dumps({"ticks_before": before.tolist(), "corner_ids": ids.tolist(), "pixels": pixels.tolist()}) + "\n")
            print(f"  good, {len(ids)} corners")
        board, spread = find_board(Kinematics(), views)
        while True:
            input("Now fold the arm back so that nothing covers the board or the far table edge, step away, then Enter ")
            picture = grab(args.topdown, 7)
            try:
                write(folder, board, spread, picture)
                break
            except Stop as problem:
                print(f"  not used: {problem}")
        cv2.imwrite(str(folder / "topdown.png"), picture)
    except Stop as problem:
        raise SystemExit(f"stopped: {problem}") from None
    finally:
        bus.close()
    print("\nIf the errors look right, import it with:\n  uv run python -m so101_stacking.twin.import_session "
          f"~/Desktop/SO-101_Calibration_2026 --hand-eye hand_eye_20261227-235813 --topdown {folder.name}")


if __name__ == "__main__":
    main()
