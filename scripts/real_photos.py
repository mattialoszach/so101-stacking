"""Does a student find real cubes? Runs its cube-centre maps on calibration photos. Photos are never used for training.

    uv run python scripts/real_photos.py runs/<name>/best.pt --folder ~/Desktop/SO-101_Calibration_2026 --save outputs/real.png

For the top-down photo with a hand-aligned cube the true place is known, so the error is printed in millimetres.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from so101_stacking.eyes import GRID, augment
from so101_stacking.student import make_student
from so101_stacking.twin.cameras import CALIBRATION, invert, transform
from so101_stacking.twin.views import HEIGHT, VIEWS, WIDTH


def peaks(heat: np.ndarray, least: float) -> list[tuple[float, float, float]]:
    """Local maxima as (x, y, score) in view pixels, refined between cells."""
    found, logs = [], np.log(heat.clip(1e-6))
    for r, c in zip(*np.nonzero(heat > least), strict=True):
        r0, r1, c0, c1 = max(r - 1, 0), min(r + 2, heat.shape[0]), max(c - 1, 0), min(c + 2, heat.shape[1])
        if heat[r, c] < heat[r0:r1, c0:c1].max():
            continue
        shift = [0.0, 0.0]
        for axis, (i, size) in enumerate(((r, heat.shape[0]), (c, heat.shape[1]))):
            if 0 < i < size - 1:
                a, b, d = logs[i - 1:i + 2, c] if axis == 0 else logs[r, i - 1:i + 2]
                shift[axis] = float(np.clip(0.5 * (a - d) / min(a - 2 * b + d, -1e-6), -0.5, 0.5))
        found.append(((c + shift[1] + 0.5) * GRID - 0.5, (r + shift[0] + 0.5) * GRID - 0.5, float(heat[r, c])))
    return found


def on_table(pose: np.ndarray, x: float, y: float, height: float = 0.0125) -> np.ndarray:
    """Robot-frame point seen at a top-down view pixel, at cube-centre height, by a camera with this pose."""
    table = json.loads((CALIBRATION / "twin_geometry.json").read_text())["table_z_in_base_m"]
    ray = pose[:3, :3] @ np.linalg.solve(VIEWS["topdown"].K, [x, y, 1])
    return pose[:3, 3] + ray * (table + height - pose[2, 3]) / ray[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("~/Desktop/SO-101_Calibration_2026"))
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="more photos; names must contain topdown or wristcam")
    parser.add_argument("--least", type=float, default=0.3)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    student = make_student(saved["config"], *saved["sizes"])
    student.load_state_dict(saved["student"])
    student.eval()
    folder = args.folder.expanduser()
    photos = [*sorted(folder.glob("snapshots/*/*.png")), *sorted(folder.glob("extrinsics/topdown_*/[tc]*.png")),
              *sorted(folder.glob("extrinsics/hand_eye_*/*.png"))[::4], *args.extra]
    tiles = []
    for path in photos:
        name = "topdown" if "topdown" in path.name or path.name == "cube_check.png" else "wristcam"
        view = cv2.cvtColor(VIEWS[name].rectify(cv2.imread(str(path))), cv2.COLOR_BGR2RGB)
        picture = augment(torch.as_tensor(np.stack([view, view]))[None], None)
        with torch.no_grad():
            heat = student.eyes[list(VIEWS).index(name)](picture[:, 0])[1][0].sigmoid().numpy()
        spots = peaks(heat, args.least)
        line = f"{path.parent.name[:22]}/{path.name:20}" + "".join(f"  ({x:.0f},{y:.0f}) {s:.2f}" for x, y, s in spots)
        truth = path.parent / "cube_check.json"
        if path.name == "cube_check.png" and truth.exists():
            place = np.array(json.loads(truth.read_text())["nominal_cube_center_base_mm"])
            pose = np.array(json.loads((path.parent / "extrinsics.json").read_text())["T_base_topdown"])    # the camera has moved since
            errors = [np.linalg.norm(on_table(pose, x, y)[:2] * 1000 - place[:2]) for x, y, _ in spots]
            pixel = VIEWS["topdown"].project(transform(invert(pose), place[None] / 1000))[0]
            line += f"  | true pixel ({pixel[0]:.0f},{pixel[1]:.0f}), errors mm: " + ", ".join(f"{e:.1f}" for e in errors)
        print(line)
        tile = cv2.resize(view, (WIDTH * 2, HEIGHT * 2), interpolation=cv2.INTER_CUBIC)
        glow = cv2.resize(heat, (WIDTH * 2, HEIGHT * 2))[..., None]
        tile = (tile * (1 - 0.5 * glow) + 0.5 * glow * np.array([255, 0, 0])).astype(np.uint8)
        for x, y, _ in spots:
            cv2.drawMarker(tile, (round(2 * x + 0.5), round(2 * y + 0.5)), (255, 255, 0), cv2.MARKER_CROSS, 14, 2)
        tiles.append(tile)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        cv2.imwrite(str(args.save), np.vstack(rows)[..., ::-1])


if __name__ == "__main__":
    main()
