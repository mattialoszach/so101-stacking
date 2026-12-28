"""OpenCV camera geometry for the two calibrated cameras, and matching MuJoCo renders.

Frames: `T_a_b` maps homogeneous points from b to a. Camera frames follow OpenCV
(+X right, +Y down, +Z forward); MuJoCo cameras look along -Z with +Y up.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CALIBRATION = Path(__file__).resolve().parents[3] / "assets" / "calibration"
CV_TO_GL = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class Lens:
    size: tuple[int, int]
    K: np.ndarray
    dist: np.ndarray

    @classmethod
    def load(cls, path: Path) -> Lens:
        raw = json.loads(Path(path).read_text())
        return cls(tuple(raw["size"]), np.array(raw["matrix"]), np.array(raw["distortion"]))

    def project(self, points_cam: np.ndarray) -> np.ndarray:
        """Camera-frame points (N, 3) to distorted pixels (N, 2)."""
        x, y = (points_cam[:, :2] / points_cam[:, 2:3]).T
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return np.stack([self.K[0, 0] * xd + self.K[0, 2], self.K[1, 1] * yd + self.K[1, 2]], 1)

    def rays(self, pixels: np.ndarray, iterations: int = 30) -> np.ndarray:
        """Distorted pixels (N, 2) to unit-depth rays (N, 3), by fixed-point undistortion."""
        pixels = np.asarray(pixels, float)
        target = (pixels - self.K[:2, 2]) / self.K[[0, 1], [0, 1]]
        xy = target.copy()
        for _ in range(iterations):
            x, y = xy.T
            k1, k2, p1, p2, k3 = self.dist
            r2 = x * x + y * y
            radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            tangential = np.stack([2 * p1 * x * y + p2 * (r2 + 2 * x * x), p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], 1)
            xy = (target - tangential) / radial[:, None]
        return np.column_stack([xy, np.ones(len(xy))])


def load_extrinsics(path: Path = CALIBRATION / "extrinsics.json") -> dict[str, np.ndarray]:
    """Camera poses in the ChArUco board frame (origin top-left corner, +Z into the table)."""
    raw = json.loads(Path(path).read_text())["cameras"]
    return {name: np.array(camera["T_board_camera"]) for name, camera in raw.items()}


def to_table(lens: Lens, T_board_cam: np.ndarray, pixels: np.ndarray, height: float = 0.0) -> np.ndarray:
    """Intersect pixel rays with the plane `height` metres above the table. Returns board-frame points."""
    rays = lens.rays(pixels) @ T_board_cam[:3, :3].T
    scale = (-height - T_board_cam[2, 3]) / rays[:, 2]
    return T_board_cam[:3, 3] + rays * scale[:, None]


def transform(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


def invert(T: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out
