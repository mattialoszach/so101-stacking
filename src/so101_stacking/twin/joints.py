"""Servo encoder ticks to simulator joint angles and back, using measured joint zeros."""
from __future__ import annotations

import json

import numpy as np

from .cameras import CALIBRATION


class JointMap:
    """Six joints in servo order (IDs 1-6). Ticks are raw encoder positions, angles are MuJoCo radians."""

    def __init__(self) -> None:
        raw = json.loads((CALIBRATION / "joints.json").read_text())
        self.scale = 2 * np.pi / raw["ticks_per_turn"]
        gripper = raw["gripper_reference"]
        zero = np.array(raw["midpoint_ticks"]) - np.array(raw["additive_offsets_rad"]) / self.scale
        self.zero = np.r_[zero, gripper["ticks"] - np.deg2rad(gripper["angle_deg"]) / self.scale]

    def to_angles(self, ticks) -> np.ndarray:
        return (np.asarray(ticks, float) - self.zero) * self.scale

    def to_ticks(self, angles) -> np.ndarray:
        return np.rint(np.asarray(angles) / self.scale + self.zero).astype(int)
