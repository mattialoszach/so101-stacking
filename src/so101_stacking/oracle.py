"""Scripted stacker with privileged state. Measures whether the task is solvable in the twin.

    uv run python -m so101_stacking.oracle --episodes 100
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from .kinematics import PAN_AXIS_X, ArmIK
from .twin.scene import HOME, build_model, load_config, reset

OPEN, CLOSED = 0.55, -0.17
TILTS = np.deg2rad([0, 5, 10, 15, 20, 25, 30, 35])
SPEED = 0.12                # m/s of the pinch point
LIFT = 0.030


class Oracle:
    def __init__(self, seed: int, config: dict | None = None):
        self.config = config or load_config()
        self.model, self.rng = build_model(self.config), np.random.default_rng(seed)
        self.data, self.ik = mujoco.MjData(self.model), ArmIK(self.model)
        self.size = self.config["cube"]["size_m"]
        self.table = self.model.geom("table").pos[2]
        self.substeps = self.config["control"]["physics_hz"] // self.config["control"]["hz"]
        self.steps = 0

    def cubes(self) -> np.ndarray:
        return self.data.qpos[6:27].reshape(3, 7)

    def scatter(self) -> None:
        reset(self.model, self.data)
        low, high = np.array([self.config["workspace"]["x"], self.config["workspace"]["y"]]).T
        while True:
            xy = self.rng.uniform(low, high, (3, 2))
            gaps = np.linalg.norm(xy[:, None] - xy[None], axis=-1)[np.triu_indices(3, 1)]
            if gaps.min() > 0.055:
                break
        yaw = self.rng.uniform(-np.pi, np.pi, 3)
        self.cubes()[:] = np.column_stack([xy, np.full(3, self.table + self.size / 2), np.cos(yaw / 2),
                                           np.zeros((3, 2)), np.sin(yaw / 2)])
        mujoco.mj_forward(self.model, self.data)

    def command(self, joints: np.ndarray, gripper: float) -> None:
        """Send one joint goal, spread over several control steps if it is too far for the servos' speed."""
        start = self.data.ctrl[:5].copy()
        limit = self.config["control"]["joint_speed"] / self.config["control"]["hz"]
        count = max(1, int(np.ceil(np.abs(joints - start).max() / limit)))
        for fraction in np.arange(1, count + 1) / count:
            self.step(start + fraction * (joints - start), gripper)

    def step(self, joints: np.ndarray, gripper: float) -> None:
        self.data.ctrl[:5], self.data.ctrl[5] = joints, gripper
        mujoco.mj_step(self.model, self.data, self.substeps)
        self.steps += 1

    def move(self, start, goal, tilt, yaw, gripper, extra: int = 0) -> None:
        distance = np.linalg.norm(goal - start)
        count = max(2, int(np.ceil(distance / SPEED * self.config["control"]["hz"])))
        for fraction in np.r_[np.arange(1, count + 1) / count, np.ones(extra)]:
            # Transit poses may miss the requested orientation; plan() already checked pick and place.
            joints, _ = self.ik.solve(start + fraction * (goal - start), tilt, yaw, self.data.ctrl[:5], iterations=30)
            self.command(joints, gripper)

    def plan(self, pick, place, pick_yaw) -> tuple[float, float, float] | None:
        """Smallest shared tilt that reaches both ends with clearance, and jaw yaw at each end."""
        radial = [np.arctan2(p[1], p[0] - PAN_AXIS_X) + np.pi / 2 for p in (pick, place)]
        turns = pick_yaw + np.arange(-4, 5) * np.pi / 2
        grasp = turns[np.argmin(np.abs(turns - radial[0]))]
        release = radial[1]
        up = np.array([0, 0, LIFT])
        for tilt in TILTS:
            if all(self.ik.solve(p, tilt, yaw, HOME)[1] for p, yaw in
                   ((pick, grasp), (pick + up, grasp), (place, release), (place + up, release))):
                return tilt, grasp, release
        return None

    def transfer(self, cube: int, target_xy, target_z) -> str | None:
        state = self.cubes()[cube].copy()
        yaw = 2 * np.arctan2(state[6], state[3])
        pick, place = state[:3].copy(), np.array([*target_xy, target_z + 0.002])
        plan = self.plan(pick, place, yaw)
        if plan is None:
            return "unreachable"
        tilt, grasp, release = plan
        up = np.array([0, 0, LIFT])
        here = self.data.site("pinch").xpos.copy()
        safe = max(here[2], pick[2] + LIFT, self.table + 0.10)
        high = np.array([*pick[:2], safe])
        carry = max(place[2] + LIFT * 0.8, pick[2] + LIFT)
        moves = [(here, np.array([*here[:2], safe]), grasp, OPEN, 0), (np.array([*here[:2], safe]), high, grasp, OPEN, 0),
                 (high, pick, grasp, OPEN, 3), (pick, pick, grasp, CLOSED, 8),
                 (pick, np.array([*pick[:2], carry]), grasp, CLOSED, 0),
                 (np.array([*pick[:2], carry]), np.array([*place[:2], carry]), release, CLOSED, 4),
                 (np.array([*place[:2], carry]), place, release, CLOSED, 4), (place, place, release, OPEN, 6),
                 (place, place + up, release, OPEN, 2)]
        for start, goal, jaw, gripper, extra in moves:
            self.move(start, goal, tilt, jaw, gripper, extra)
        error = self.cubes()[cube][:3] - [*target_xy, target_z]
        return None if np.linalg.norm(error[:2]) < self.size / 2 and abs(error[2]) < 0.004 else "misplaced"

    def episode(self) -> tuple[int, str, float, float]:
        """Cubes stacked, outcome, seconds and worst horizontal offset in millimetres."""
        self.steps = 0
        self.scatter()
        order = np.argsort(np.linalg.norm(self.cubes()[:, :2] - [PAN_AXIS_X, 0], axis=1))
        height, reason = 1, "ok"
        for cube in order[1:]:
            below = self.cubes()[order[height - 1]][:3]
            reason = self.transfer(cube, below[:2].copy(), below[2] + self.size) or "ok"
            if reason != "ok":
                break
            height += 1
        mujoco.mj_step(self.model, self.data, self.config["control"]["physics_hz"])
        stack = self.cubes()[order[:height], :3]
        standing = np.all(np.abs(np.diff(stack[:, 2]) - self.size) < 0.004)
        offset = 1000 * np.linalg.norm(np.diff(stack[:, :2], axis=0), axis=1).max() if height > 1 else np.nan
        return (height if standing else 1), (reason if standing else "toppled"), self.steps / self.config["control"]["hz"], offset


def _run(seed: int):
    return Oracle(seed).episode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_run, range(args.seed, args.seed + args.episodes)))
    heights = np.array([r[0] for r in results])
    full = [r for r in results if r[0] == 3]
    print(f"three-cube {np.mean(heights == 3):.1%}  two-cube {np.mean(heights >= 2):.1%}  outcomes {Counter(r[1] for r in results)}")
    if full:
        print(f"successes: median {np.median([r[2] for r in full]):.1f} s, offset median {np.median([r[3] for r in full]):.1f} mm, "
              f"95th {np.percentile([r[3] for r in full], 95):.1f} mm")


if __name__ == "__main__":
    main()
