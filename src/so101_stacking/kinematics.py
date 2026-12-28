"""Task-space control of the five arm joints: pinch position, approach tilt and jaw yaw.

Five joints cannot hold an arbitrary orientation. The approach axis always lies in the vertical
plane through the pan axis, so the reachable set is exactly (x, y, z, tilt, yaw).
"""
from __future__ import annotations

from itertools import pairwise

import mujoco
import numpy as np

PAN_AXIS_X = 0.0388


def target_axes(position: np.ndarray, tilt: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """Approach direction (tilt from straight down, leaning outwards) and jaw closing direction."""
    heading = np.arctan2(position[1], position[0] - PAN_AXIS_X)
    approach = np.array([np.sin(tilt) * np.cos(heading), np.sin(tilt) * np.sin(heading), -np.cos(tilt)])
    closing = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    closing -= approach * (closing @ approach)
    return approach, closing / np.linalg.norm(closing)


class ArmIK:
    def __init__(self, model: mujoco.MjModel):
        self.model, self.data = model, mujoco.MjData(model)
        self.site, self.body = model.site("pinch").id, model.body("gripper").id
        self.low, self.high = model.jnt_range[:5].T
        self.jacp, self.jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def solve(self, position, tilt, yaw, start, iterations: int = 100) -> tuple[np.ndarray, bool]:
        q = np.array(start[:5], float)
        approach, closing = target_axes(position, tilt, yaw)
        for _ in range(iterations):
            self.data.qpos[:5] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            rotation = self.data.xmat[self.body].reshape(3, 3)
            error = position - self.data.site_xpos[self.site]
            turn = np.cross(-rotation[:, 2], approach)
            turn += approach * (np.cross(rotation[:, 0], closing) @ approach)
            if np.linalg.norm(error) < 3e-4 and np.linalg.norm(turn) < 0.01:
                return q, True
            mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.site)
            jacobian = np.vstack([self.jacp[:, :5], 0.1 * self.jacr[:, :5]])
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-5 * np.eye(6), np.r_[error, 0.1 * turn])
            q = np.clip(q + np.clip(step, -0.2, 0.2), self.low, self.high)
        return q, False


class BatchArm:
    """The same five-joint kinematics for thousands of worlds at once, in torch."""

    def __init__(self, model: mujoco.MjModel):
        import torch

        self.torch = torch
        joints = range(5)
        body = [int(model.jnt_bodyid[j]) for j in joints]
        site = model.site("pinch").id
        if model.site_bodyid[site] != body[-1] or any(model.body_parentid[b] != a for a, b in pairwise(body)):
            raise ValueError("expected a serial chain that ends at the pinch site")

        def tensor(x):
            return torch.as_tensor(np.array(x), dtype=torch.float32)
        rotations = np.zeros((5, 9))
        for row, b in zip(rotations, body, strict=True):
            mujoco.mju_quat2Mat(row, model.body_quat[b])
        self.offset, self.turn = tensor(model.body_pos[body]), tensor(rotations.reshape(5, 3, 3))
        self.anchor, self.axis = tensor(model.jnt_pos[:5]), tensor(model.jnt_axis[:5])
        self.pinch = tensor(model.site_pos[site])
        self.low, self.high = tensor(model.jnt_range[:5]).T
        x, y, z = self.axis.T
        zero = torch.zeros_like(x)
        self.cross = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(5, 3, 3)

    def forward(self, q):
        """Pinch position (N,3), gripper rotation (N,3,3), joint anchors and axes (N,5,3)."""
        torch = self.torch
        position, rotation = torch.zeros(len(q), 3), torch.eye(3).expand(len(q), 3, 3)
        anchors, axes = [], []
        for j in range(5):
            position = position + rotation @ self.offset[j]
            rotation = rotation @ self.turn[j]
            anchor = position + rotation @ self.anchor[j]
            anchors.append(anchor)
            axes.append(rotation @ self.axis[j])
            angle = q[:, j, None, None]
            spin = torch.eye(3) + torch.sin(angle) * self.cross[j] + (1 - torch.cos(angle)) * (self.cross[j] @ self.cross[j])
            rotation = rotation @ spin
            position = anchor - rotation @ self.anchor[j]
        return position + rotation @ self.pinch, rotation, torch.stack(anchors, 1), torch.stack(axes, 1)

    def _pose(self, position, rotation):
        torch = self.torch
        heading = torch.atan2(position[:, 1], position[:, 0] - PAN_AXIS_X)
        outward = torch.stack([heading.cos(), heading.sin(), torch.zeros_like(heading)], 1)
        approach, closing = -rotation[:, :, 2], rotation[:, :, 0]
        tilt = torch.atan2((approach * outward).sum(1), -approach[:, 2])
        return torch.cat([position, tilt[:, None], torch.atan2(closing[:, 1], closing[:, 0])[:, None]], 1), outward

    def pose(self, q):
        """(N,5): pinch x, y, z, tilt and jaw yaw, the coordinates that actions move in."""
        return self._pose(*self.forward(q)[:2])[0]

    def solve(self, target, q, iterations: int = 4):
        """Joint angles for (N,5) poses, starting at `q`. Out-of-reach targets give the nearest pose found.

        Newton steps on the same five numbers that pose() returns, so asking for the present pose moves nothing.
        """
        torch = self.torch
        weight = torch.tensor([1, 1, 1, 0.1, 0.1])
        up = torch.tensor([0.0, 0.0, 1.0])
        for _ in range(iterations):
            position, rotation, anchors, axes = self.forward(q)
            pose, outward = self._pose(position, rotation)
            error = target - pose
            error[:, 4] = torch.remainder(error[:, 4] + np.pi, 2 * np.pi) - np.pi
            linear = torch.linalg.cross(axes, position[:, None] - anchors)
            tilt = (axes * torch.linalg.cross(outward, up.expand_as(outward))[:, None]).sum(-1)
            closing = rotation[:, None, :, 0].expand_as(axes)
            swing = torch.linalg.cross(axes, closing)
            flat = closing[..., 0].square() + closing[..., 1].square()
            yaw = (closing[..., 0] * swing[..., 1] - closing[..., 1] * swing[..., 0]) / flat.clamp(min=1e-3)
            jacobian = torch.cat([linear, tilt[..., None], yaw[..., None]], 2).transpose(1, 2) * weight[:, None]
            square = jacobian.transpose(1, 2) @ jacobian + 1e-6 * torch.eye(5)
            step = torch.linalg.solve(square, jacobian.transpose(1, 2) @ (error * weight)[:, :, None])[:, :, 0]
            q = (q + step.clamp(-0.2, 0.2)).clamp(self.low, self.high)
        return q
