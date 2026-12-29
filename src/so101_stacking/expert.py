"""Scripted stacker that looks at the scene at every step and corrects itself.

Unlike oracle.py it keeps no plan. Its action depends only on the present state, so it can label any state a
learning policy gets into. It uses exact simulator state and the environment's own six actions.

    uv run python -m so101_stacking.expert --randomize measured
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .env import ACTIONS, JAW_CLOSED, JAW_OPEN, MOVE, EnvConfig, StackEnv
from .kinematics import PAN_AXIS_X
from .rewards import RewardConfig, supported_on

HOVER, OPEN, SHUT = 0.045, 0.45, -0.17
CARRY = 0.026                    # metres between a carried cube and the top of the tower until it is above it
NEAR, CLOSE_ENOUGH = 0.012, 0.004
GENTLE = 0.6                     # share of the usual step while the jaws or a carried cube are close to another cube


class Expert:
    def __init__(self, env: StackEnv):
        self.env, self.size = env, env.reward_cfg.size
        self._reach_table()

    def _reach_table(self) -> None:
        """Smallest tilt from which each radius and height can be reached, checked once on a grid."""
        arm, table = self.env.physics.arm, self.env.physics.table
        self.radii, self.heights = torch.linspace(0.08, 0.36, 57), torch.linspace(0.0, 0.16, 33)
        r, z = torch.meshgrid(self.radii, self.heights, indexing="ij")
        best = torch.full((r.numel(),), 0.7)
        start = torch.tensor([0.0, -0.9, 0.9, 1.1, np.pi / 2])
        for tilt in torch.arange(0.65, -0.01, -0.05):
            target = torch.stack([PAN_AXIS_X + r.flatten(), torch.zeros(r.numel()), table + z.flatten(),
                                  tilt.expand(r.numel()), torch.full((r.numel(),), np.pi / 2)], 1)
            q = arm.solve(target, start.expand(len(target), 5), 60)
            good = ((arm.pose(q) - target).abs() < torch.tensor([0.002, 0.002, 0.002, 0.03, 0.05])).all(1)
            best = torch.where(good, tilt, best)
        self.tilts = best.reshape(r.shape)

    def tilt_for(self, point: torch.Tensor) -> torch.Tensor:
        radius = (point[:, 0] - PAN_AXIS_X).hypot(point[:, 1])
        row = ((radius - 0.08) / 0.005).round().long().clamp(0, len(self.radii) - 1)
        column = ((point[:, 2] - self.env.physics.table) / 0.005).round().long().clamp(0, len(self.heights) - 1)
        return self.tilts[row, column]

    @torch.no_grad()
    def act(self) -> torch.Tensor:
        env, task, size = self.env, self.env.task, self.size
        n, rows, table = len(env.joints), torch.arange(len(env.joints)), env.physics.table
        base, middle, top = env.order.T
        stacked = supported_on(task, env.reward_cfg)
        first = stacked[rows, middle, base]
        second = first & stacked[rows, top, middle]
        cube, below = torch.where(first, top, middle), torch.where(first, middle, base)
        finished = second | (first & (env.reward_cfg.goal_height == 2))
        here, target = task.cube_pos[rows, cube], task.cube_pos[rows, below] + torch.tensor([0, 0, size])
        held = task.gripped[rows, cube]
        wrong = task.gripped.any(1) & ~held
        true = env.physics.arm.pose(env.joints[:, :5])
        asked = env.physics.arm.pose(env.goal[:, :5] - env.slack - env.bias)
        pinch, closing = true[:, :3], env.goal[:, 5] < 0.2

        # ---- fetch the cube ----
        rotation = task.cube_rot[rows, cube]
        side = (rotation[:, 2].abs().argmax(1) + 1) % 3
        edge = torch.take_along_dim(rotation, side[:, None, None], 2)[..., 0]
        radial = torch.atan2(here[:, 1], here[:, 0] - PAN_AXIS_X) + np.pi / 2
        yaw = radial + torch.remainder(torch.atan2(edge[:, 1], edge[:, 0]) - radial + np.pi / 4, np.pi / 2) - np.pi / 4
        off = (pinch - here)[:, :2].norm(dim=1)
        turn = (true[:, 4] - yaw).abs()
        lift = torch.tensor([0, 0, HOVER])
        inward = (target - here) * torch.tensor([1.0, 1.0, 0.0])
        inward = inward * (0.03 / inward.norm(dim=1, keepdim=True).clamp(min=0.03))
        high = torch.cat([(here + inward)[:, :2], target[:, 2:] + 0.02], 1)          # where the lifted cube passes
        tilt = torch.stack([self.tilt_for(p) for p in (here, here + lift, high, target, target + lift / 2)]).amax(0)
        safe = task.cube_pos[..., 2].amax(1) + HOVER
        aim = torch.cat([here, tilt[:, None], yaw[:, None]], 1)
        low = here[:, 2].clamp(min=table + 0.010)
        above = torch.where(off > 0.03, safe, here[:, 2] + HOVER)
        ready = (off < NEAR) & (turn < 0.2)
        aim[:, 2] = torch.where(ready, low, above)
        climb = (off > 0.03) & (pinch[:, 2] < safe - 0.012)                  # first straight up, then sideways
        aim[:, :2] = torch.where(climb[:, None], pinch[:, :2], aim[:, :2])
        slack = torch.where(closing, 0.012, CLOSE_ENOUGH)                    # closing jaws may shift the cube a little
        grab = (off < slack) & ((pinch[:, 2] - low).abs() < slack) & (turn < 0.25)
        jaw = torch.where(grab, SHUT, OPEN)

        # ---- bring it to the tower ----
        gap = target - here
        aside = gap[:, :2].norm(dim=1)
        radial = torch.atan2(target[:, 1], target[:, 0] - PAN_AXIS_X) + np.pi / 2
        rise = here[:, 2] < target[:, 2] + CARRY - 0.010
        want = target.clone()
        want[:, 2] += torch.where(aside > CLOSE_ENOUGH, CARRY, -0.001)
        want[:, :2] = torch.where((rise & (aside > 0.02) & (aside < 0.06))[:, None], here[:, :2], want[:, :2])
        # Keep the cube level: turn the gripper by however much the held cube leans outwards.
        up_axis = rotation[:, 2].abs().argmax(1)
        up = torch.take_along_dim(rotation, up_axis[:, None, None], 2)[..., 0]
        up = up * up[:, 2:].sign()
        heading = torch.atan2(pinch[:, 1], pinch[:, 0] - PAN_AXIS_X)
        lean = torch.atan2(up[:, 0] * heading.cos() + up[:, 1] * heading.sin(), up[:, 2])
        carry = torch.cat([pinch + want - here, (true[:, 3] + lean)[:, None], radial[:, None]], 1)
        soon = pinch + (carry[:, :3] - pinch).clamp(-0.03, 0.03)
        carry[:, 3] = torch.maximum(carry[:, 3], self.tilt_for(soon))         # level only as far as the arm can reach
        placed = (aside < 0.006) & (gap[:, 2].abs() < 0.003)
        aim = torch.where(held[:, None], carry, aim)
        jaw = torch.where(held, torch.where(placed, OPEN, SHUT), jaw)

        # ---- let go of the wrong cube, or back away when done ----
        leave = finished | wrong
        away = true.clone()
        away[:, 2] += torch.where(finished & (env.goal[:, 5] > 0.3), 0.03, 0.0)
        aim = torch.where(leave[:, None], away, aim)
        jaw = torch.where(leave, OPEN, jaw)

        # Servos sag under load, so once nearly there steer by where the gripper is, not by where it was sent.
        sag = (asked - true).clamp(-0.008, 0.008)
        move = aim - asked
        move[:, 4] = torch.remainder(move[:, 4] + np.pi, 2 * np.pi) - np.pi
        near = move[:, :3].norm(dim=1, keepdim=True) < 0.015
        # Close means: around the cube to be fetched, or a carried cube over the tower.
        close = torch.where(held, (aside < 0.03) & (gap[:, 2] < 0.004), (off < 0.03) & (pinch[:, 2] < here[:, 2] + 0.035)) | finished
        step = move[:, :3].norm(dim=1, keepdim=True).clamp(min=1e-6)
        slower = (GENTLE * MOVE[0] * env.cfg.speed / step).clamp(max=1)
        move = torch.where(close[:, None], move * slower, move)               # all of it, so that the tilt does not run ahead
        action = torch.empty(n, ACTIONS)
        action[:, :5] = (move + 0.5 * sag * near) / MOVE
        if env.cfg.smooth:                                                   # ask for what is still missing, or it would overshoot
            action[:, :5] -= env.cfg.smooth * env.action[:, :5]
        action[:, :5] /= env.cfg.speed
        action[:, 5] = 2 * (jaw - JAW_CLOSED) / (JAW_OPEN - JAW_CLOSED) - 1
        return action.clamp(-1, 1)


def score(env: StackEnv, act) -> dict:
    """One episode per world from the environment's present start states."""
    n = env.cfg.worlds
    running, facts = torch.ones(n, dtype=torch.bool), {k: torch.zeros(n, dtype=torch.bool) for k in ("two", "three", "success", "lost")}
    seconds = torch.full((n,), torch.nan)
    for _ in range(env.horizon):
        _, _, ended, cut, info = env.step(act())
        facts["two"] |= running & (info["height"] >= 2)
        facts["three"] |= running & (info["height"] == 3)
        for name in ("success", "lost"):
            facts[name] |= running & info[name]
        seconds = torch.where(running & info["success"], info["steps"] / 15, seconds)
        running &= ~(ended | cut)
    return {name: round(float(v.float().mean()), 3) for name, v in facts.items()} | {"seconds": round(float(seconds.nanmedian()), 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--randomize", nargs="+", default=["none", "measured", "wide"])
    parser.add_argument("--scenes", type=int, default=1024)
    parser.add_argument("--seconds", type=float, default=25)
    parser.add_argument("--goal", type=int, default=3)
    args = parser.parse_args()
    for preset in args.randomize:
        cfg = EnvConfig(worlds=args.scenes, bank=args.scenes, seconds=args.seconds, randomize=preset)
        env = StackEnv(cfg, RewardConfig(goal_height=args.goal), seed=2000)
        print(preset, score(env, Expert(env).act), flush=True)


if __name__ == "__main__":
    main()
