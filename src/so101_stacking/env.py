"""Thousands of stacking worlds stepped together on CPU threads.

Actions are small moves of the pinch pose plus a jaw target, each in [-1, 1]:
(dx, dy, dz, dtilt, dyaw, jaw). The policy never sees a cube's index when cubes are rule-sorted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch
from mujoco import rollout

from .kinematics import PAN_AXIS_X, BatchArm
from .rewards import ORDERS, RewardConfig, StackReward, StackState, supported_on, tower_height
from .twin.scene import CUBES, HOME, build_spec, fill_delay, load_config

STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS
QPOS, QVEL = 1, 28                         # where qpos and qvel start in a state row (time comes first)
JAW_CLOSED, JAW_OPEN = -0.17, 0.55
MOVE = torch.tensor([0.015, 0.015, 0.015, 0.08, 0.12])       # metres and radians per control step at full action
KINDS = ("scatter", "held", "pair", "held_pair")
ACTIONS = 6


@dataclass(frozen=True)
class EnvConfig:
    worlds: int = 2048
    threads: int = 16
    goal_height: int = 3
    seconds: float = 20.0
    cube_order: str = "rule"               # rule, fixed or random
    play_scale: float = 0.0                # 1 simulates the measured joint play
    starts: dict = field(default_factory=lambda: {"scatter": 1.0})
    bank: int = 4096                       # settled start states kept per kind


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


class Physics:
    """Raw batched stepping: joint goals in, state rows and jaw contacts out."""

    def __init__(self, threads: int, config: dict | None = None):
        self.config = config or load_config()
        spec = build_spec(self.config)
        for cube in CUBES:
            for jaw in ("gripper", "moving_jaw_so101_v1"):
                sensor = spec.add_sensor(name=f"{cube}_{jaw}", type=mujoco.mjtSensor.mjSENS_CONTACT,
                                         objtype=mujoco.mjtObj.mjOBJ_BODY, objname=cube,
                                         reftype=mujoco.mjtObj.mjOBJ_BODY, refname=jaw)
                sensor.intprm[:3] = [1, 0, 1]                    # report only whether they touch
        self.model = spec.compile()
        self.size = mujoco.mj_stateSize(self.model, STATE)
        self.substeps = self.config["control"]["physics_hz"] // self.config["control"]["hz"]
        self.pool = rollout.Rollout(nthread=threads)
        self.data = [mujoco.MjData(self.model) for _ in range(threads)]
        self.table = float(self.model.geom("table").pos[2])
        self.arm = BatchArm(self.model)
        play = self.config["servo"]["play_deg"]
        names = [self.model.joint(j).name for j in range(5)]
        self.play = torch.tensor([play[name] for name in names]).deg2rad().float()

    def rows(self, qpos: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
        """State rows at rest, with `ctrl` as the command that is already in the servo delay line."""
        out, data = np.empty((len(qpos), self.size)), mujoco.MjData(self.model)
        for row, position, command in zip(out, qpos, ctrl, strict=True):
            mujoco.mj_resetData(self.model, data)
            data.qpos[:], data.ctrl[:] = position, command
            fill_delay(self.model, data)
            mujoco.mj_getState(self.model, data, row, STATE)
        return out

    def step(self, state: np.ndarray, ctrl: np.ndarray, count: int = 1) -> tuple[np.ndarray, np.ndarray]:
        steps = self.substeps * count
        control = np.repeat(np.asarray(ctrl, float)[:, None], steps, 1)
        states, sensors = self.pool.rollout(self.model, self.data, state, control)
        return states[:, -1].copy(), sensors[:, -1].copy()

    def view(self, state: np.ndarray, contact: np.ndarray) -> tuple[StackState, torch.Tensor]:
        """Task state for the reward, and the six joint angles."""
        row = torch.as_tensor(state, dtype=torch.float32)
        joints = row[:, QPOS:QPOS + 6]
        cubes = row[:, QPOS + 6:QPOS + 27].reshape(-1, 3, 7)
        speed = row[:, QVEL + 6:QVEL + 24].reshape(-1, 3, 6)[..., :3].norm(dim=-1)
        touching = torch.as_tensor(contact).reshape(-1, 3, 2) > 0
        pinch = self.arm.forward(joints[:, :5])[0]
        return StackState(cubes[..., :3], quat_to_mat(cubes[..., 3:]), speed, pinch, touching.all(-1), self.table), joints


class Starts:
    """Settled start states of every kind. They are simulator states, not demonstrations."""

    def __init__(self, physics: Physics, kinds, count: int, seed: int):
        self.states, self.goals = {}, {}
        for number, kind in enumerate(KINDS):
            if kind in kinds:
                self.states[kind], self.goals[kind] = self._make(physics, kind, count, np.random.default_rng([seed, number]))

    @staticmethod
    def _make(physics: Physics, kind: str, count: int, rng) -> tuple[np.ndarray, torch.Tensor]:
        size, table, area = physics.config["cube"]["size_m"], physics.table, physics.config["workspace"]
        (x0, x1), (y0, y1) = area["x"], area["y"]
        reward = RewardConfig()
        kept, goals, total = [], [], 0
        for _ in range(20):
            n = 2 * count
            xy = np.empty((n, 3, 2))
            todo = np.arange(n)
            while len(todo):
                xy[todo] = rng.uniform([x0, y0], [x1, y1], (len(todo), 3, 2))
                pairs = xy[todo][:, [0, 0, 1]] - xy[todo][:, [1, 2, 2]]
                todo = todo[np.linalg.norm(pairs, axis=-1).min(1) < 0.055]
            z = np.full((n, 3), table + size / 2)
            yaw = rng.uniform(-np.pi, np.pi, (n, 3))
            if "pair" in kind:
                xy[:, 1] = xy[:, 0] + rng.uniform(-0.004, 0.004, (n, 2))
                z[:, 1] += size + 0.0003
            # Arm above the cubes, or holding cube 2.
            held = kind.startswith("held")
            target = np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), table + rng.uniform(0.09, 0.15, n),
                                      rng.uniform(0, 0.45, n), np.zeros(n)])
            if held:
                target[:, 2] = table + rng.uniform(0.02 + (0.05 if "pair" in kind else 0), 0.12, n)
            heading = np.arctan2(target[:, 1], target[:, 0] - PAN_AXIS_X)
            target[:, 4] = heading + np.pi / 2 + rng.uniform(-0.3, 0.3, n)
            goal = physics.arm.solve(torch.as_tensor(target).float(), torch.as_tensor(HOME[:5]).float().expand(n, 5), 60)
            reached = physics.arm.pose(goal)
            good = (reached[:, :3] - torch.as_tensor(target[:, :3])).norm(dim=1).numpy() < 0.002
            if held:
                xy[:, 2], z[:, 2] = reached[:, :2].numpy(), reached[:, 2].numpy()
                yaw[:, 2] = reached[:, 4].numpy()
            jaw = np.full(n, 0.125) if held else rng.uniform(0.1, JAW_OPEN, n)
            order = rng.permuted(np.tile(np.arange(3), (n, 1)), axis=1)      # which physical cube plays which part
            cubes = np.zeros((n, 3, 7))
            cubes[..., :2], cubes[..., 2] = xy, z
            cubes[..., 3], cubes[..., 6] = np.cos(yaw / 2), np.sin(yaw / 2)
            cubes = np.take_along_axis(cubes, order[:, :, None], 1)
            qpos = np.column_stack([goal.numpy(), jaw, cubes.reshape(n, -1)])
            command = np.column_stack([goal.numpy(), np.full(n, JAW_CLOSED) if held else jaw])
            state, contact = physics.step(physics.rows(qpos, command), command, 15)
            task, _ = physics.view(state, contact)
            height = tower_height(task, reward).numpy()
            good &= height == (2 if "pair" in kind else 1)
            good &= (task.gripped.sum(1).numpy() == held) & (task.cube_speed.amax(1).numpy() < 0.02)
            good &= (task.cube_rot[..., 2, :].abs().amax(-1).amin(1) > reward.min_upright).numpy()
            kept.append(state[good])
            goals.append(command[good])
            total += good.sum()
            if total >= count:
                return np.concatenate(kept)[:count], torch.as_tensor(np.concatenate(goals)[:count]).float()
        raise RuntimeError(f"only {total} of {count} usable '{kind}' starts")


def sort_cubes(task: StackState, old: torch.Tensor, cfg: RewardConfig) -> torch.Tensor:
    """(N, 3) cube indices as tower base, next cube, last cube.

    An existing tower fixes the order. Otherwise the base is the cube nearest a comfortable reach, next is
    the one nearest the gripper, and an earlier choice stays until another is clearly better.
    """
    orders = ORDERS.to(old.device)
    base, middle, top = orders.T
    stacked = supported_on(task, cfg)
    grounded = (task.cube_pos[..., 2] - task.table_z - cfg.size / 2).abs() < cfg.height_tolerance
    built = stacked[:, middle, base] & grounded[:, base]
    built = built.float() + (built & stacked[:, top, middle]).float()
    reach = (task.cube_pos[..., 0] - PAN_AXIS_X).hypot(task.cube_pos[..., 1])
    comfort = (reach - 0.19).abs() + 0.2 * (~grounded).float()               # a lifted cube is no base
    near = (task.cube_pos - task.pinch[:, None]).norm(dim=-1)
    cost = comfort[:, base] + near[:, middle] - 10 * built
    cost = cost - 0.03 * (orders[None] == old[:, None]).all(-1).float()
    return orders[cost.argmin(1)]


class StackEnv:
    def __init__(self, cfg: EnvConfig, reward: RewardConfig | None = None, seed: int = 0, physics: Physics | None = None):
        self.cfg, self.reward_cfg = cfg, reward or RewardConfig()
        self.physics = physics or Physics(cfg.threads)
        self.rng = np.random.default_rng(seed)
        self.kinds = [k for k in KINDS if cfg.starts.get(k, 0) > 0]
        self.weights = np.array([cfg.starts[k] for k in self.kinds]) / sum(cfg.starts[k] for k in self.kinds)
        self.starts = Starts(self.physics, self.kinds, cfg.bank, seed)
        hz = self.physics.config["control"]["hz"]
        self.horizon = int(cfg.seconds * hz)
        self.joint_step = self.physics.config["control"]["joint_speed"] / hz
        self.reward = StackReward(cfg.worlds, self.reward_cfg)
        n = cfg.worlds
        self.state, self.contact = np.zeros((n, self.physics.size)), np.zeros((n, 6))
        self.goal, self.slack = torch.zeros(n, 6), torch.zeros(n, 5)
        self.action = torch.zeros(n, ACTIONS)
        self.order = torch.arange(3).repeat(n, 1)
        self.clock = torch.zeros(n, dtype=torch.long)
        self.kind = torch.zeros(n, dtype=torch.long)
        self.reset()

    # ---- resets ----
    def reset(self) -> dict[str, torch.Tensor]:
        self._restart(torch.ones(self.cfg.worlds, dtype=torch.bool))
        return self.observe()

    def _restart(self, mask: torch.Tensor, rows: np.ndarray | None = None) -> None:
        """New episodes where `mask` is set; `rows` picks exact starts (used by evaluation)."""
        index = torch.nonzero(mask)[:, 0]
        if not len(index):
            return
        kinds = self.rng.choice(len(self.kinds), len(index), p=self.weights)
        rows = self.rng.integers(self.cfg.bank, size=len(index)) if rows is None else rows
        for number, kind in enumerate(self.kinds):
            chosen = kinds == number
            at = index[torch.as_tensor(chosen)]
            self.state[at.numpy()] = self.starts.states[kind][rows[chosen]]
            self.goal[at] = self.starts.goals[kind][rows[chosen]]
            self.kind[at] = KINDS.index(kind)
            self.contact[at.numpy()] = 0
        half = self.physics.play * self.cfg.play_scale / 2
        self.slack[index] = (2 * torch.as_tensor(self.rng.random((len(index), 5))).float() - 1) * half
        self.action[index], self.clock[index] = 0, 0
        if self.cfg.cube_order == "random":
            shuffled = np.argsort(self.rng.random((len(index), 3)), 1)
            self.order[index] = torch.as_tensor(shuffled)
        self._refresh()
        self.reward.reset(self.task, mask)

    def _refresh(self) -> None:
        self.task, self.joints = self.physics.view(self.state, self.contact)
        if self.cfg.cube_order == "rule":
            self.order = sort_cubes(self.task, self.order, self.reward_cfg)

    # ---- one control step ----
    def step(self, action: torch.Tensor):
        """Returns observation, reward, terminated, truncated and a dict with episode facts."""
        action = action.clamp(-1, 1)
        old = self.goal.clone()
        target = self.physics.arm.pose(old[:, :5]) + action[:, :5] * MOVE
        target[:, 0].clamp_(0.10, 0.36)
        target[:, 1].clamp_(-0.20, 0.20)
        target[:, 2].clamp_(self.physics.table + 0.008, self.physics.table + 0.20)
        target[:, 3].clamp_(-0.1, 0.7)
        move = self.physics.arm.solve(target, old[:, :5]) - old[:, :5]
        move = move * (self.joint_step / move.abs().amax(1, keepdim=True).clamp(min=1e-6)).clamp(max=1)
        self.goal[:, :5] = old[:, :5] + move
        self.goal[:, 5] = JAW_CLOSED + (action[:, 5] + 1) / 2 * (JAW_OPEN - JAW_CLOSED)
        # Play: a joint's link stays behind until the motor has crossed the gap. Encoders sit on the motor side.
        half = self.physics.play * self.cfg.play_scale / 2
        self.slack = torch.minimum(torch.maximum(self.slack + move, -half), half)
        command = self.goal.clone()
        command[:, :5] -= self.slack
        self.state, self.contact = self.physics.step(self.state, command.numpy())
        self._refresh()
        self.clock += 1

        change, self.action = action - self.action, action
        reward, success, terms = self.reward.step(self.task, change)
        if self.cfg.goal_height == 2:
            raise_two = self._two_done(terms["height"])
            success, reward = raise_two, reward + self.reward_cfg.success_bonus * raise_two
        cubes = self.task.cube_pos
        lost = ((cubes[..., 0] < 0.08) | (cubes[..., 0] > 0.42) | (cubes[..., 1].abs() > 0.25)).any(1)
        lost |= ~torch.isfinite(torch.as_tensor(self.state)).all(1)
        reward = torch.where(lost, reward - self.reward_cfg.collapse_penalty, reward)
        terminated, truncated = success | lost, self.clock >= self.horizon
        info = {"success": success, "lost": lost, "height": terms["height"], "steps": self.clock.clone(), "kind": self.kind.clone(),
                "lifted": (self.task.gripped & (cubes[..., 2] > self.physics.table + 0.04)).any(1), "terms": terms}
        done = terminated | truncated
        if done.any():
            info["final"] = self.observe()
            self._restart(done)
        return self.observe(), reward, terminated, truncated & ~terminated, info

    def _two_done(self, height: torch.Tensor) -> torch.Tensor:
        """Two released cubes, jaws clear, everything still for one second (the short task of stage 1a)."""
        away = (self.task.cube_pos - self.task.pinch[:, None]).norm(dim=-1).amin(1) > self.reward_cfg.clearance
        calm = (self.task.cube_speed < self.reward_cfg.max_speed).all(1) & ~self.task.gripped.any(1)
        self.reward.held = torch.where((height >= 2) & away & calm, self.reward.held + 1, 0)
        return self.reward.held >= self.reward_cfg.hold_steps

    # ---- observations ----
    def observe(self) -> dict[str, torch.Tensor]:
        """`robot` can be read on the real arm, `cubes` is what cameras could show, `hidden` is for the critic only."""
        task, table = self.task, self.physics.table
        encoder = self.joints.clone()
        encoder[:, :5] += self.slack
        pose = self.physics.arm.pose(encoder[:, :5])
        centre = torch.tensor([0.235, 0.0, table + 0.05])
        robot = torch.cat([encoder, self.goal - encoder, (pose[:, :3] - centre) * 10, pose[:, 3:4],
                           torch.stack([(2 * pose[:, 4]).cos(), (2 * pose[:, 4]).sin()], 1), self.action], 1)
        rows = torch.arange(len(robot))[:, None]
        position, rotation = task.cube_pos[rows, self.order], task.cube_rot[rows, self.order]
        vertical = rotation[..., 2, :].abs()
        side = (vertical.argmax(-1) + 1) % 3
        edge = torch.take_along_dim(rotation, side[..., None, None], -1)[..., 0]
        angle = 4 * torch.atan2(edge[..., 1], edge[..., 0])
        jaw = 4 * pose[:, None, 4]
        relative = position - pose[:, None, :3]
        cubes = torch.cat([relative * 10, (position - centre) * 10, torch.stack(
            [angle.cos(), angle.sin(), (angle - jaw).cos(), (angle - jaw).sin(), vertical.amax(-1)], -1)], -1)
        hidden = torch.cat([task.gripped[rows, self.order].float(), task.cube_speed[rows, self.order].clamp(max=1),
                            self.reward.phi[:, None], self.reward.held[:, None] / self.reward_cfg.hold_steps,
                            1 - self.clock[:, None] / self.horizon], 1)
        return {"robot": robot, "cubes": cubes, "hidden": hidden}
