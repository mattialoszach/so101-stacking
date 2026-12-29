"""Thousands of stacking worlds stepped together on CPU threads.

Actions are small moves of the pinch pose plus a jaw target, each in [-1, 1]:
(dx, dy, dz, dtilt, dyaw, jaw). The policy never sees a cube's index when cubes are rule-sorted.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch
import yaml
from mujoco import rollout

from .kinematics import PAN_AXIS_X, BatchArm
from .rewards import ORDERS, RewardConfig, StackReward, StackState, supported_on, tower_height
from .twin.scene import CONFIG, CUBES, HOME, PINCH, build_spec, fill_delay, load_config

STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS
QPOS, QVEL = 1, 28                         # where qpos and qvel start in a state row (time comes first)
JAW_CLOSED, JAW_OPEN = -0.17, 0.55
MOVE = torch.tensor([0.015, 0.015, 0.015, 0.08, 0.12])       # metres and radians per control step at full action
# over: the held cube is just above its target, so that letting go gets practised early.
KINDS = ("scatter", "held", "pair", "held_pair", "over", "over_pair")
ACTIONS = 6


@dataclass(frozen=True)
class EnvConfig:
    worlds: int = 2048
    threads: int = 16
    seconds: float = 20.0
    cube_order: str = "rule"               # reach, rule (used until 29 December 2026), fixed or random
    speed: float = 1.0                     # share of MOVE that a full action asks for
    smooth: float = 0.0                    # share of the previous movement kept in each new one
    cube_error: float = 0.0                # metres; how wrong the observed place of a cube may be, fixed for an episode, until it is held
    randomize: str = "none"                # a preset in configs/randomization.yaml
    starts: dict = field(default_factory=lambda: {"scatter": 1.0})
    bank: int = 4096                       # settled start states kept per kind


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


LONGEST_DELAY = 0.05                      # seconds; sizes the servo delay line


def applied(action: torch.Tensor, before: torch.Tensor, speed: float, smooth: float) -> torch.Tensor:
    """The movement that is carried out, from what the policy asks for and the movement before. The jaw is left alone."""
    move = (1 - smooth) * speed * action[:, :5] + smooth * before[:, :5]
    return torch.cat([move, action[:, 5:]], 1)


def next_goal(arm: BatchArm, goal: torch.Tensor, action: torch.Tensor, table: float, joint_step: float) -> torch.Tensor:
    """The six joint goals after one action. Used by the simulator and by the real arm."""
    target = arm.pose(goal[:, :5]) + action[:, :5] * MOVE
    target[:, 0].clamp_(0.10, 0.36)
    target[:, 1].clamp_(-0.20, 0.20)
    target[:, 2].clamp_(table + 0.008, table + 0.20)
    target[:, 3].clamp_(-0.1, 0.7)
    move = arm.solve(target, goal[:, :5]) - goal[:, :5]
    move = move * (joint_step / move.abs().amax(1, keepdim=True).clamp(min=1e-6)).clamp(max=1)
    jaw = JAW_CLOSED + (action[:, 5:] + 1) / 2 * (JAW_OPEN - JAW_CLOSED)
    return torch.cat([goal[:, :5] + move, jaw], 1)


def robot_reading(arm: BatchArm, encoder: torch.Tensor, goal: torch.Tensor, action: torch.Tensor, table: float) -> torch.Tensor:
    """What the arm knows about itself: encoders, distance to the goals, gripper pose and the last action."""
    pose = arm.pose(encoder[:, :5])
    centre = torch.tensor([0.235, 0.0, table + 0.05])
    return torch.cat([encoder, goal - encoder, (pose[:, :3] - centre) * 10, pose[:, 3:4],
                      torch.stack([(2 * pose[:, 4]).cos(), (2 * pose[:, 4]).sin()], 1), action], 1)


class Ranges:
    """One randomization preset. `draw` gives one value per robot around a nominal value."""

    def __init__(self, preset: str):
        presets = yaml.safe_load((CONFIG.parent / "randomization.yaml").read_text())
        self.values = presets[preset]

    def draw(self, rng, name: str, nominal, count: int) -> np.ndarray:
        nominal = np.asarray(nominal, float)
        rule = self.values.get(name)
        if rule is None:
            return np.broadcast_to(nominal, (count, *nominal.shape)).copy()
        (kind, (low, high)), = rule.items()
        drawn = rng.uniform(low, high, (count, *nominal.shape))
        return drawn if kind == "between" else nominal * drawn if kind == "scale" else nominal + drawn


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
        # Visual meshes play no part in the physics, and without them every robot can have its own model.
        for geom in list(spec.geoms):
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
                spec.delete(geom)
        for mesh in list(spec.meshes):
            spec.delete(mesh)
        for actuator in spec.actuators:
            actuator.nsample = int(np.ceil(LONGEST_DELAY / spec.option.timestep)) + 1
        self.model = spec.compile()
        self.size = mujoco.mj_stateSize(self.model, STATE)
        self.substeps = self.config["control"]["physics_hz"] // self.config["control"]["hz"]
        self.pool = rollout.Rollout(nthread=threads)
        self.data = [mujoco.MjData(self.model) for _ in range(threads)]
        self.table = float(self.model.geom("table").pos[2])
        self.arm = BatchArm(self.model)
        jaw, turn = self.model.body("moving_jaw_so101_v1"), np.empty(9)
        mujoco.mju_quat2Mat(turn, jaw.quat)
        self.jaw = [torch.as_tensor(np.array(x)).float() for x in (jaw.pos, turn.reshape(3, 3), self.model.geom("moving_jaw_sph_tip1").pos)]
        self.rigid_tip = torch.as_tensor(self.model.geom("fixed_jaw_sph_tip1").pos - PINCH).float()
        play = self.config["servo"]["play_deg"]
        names = [self.model.joint(j).name for j in range(5)]
        self.play = torch.tensor([play[name] for name in names]).deg2rad().float()

    def variants(self, ranges: Ranges, count: int, rng) -> list[mujoco.MjModel]:
        """One model per robot with its own servo, contact and cube properties."""
        m, cubes = self.model, [self.model.geom(name).id for name in CUBES]
        jaws = [i for i in range(m.ngeom) if m.geom(i).name.startswith(("fixed_jaw", "moving_jaw"))]
        table = m.geom("table").id
        kp, kv = (ranges.draw(rng, name, value, count) for name, value in
                  (("servo_kp", m.actuator_gainprm[:5, 0]), ("servo_kv", -m.actuator_biasprm[:5, 2])))
        friction = ranges.draw(rng, "servo_friction", m.dof_frictionloss[:6], count)
        delay = ranges.draw(rng, "servo_delay_s", m.actuator_delay[0], count)
        grip, torque = (ranges.draw(rng, name, value, count) for name, value in
                        (("gripper_kp", m.actuator_gainprm[5, 0]), ("gripper_torque", m.actuator_forcerange[5, 1])))
        mass, size = (ranges.draw(rng, name, value, count) for name, value in
                      (("cube_mass", m.body_mass[m.geom_bodyid[cubes]]), ("cube_size_m", 2 * m.geom_size[cubes, 0])))
        slip, hold = (ranges.draw(rng, name, value, count) for name, value in
                      (("cube_friction", m.geom_friction[cubes[0], 0]), ("jaw_friction", m.geom_friction[jaws[0], 0])))
        height = ranges.draw(rng, "table_m", m.geom_pos[table, 2], count)
        out = []
        for i in range(count):
            new = copy.copy(m)
            new.actuator_gainprm[:5, 0], new.actuator_biasprm[:5, 1], new.actuator_biasprm[:5, 2] = kp[i], -kp[i], -kv[i]
            new.actuator_gainprm[5, 0], new.actuator_biasprm[5, 1] = grip[i], -grip[i]
            new.actuator_forcerange[5] = -torque[i], torque[i]
            new.dof_frictionloss[:6], new.actuator_delay[:] = friction[i], delay[i]
            for c, geom in enumerate(cubes):
                body = m.geom_bodyid[geom]
                new.body_mass[body] = mass[i, c]
                new.body_inertia[body] = mass[i, c] * size[i, c] ** 2 / 6
                new.geom_size[geom] = new.geom_aabb[geom, 3:] = size[i, c] / 2
                new.geom_rbound[geom] = size[i, c] / 2 * 3**0.5
            new.geom_friction[[*cubes, table], 0], new.geom_friction[jaws, 0] = slip[i], hold[i]
            new.geom_pos[table, 2] = height[i]
            mujoco.mj_setConst(new, self.data[0])
            out.append(new)
        return out

    def rows(self, qpos: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
        """State rows at rest, with `ctrl` as the command that is already in the servo delay line."""
        out, data = np.empty((len(qpos), self.size)), mujoco.MjData(self.model)
        for row, position, command in zip(out, qpos, ctrl, strict=True):
            mujoco.mj_resetData(self.model, data)
            data.qpos[:], data.ctrl[:] = position, command
            fill_delay(self.model, data)
            mujoco.mj_getState(self.model, data, row, STATE)
        return out

    def step(self, state: np.ndarray, ctrl: np.ndarray, count: int = 1, models=None) -> tuple[np.ndarray, np.ndarray]:
        steps = self.substeps * count
        control = np.repeat(np.asarray(ctrl, float)[:, None], steps, 1)
        states, sensors = self.pool.rollout(models or self.model, self.data, state, control)
        self.path = states[:, :, QPOS:QVEL]                             # every moment of this step, for late camera frames
        return states[:, -1].copy(), sensors[:, -1].copy()

    def view(self, state: np.ndarray, contact: np.ndarray) -> tuple[StackState, torch.Tensor]:
        """Task state for the reward, and the six joint angles."""
        row = torch.as_tensor(state, dtype=torch.float32)
        joints = row[:, QPOS:QPOS + 6]
        cubes = row[:, QPOS + 6:QPOS + 27].reshape(-1, 3, 7)
        speed = row[:, QVEL + 6:QVEL + 24].reshape(-1, 3, 6)[..., :3].norm(dim=-1)
        touching = torch.as_tensor(contact).reshape(-1, 3, 2) > 0
        pinch, rotation = self.arm.forward(joints[:, :5])[:2]
        place = StackState(cubes[..., :3], quat_to_mat(cubes[..., 3:]), speed, pinch, touching.all(-1), self.table,
                           self.fingertips(pinch, rotation, joints[:, 5]))
        return place, joints

    def fingertips(self, pinch: torch.Tensor, rotation: torch.Tensor, jaw: torch.Tensor) -> torch.Tensor:
        """(N, 2, 3) ends of the rigid and the moving finger."""
        hinge, turn, (x, y, z) = *self.jaw[:2], self.jaw[2]
        swung = torch.stack([x * jaw.cos() - y * jaw.sin(), x * jaw.sin() + y * jaw.cos(), z.expand_as(jaw)], 1)       # about the hinge's z axis
        moving = hinge + swung @ turn.T - torch.as_tensor(PINCH).float()
        return pinch[:, None] + torch.stack([self.rigid_tip.expand_as(moving), moving], 1) @ rotation.transpose(1, 2)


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
            over = kind.startswith("over")
            held = kind.startswith("held") or over
            target = np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), table + rng.uniform(0.09, 0.15, n),
                                      rng.uniform(0, 0.45, n), np.zeros(n)])
            if held:
                target[:, 2] = table + rng.uniform(0.02 + (0.05 if "pair" in kind else 0), 0.12, n)
            if over:                                             # cube 2 goes onto the tower top, cube 0 or 1
                levels = 2 if "pair" in kind else 1
                target[:, :2] = xy[:, levels - 1] + rng.uniform(-0.004, 0.004, (n, 2))
                target[:, 2] = table + size * (levels + 0.5) + rng.uniform(0.001, 0.03, n)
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


def sort_by_reach(task: StackState, old: torch.Tensor, cfg: RewardConfig) -> torch.Tensor:
    """(N, 3) cube indices as tower base, next cube, last cube: simply from near to far.

    One number decides, so cameras can see the order, and it is unclear only when two cubes are equally far away.
    An existing tower and a cube in the gripper come first. `old` is -1 in new episodes; it wins within 5 mm.
    """
    orders = ORDERS.to(old.device)
    base, middle, top = orders.T
    stacked = supported_on(task, cfg)
    grounded = (task.cube_pos[..., 2] - task.table_z - cfg.size / 2).abs() < cfg.height_tolerance
    built = stacked[:, middle, base] & grounded[:, base]
    built = built.float() + (built & stacked[:, top, middle]).float()
    reach = (task.cube_pos[..., 0] - PAN_AXIS_X).hypot(task.cube_pos[..., 1])
    held = task.gripped.float()
    moving = torch.where(built > 0, held[:, top], held[:, middle])
    cost = 2 * reach[:, base] + reach[:, middle] - 10 * built - 5 * moving + 2 * (~grounded).float()[:, base]
    cost = cost - 0.005 * (orders[None] == old[:, None]).all(-1).float()
    return orders[cost.argmin(1)]


class StackEnv:
    def __init__(self, cfg: EnvConfig, reward: RewardConfig | None = None, seed: int = 0, physics: Physics | None = None):
        self.cfg, self.reward_cfg = cfg, reward or RewardConfig()
        self.physics = physics or Physics(cfg.threads)
        self.rng = np.random.default_rng(seed)
        self.ranges = Ranges(cfg.randomize)
        self.models = self.physics.variants(self.ranges, cfg.worlds, np.random.default_rng([seed, 99])) if cfg.randomize != "none" else None
        self.kinds = [k for k in KINDS if cfg.starts.get(k, 0) > 0]
        self.weights = np.array([cfg.starts[k] for k in self.kinds]) / sum(cfg.starts[k] for k in self.kinds)
        self.starts = Starts(self.physics, self.kinds, cfg.bank, seed)
        hz = self.physics.config["control"]["hz"]
        self.horizon = int(cfg.seconds * hz)
        self.joint_step = self.physics.config["control"]["joint_speed"] / hz
        self.reward = StackReward(cfg.worlds, self.reward_cfg)
        n = cfg.worlds
        self.state, self.contact = np.zeros((n, self.physics.size)), np.zeros((n, 6))
        # The controller's joint angles are the link's plus joint play (slack) plus a wrong zero (bias).
        self.goal, self.slack, self.bias, self.half_play = torch.zeros(n, 6), *(torch.zeros(n, 5) for _ in range(3))
        self.noise = np.deg2rad(self.ranges.values.get("encoder_noise_deg", 0.0))
        self.action = torch.zeros(n, ACTIONS)
        self.order = torch.arange(3).repeat(n, 1)
        self.misplaced = torch.zeros(n, 3, 3)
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
        if "play" in self.ranges.values:
            self.half_play[index] = torch.as_tensor(self.ranges.draw(self.rng, "play", self.physics.play.numpy(), len(index))).float() / 2
        self.slack[index] = (2 * torch.as_tensor(self.rng.random((len(index), 5))).float() - 1) * self.half_play[index]
        sigma = np.deg2rad(self.ranges.values.get("joint_zero_deg", 0.0))
        self.bias[index] = torch.as_tensor(self.rng.normal(size=(len(index), 5)) * sigma).float()
        self.goal[index, :5] += self.slack[index] + self.bias[index]
        self.action[index], self.clock[index] = 0, 0
        self.order[index] = -1                                           # a new scene owes nothing to the one before
        if self.cfg.cube_order == "fixed":
            self.order[index] = torch.arange(3)
        if self.cfg.cube_order == "random":
            shuffled = np.argsort(self.rng.random((len(index), 3)), 1)
            self.order[index] = torch.as_tensor(shuffled)
        if self.cfg.cube_error:
            far, way = (torch.as_tensor(self.rng.random((len(index), 3))).float() for _ in range(2))
            far, way = self.cfg.cube_error * far.sqrt(), 2 * np.pi * way
            self.misplaced[index] = torch.stack([far * way.cos(), far * way.sin(), torch.zeros_like(far)], -1)
        self._refresh()
        self.reward.reset(self.task, mask)

    def _refresh(self) -> None:
        self.task, self.joints = self.physics.view(self.state, self.contact)
        if self.cfg.cube_order == "rule":
            self.order = sort_cubes(self.task, self.order, self.reward_cfg)
        elif self.cfg.cube_order == "reach":
            self.order = sort_by_reach(self.task, self.order, self.reward_cfg)

    # ---- one control step ----
    def step(self, action: torch.Tensor):
        """Returns observation, reward, terminated, truncated and a dict with episode facts."""
        action = applied(action.clamp(-1, 1), self.action, self.cfg.speed, self.cfg.smooth)
        old = self.goal.clone()
        self.goal = next_goal(self.physics.arm, old, action, self.physics.table, self.joint_step)
        move = self.goal[:, :5] - old[:, :5]
        # Play: a joint's link stays behind until the motor has crossed the gap. Encoders sit on the motor side.
        self.slack = torch.minimum(torch.maximum(self.slack + move, -self.half_play), self.half_play)
        command = self.goal.clone()
        command[:, :5] -= self.slack + self.bias
        self.state, self.contact = self.physics.step(self.state, command.numpy(), models=self.models)
        self._refresh()
        self.clock += 1

        change, self.action = action - self.action, action
        reward, success, terms = self.reward.step(self.task, change)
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

    # ---- observations ----
    def observe(self) -> dict[str, torch.Tensor]:
        """`robot` can be read on the real arm, `cubes` is what cameras could show, `hidden` is for the critic only."""
        task, table = self.task, self.physics.table
        encoder = self.joints.clone()
        encoder[:, :5] += self.slack + self.bias
        if self.noise:
            encoder += torch.as_tensor(self.rng.normal(size=encoder.shape) * self.noise).float()
        robot = robot_reading(self.physics.arm, encoder, self.goal, self.action, table)
        centre = torch.tensor([0.235, 0.0, table + 0.05])
        rows = torch.arange(len(robot))[:, None]
        position, rotation = (task.cube_pos + self.misplaced * ~task.gripped[..., None])[rows, self.order], task.cube_rot[rows, self.order]
        vertical = rotation[..., 2, :].abs()
        side = (vertical.argmax(-1) + 1) % 3
        edge = torch.take_along_dim(rotation, side[..., None, None], -1)[..., 0]
        angle = 4 * torch.atan2(edge[..., 1], edge[..., 0])
        # Cameras see where the gripper really is; encoders only believe they do.
        true = self.physics.arm.pose(self.joints[:, :5])
        jaw = 4 * true[:, None, 4]
        relative = position - true[:, None, :3]
        cubes = torch.cat([relative * 10, (position - centre) * 10, torch.stack(
            [angle.cos(), angle.sin(), (angle - jaw).cos(), (angle - jaw).sin(), vertical.amax(-1)], -1)], -1)
        hidden = torch.cat([task.gripped[rows, self.order].float(), task.cube_speed[rows, self.order].clamp(max=1),
                            self.reward.phi[:, None], self.reward.held[:, None] / self.reward_cfg.hold_steps,
                            1 - self.clock[:, None] / self.horizon], 1)
        return {"robot": robot, "cubes": cubes, "hidden": hidden}
