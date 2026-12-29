"""Permutation-invariant stacking reward.

The potential is a maximum over all six assignments (base, middle, top) of the three cubes, so no
cube identity, order or tower position is preferred. Shaping is `phi(s') - phi(s)`: progress that is
undone is paid back in full, so with discounting a grasp/drop or stack/unstack loop always earns less than
keeping the progress. The textbook form `gamma * phi(s') - phi(s)` was tried first. It makes every policy
that never succeeds equally good, and training then learned to sit still.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import torch

ORDERS = torch.tensor(list(permutations(range(3))))


@dataclass(frozen=True)
class RewardConfig:
    goal_height: int = 3                # 2 for the short task of stage 1a
    gamma: float = 0.99
    potential_scale: float = 10.0
    success_bonus: float = 5.0          # 20 drowned out the small early signals once easy starts succeeded
    collapse_penalty: float = 5.0       # on top of the potential that a collapse gives back
    action_rate_cost: float = 0.001
    disturb_cost: float = 0.0           # per m/s of every cube that moves without being held
    graze_cost: float = 0.0             # for carrying a cube beside another one below its top face
    finger_cost: float = 0.0            # for an empty gripper's fingertip that goes down past a cube's top with too little room
    finger_room: float = 0.004          # metres beside the cube that cost nothing
    finger_target: float = 0.0          # metres the rigid finger should keep beside the cube it goes for; 0 for no preference
    size: float = 0.025
    reach_scale: float = 0.08
    far_scale: float = 0.35             # metres; draws a held cube across the workspace with a constant pull
    align_scale: float = 0.02           # and then onto the cube below
    drop_scale: float = 0.20            # metres; constant pull downwards once above the target
    lower_scale: float = 0.015
    carry_clearance: float = 0.02       # carry this much above the target's top face until over it
    max_offset: float = 0.010           # resting cube centre against the one below; topples at 0.0125
    height_tolerance: float = 0.004
    min_upright: float = 0.97
    max_speed: float = 0.03
    clearance: float = 0.04             # pinch point to top cube before success counts
    hold_steps: int = 15                # one second at 15 Hz


@dataclass
class StackState:
    """Batched privileged state. `gripped` means both jaws press on that cube."""
    cube_pos: torch.Tensor       # (N, 3, 3)
    cube_rot: torch.Tensor       # (N, 3, 3, 3)
    cube_speed: torch.Tensor     # (N, 3)
    pinch: torch.Tensor          # (N, 3)
    gripped: torch.Tensor        # (N, 3) bool
    table_z: float
    tips: torch.Tensor | None = None     # (N, 2, 3) lowest points of the rigid and the moving finger


def supported_on(state: StackState, cfg: RewardConfig) -> torch.Tensor:
    """(N, 3, 3) bool: cube i rests squarely on cube j and is not held."""
    delta = state.cube_pos[:, :, None] - state.cube_pos[:, None]
    upright = state.cube_rot[..., 2, :].abs().amax(-1) > cfg.min_upright      # any face may point up
    level = (delta[..., 2] - cfg.size).abs() < cfg.height_tolerance
    centred = delta[..., :2].norm(dim=-1) < cfg.max_offset
    return level & centred & (upright & ~state.gripped)[:, :, None] & upright[:, None]


def _on_table(state: StackState, cfg: RewardConfig) -> torch.Tensor:
    return (state.cube_pos[..., 2] - state.table_z - cfg.size / 2).abs() < cfg.height_tolerance


def _placing(state: StackState, cfg: RewardConfig) -> torch.Tensor:
    """(N, 3, 3) progress in [0, 0.9] of putting cube i onto cube j: reach, grasp, raise, align, lower level.

    Every distance has a constant-pull part and a fine part. With only the fine part, policies stopped
    wherever it faded: first holding a cube 21 cm to the side, then 18 cm above the target.
    """
    delta = state.cube_pos[:, :, None] - state.cube_pos[:, None]
    reach = 1 - torch.tanh((state.cube_pos - state.pinch[:, None]).norm(dim=-1) / cfg.reach_scale)
    # Lowest corner, not centre: tipping a cube on its edge against the table is not lifting.
    bottom = state.cube_pos[..., 2] - state.table_z - cfg.size / 2 * state.cube_rot[..., 2, :].abs().sum(-1)
    needed = state.cube_pos[..., 2] - state.table_z + cfg.size / 2            # top face of j
    apart = delta[..., :2].norm(dim=-1)
    near = 1 - torch.tanh(apart / cfg.align_scale)
    raised = (bottom[:, :, None] / (needed[:, None] + cfg.carry_clearance * (1 - near))).clamp(0, 1)
    aligned = (0.5 * (1 - apart / cfg.far_scale).clamp(min=0) + 0.5 * near) * raised
    gap = (delta[..., 2] - cfg.size).abs()
    lowered = (0.5 * (1 - gap / cfg.drop_scale).clamp(min=0) + 0.5 * (1 - torch.tanh(gap / cfg.lower_scale))) * near * raised
    level = ((state.cube_rot[..., 2, :].abs().amax(-1) - 0.7) / 0.3).clamp(0, 1)[:, :, None] * raised
    held = state.gripped.float()[:, :, None]
    return 0.15 * reach[:, :, None] + held * (0.15 + 0.2 * raised + 0.2 * aligned + 0.15 * lowered + 0.05 * level)


def _grazing(state: StackState, cfg: RewardConfig) -> torch.Tensor:
    """(N,) 0 to 1: how far a held cube is below the top of a neighbour that it is not yet lined up with."""
    delta = state.cube_pos[:, :, None] - state.cube_pos[:, None]
    apart = delta[..., :2].norm(dim=-1)
    beside = (apart > cfg.max_offset) & (apart < 2 * cfg.size)
    short = ((cfg.size + 0.008 - delta[..., 2]) / cfg.size).clamp(0, 1)
    return (short * beside * state.gripped[:, :, None]).amax((1, 2))


TIP_RADIUS, TIP_WINDOW = 0.0008, (-0.004, 0.012)     # metres; the window is the tip's height against the cube's top


def _cramped(state: StackState, before: torch.Tensor, cfg: RewardConfig) -> torch.Tensor:
    """(N,) what descending beside or onto a cube costs, charged per metre and not per second, so that haste does not pay.

    One pass costs up to 1 for a fingertip that just slides along a face, and up to 2 for one that lands on top.
    """
    tips = state.tips[:, :, None]                                                                # (N, 2, 1, 3)
    offset = tips - state.cube_pos[:, None]
    local = torch.einsum("ncji,ntcj->ntci", state.cube_rot, offset).abs() - cfg.size / 2
    vertical = state.cube_rot[..., 2, :].abs().argmax(-1)[:, None, :, None].expand(-1, 2, -1, 1)
    local = local.scatter(-1, vertical, -1.0)                                                    # only distances to the sides count
    apart = local.clamp(min=0).norm(dim=-1) + local.amax(-1).clamp(max=0) - TIP_RADIUS
    short = ((cfg.finger_room - apart) / cfg.finger_room).clamp(0, 2)
    if cfg.finger_target:                                                                        # too far is wrong as well, so that it always looks the same
        off = ((apart[:, 0] - cfg.finger_target).abs() / cfg.finger_target).clamp(max=2) * (apart[:, 0] < 0.015)
        short = torch.stack([short[:, 0] + off, short[:, 1]], 1)
    height = offset[..., 2] - cfg.size / 2
    passing = (height > TIP_WINDOW[0]) & (height < TIP_WINDOW[1])
    down = (before[..., 2] - state.tips[..., 2]).clamp(0, 0.02)[:, :, None] / (TIP_WINDOW[1] - TIP_WINDOW[0])
    return (short * passing * down).sum((1, 2)) * ~state.gripped.any(-1)


def _backed_away(state: StackState, cfg: RewardConfig) -> torch.Tensor:
    """(N,) 1 once the gripper is clear: well above the highest cube, or away from every cube."""
    above = state.pinch[:, 2] - state.cube_pos[..., 2].amax(-1)
    away = (state.cube_pos - state.pinch[:, None]).norm(dim=-1).amin(-1)
    return (torch.maximum(above, away) / cfg.clearance).clamp(0, 1)


def potential(state: StackState, cfg: RewardConfig) -> torch.Tensor:
    """(N,) one unit per cube resting on the tower, partial credit for the next one or for backing away at the end."""
    stacked, placing = supported_on(state, cfg), _placing(state, cfg)
    base, middle, top = ORDERS.to(state.cube_pos.device).T
    first, second = stacked[:, middle, base], stacked[:, top, middle]
    done = 1 + 0.5 * _backed_away(state, cfg)[:, None]
    after = done if cfg.goal_height == 2 else 1 + torch.where(second, done, placing[:, top, middle])
    value = torch.where(first, after, placing[:, middle, base])
    return (value * _on_table(state, cfg)[:, base]).amax(-1)


def tower_height(state: StackState, cfg: RewardConfig) -> torch.Tensor:
    """(N,) 1, 2 or 3 cubes in the tallest released stack."""
    stacked = supported_on(state, cfg)
    base, middle, top = ORDERS.to(state.cube_pos.device).T
    first = stacked[:, middle, base] & _on_table(state, cfg)[:, base]
    return 1 + (first.long() + (first & stacked[:, top, middle]).long()).amax(-1)


class StackReward:
    """Holds the per-world memory: previous potential, previous height and the stability counter."""

    def __init__(self, worlds: int, cfg: RewardConfig = RewardConfig(), device="cpu"):
        self.cfg = cfg
        self.phi = torch.zeros(worlds, device=device)
        self.height = torch.ones(worlds, dtype=torch.long, device=device)
        self.held = torch.zeros(worlds, dtype=torch.long, device=device)
        self.tips = torch.zeros(worlds, 2, 3, device=device)

    def reset(self, state: StackState, mask: torch.Tensor) -> None:
        self.phi = torch.where(mask, potential(state, self.cfg), self.phi)
        self.height = torch.where(mask, tower_height(state, self.cfg), self.height)
        self.held = torch.where(mask, 0, self.held)
        if state.tips is not None:
            self.tips = torch.where(mask[:, None, None], state.tips, self.tips)

    def step(self, state: StackState, action_change: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        cfg = self.cfg
        phi, height = potential(state, cfg), tower_height(state, cfg)
        clear = _backed_away(state, cfg) >= 1
        calm = (state.cube_speed < cfg.max_speed).all(-1) & ~state.gripped.any(-1)
        self.held = torch.where((height >= cfg.goal_height) & clear & calm, self.held + 1, 0)
        success = self.held >= cfg.hold_steps
        # Regripping the top cube also lowers the released height, so a collapse needs an ungripped fall.
        collapse = (height < self.height) & ~state.gripped.any(-1)
        terms = {
            "progress": cfg.potential_scale * (phi - self.phi),
            "success": cfg.success_bonus * success,
            "collapse": -cfg.collapse_penalty * collapse,
            "disturb": -cfg.disturb_cost * (state.cube_speed.clamp(max=0.5) * ~state.gripped).sum(-1),
            "graze": -cfg.graze_cost * _grazing(state, cfg),
            "action_rate": -cfg.action_rate_cost * action_change.square().sum(-1),
        }
        if cfg.finger_cost:
            terms["finger"] = -cfg.finger_cost * _cramped(state, self.tips, cfg)
            self.tips = state.tips
        self.phi, self.height = phi, height
        return sum(terms.values()), success, terms | {"height": height}
