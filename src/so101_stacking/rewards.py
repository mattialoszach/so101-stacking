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
    gamma: float = 0.99
    potential_scale: float = 10.0
    success_bonus: float = 20.0
    collapse_penalty: float = 5.0       # on top of the potential that a collapse gives back
    action_rate_cost: float = 0.001
    size: float = 0.025
    reach_scale: float = 0.08
    far_scale: float = 0.35             # metres; draws a held cube across the workspace with a constant pull
    align_scale: float = 0.02           # and then onto the cube below
    lower_scale: float = 0.03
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
    """(N, 3, 3) progress in [0, 0.9] of putting cube i onto cube j: reach, grasp, raise, align, lower."""
    delta = state.cube_pos[:, :, None] - state.cube_pos[:, None]
    reach = 1 - torch.tanh((state.cube_pos - state.pinch[:, None]).norm(dim=-1) / cfg.reach_scale)
    bottom = state.cube_pos[..., 2] - state.table_z - cfg.size / 2
    needed = state.cube_pos[..., 2] - state.table_z + cfg.size / 2            # top face of j
    raised = (bottom[:, :, None] / needed[:, None]).clamp(0, 1)
    apart = delta[..., :2].norm(dim=-1)
    near = 1 - torch.tanh(apart / cfg.align_scale)
    aligned = (0.5 * (1 - apart / cfg.far_scale).clamp(min=0) + 0.5 * near) * raised
    lowered = (1 - torch.tanh((delta[..., 2] - cfg.size).abs() / cfg.lower_scale)) * near * raised
    held = state.gripped.float()[:, :, None]
    return 0.2 * reach[:, :, None] + held * (0.2 + 0.1 * raised + 0.25 * aligned + 0.15 * lowered)


def potential(state: StackState, cfg: RewardConfig) -> torch.Tensor:
    """(N,) in [0, 2]: one unit per cube resting on the tower, partial credit for the next one."""
    stacked, placing = supported_on(state, cfg), _placing(state, cfg)
    base, middle, top = ORDERS.to(state.cube_pos.device).T
    first, second = stacked[:, middle, base], stacked[:, top, middle]
    value = torch.where(first, 1 + torch.where(second, 1.0, placing[:, top, middle]), placing[:, middle, base])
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

    def reset(self, state: StackState, mask: torch.Tensor) -> None:
        self.phi = torch.where(mask, potential(state, self.cfg), self.phi)
        self.height = torch.where(mask, tower_height(state, self.cfg), self.height)
        self.held = torch.where(mask, 0, self.held)

    def step(self, state: StackState, action_change: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        cfg = self.cfg
        phi, height = potential(state, cfg), tower_height(state, cfg)
        top = state.cube_pos[..., 2].amax(-1)
        clear = (state.pinch[:, 2] - top > cfg.clearance) | \
            ((state.cube_pos - state.pinch[:, None]).norm(dim=-1).amin(-1) > cfg.clearance)
        calm = (state.cube_speed < cfg.max_speed).all(-1) & ~state.gripped.any(-1)
        self.held = torch.where((height == 3) & clear & calm, self.held + 1, 0)
        success = self.held >= cfg.hold_steps
        # Regripping the top cube also lowers the released height, so a collapse needs an ungripped fall.
        collapse = (height < self.height) & ~state.gripped.any(-1)
        terms = {
            "progress": cfg.potential_scale * (phi - self.phi),
            "success": cfg.success_bonus * success,
            "collapse": -cfg.collapse_penalty * collapse,
            "action_rate": -cfg.action_rate_cost * action_change.square().sum(-1),
        }
        self.phi, self.height = phi, height
        return sum(terms.values()), success, terms | {"height": height}
