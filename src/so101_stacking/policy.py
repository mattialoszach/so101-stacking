"""Actor and critic networks. The actor is only ever given observation groups that it lists."""
from __future__ import annotations

from itertools import pairwise

import torch
from torch import nn


class Normalizer(nn.Module):
    """Running mean and variance over the last dimension."""

    def __init__(self, size: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-2))

    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1])
        mean, var, n = x.mean(0), x.var(0, unbiased=False), len(x)
        total = self.count + n
        shift = mean - self.mean
        self.var.copy_((self.var * self.count + var * n + shift.square() * self.count * n / total) / total)
        self.mean.add_(shift * n / total)
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var + 1e-4).sqrt()).clamp(-8, 8)


def mlp(sizes: list[int], last: float) -> nn.Sequential:
    layers = []
    for a, b in pairwise(sizes):
        layers += [nn.Linear(a, b), nn.ELU()]
        nn.init.orthogonal_(layers[-2].weight, 2**0.5)
        nn.init.zeros_(layers[-2].bias)
    nn.init.orthogonal_(layers[-2].weight, last)
    return nn.Sequential(*layers[:-1])


class Trunk(nn.Module):
    """Robot vector and per-cube rows to one output. `pool` cannot depend on cube order, `flat` can."""

    def __init__(self, encoder: str, robot: int, cube: int, hidden: list[int], out: int, last: float):
        super().__init__()
        self.kind = encoder
        self.cube_norm = Normalizer(cube)
        self.robot_norm = Normalizer(robot)
        if encoder == "pool":
            self.each = nn.Sequential(mlp([robot + cube, 128, 128], 2**0.5), nn.ELU())
            self.head = mlp([robot + 128, *hidden, out], last)
        elif encoder == "flat":
            self.head = mlp([robot + 3 * cube, *hidden, out], last)
        else:
            raise ValueError(f"unknown encoder {encoder!r}")

    def update(self, robot, cubes) -> None:
        self.robot_norm.update(robot)
        self.cube_norm.update(cubes)

    def forward(self, robot, cubes):
        robot, cubes = self.robot_norm(robot), self.cube_norm(cubes)
        if self.kind == "flat":
            return self.head(torch.cat([robot, cubes.flatten(-2)], -1))
        rows = torch.cat([robot[..., None, :].expand(*cubes.shape[:-1], robot.shape[-1]), cubes], -1)
        return self.head(torch.cat([robot, self.each(rows).amax(-2)], -1))


class ActorCritic(nn.Module):
    def __init__(self, sizes: dict[str, int], actions: int, encoder: str = "flat", hidden=(256, 256, 128),
                 start_std: float = 0.6):
        super().__init__()
        self.actor = Trunk(encoder, sizes["robot"], sizes["cubes"], list(hidden), actions, 0.01)
        # Per-cube critic extras join their cube, so the critic keeps the same symmetry as the actor.
        self.critic = Trunk(encoder, sizes["robot"] + sizes["hidden"] - 6, sizes["cubes"] + 2, list(hidden), 1, 1.0)
        self.log_std = nn.Parameter(torch.full((actions,), float(start_std)).log())

    @staticmethod
    def _critic_inputs(obs):
        extra = obs["hidden"][..., :6].unflatten(-1, (2, 3)).transpose(-1, -2)
        return torch.cat([obs["robot"], obs["hidden"][..., 6:]], -1), torch.cat([obs["cubes"], extra], -1)

    def update_norms(self, obs) -> None:
        self.actor.update(obs["robot"], obs["cubes"])
        self.critic.update(*self._critic_inputs(obs))

    def act(self, obs) -> torch.Tensor:
        """Mean action, for evaluation and deployment."""
        return self.actor(obs["robot"], obs["cubes"])

    def distribution(self, obs) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.act(obs), self.log_std.clamp(-3, 0.3).exp())

    def value(self, obs) -> torch.Tensor:
        return self.critic(*self._critic_inputs(obs))[..., 0]
