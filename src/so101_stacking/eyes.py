"""Networks that see: image augmentation, camera encoders and the student policy.

The student's cube head answers in the teacher's own observation format, so its error can be read in millimetres.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .policy import Normalizer, Trunk, mlp

CUBE = 11                                 # numbers per cube in the environment's observation
GRID = 8                                  # image pixels per feature cell


def augment(images: torch.Tensor, wide: dict | None) -> torch.Tensor:
    """(B, 2, H, W, 3) bytes to (B, 2, 3, H, W) floats around zero, each picture with its own camera faults."""
    b, views, h, w, _ = images.shape
    x = images.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
    if wide and "gains" in wide:                                     # known cameras: always the same colours, a little noise
        x = x * x.new_tensor(wide["gains"]).repeat(b, 1)[..., None, None]
        x = x + torch.randn_like(x) * wide["noise"]
    elif wide:
        n, device = len(x), x.device

        def draw(low, high, *shape):
            return torch.rand(n, *shape, device=device) * (high - low) + low

        smear = max(int(wide["smear"]) | 1, 3)                       # motion blur along the rows or the columns
        length = draw(0, smear, 1) * (torch.rand(n, 1, device=device) < 0.4)
        at = torch.arange(smear, device=device) - smear // 2
        line = ((length / 2 + 0.5 - at.abs()).clamp(0, 1))
        line = line / line.sum(1, keepdim=True)
        sigma = draw(0.05, max(wide["blur"], 0.06), 1)
        bell = torch.exp(-0.5 * (torch.arange(-3, 4, device=device) / sigma) ** 2)
        bell = bell / bell.sum(1, keepdim=True)
        flat = x.permute(1, 0, 2, 3)                                 # colours as batch, pictures as groups
        flip = torch.rand(n, device=device) < 0.5
        across = torch.where(flip[:, None], line, (at == 0).float()[None])
        down = torch.where(flip[:, None], (at == 0).float()[None], line)
        for kernel, axis in ((across, 3), (down, 2), (bell, 3), (bell, 2)):
            size = kernel.shape[1]
            shape = (n, 1, 1, size) if axis == 3 else (n, 1, size, 1)
            pad = (size // 2, size // 2, 0, 0) if axis == 3 else (0, 0, size // 2, size // 2)
            flat = F.conv2d(F.pad(flat, pad, mode="replicate"), kernel.reshape(shape), groups=n)
        x = flat.permute(1, 0, 2, 3)
        x = x.clamp(1e-4, 1) ** draw(*wide["gamma"], 1, 1, 1)
        grey = (x * x.new_tensor([0.3, 0.59, 0.11])[:, None, None]).sum(1, keepdim=True)
        x = grey + (x - grey) * draw(*wide["saturation"], 1, 1, 1)
        x = x * draw(*wide["gain"], 1, 1, 1) * (1 + draw(-wide["tint"], wide["tint"], 3, 1, 1))
        warm = draw(0, wide["warm"], 1) * (torch.rand(n, 1, device=device) < 0.25)       # white balance gone yellow
        x = x * (1 + warm * x.new_tensor([0.3, 0.0, -1.0]))[..., None, None]
        rows, columns = torch.linspace(-1, 1, h, device=device)[:, None], torch.linspace(-1, 1, w, device=device)
        x = x * (1 - draw(0, wide["corners"], 1, 1, 1) * (rows**2 + columns**2) / 2)
        x = x + torch.randn_like(x) * draw(0, wide["noise"], 1, 1, 1)
        erase = torch.rand(n, device=device) < wide["erase"]         # a patch the camera cannot see
        size, corner = draw(0.05, 0.25, 2), draw(0, 0.9, 2)
        rows, columns = torch.arange(h, device=device)[None] / h, torch.arange(w, device=device)[None] / w
        inside = ((rows > corner[:, :1]) & (rows < corner[:, :1] + size[:, :1]))[:, :, None] \
            & ((columns > corner[:, 1:]) & (columns < corner[:, 1:] + size[:, 1:]))[:, None]
        x = torch.where((inside & erase[:, None, None])[:, None], draw(0, 1, 3, 1, 1), x)
    return ((x.clamp(0, 1) - 0.5) * 4).unflatten(0, (b, views))


class Residual(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.ELU(),
                                  nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width))

    def forward(self, x):
        return F.elu(x + self.body(x))


class Eye(nn.Module):
    """One camera. Returns where its feature maps respond, what they respond to, and a map of cube centres."""

    def __init__(self, kind: str = "small", points: int = 32):
        super().__init__()
        if kind == "small":
            def down(a, b, size):
                return [nn.Conv2d(a, b, size, stride=2, padding=size // 2), nn.GroupNorm(8, b), nn.ELU()]
            self.body, width = nn.Sequential(*down(3, 32, 5), *down(32, 64, 3), Residual(64), *down(64, 128, 3),
                                             Residual(128), Residual(128), Residual(128)), 128
        elif kind == "resnet18":
            from torchvision.models import ResNet18_Weights, resnet18
            net = resnet18(weights=ResNet18_Weights.DEFAULT, norm_layer=lambda n: nn.BatchNorm2d(n))
            self.body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2)
            self.deep, self.join, width = net.layer3, nn.Conv2d(128 + 256, 128, 1), 128
        else:
            raise ValueError(f"unknown eye {kind!r}")
        self.kind = kind
        self.heat, self.what = nn.Conv2d(width, points, 1), nn.Conv2d(width, 32, 1)
        self.centres = nn.Conv2d(width, 1, 1)
        nn.init.constant_(self.centres.bias, -4.0)
        self.out = points * 2 + points * 32 // 4 + width
        self.mix = nn.Linear(points * 32, points * 32 // 4)

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self.modules():                                # keep ImageNet's image statistics
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, x):
        x = self.body(x)
        if self.kind == "resnet18":
            x = F.elu(self.join(torch.cat([x, F.interpolate(self.deep(x), size=x.shape[-2:], mode="bilinear")], 1)))
        h, w = x.shape[-2:]
        share = self.heat(x).flatten(2).softmax(-1)
        columns = torch.linspace(-1, 1, w, device=x.device).repeat(h)
        rows = torch.linspace(-1, 1, h, device=x.device).repeat_interleave(w)
        where = torch.stack([share @ columns, share @ rows], -1).flatten(1)
        what = F.elu(self.mix((share @ self.what(x).flatten(2).transpose(1, 2)).flatten(1)))
        return torch.cat([where, what, x.mean((2, 3))], 1), self.centres(x)[:, 0]


class Student(nn.Module):
    """Pictures and joint readings to actions.

    route `positions`: actions see the estimated cubes only. `latent`: they see image features only. `both`: both.
    """

    def __init__(self, robot: int, when: int, actions: int, route: str = "both", eye: str = "small", memory: int = 0,
                 hidden=(256, 256, 128), width: int = 512):
        super().__init__()
        self.route, self.memory = route, memory
        self.eyes = nn.ModuleList([Eye(eye), Eye(eye)])
        self.robot_norm, self.when_norm = Normalizer(robot), Normalizer(when)
        self.join = nn.Sequential(nn.Linear(2 * self.eyes[0].out + robot + when, width), nn.LayerNorm(width), nn.ELU(),
                                  nn.Linear(width, width), nn.LayerNorm(width), nn.ELU())
        if memory:
            self.recall = nn.GRU(width, memory)
            self.after = nn.Linear(memory, width)
        self.cubes = nn.Sequential(nn.Linear(width + robot + when, width), nn.ELU(), nn.Linear(width, 3 * CUBE))
        if route == "positions":
            self.actor = Trunk("flat", robot, CUBE, list(hidden), actions, 0.01)
        else:
            self.actor = mlp([width + robot + when + (3 * CUBE if route == "both" else 0), *hidden, actions], 0.01)

    def update_norms(self, robot, when) -> None:
        self.robot_norm.update(robot)
        self.when_norm.update(when)

    def start(self, count: int, device) -> torch.Tensor:
        return torch.zeros(count, max(self.memory, 1), device=device)

    def forward(self, pictures, robot, when, state=None, fresh=None):
        """One step (B, ...) or a sequence (T, B, ...) with memory `state` (B, M). `fresh` marks new episodes."""
        lead = robot.shape[:-1]
        x = pictures.flatten(0, len(lead) - 1)
        seen, maps = zip(*(eye(x[:, i]) for i, eye in enumerate(self.eyes)), strict=True)
        side = torch.cat([self.robot_norm(robot), self.when_norm(when)], -1)
        z = self.join(torch.cat([*(s.unflatten(0, lead) for s in seen), side], -1))
        if self.memory:
            steps, out = z if len(lead) == 2 else z[None], []
            marks = fresh if len(lead) == 2 else fresh[None]
            for step, mark in zip(steps, marks, strict=True):
                state = state * (~mark)[:, None]
                y, new = self.recall(step[None], state[None])
                state = new[0]
                out.append(y[0])
            y = torch.stack(out) if len(lead) == 2 else out[0]
            z = z + self.after(y)
        cubes = self.cubes(torch.cat([z, side], -1)).unflatten(-1, (3, CUBE))
        if self.route == "positions":
            action = self.actor(robot, cubes)
        else:
            action = self.actor(torch.cat([z, side, *([cubes.flatten(-2)] if self.route == "both" else [])], -1))
        return {"action": action, "cubes": cubes, "maps": torch.stack(maps, 1), "state": state}
