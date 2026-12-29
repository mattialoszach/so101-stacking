"""How often does a student's top-down cube map miss a cube that is in plain view?

    uv run python scripts/missed_cubes.py runs/<name>/best.pt --looks front train

Success in simulation hides such misses, but on the arm each one makes it jump. The first student missed 0 % of the cubes whose
top is brighter than their front and about a quarter of those with a dark top. Scenes are new, with the arm above the table.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

from so101_stacking.eyes import GRID, augment
from so101_stacking.render import QPOS, Painter, load_visuals
from so101_stacking.student import make_student
from so101_stacking.train import pick_device
from so101_stacking.twin.scene import CUBES
from so101_stacking.twin.views import HEIGHT, VIEWS, WIDTH

HALF, LEAST = 0.0125, 0.3                              # half a cube in metres, and the map value that counts as found
BANDS = ((0, 0.8), (0.8, 1), (1, 1.3), (1.3, 9))       # brightness of the top half against the lowest part


def scene(rng: np.random.Generator, table: float) -> np.ndarray:
    qpos = np.zeros(QPOS)
    qpos[:6] = [rng.uniform(-0.6, 0.6), rng.uniform(-0.95, 0.2), rng.uniform(0.2, 0.85), rng.uniform(0.9, 1.3), np.pi / 2, 0.5]
    while True:
        xy = rng.uniform([0.17, -0.13], [0.30, 0.13], (3, 2))
        if min(np.linalg.norm(xy[a] - xy[b]) for a, b in ((0, 1), (0, 2), (1, 2))) > 0.05:
            break
    for i, turn in enumerate(rng.uniform(-np.pi, np.pi, 3)):
        qpos[6 + 7 * i:13 + 7 * i] = [*xy[i], table + HALF + 0.0001, np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
    return qpos


def visible(painter: Painter, qpos: np.ndarray, camera: np.ndarray, grey: np.ndarray) -> list[tuple[float, float, float]]:
    """View pixel and top-to-front brightness of every cube of which at least about three quarters are in view."""
    renderer, K, out = painter.renderer, VIEWS["topdown"].K, []
    painter.data.qpos[:] = qpos
    mujoco.mj_kinematics(painter.model, painter.data)
    mujoco.mj_camlight(painter.model, painter.data)
    renderer.enable_segmentation_rendering()
    renderer.update_scene(painter.data, painter.cameras[0])
    owner = renderer.render()[..., 0].copy()
    renderer.disable_segmentation_rendering()
    for i, name in enumerate(CUBES):
        mask = owner == painter.id[name]
        point = camera[:, :3].T @ (qpos[6 + 7 * i:9 + 7 * i] - camera[:, 3])
        x, y = (K @ (point / point[2]))[:2]
        if mask.sum() < 0.75 * np.pi / 4 * (K[0, 0] * 0.030 / point[2]) ** 2 or not (8 < x < WIDTH - 8 and 8 < y < HEIGHT - 8):
            continue
        row, height = np.nonzero(mask.any(1))[0][0], mask.any(1).sum()
        top, front = mask.copy(), mask.copy()
        top[row + height // 2:], front[:row + int(0.72 * height)] = False, False
        out.append((x, y, grey[top].mean() / max(grey[front].mean(), 1)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--looks", nargs="+", default=["front", "train"])
    parser.add_argument("--scenes", type=int, default=900)
    parser.add_argument("--seed", type=int, default=500_000)
    args = parser.parse_args()
    saved, device = torch.load(args.checkpoint, weights_only=False, map_location="cpu"), pick_device()
    student = make_student(saved["config"], *saved["sizes"]).to(device).eval()
    student.load_state_dict(saved["student"])
    for looks in args.looks:
        visuals = load_visuals(looks)
        painter, rng = Painter(visuals), np.random.default_rng(args.seed)
        table, found = float(painter.model.geom("table").pos[2]), []
        torch.manual_seed(0)
        for start in range(0, args.scenes, 50):
            pictures, cubes = np.empty((50, 2, HEIGHT, WIDTH, 3), np.uint8), []
            for k in range(50):
                qpos = scene(rng, table)
                camera = painter.paint(qpos, args.seed + start + k, table, np.full(3, 2 * HALF), pictures[k])[0]
                cubes += [(k, *cube) for cube in visible(painter, qpos, camera, pictures[k, 0].astype(float).mean(2))]
            with torch.no_grad():
                maps = student.eyes[0](augment(torch.as_tensor(pictures).to(device), visuals.get("images"))[:, 0])[1].sigmoid().cpu().numpy()
            for k, x, y, ratio in cubes:
                r, c = int(y) // GRID, int(x) // GRID
                found.append((ratio, maps[k, max(r - 2, 0):r + 3, max(c - 2, 0):c + 3].max() >= LEAST))
        ratio, seen = np.array(found).T
        print(f"{looks}: {100 * (1 - seen.mean()):.1f}% of {len(seen)} cubes missed; by brightness of the top against the front: " + ", ".join(
            f"{a}-{b}: {100 * (1 - seen[inside].mean()):.0f}% of {inside.sum()}" for a, b in BANDS if (inside := (ratio >= a) & (ratio < b)).any()))


if __name__ == "__main__":
    main()
