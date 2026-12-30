"""Side comparison: cube places from colour, a written rule for which cube goes where, and the state teacher's movements.

    uv run python -m so101_stacking.classical --visuals home train --scenes 200

It has the same interface as a camera student, so both are scored by the same test. It uses only the top-down picture and the joint
readings. Each step it looks for single blue cubes on the table and remembers the ones it cannot see. A closed jaw that stops at a cube's
width is holding the nearest one; that cube then moves with the gripper, and stays where the jaw opens.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .env import Physics
from .evaluate import HELD_OUT, wilson
from .kinematics import PAN_AXIS_X
from .rewards import ORDERS
from .student import VisionEvaluator, load_teacher
from .train import load
from .twin.cameras import CALIBRATION
from .twin.views import HEIGHT, VIEWS, WIDTH

SIZE, HALF = 0.025, 0.0125
HOLDS = (0.02, 0.24)                       # jaw angle (rad) when closed around a cube; a cube held squarely gives about 0.12
CATCH = 0.022                              # metres between pinch point and cube centre for it to count as caught
BLUE, DARK = 0.30, 20                      # how much less red than blue a cube pixel has, and the least blue of 255
ANGLES = np.deg2rad(np.arange(0, 90, 7.5))
ORDER = ORDERS.numpy()
CORNERS = HALF * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


class Finder:
    """Single cubes that stand on the table in a top-down view."""

    def __init__(self, pose: np.ndarray, table: float):
        self.turn, self.at, self.K, self.table = pose[:3, :3], pose[:3, 3], VIEWS["topdown"].K, table

    def pixels(self, points: np.ndarray) -> np.ndarray:
        local = (points - self.at) @ self.turn @ self.K.T
        return local[..., :2] / local[..., 2:]

    def ground(self, pixel: np.ndarray) -> np.ndarray:
        """The point at half a cube's height that is seen at a pixel."""
        ray = self.turn @ np.linalg.solve(self.K, [*pixel, 1])
        return (self.at + ray * (self.table + HALF - self.at[2]) / ray[2])[:2]

    def outline(self, xy: np.ndarray, angle: float) -> np.ndarray:
        c, s = np.cos(angle), np.sin(angle)
        corners = CORNERS @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [*xy, self.table + HALF]
        return cv2.convexHull(self.pixels(corners).astype(np.float32))[:, 0]

    def __call__(self, picture: np.ndarray) -> list[tuple[float, float, float]]:
        """(x, y, angle) of every blob with the size and shape of one cube."""
        image = picture.astype(np.int16)
        mask = ((image[..., 2] - image[..., 0] > BLUE * image[..., 2]) & (image[..., 2] > DARK)).astype(np.uint8)
        count, labels, stats, middles = cv2.connectedComponentsWithStats(mask, connectivity=4)
        found = []
        for i in range(1, count):
            left, top, width, height, area = stats[i]
            if area < 80 or left == 0 or top == 0 or left + width == WIDTH or top + height == HEIGHT:
                continue
            xy, best = self.ground(middles[i]), (0.0, 0.0, None)
            if not (0.10 < xy[0] < 0.38 and abs(xy[1]) < 0.22):
                continue
            x0, y0 = left - 4, top - 4
            window = np.zeros((height + 8, width + 8), np.uint8)
            window[4:-4, 4:-4] = labels[top:top + height, left:left + width] == i
            for angle in ANGLES:
                place = xy.copy()
                for _ in range(2):                                   # move the model until its middle lies on the blob's
                    moment = cv2.moments(self.outline(place, angle))
                    middle = np.array([moment["m10"], moment["m01"]]) / moment["m00"]
                    place += self.ground(middles[i]) - self.ground(middle)
                model = np.zeros_like(window)
                cv2.fillConvexPoly(model, np.round((self.outline(place, angle) - [x0, y0]) * 16).astype(np.int32), 1, shift=4)
                overlap = (model & window).sum() / max((model | window).sum(), 1)
                if overlap > best[0]:
                    best = (overlap, angle, place)
            if best[0] > 0.8:
                found.append((*best[2], best[1]))
        return found


class Classical(torch.nn.Module):
    """Memory per world: three cubes as (x, y, z, angle, seen), which one is held (-1 for none), the order in use (-1 for
    none), and where the held cube sits: along the fingers' width and above the pinch point."""

    def __init__(self, teacher, arm, table: float, camera: np.ndarray | None = None):
        super().__init__()
        geometry = json.loads((CALIBRATION / "twin_geometry.json").read_text())
        self.find = Finder(np.array(geometry["T_base_topdown"]) if camera is None else camera, table)
        self.teacher, self.arm, self.table = teacher, arm, table

    def start(self, count: int, _device) -> torch.Tensor:
        state = torch.zeros(count, 19)
        state[:, 15:17] = -1
        return state

    def track(self, cubes: np.ndarray, held: int, seat: np.ndarray, picture: np.ndarray, gripper: np.ndarray, jaw: float, closing: bool) -> int:
        """Bring the memory of one world up to date in place. Returns the held cube."""
        table, holding = self.table, closing and HOLDS[0] < jaw < HOLDS[1]
        if held >= 0 and not holding:                                # let go: it now stands on whatever is below it
            below = [c for i, c in enumerate(cubes) if i != held and c[4] and np.hypot(*(c[:2] - cubes[held, :2])) < 0.016
                     and c[2] < cubes[held, 2] - 0.4 * SIZE]
            cubes[held, 2] = max((c[2] for c in below), default=table - HALF) + SIZE
            held = -1
        def tower(i):                                                # on another cube, or under one
            return any(j != i and c[4] and cubes[i, 4] and np.hypot(*(c[:2] - cubes[i, :2])) < 0.02 and abs(c[2] - cubes[i, 2]) > HALF for j, c in enumerate(cubes))
        fixed = [i for i in range(3) if i == held or tower(i)]
        spots = self.find.pixels(cubes[fixed, :3]) if fixed else np.zeros((0, 2))
        # From above and in front, a raised cube seems to stand elsewhere on the table. So blobs that these cubes explain are left out.
        blobs = [b for b in self.find(picture) if not (np.hypot(*(spots - self.find.pixels(np.array([*b[:2], table + HALF]))).T) < 16).any()]
        free, later = [i for i in range(3) if i not in fixed], []
        for blob in blobs:
            gaps = {i: np.hypot(*(cubes[i, :2] - blob[:2])) for i in free if cubes[i, 4]}
            near = min(gaps, key=gaps.get, default=None)
            if near is None or gaps[near] > 0.025:
                later.append(blob)
                continue
            free.remove(near)
            cubes[near, :2] += (0.4 if gaps[near] < 0.006 else 1.0) * (np.array(blob[:2]) - cubes[near, :2])      # average while it rests, follow when it moved
            cubes[near, 2:4] = table + HALF, blob[2]
        for blob in later:                                           # a cube seen for the first time, or one that was pushed away
            free.sort(key=lambda i: cubes[i, 4])
            if free:
                cubes[free.pop(0)] = *blob[:2], table + HALF, blob[2], 1
        across = np.array([-np.sin(gripper[4]), np.cos(gripper[4])])      # the jaws centre a cube between them, but not along their width
        if held < 0 and holding:
            gaps = np.linalg.norm(cubes[:, :3] - gripper[:3], axis=1) + 9 * (cubes[:, 4] == 0)
            if gaps.min() < CATCH:
                held = int(gaps.argmin())
                seat[:] = np.clip([(cubes[held, :2] - gripper[:2]) @ across, cubes[held, 2] - gripper[2]], -0.012, 0.012)
        if held >= 0:
            cubes[held, :4] = *(gripper[:2] + seat[0] * across), gripper[2] + seat[1], gripper[4]
        return held

    def choose(self, cubes: np.ndarray, held: int, old: int) -> int:
        """Which cube is the base, which comes next, which last: the tower first, then the held cube, then from near to far."""
        reach = np.hypot(cubes[:, 0] - PAN_AXIS_X, cubes[:, 1]) + 0.5 * (cubes[:, 4] == 0)
        ground = cubes[:, 2] < self.table + 0.7 * SIZE
        costs = []
        for number, (base, middle, top) in enumerate(ORDER):
            def on(a, b):
                return a != held and np.hypot(*(cubes[a, :2] - cubes[b, :2])) < 0.016 and abs(cubes[a, 2] - cubes[b, 2] - SIZE) < 0.008
            built = int(ground[base] and on(middle, base))
            built += int(built and on(top, middle))
            moving = held == (top if built else middle)
            costs.append(2 * reach[base] + reach[middle] - 10 * built - 5 * moving + 2 * (not ground[base]) - 0.01 * (number == old))
        return int(np.argmin(costs))

    @torch.no_grad()
    def forward(self, pictures, robot, _when, state, fresh):
        state = torch.where(fresh.cpu()[:, None], self.start(len(state), "cpu"), state.cpu())
        views = ((pictures[:, 0] / 4 + 0.5) * 255).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        robot = robot.cpu()
        memory, encoder, goal = state.numpy().astype(float), robot[:, :6], robot[:, :6] + robot[:, 6:12]
        gripper = self.arm.pose(encoder[:, :5])
        g = gripper.numpy().astype(float)
        rows = np.zeros((len(g), 3, 5))
        for world, m in enumerate(memory):
            cubes = m[:15].reshape(3, 5)
            m[15] = self.track(cubes, int(m[15]), m[17:], views[world], g[world], float(encoder[world, 5]), float(goal[world, 5]) < 0)
            m[16] = self.choose(cubes, int(m[15]), int(m[16]))
            rows[world] = cubes[ORDER[int(m[16])]]
        rows[..., :3] = np.where(rows[..., 4:] == 0, [0.30, 0.0, self.table + HALF], rows[..., :3])      # not seen yet: probably under the arm
        place, angle = torch.as_tensor(rows[..., :3]).float(), 4 * torch.as_tensor(rows[..., 3]).float()
        jaw, centre = 4 * gripper[:, None, 4], torch.tensor([0.235, 0.0, self.table + 0.05])
        cubes = torch.cat([(place - gripper[:, None, :3]) * 10, (place - centre) * 10, torch.stack(
            [angle.cos(), angle.sin(), (angle - jaw).cos(), (angle - jaw).sin(), torch.ones_like(angle)], -1)], -1)
        return {"action": self.teacher.act({"robot": robot, "cubes": cubes}).clamp(-1, 1), "cubes": cubes, "state": torch.as_tensor(memory).float()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", type=Path, default=Path("runs/careful-v3/best.pt"))
    parser.add_argument("--visuals", nargs="+", default=["home", "train"])
    parser.add_argument("--randomize", default="measured")
    parser.add_argument("--hide", type=float, default=0.0)
    parser.add_argument("--scenes", type=int, default=200)
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=HELD_OUT, help="which scenes")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    config, physics, rows = load("configs/train/student.yaml", []), Physics(8), []
    config["render"]["processes"] = args.processes
    for visuals in args.visuals:
        evaluate = VisionEvaluator(config, physics, visuals, args.randomize, args.scenes, args.seed, args.hide)
        r = evaluate(Classical(load_teacher(args.teacher, evaluate.env), physics.arm, physics.table), "cpu")
        evaluate.cameras.studio.close()
        low, high = wilson(r["success"], args.scenes)
        print(f"classical {visuals:9}{r['success']:>7.1%} [{low:.1%}, {high:.1%}]  two {r['two']:.1%}  toppled {r['toppled']:.1%}  pushed {r['pushed']:.1%}"
              f"  accel {r['accel']:.2f}  near {r['near_mm']:.1f} mm  p90 {r['near_p90_mm'] or float('nan'):.1f}  {r['seconds'] or float('nan'):.1f} s", flush=True)
        rows.append({"student": "classical", "visuals": visuals, "physics": args.randomize, "hide": args.hide, "seed": args.seed, "scenes": args.scenes, "low": low, "high": high} | r)
    if args.save:
        args.save.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
