"""Teach a camera policy to act like the state teacher (DAgger), entirely in simulation.

    uv run python -m so101_stacking.student configs/train/student.yaml --name st --set student.route=both

The student drives, the teacher labels every state the student reaches. The student gets two late pictures and
joint readings. It never gets cube positions, which serve only as training targets and to measure its error.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .env import ACTIONS, EnvConfig, Physics, StackEnv
from .eyes import GRID, Student, augment
from .render import QPOS, Studio, load_visuals
from .rewards import RewardConfig
from .train import load, make_policy, pick_device
from .twin.cameras import CALIBRATION
from .twin.scene import CUBES
from .twin.views import HEIGHT, VIEWS, WIDTH

BELIEVED_LAG = 0.056                      # seconds from exposure to memory, as measured on the wrist camera
CENTRE = torch.tensor([0.235, 0.0, 0.05])


def picture_moments(arm, then: torch.Tensor, now: torch.Tensor) -> torch.Tensor:
    """Where the gripper was when each picture was taken (N, 2, 6), and how far it has moved since."""
    here, parts = arm.pose(now[:, :5]), []
    for camera in range(2):
        pose = arm.pose(then[:, camera, :5])
        turn = pose[:, 4] - here[:, 4]
        parts += [(pose[:, :3] - CENTRE) * 10, pose[:, 3:4], torch.stack([(2 * pose[:, 4]).cos(), (2 * pose[:, 4]).sin()], 1),
                  (here[:, :3] - pose[:, :3]) * 30, (here[:, 3:4] - pose[:, 3:4]) * 5, 3 * torch.sin(turn)[:, None],
                  then[:, camera, 5:]]
    return torch.cat(parts, 1)


class Cameras:
    """Both cameras of every world in `env`: what they show, how late, and the joint readings of that moment."""

    def __init__(self, env: StackEnv, visuals: dict, lag: dict, processes: int, seed: int):
        self.env, self.lag, n = env, lag, env.cfg.worlds
        self.studio = Studio(n, visuals, processes)
        self.rng, self.seed = np.random.default_rng([seed, 5]), seed
        self.hz, self.substeps = env.physics.config["control"]["physics_hz"], env.physics.substeps
        self.measure()
        self.K = np.stack([view.K for view in VIEWS.values()])
        self.path = np.zeros((n, 2 * self.substeps, QPOS))
        self.read = np.zeros((n, 2 * self.substeps, 6))              # encoder angles over the same moments
        self.looks, self.base = np.zeros(n, np.int64), np.zeros((n, 2))
        self.count = 0
        self.fresh = torch.ones(n, dtype=torch.bool)

    def measure(self) -> None:
        """Table heights and cube sizes to draw. Call again if the robots in `env.models` are replaced."""
        physics = self.env.physics
        cubes, table = [physics.model.geom(name).id for name in CUBES], physics.model.geom("table").id
        models = self.env.models or [physics.model] * self.env.cfg.worlds
        self.table = np.array([m.geom_pos[table, 2] for m in models])
        self.sizes = np.array([2 * m.geom_size[cubes, 0] for m in models])

    def restart(self) -> None:
        self.rng, self.count = np.random.default_rng([self.seed, 5]), 0

    def shoot(self) -> None:
        """Start drawing the pictures that are in memory now. Call after `env.reset` and every `env.step`."""
        env, k = self.env, self.substeps
        n, new = len(self.path), (env.clock == 0).numpy()
        offset = np.concatenate([(env.slack + env.bias).numpy(), np.zeros((n, 1))], 1)
        if hasattr(env.physics, "path") and env.physics.path.shape[:2] == (n, k):
            self.path[:, :k], self.path[:, k:] = self.path[:, k:], env.physics.path
            self.read[:, :k], self.read[:, k:] = self.read[:, k:], env.physics.path[..., :6] + offset[:, None]
        now = env.state[new, 1:1 + QPOS]
        self.path[new], self.read[new] = now[:, None], (now[:, :6] + offset[new])[:, None]
        if new.any():
            self.looks[new] = self.seed * 1_000_003 + self.count + np.arange(new.sum())
            self.count += int(new.sum())
            self.base[new] = self.rng.uniform(*self.lag["base"], (new.sum(), 2))
        wait = self.rng.uniform(0, self.lag["frame"], (n, 2))        # age of the newest frame
        last, rows = 2 * k - 1, np.arange(n)[:, None]
        true = np.clip(last - np.rint((self.base + wait) * self.hz), 0, last).astype(int)
        guess = np.clip(last - np.rint((BELIEVED_LAG + wait) * self.hz), 0, last).astype(int)
        self.shown = self.path[rows, true]                           # (N, 2, 27)
        self.studio.start(self.shown, self.looks, self.table, self.sizes)
        then = torch.as_tensor(self.read[rows, guess]).float()
        self.when = picture_moments(env.physics.arm, then, torch.as_tensor(self.read[:, -1]).float())
        self.fresh = torch.as_tensor(new)

    def develop(self) -> tuple[np.ndarray, torch.Tensor]:
        """The pictures (valid until the next `shoot`) and the pixel of every cube centre, (N, 2, 3, 2)."""
        images, poses = self.studio.wait()
        cubes = self.shown[..., 6:].reshape(-1, 2, 3, 7)[..., :3]
        local = np.einsum("ncji,nckj->ncki", poses[..., :3], cubes - poses[..., None, :, 3])
        pixels = np.einsum("cij,nckj->ncki", self.K, local)
        return images, torch.as_tensor(pixels[..., :2] / np.maximum(pixels[..., 2:], 1e-3)).float()


def centre_maps(pixels: torch.Tensor) -> torch.Tensor:
    """Soft dots on the feature grid at every cube centre."""
    device = pixels.device
    rows = (torch.arange(HEIGHT // GRID, device=device) + 0.5) * GRID - 0.5
    columns = (torch.arange(WIDTH // GRID, device=device) + 0.5) * GRID - 0.5
    x, y = pixels[..., 0, None], pixels[..., 1, None]
    dots = torch.exp(-((y - rows) ** 2)[..., :, None] / 128 - ((x - columns) ** 2)[..., None, :] / 128)
    return dots.amax(-3)


def millimetres(cubes: torch.Tensor, truth: torch.Tensor) -> dict[str, torch.Tensor]:
    """Distance error of each cube seen from the gripper, and in the robot frame."""
    return {"gripper": (cubes[..., :3] - truth[..., :3]).norm(dim=-1) * 100, "robot": (cubes[..., 3:6] - truth[..., 3:6]).norm(dim=-1) * 100}


class VisionEvaluator:
    """One episode per scattered scene. Neither scenes nor looks appear in training."""

    def __init__(self, config: dict, physics: Physics, visuals: str = "train", randomize: str | None = None, scenes: int | None = None,
                 seed: int | None = None):
        scenes, self.seed = scenes or config["eval"]["scenes"], config["eval"]["seed"] if seed is None else seed
        settings = config["env"] | {"worlds": scenes, "bank": scenes, "starts": {"scatter": 1.0}}
        if randomize:
            settings["randomize"] = randomize
        self.env = StackEnv(EnvConfig(**settings), RewardConfig(**config["reward"]), self.seed, physics)
        self.visuals = load_visuals(visuals)
        self.cameras = Cameras(self.env, self.visuals, config["lag"], config["render"]["processes"], self.seed)

    @torch.no_grad()
    def __call__(self, student: Student, device: str) -> dict:
        env, cameras, n = self.env, self.cameras, self.env.cfg.worlds
        student.eval()
        env.rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        env._restart(torch.ones(n, dtype=torch.bool), np.arange(n))
        cameras.restart()
        cameras.shoot()
        obs, state, running = env.observe(), student.start(n, device), torch.ones(n, dtype=torch.bool)
        facts = {name: torch.zeros(n, dtype=torch.bool) for name in ("lifted", "two", "three", "success", "lost", "toppled")}
        steps, near, far = torch.full((n,), env.horizon), [], []
        for _ in range(env.horizon):
            images, _ = cameras.develop()
            outs = []
            for part in torch.arange(n).split(256):
                pictures = augment(torch.as_tensor(images[part[0]:part[-1] + 1]).to(device), self.visuals.get("images"))
                outs.append(student(pictures, obs["robot"][part].to(device), cameras.when[part].to(device), state[part],
                                    cameras.fresh[part].to(device)))
            state = torch.cat([o["state"] for o in outs])
            cubes, truth = torch.cat([o["cubes"] for o in outs]).cpu(), obs["cubes"]
            error, close = millimetres(cubes, truth), truth[..., :3].norm(dim=-1) < 0.4
            near.append(error["gripper"][running][close[running]])
            far.append(error["robot"][running].flatten())
            obs, _, ended, cut, info = env.step(torch.cat([o["action"] for o in outs]).cpu())
            cameras.shoot()
            facts["lifted"] |= running & info["lifted"]
            facts["two"] |= running & (info["height"] >= 2)
            facts["three"] |= running & (info["height"] == 3)
            facts["toppled"] |= running & (info["terms"]["collapse"] < 0)
            facts["success"] |= running & info["success"]
            facts["lost"] |= running & info["lost"]
            steps = torch.where(running & info["success"], info["steps"], steps)
            running &= ~(ended | cut)
            if not running.any():
                break
        cameras.develop()
        near, far, won = torch.cat(near), torch.cat(far), facts["success"]
        return {name: float(value.float().mean()) for name, value in facts.items()} | {
            "near_mm": round(float(near.median()), 2), "near_p90_mm": round(float(np.quantile(near, 0.9)), 2) if len(near) else None,
            "robot_mm": round(float(far.median()), 2),
            "seconds": float(steps[won].float().median()) / 15 if won.any() else None}


def load_teacher(path: Path, env: StackEnv):
    saved = torch.load(path, weights_only=False, map_location="cpu")
    teacher = make_policy(saved["config"], env)
    teacher.load_state_dict(saved["policy"])
    return teacher


def make_student(config: dict, robot: int, when: int) -> Student:
    return Student(robot, when, ACTIONS, **config["student"])


def distill(config: dict, seed: int, folder: Path, commit=lambda: None, start: Path | None = None) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    cfg, device = config["distill"], pick_device()
    visuals = load_visuals(config["render"]["visuals"])
    env = StackEnv(EnvConfig(**config["env"]), RewardConfig(**config["reward"]), seed)
    cameras = Cameras(env, visuals, config["lag"], config["render"]["processes"], seed)
    teacher = load_teacher(Path(cfg["teacher"]), env)
    check = VisionEvaluator(config, env.physics)
    env.clock = torch.randint(1, env.horizon, (env.cfg.worlds,))
    cameras.path[:], cameras.read[:] = env.state[:, None, 1:1 + QPOS], env.state[:, None, 1:7]
    cameras.looks[:] = seed * 1_000_003 + 500_000 + np.arange(env.cfg.worlds)
    cameras.base[:] = cameras.rng.uniform(*config["lag"]["base"], (env.cfg.worlds, 2))
    cameras.shoot()
    obs = env.observe()
    n, length, keep = env.cfg.worlds, cfg["rollout"], cfg["keep"]
    student = make_student(config, obs["robot"].shape[1], cameras.when.shape[1]).to(device)
    if start:
        student.load_state_dict(torch.load(start, weights_only=False, map_location="cpu")["student"])
    elif student.route == "positions":                               # begin with the teacher's own way of acting
        student.actor.load_state_dict(teacher.actor.state_dict())
    print(json.dumps({"parameters": sum(p.numel() for p in student.parameters()), "device": device}), flush=True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg["rate"], weight_decay=1e-4)
    began, limit = time.perf_counter(), cfg["minutes"] * 60

    def pace(update: int) -> float:
        """Learning rate: a short warm-up, then down to 3 % when the rounds or the minutes run out."""
        done = min(1, max(update / (cfg["rounds"] * cfg["updates"]), (time.perf_counter() - began) / limit))
        return min(1, (update + 1) / 200) * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * done)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, pace)
    half = device == "cuda"
    store = {"images": torch.empty(keep, length, n, 2, HEIGHT, WIDTH, 3, dtype=torch.uint8, device=device)}
    small = {"robot": obs["robot"], "when": cameras.when, "cubes": obs["cubes"], "pixels": torch.empty(n, 2, 3, 2), "label": env.action,
             "fresh": cameras.fresh, "state": student.start(n, "cpu")}
    store |= {k: torch.empty(keep, length, *v.shape, dtype=v.dtype, device=device) for k, v in small.items()}
    state, best, result = student.start(n, device), -1.0, {}
    for round_ in range(cfg["rounds"]):
        slot, clock = round_ % keep, time.perf_counter()
        share = cfg["least_teacher"] if start else max(cfg["least_teacher"], 1 - round_ / cfg["handover"])
        driven = torch.rand(n) < share
        student.eval()
        with torch.no_grad():
            for t in range(length):
                images, pixels = cameras.develop()
                item = {"images": torch.as_tensor(images), "robot": obs["robot"], "when": cameras.when, "cubes": obs["cubes"], "pixels": pixels,
                        "label": teacher.act(obs).clamp(-1, 1), "fresh": cameras.fresh, "state": state}
                for key, value in item.items():
                    store[key][slot, t] = value.to(device)
                here = {k: store[k][slot, t] for k in ("images", "robot", "when", "fresh")}
                with torch.autocast(device, torch.bfloat16, enabled=half):
                    outs = [student(augment(here["images"][p], visuals.get("images")), here["robot"][p], here["when"][p], state[p], here["fresh"][p])
                            for p in torch.arange(n, device=device).split(256)]
                state = torch.cat([o["state"] for o in outs]).float()
                action = torch.where(driven[:, None], item["label"], torch.cat([o["action"] for o in outs]).float().cpu())
                action[:, :5] += cfg["noise"] * torch.randn(n, 5)
                obs = env.step(action)[0]
                cameras.shoot()
        if round_ < cfg["settle_norms"] and not start:
            student.update_norms(store["robot"][slot].flatten(0, 1), store["when"][slot].flatten(0, 1))
        gathered = time.perf_counter() - clock
        filled, sums = min(round_ + 1, keep), {}
        student.train()
        for _ in range(cfg["updates"]):
            if student.memory:                                       # whole stretches of time, so that memory can form
                count = cfg["batch"] // length
                a, c = torch.randint(filled, (count,), device=device), torch.randint(n, (count,), device=device)
                batch = {k: v[a, :, c].transpose(0, 1) for k, v in store.items()}
                begin = batch["state"][0]
            else:
                a, b, c = (torch.randint(high, (cfg["batch"],), device=device) for high in (filled, length, n))
                batch, begin = {k: v[a, b, c] for k, v in store.items() if k != "state"}, None
            pictures = batch["images"]
            seen = augment(pictures.flatten(0, -5) if pictures.dim() == 6 else pictures, visuals.get("images"))
            with torch.autocast(device, torch.bfloat16, enabled=half):
                out = student(seen.reshape(*pictures.shape[:-3], *seen.shape[-3:]), batch["robot"], batch["when"], begin, batch["fresh"])
            cubes, truth = out["cubes"].float(), batch["cubes"]
            losses = {"action": F.smooth_l1_loss(out["action"].float(), batch["label"], beta=0.1)}
            losses["place"] = 5 * F.smooth_l1_loss(cubes[..., :6], truth[..., :6], beta=0.02)
            losses["angle"] = 0.2 * F.smooth_l1_loss(cubes[..., 6:], truth[..., 6:], beta=0.1)
            dots = centre_maps(batch["pixels"].flatten(0, -4))
            losses["dots"] = 5 * F.binary_cross_entropy_with_logits(out["maps"].float(), dots)
            # The latent route is the pure form: it is never told where the cubes are.
            weight = {k: v * (k == "action" or student.route != "latent") for k, v in cfg["weights"].items()}
            loss = sum(weight[k] * v for k, v in losses.items())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            error = millimetres(cubes.detach(), truth)
            for key, value in (losses | {"gripper_mm": error["gripper"].median(), "robot_mm": error["robot"].median()}).items():
                sums[key] = sums.get(key, 0) + value.detach() / cfg["updates"]
        if (round_ + 1) % 10 == 0 or round_ == 0:
            print(json.dumps({"round": round_ + 1, "gather_s": round(gathered, 1), "learn_s": round(time.perf_counter() - clock - gathered, 1),
                              "minutes": round((time.perf_counter() - began) / 60, 1)} | {k: round(float(v), 4) for k, v in sums.items()}), flush=True)
        last = round_ + 1 == cfg["rounds"] or time.perf_counter() - began > limit
        if (round_ + 1) % cfg["eval_every"] == 0 or last:
            random = torch.get_rng_state()
            result = check(student, device) | {"round": round_ + 1, "pictures": (round_ + 1) * n * length}
            torch.set_rng_state(random)
            torch.manual_seed(seed * 1000 + round_)
            print(json.dumps(result), flush=True)
            with (folder / "eval.jsonl").open("a") as file:
                file.write(json.dumps(result) + "\n")
            saved = {"student": {k: v.cpu() for k, v in student.state_dict().items()}, "config": config, "seed": seed, "result": result,
                     "sizes": [obs["robot"].shape[1], cameras.when.shape[1]],
                     "T_base_topdown": json.loads((CALIBRATION / "twin_geometry.json").read_text())["T_base_topdown"]}
            torch.save(saved, folder / "last.pt")
            if result["success"] > best:
                best = result["success"]
                torch.save(saved, folder / "best.pt")
            commit()
        if last:
            break
    cameras.studio.close()
    check.cameras.studio.close()
    return result


def run(path, overrides, seed: int, name: str, root: Path = Path("runs"), commit=lambda: None, start: Path | None = None) -> dict:
    config = load(path, overrides)
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(copy.deepcopy(config), sort_keys=False))
    return distill(config, seed, folder, commit, start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    parser.add_argument("--name", required=True)
    parser.add_argument("--start", type=Path, help="checkpoint to continue from")
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.set, args.seed, args.name, start=args.start)))


if __name__ == "__main__":
    main()
