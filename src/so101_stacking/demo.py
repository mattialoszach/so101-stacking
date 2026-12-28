"""Step through random scenes and watch a trained policy stack, one robot at a time.

    uv run mjpython -m so101_stacking.demo                  # macOS; plain python on Linux

Right / left arrow: next / previous scene.  Enter: replay.  Space: pause.
Up / down arrow: faster / slower.  Page up / page down: harder / easier physics.
"""
from __future__ import annotations

import argparse
import queue
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from .env import QPOS, EnvConfig, StackEnv
from .rewards import RewardConfig
from .train import make_policy
from .twin.scene import build_model

RIGHT, LEFT, DOWN, UP, PAGE_UP, PAGE_DOWN, ENTER, SPACE = 262, 263, 264, 265, 266, 267, 257, 32
PRESETS, SPEEDS, FRAMES = ("none", "measured", "wide"), (0.25, 0.5, 1.0, 2.0), 4
LABELS = {"none": "nominal", "measured": "varied robots", "wide": "harsh variation"}


class Demo:
    def __init__(self, checkpoint: Path, scenes: int = 200, seed: int = 90_000, physics: str = "measured"):
        saved = torch.load(checkpoint, weights_only=False)
        self.settings = saved["config"]["env"] | {"worlds": 1, "threads": 1, "bank": scenes, "starts": {"scatter": 1.0}}
        self.reward, self.seed, self.scenes = RewardConfig(**saved["config"]["reward"]), seed, scenes
        self.envs: dict[str, StackEnv] = {}
        self.preset, self.scene, self.speed, self.paused = PRESETS.index(physics), 0, 2, False
        self.load_scene()
        self.policy = make_policy(saved["config"], self.env)
        self.policy.load_state_dict(saved["policy"])
        self.load_scene()                               # building the policy drew sensor noise; start the scene afresh
        self.model = build_model(self.env.physics.config)
        self.model.vis.headlight.ambient[:], self.model.vis.headlight.diffuse[:] = 0.3, 0.4
        self.data = mujoco.MjData(self.model)

    def load_scene(self) -> None:
        """The same scene number always gives the same cubes and the same robot."""
        name = PRESETS[self.preset]
        if name not in self.envs:
            self.envs[name] = StackEnv(EnvConfig(**self.settings | {"randomize": name}), self.reward, self.seed)
        env = self.env = self.envs[name]
        env.rng = np.random.default_rng([self.seed, self.scene])
        if env.models:
            env.models = env.physics.variants(env.ranges, 1, np.random.default_rng([self.seed, self.scene, 1]))
        env.order[:] = torch.arange(3)
        StackEnv._restart(env, torch.ones(1, dtype=torch.bool), np.array([self.scene]))
        env._restart = lambda *_: None                  # keep the finished tower instead of starting over
        self.obs, self.ended, self.outcome = env.observe(), False, "stacking"
        self.before = self.after = env.state[0, QPOS:QPOS + 27].copy()

    @torch.no_grad()
    def step(self) -> None:
        if self.ended:
            return
        self.before = self.after
        self.obs, _, ended, cut, info = self.env.step(self.policy.act(self.obs))
        self.after = self.env.state[0, QPOS:QPOS + 27].copy()
        if ended or cut:
            self.ended = True
            self.outcome = "STACKED" if info["success"] else "cube lost" if info["lost"] else "out of time"

    def press(self, key: int) -> None:
        if key in (RIGHT, LEFT):
            self.scene = (self.scene + (1 if key == RIGHT else -1)) % self.scenes
        elif key in (PAGE_UP, PAGE_DOWN):
            self.preset = int(np.clip(self.preset + (1 if key == PAGE_UP else -1), 0, len(PRESETS) - 1))
        elif key in (UP, DOWN):
            self.speed = int(np.clip(self.speed + (1 if key == UP else -1), 0, len(SPEEDS) - 1))
        elif key == SPACE:
            self.paused = not self.paused
        if key in (RIGHT, LEFT, PAGE_UP, PAGE_DOWN, ENTER):
            self.load_scene()

    def pose(self, fraction: float) -> None:
        """Blend between two control steps, so the picture is smoother than 15 frames a second."""
        blend = self.before + fraction * (self.after - self.before)
        for start in (9, 16, 23):
            a, b = self.before[start:start + 4], self.after[start:start + 4]
            quat = a + fraction * (b * (1 if a @ b >= 0 else -1) - a)
            blend[start:start + 4] = quat / np.linalg.norm(quat)
        self.data.qpos[:] = blend
        mujoco.mj_forward(self.model, self.data)

    def caption(self) -> tuple[str, str]:
        env = self.env
        model = env.models[0] if env.models else env.physics.model
        zero = np.rad2deg(env.bias.abs().max().item())
        rows = [("scene", f"{self.scene + 1} of {self.scenes}"), ("result", "paused" if self.paused else self.outcome),
                ("tower", f"{int(env.reward.height[0])} cubes"), ("time", f"{int(env.clock[0]) / 15:.1f} s"),
                ("speed", f"{SPEEDS[self.speed]:g}x"), ("", ""), ("physics", LABELS[PRESETS[self.preset]]),
                ("servo delay", f"{1000 * model.actuator_delay[0]:.0f} ms"),
                ("largest joint error", f"{zero:.1f} deg"),
                ("cube friction", f"{model.geom('cube_0').friction[0]:.2f}"),
                ("cube weights", ", ".join(f"{1000 * model.body(f'cube_{i}').mass[0]:.1f}" for i in range(3)) + " g")]
        return "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)


KEYS = ("right / left\nenter\nspace\nup / down\npage up / down", "next / previous scene\nreplay\npause\nspeed\nharder / easier physics")


def window(demo: Demo, seconds: float | None) -> None:
    import mujoco.viewer

    keys: queue.Queue[int] = queue.Queue()              # the callback runs on the viewer's thread
    with mujoco.viewer.launch_passive(demo.model, demo.data, key_callback=keys.put, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:], viewer.cam.distance = (0.18, 0, 0.06), 0.75
        viewer.cam.azimuth, viewer.cam.elevation = 140, -28
        font, grid = mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos
        began, due, frame = time.time(), time.time(), 0
        while viewer.is_running() and (seconds is None or time.time() - began < seconds):
            while not keys.empty():
                demo.press(keys.get())
                frame = 0
            if not demo.paused:
                if frame % FRAMES == 0:
                    demo.step()
                frame += 1
            with viewer.lock():
                demo.pose(1.0 if demo.ended else ((frame - 1) % FRAMES + 1) / FRAMES)
            viewer.set_texts([(font, grid.mjGRID_TOPLEFT, *demo.caption()), (font, grid.mjGRID_BOTTOMLEFT, *KEYS)])
            viewer.sync()
            due = max(due + 1 / (15 * FRAMES * SPEEDS[demo.speed]), time.time())
            time.sleep(max(0.0, due - time.time()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=Path("runs/rl-s0b/best.pt"))
    parser.add_argument("--physics", choices=PRESETS, default="measured")
    parser.add_argument("--seconds", type=float, help="close by itself after this long")
    args = parser.parse_args()
    if not args.checkpoint.exists():
        parser.error(f"{args.checkpoint} does not exist; give the path of a trained policy")
    window(Demo(args.checkpoint, physics=args.physics), args.seconds)


if __name__ == "__main__":
    main()
