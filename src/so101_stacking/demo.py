"""Step through random scenes and watch a trained policy stack, one robot at a time.

    uv run mjpython -m so101_stacking.demo                                  # macOS; plain python on Linux
    uv run mjpython -m so101_stacking.demo runs/careful-both-s0/best.pt     # a camera student and the pictures it gets
    uv run mjpython -m so101_stacking.demo runs/careful-*-s0/best.pt        # several policies; keys 6 to 9 switch, on the same scene

Right / left arrow: next / previous scene.  Enter: replay.  Space: pause.
Up / down arrow: faster / slower playback.  Page up / page down: harder / easier physics.
Camera students only.  Home: usual, shifted or home looks (`home` imitates the real setup).  End: arm speed, as `--speed` of `hardware.stack`.
"""
from __future__ import annotations

import argparse
import json
import queue
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from .env import QPOS, EnvConfig, StackEnv
from .eyes import augment
from .render import Painter, load_visuals
from .rewards import RewardConfig
from .student import CENTRE, Cameras, make_student
from .train import make_policy, pick_device
from .twin.cameras import CALIBRATION
from .twin.scene import build_model

FIRST = 54                                              # key 6; MuJoCo's viewer uses 0 to 5 itself
RIGHT, LEFT, DOWN, UP, PAGE_UP, PAGE_DOWN, HOME, END, ENTER, SPACE = 262, 263, 264, 265, 266, 267, 268, 269, 257, 32
PRESETS, SPEEDS, FRAMES = ("none", "measured", "wide"), (0.25, 0.5, 1.0, 2.0), 4
LOOKS, ARM_SPEEDS = ("train", "shifted", "home"), (1.0, 0.75, 0.5)
LOOK_LABELS = {"train": "random", "shifted": "shifted, beyond training", "home": "like the real setup"}
LABELS = {"none": "nominal", "measured": "varied robots", "wide": "harsh variation"}


class Demo:
    more = ()                                           # keys that also start the scene again

    def __init__(self, checkpoint: Path, scenes: int = 200, seed: int = 90_000, physics: str = "measured", looks: str = "train"):
        saved = torch.load(checkpoint, weights_only=False)
        self.settings = saved["config"]["env"] | {"worlds": 1, "threads": 1, "bank": scenes, "starts": {"scatter": 1.0}, "cube_error": 0.0}
        self.reward, self.seed, self.scenes = RewardConfig(**saved["config"]["reward"]), seed, scenes
        self.envs: dict[str, StackEnv] = {}
        self.preset, self.scene, self.speed, self.paused = PRESETS.index(physics), 0, 2, False
        self.looks = LOOKS.index(looks)
        self.load_scene()
        self.prepare(saved)
        self.load_scene()                               # building the policy drew sensor noise; start the scene afresh
        self.model = self.build()
        self.model.vis.headlight.ambient[:], self.model.vis.headlight.diffuse[:] = 0.3, 0.4
        self.data = mujoco.MjData(self.model)

    def prepare(self, saved: dict) -> None:
        self.policy = make_policy(saved["config"], self.env)
        self.policy.load_state_dict(saved["policy"])

    def build(self) -> mujoco.MjModel:
        return build_model(self.env.physics.config)

    def act(self) -> torch.Tensor:
        return self.policy.act(self.obs)

    def close(self) -> None:
        pass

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
        self.obs, _, ended, cut, info = self.env.step(self.act())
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
        if key in (RIGHT, LEFT, PAGE_UP, PAGE_DOWN, ENTER, *self.more):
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
                ("playback", f"{SPEEDS[self.speed]:g}x"), ("", ""), ("physics", LABELS[PRESETS[self.preset]]),
                ("servo delay", f"{1000 * model.actuator_delay[0]:.0f} ms"),
                ("largest joint error", f"{zero:.1f} deg"),
                ("cube friction", f"{model.geom('cube_0').friction[0]:.2f}"),
                ("cube weights", ", ".join(f"{1000 * model.body(f'cube_{i}').mass[0]:.1f}" for i in range(3)) + " g")]
        return "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)


class StudentDemo(Demo):
    """A camera student on the same scenes, with the late and altered pictures it is tested with."""

    more = (HOME, END)

    def prepare(self, saved: dict) -> None:
        self.lag, self.device = saved["config"]["lag"], pick_device()
        self.place = camera_of(saved)
        self.policy = make_student(saved["config"], *saved["sizes"]).to(self.device).eval()
        self.policy.load_state_dict(saved["student"])
        self.eyes: dict[tuple[str, str], Cameras] = {}
        self.arm, self.home = 0, Painter(load_visuals("home"))
        self.fields = [name for name in self.home.fields if not name.startswith("cam")]

    def load_scene(self) -> None:
        super().load_scene()
        if not hasattr(self, "eyes"):
            return                                      # first call, before there is a student
        name = PRESETS[self.preset], LOOKS[self.looks]
        if name not in self.eyes:
            self.eyes[name] = Cameras(self.env, load_visuals(name[1]) | self.place, self.lag, 1, 0)
        self.cameras, self.faults = self.eyes[name], load_visuals(name[1])["images"]
        self.cameras.seed = self.seed + self.scene      # its own look for every scene
        self.cameras.measure()
        self.cameras.restart()
        self.env.horizon = int(self.env.cfg.seconds * 15 / ARM_SPEEDS[self.arm])
        torch.manual_seed(self.seed + self.scene)
        self.memory = self.policy.start(1, self.device) if hasattr(self.policy, "start") else None
        self.look()
        # The window shows the real setup in the home look and a plain scene otherwise.
        look = self.home.look(int(self.cameras.looks[0]))["fields"] if name[1] == "home" else self.home.plain
        for field in self.fields:
            getattr(self.home.model, field)[:] = look[field]

    def build(self) -> mujoco.MjModel:
        return self.home.model

    def look(self) -> None:
        self.cameras.shoot()
        images, _ = self.cameras.develop()
        self.seen = augment(torch.as_tensor(images.copy()).to(self.device), self.faults)
        with torch.no_grad():
            out = self.policy(self.seen, self.obs["robot"].to(self.device), self.cameras.when.to(self.device), self.memory,
                              self.cameras.fresh.to(self.device))
        self.memory, self.action = out["state"], out["action"].cpu().clamp(-1, 1)
        self.guess = (out["cubes"][0, :, 3:6].cpu() / 10 + CENTRE + torch.tensor([0, 0, self.env.physics.table])).numpy()

    def act(self) -> torch.Tensor:
        action = self.action.clone()
        action[:, :5] *= ARM_SPEEDS[self.arm]
        return action

    def step(self) -> None:
        if not self.ended:
            super().step()
            self.look()

    def press(self, key: int) -> None:
        if key == HOME:
            self.looks = (self.looks + 1) % len(LOOKS)
        elif key == END:
            self.arm = (self.arm + 1) % len(ARM_SPEEDS)
        super().press(key)

    def pictures(self) -> np.ndarray:
        """What the student was given last, top-down above wrist."""
        views = (self.seen[0] / 4 + 0.5).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()
        return np.ascontiguousarray(np.concatenate(views))

    def caption(self) -> tuple[str, str]:
        names, values = super().caption()
        truth = self.after[6:27].reshape(3, 7)[self.env.order[0].numpy(), :3]
        error = 1000 * np.linalg.norm(self.guess - truth, axis=1)
        return (f"{names}\n\nlooks\narm speed\ncube estimates off by",
                f"{values}\n\n{LOOK_LABELS[LOOKS[self.looks]]}\n{ARM_SPEEDS[self.arm]:.0%}\n{', '.join(f'{e:.0f}' for e in error)} mm")

    def close(self) -> None:
        for cameras in self.eyes.values():
            cameras.studio.close()


def camera_of(saved: dict) -> dict:
    """The top-down camera a student was trained with, as an addition to a look. Old checkpoints do not say, so theirs is on file."""
    pose = saved.get("T_base_topdown") or json.loads((CALIBRATION / "topdown_until_20261230.json").read_text())["T_base_topdown"]
    return {"topdown_pose": pose}


class SwitchDemo(StudentDemo):
    """Several policies, camera students or state teachers, that take turns on the same scenes. The first must be a camera student."""

    kept = ("settings", "reward", "envs", "eyes", "policy", "place")

    def __init__(self, checkpoints: list[Path], **settings):
        self.names, self.files = [path.parent.name for path in checkpoints], checkpoints
        self.choice, self.parts = 0, {}
        super().__init__(checkpoints[0], **settings)

    def switch(self, number: int) -> None:
        self.parts[self.choice] = {name: getattr(self, name) for name in self.kept}
        self.choice = number
        if number in self.parts:
            vars(self).update(self.parts[number])
        else:
            saved = torch.load(self.files[number], weights_only=False, map_location="cpu")
            self.settings = self.settings | {k: v for k, v in saved["config"]["env"].items() if k not in ("worlds", "threads", "bank", "starts", "cube_error")}
            for name in ("speed", "smooth", "cube_order"):           # older checkpoints do not have these
                if name not in saved["config"]["env"]:
                    self.settings.pop(name, None)
            self.reward, self.envs, self.eyes = RewardConfig(**saved["config"]["reward"]), {}, {}
            Demo.load_scene(self)
            if "student" in saved:
                self.policy, self.place = make_student(saved["config"], *saved["sizes"]).to(self.device).eval(), camera_of(saved)
                self.policy.load_state_dict(saved["student"])
            else:
                self.policy, self.place = make_policy(saved["config"], self.env), {}
                self.policy.load_state_dict(saved["policy"])
        self.load_scene()

    def look(self) -> None:
        if hasattr(self.policy, "start"):
            super().look()
            return
        self.cameras.shoot()                                         # a teacher knows where the cubes are; the pictures are only for the window
        images, _ = self.cameras.develop()
        self.seen = augment(torch.as_tensor(images.copy()).to(self.device), self.faults)
        with torch.no_grad():
            self.action = self.policy.act(self.obs).clamp(-1, 1)
        self.guess = self.after[6:27].reshape(3, 7)[self.env.order[0].numpy(), :3].copy()

    def press(self, key: int) -> None:
        number = key - FIRST
        if 0 <= number < len(self.files):
            if number != self.choice:
                self.switch(number)
            return
        super().press(key)

    def caption(self) -> tuple[str, str]:
        names, values = super().caption()
        return f"POLICY\n\n{names}", f"{self.names[self.choice]}{'' if hasattr(self.policy, 'start') else ' (exact positions)'}\n\n{values}"


def load_demo(checkpoint: Path, **settings) -> Demo:
    kind = StudentDemo if "student" in torch.load(checkpoint, weights_only=False, map_location="cpu") else Demo
    return kind(checkpoint, **settings)


def mark(scene, places: np.ndarray) -> None:
    """Orange balls where the student believes the cubes are. They are a little wider than a cube, so they show through it."""
    scene.ngeom = len(places)
    for geom, place in zip(scene.geoms, places, strict=False):
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.0155), place, np.eye(3).ravel(), np.array([1, 0.5, 0, 1], np.float32))


KEYS = ("right / left\nenter\nspace\nup / down\npage up / down", "next / previous scene\nreplay\npause\nplayback speed\nharder / easier physics")
STUDENT_KEYS = (KEYS[0] + "\nhome (fn left)\nend (fn right)", KEYS[1] + "\nrandom / shifted / real-setup looks\narm speed")


def window(demo: Demo, seconds: float | None) -> None:
    import mujoco.viewer

    sees = isinstance(demo, StudentDemo)
    help_ = STUDENT_KEYS if sees else KEYS
    if isinstance(demo, SwitchDemo):
        help_ = "\n".join(str(6 + i) for i in range(len(demo.names))) + "\n" + help_[0], "\n".join(demo.names) + "\n" + help_[1]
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
                if sees:
                    mark(viewer.user_scn, demo.guess)
            viewer.set_texts([(font, grid.mjGRID_TOPLEFT, *demo.caption()), (font, grid.mjGRID_BOTTOMLEFT, *help_)])
            if not viewer.is_running():                             # asking a closed window for its size crashes Python
                break
            if sees and viewer.viewport:
                picture = demo.pictures()
                scale = max(1, int(0.4 * viewer.viewport.width / picture.shape[1]))
                picture = np.ascontiguousarray(picture.repeat(scale, 0).repeat(scale, 1))
                high, wide = picture.shape[:2]
                viewer.set_images((mujoco.MjrRect(viewer.viewport.width - wide, viewer.viewport.height - high, wide, high), picture))
            viewer.sync()
            due = max(due + 1 / (15 * FRAMES * SPEEDS[demo.speed]), time.time())
            time.sleep(max(0.0, due - time.time()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, nargs="*", default=[Path("runs/careful-v3/best.pt")], help="up to four, a camera student first")
    parser.add_argument("--physics", choices=PRESETS, default="measured")
    parser.add_argument("--looks", choices=LOOKS, default="train", help="camera students only; `home` imitates the real setup")
    parser.add_argument("--seconds", type=float, help="close by itself after this long")
    args = parser.parse_args()
    if missing := [str(path) for path in args.checkpoint if not path.exists()]:
        parser.error(f"{', '.join(missing)} does not exist; give the path of a trained policy")
    settings = {"physics": args.physics, "looks": args.looks}
    demo = SwitchDemo(args.checkpoint[:4], **settings) if len(args.checkpoint) > 1 else load_demo(args.checkpoint[0], **settings)
    try:
        window(demo, args.seconds)
    finally:
        demo.close()


if __name__ == "__main__":
    main()
