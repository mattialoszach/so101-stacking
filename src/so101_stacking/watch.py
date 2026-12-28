"""Watch the newest policy of a training run on a grid of robots, in real time.

    uv run mjpython -m so101_stacking.watch runs/two-v2-s0             # macOS; plain python on Linux
    uv run python -m so101_stacking.watch runs/two-v2-s0 --picture grid.png

Training itself draws nothing. This runs its own few worlds and reloads the policy whenever a new one is saved.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from .env import QPOS, EnvConfig, StackEnv
from .train import make_policy
from .twin.scene import build_model

SPACING = 0.75           # metres between robots


class Show:
    def __init__(self, run: Path, worlds: int):
        self.file = run / "last.pt"
        if not self.file.exists():
            raise SystemExit(f"{self.file} does not exist yet; training saves its first policy within a minute")
        saved = torch.load(self.file, weights_only=False)
        settings = saved["config"]["env"] | {"worlds": worlds, "bank": max(64, worlds), "threads": 2, "starts": {"scatter": 1.0}}
        self.env = StackEnv(EnvConfig(**settings), seed=int(time.time()))
        self.policy = make_policy(saved["config"], self.env)
        self.obs, self.stamp = self.env.observe(), 0.0
        self.reload()
        self.model = build_model(self.env.physics.config)            # training's own model has no visual meshes
        self.data = mujoco.MjData(self.model)
        self.model.geom("table").size[:2] = 0                       # endless floor
        self.model.vis.headlight.ambient[:], self.model.vis.headlight.diffuse[:] = 0.45, 0.55    # the lamp lights one robot only
        self.model.light_active[:] = 0
        self.option = mujoco.MjvOption()
        columns = int(np.ceil(np.sqrt(worlds)))
        self.places = [(SPACING * (i // columns), SPACING * (i % columns - columns // 2), 0) for i in range(worlds)]
        self.centre = np.array([SPACING * (columns - 1) / 2 + 0.2, 0, 0])
        self.width = SPACING * columns

    def reload(self) -> None:
        if (stamp := self.file.stat().st_mtime) == self.stamp:
            return
        try:
            saved = torch.load(self.file, weights_only=False)
        except (RuntimeError, EOFError):                            # training is writing it right now
            return
        self.policy.load_state_dict(saved["policy"])
        self.result, self.stamp = saved["result"], stamp

    @torch.no_grad()
    def step(self) -> None:
        self.obs = self.env.step(self.policy.act(self.obs))[0]

    def pose(self, world: int) -> None:
        self.data.qpos[:] = self.env.state[world, QPOS:QPOS + self.model.nq]
        mujoco.mj_kinematics(self.model, self.data)

    def draw(self, scene: mujoco.MjvScene, first: int) -> None:
        """Append worlds from `first` on, each shifted to its place in the grid."""
        pert, moving = mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_ALL
        for world in range(first, len(self.places)):
            self.pose(world)
            start = scene.ngeom
            mujoco.mjv_addGeoms(self.model, self.data, self.option, pert, moving, scene)
            for index in range(start, scene.ngeom):
                geom = scene.geoms[index]
                if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
                    geom.rgba[3] = 0                                # one floor is enough
                geom.pos[:] += self.places[world]

    def caption(self) -> str:
        r = self.result
        return f"{r['steps'] / 1e6:.0f} M steps: lifted {r['lifted']:.0%}, two stacked {r['two']:.0%}, three {r['three']:.0%}"


def picture(show: Show, path: Path, seconds: float) -> None:
    from PIL import Image

    for _ in range(int(seconds * 15)):
        show.step()
    show.model.vis.global_.offwidth, show.model.vis.global_.offheight = 1600, 1000
    with mujoco.Renderer(show.model, 1000, 1600, max_geom=60 * len(show.places)) as renderer:
        camera = mujoco.MjvCamera()
        camera.lookat, camera.distance, camera.azimuth, camera.elevation = show.centre, 0.9 * show.width, 180, -40
        show.pose(0)
        mujoco.mj_forward(show.model, show.data)
        renderer.update_scene(show.data, camera)
        show.draw(renderer.scene, 1)
        Image.fromarray(renderer.render()).save(path)
    print(show.caption())


def window(show: Show, seconds: float | None) -> None:
    import mujoco.viewer

    with mujoco.viewer.launch_passive(show.model, show.data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:], viewer.cam.distance = show.centre, 0.9 * show.width
        viewer.cam.azimuth, viewer.cam.elevation = 180, -40
        began, due = time.time(), time.time()
        while viewer.is_running() and (seconds is None or time.time() - began < seconds):
            show.reload()
            show.step()
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                show.draw(viewer.user_scn, 1)
                show.pose(0)
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, show.caption(), ""))
            viewer.sync()
            due = max(due + 1 / 15, time.time())
            time.sleep(max(0.0, due - time.time()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="training folder, such as runs/two-v2-s0")
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--seconds", type=float, help="stop after this long")
    parser.add_argument("--picture", type=Path, help="save one image instead of opening a window")
    args = parser.parse_args()
    show = Show(args.run, args.worlds)
    if args.picture:
        picture(show, args.picture, args.seconds or 8)
    else:
        window(show, args.seconds)


if __name__ == "__main__":
    main()
