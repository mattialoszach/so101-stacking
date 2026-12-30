"""Camera pictures for thousands of simulated robots, each with its own look.

A look is one episode's camera errors, lamp, colours, table and clutter, drawn from configs/visuals.yaml.
Rendering runs in worker processes that write into shared memory. Works on macOS and, with MUJOCO_GL=egl, on Linux GPUs.
"""
from __future__ import annotations

import multiprocessing as mp
from itertools import pairwise
from multiprocessing import shared_memory

import mujoco
import numpy as np
import yaml

from .twin.cameras import CV_TO_GL
from .twin.scene import CONFIG, CUBES, build_spec, load_config
from .twin.views import HEIGHT, VIEWS, WIDTH

CELL = 0.003                              # metres; meshes are reduced to this resolution
AROUND, FLAT, TEXTURES, PRINTS = 6, 6, 24, 6
SHADES, WIRES = 2, ("upper_arm", "lower_arm", "lower_arm", "wrist", "gripper", "world", "world")      # which part carries each wire
GREEN, WHITE, BLACK = (0.52, 0.72, 0.42), (0.95, 0.95, 0.93), (0.06, 0.06, 0.06)
WHITE_PARTS = ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1")
QPOS = 27                                 # six joints and three free cubes


def load_visuals(preset: str) -> dict:
    return yaml.safe_load((CONFIG.parent / "visuals.yaml").read_text())[preset]


def _texture(rng: np.random.Generator, size: int = 256) -> np.ndarray:
    """Plain-ish surfaces: soft stains, grain along one axis, speckle, or large patches."""
    image = np.zeros((size, size))
    for cells in (4, 8, 16, 32, 64):
        rough = rng.normal(size=(cells + 1, cells + 1))
        stretch = rng.choice([1, 1, 8])
        at = np.linspace(0, cells, size, endpoint=False)
        u, v = np.meshgrid(at, at / stretch)
        i, j, fu, fv = v.astype(int), u.astype(int), u % 1, v % 1
        smooth = ((rough[i, j] * (1 - fu) + rough[i, j + 1] * fu) * (1 - fv) + (rough[i + 1, j] * (1 - fu) + rough[i + 1, j + 1] * fu) * fv)
        image += smooth * rng.uniform(0, 1)
    image = (image - image.mean()) / (image.std() + 1e-6) * rng.uniform(0.02, 0.16)
    tint = 1 + rng.normal(size=3) * 0.15
    return (255 * np.clip(0.82 + image[..., None] * tint, 0, 1)).astype(np.uint8)


def _print(rng: np.random.Generator, size: int = 256) -> np.ndarray:
    """Black marks on paper, like a calibration board: easily mistaken for cubes and shadows."""
    cells = int(rng.choice([8, 16, 32]))
    marks = rng.random((cells, cells)) < rng.uniform(0.2, 0.6)
    if rng.random() < 0.5:
        marks |= np.kron(np.indices((8, 8)).sum(0) % 2, np.ones((cells // 8, cells // 8))) > 0
    paper = np.where(np.kron(marks, np.ones((size // cells, size // cells))) > 0, 0.08, 0.92)
    return (255 * np.repeat(paper[..., None], 3, 2)).astype(np.uint8)


def visual_spec(config: dict | None = None) -> mujoco.MjSpec:
    """The calibrated scene in its real colours, with light meshes, the two views, spare lamp and clutter."""
    config = config or load_config()
    full, spec = build_spec(config).compile(), build_spec(config)
    for mesh in list(spec.meshes):
        i = full.mesh(mesh.name).id
        first, count, face, faces = full.mesh_vertadr[i], full.mesh_vertnum[i], full.mesh_faceadr[i], full.mesh_facenum[i]
        # Back to the file's own frame, because compiling recentres again.
        turn = np.empty(9)
        mujoco.mju_quat2Mat(turn, full.mesh_quat[i])
        points = full.mesh_vert[first:first + count].astype(float) @ turn.reshape(3, 3).T + full.mesh_pos[i]
        _, group, number = np.unique(np.round(points / CELL).astype(int), axis=0, return_inverse=True, return_counts=True)
        group = group.ravel()
        merged = np.stack([np.bincount(group, points[:, axis]) for axis in range(3)], 1) / number[:, None]
        triangles = group[full.mesh_face[face:face + faces]]
        a, b, c = triangles.T
        triangles = np.unique(triangles[(a != b) & (b != c) & (a != c)], axis=0)
        mesh.file, mesh.scale, mesh.refpos, mesh.refquat = "", [1, 1, 1], [0, 0, 0], [1, 0, 0, 0]
        mesh.uservert, mesh.userface = merged.astype(np.float32).ravel(), triangles.astype(np.int32).ravel()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    for material in spec.materials:
        part = material.name.removesuffix("_material")
        colour = BLACK if part.startswith("sts3215") or "mounting_plate" in part else WHITE if part in WHITE_PARTS else GREEN
        material.rgba = [*colour, 1]
    for name, view in VIEWS.items():
        camera = spec.camera(name)
        camera.resolution = [WIDTH, HEIGHT]
        camera.sensor_size = [WIDTH * 1e-6, HEIGHT * 1e-6]
        camera.focal_pixel = [view.K[0, 0], view.K[1, 1]]
        camera.principal_pixel = [(WIDTH - 1) / 2 - view.K[0, 2], (HEIGHT - 1) / 2 - view.K[1, 2]]
    rng = np.random.default_rng(0)
    for number in range(TEXTURES):
        spec.add_texture(name=f"surface_{number}", type=mujoco.mjtTexture.mjTEXTURE_2D, width=256, height=256, nchannel=3,
                         data=_texture(rng).ravel())
        material = spec.add_material(name=f"surface_{number}", texrepeat=[2, 2], specular=0.2, shininess=0.3)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"surface_{number}"
    spec.light("lamp").diffuse = [0.45, 0.45, 0.45]
    for number in range(PRINTS):
        spec.add_texture(name=f"print_{number}", type=mujoco.mjtTexture.mjTEXTURE_2D, width=256, height=256, nchannel=3,
                         data=_print(rng).ravel())
        material = spec.add_material(name=f"print_{number}", texrepeat=[1, 1], specular=0.1, shininess=0.1)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"print_{number}"
    world, box = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX
    none = {"contype": 0, "conaffinity": 0}
    world.add_light(name="second", pos=[0.3, 0.7, 1.2], dir=[0, -0.5, -0.85], diffuse=[0, 0, 0], castshadow=False)
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, -0.7], size=[3, 3, 0.1], rgba=[0.2, 0.13, 0.1, 1], **none)
    for number in range(AROUND):
        world.add_geom(name=f"around_{number}", type=box, size=[0.02] * 3, rgba=[0, 0, 0, 0], **none)
    for number in range(FLAT):
        world.add_geom(name=f"flat_{number}", type=box, size=[0.02, 0.02, 0.0003], rgba=[0, 0, 0, 0], **none)
    for number in range(SHADES):                                        # above the cameras: only their shadows are seen
        world.add_geom(name=f"shade_{number}", type=box, size=[0.02] * 3, rgba=[0, 0, 0, 0], **none)
    for number, part in enumerate(WIRES):
        (world if part == "world" else spec.body(part)).add_geom(name=f"wire_{number}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.002, 0.02, 0],
                                                                rgba=[0, 0, 0, 0], mass=0, **none)
    spec.visual.quality.shadowsize = 2048
    spec.visual.quality.offsamples = 4
    return spec


def _turn(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """`quat` followed by a small rotation, given as a rotation vector in its own frame."""
    angle, out = np.linalg.norm(vector), np.empty(4)
    small = np.r_[np.cos(angle / 2), np.sin(angle / 2) * vector / max(angle, 1e-12)]
    mujoco.mju_mulQuat(out, quat, small)
    return out


class Painter:
    """One renderer, opened by the first `paint`, which draws one robot from both cameras."""

    def __init__(self, visuals: dict):
        self.visuals = visuals
        self.model = visual_spec().compile()
        self.model.geom_sameframe[self.model.geom_bodyid == 0] = 0    # these geoms move, so no shortcuts in kinematics
        self.wires, self.shades = ([self.model.geom(f"{kind}_{i}").id for i in range(n)] for kind, n in (("wire", len(WIRES)), ("shade", SHADES)))
        self.model.geom_sameframe[self.wires] = 0
        self.data = mujoco.MjData(self.model)
        self.renderer, m = None, self.model
        self.fields = ("cam_pos", "cam_quat", "cam_intrinsic", "light_pos", "light_dir", "light_diffuse", "light_castshadow",
                       "mat_rgba", "mat_specular", "geom_rgba", "geom_matid", "geom_pos", "geom_quat", "geom_size")
        self.plain = {name: getattr(m, name).copy() for name in self.fields}
        if "topdown_pose" in visuals:                                    # a student from before the camera moved, tested with its own camera
            pose, camera = np.array(visuals["topdown_pose"]), m.camera("topdown").id
            self.plain["cam_pos"][camera] = pose[:3, 3]
            mujoco.mju_mat2Quat(self.plain["cam_quat"][camera], (pose[:3, :3] @ CV_TO_GL).ravel())
        self.ambient = m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy()
        self.id = {name: m.geom(name).id for name in (*CUBES, "table", "floor")}
        self.around = [m.geom(f"around_{i}").id for i in range(AROUND)]
        self.flat = [m.geom(f"flat_{i}").id for i in range(FLAT)]
        self.cameras = [m.camera(name).id for name in VIEWS]
        self.arm = [i for i in range(m.nmat) if not m.material(i).name.startswith(("surface", "print"))]
        self.looks: dict[int, dict] = {}

    def look(self, seed: int) -> dict:
        """All model fields of one episode's appearance."""
        if seed in self.looks:
            return self.looks[seed]
        rng, v, m = np.random.default_rng([seed, 7]), self.visuals, self.model
        f = {name: value.copy() for name, value in self.plain.items()}
        ambient, head = 0.4, 0.25
        for name, key in (("topdown", "topdown_camera"), ("wristcam", "wrist_camera")):
            if key in v:
                camera, wide = m.camera(name).id, v[key]
                f["cam_pos"][camera] += rng.uniform(-1, 1, 3) * wide["shift_m"]
                f["cam_quat"][camera] = _turn(f["cam_quat"][camera], np.deg2rad(rng.uniform(-1, 1, 3) * wide["turn_deg"]))
                f["cam_intrinsic"][camera, :2] *= 1 + rng.uniform(-1, 1) * wide["zoom"]
        lamp, second = m.light("lamp").id, m.light("second").id
        if "lamp" in v:
            wide = v["lamp"]
            for light, spread in ((lamp, wide["shift_m"]), (second, 0.8)):
                f["light_pos"][light] += rng.uniform(-1, 1, 3) * spread * [1, 1, 0.5]
                aim = np.r_[rng.uniform(0.1, 0.35), rng.uniform(-0.15, 0.15), 0] - f["light_pos"][light]
                f["light_dir"][light] = aim / np.linalg.norm(aim)
            warm = 1 + rng.uniform(-1, 1, 3) * 0.1
            f["light_diffuse"][lamp] = rng.uniform(*wide["bright"]) * warm
            f["light_diffuse"][second] = (rng.random() < wide["second"]) * rng.uniform(0.05, 0.3) * warm
            f["light_castshadow"][lamp] = rng.random() >= wide["no_shadow"]
            ambient, head = rng.uniform(*wide["ambient"]), rng.uniform(0.05, 0.4)
        if "colours" in v:
            wide, table = v["colours"], self.id["table"]
            common, dim = rng.uniform(-1, 1, 3) * wide["cube"], rng.uniform(*wide["cube_dim"])
            for name in CUBES:
                f["geom_rgba"][self.id[name], :3] = np.clip(dim * f["geom_rgba"][self.id[name], :3] + common + rng.uniform(-0.02, 0.02, 3), 0, 1)
            for material in self.arm:
                change = rng.uniform(-1, 1, 3) * wide["arm"] * 0.3 + rng.uniform(-1, 1) * wide["arm"]
                if rng.random() < wide["arm"]:                                # printed parts may have other colours
                    f["mat_rgba"][material, :3] = rng.choice([GREEN, WHITE, BLACK])
                f["mat_rgba"][material, :3] = np.clip(f["mat_rgba"][material, :3] + change, 0.01, 1)
                f["mat_specular"][material] = rng.uniform(0, 0.6)
            f["geom_rgba"][table, :3] = np.clip(rng.uniform(*wide["table"]) * (1 + rng.uniform(-1, 1, 3) * wide["table_tint"]), 0, 1)
            if rng.random() < wide["textured"]:
                f["geom_matid"][table] = m.material(f"surface_{rng.integers(TEXTURES)}").id
            f["geom_pos"][table, 0] = 0.6 + rng.uniform(-0.15, 0.0)          # the near table edge lies beside the base
            f["geom_rgba"][self.id["floor"], :3] = rng.uniform(0.02, 0.5) * rng.uniform(0.6, 1, 3)
        top = f["geom_pos"][self.id["table"], 2]
        if "clutter" in v:
            for number in range(rng.integers(v["clutter"]["around"] + 1)):
                geom = self.around[number]
                while True:                                                 # anywhere but the work area
                    x, y = rng.uniform([-0.1, -0.6], [0.8, 0.6])
                    if x > 0.45 or abs(y) > 0.27:
                        break
                size = rng.uniform(0.008, 0.07, 3)
                f["geom_size"][geom], f["geom_pos"][geom] = size, [x, y, top + size[2]]
                f["geom_rgba"][geom] = [*rng.uniform(0.03, 0.95, 3), 1]
                spin = rng.uniform(0, np.pi)
                f["geom_quat"][geom] = [np.cos(spin), 0, 0, np.sin(spin)]
            for number in range(rng.integers(v["clutter"]["flat"] + 1)):    # sheets, tape and marks lying on the table
                geom, spin = self.flat[number], rng.uniform(0, np.pi)
                f["geom_size"][geom, :2] = rng.uniform(0.003, 0.02, 2) if rng.random() < 0.6 else rng.uniform(0.03, 0.15, 2)
                f["geom_pos"][geom] = [*rng.uniform([0.05, -0.3], [0.5, 0.3]), top + 0.0001 * number]
                f["geom_rgba"][geom] = [*rng.uniform(0.03, 0.98, 3), 1]
                kind = rng.random()
                if kind < 0.3:                                              # tape close to the cube colour
                    f["geom_rgba"][geom, :3] = np.clip([0.1, 0.5, 0.75] + rng.uniform(-0.12, 0.12, 3), 0, 1)
                    f["geom_size"][geom, :2] = rng.uniform(0.006, 0.012), rng.uniform(0.015, 0.03)
                elif kind < 0.55:                                           # printed paper
                    f["geom_rgba"][geom, :3] = rng.uniform(0.7, 1)
                    f["geom_matid"][geom] = m.material(f"print_{rng.integers(PRINTS)}").id
                    f["geom_size"][geom, :2] = rng.uniform(0.05, 0.14, 2)
                f["geom_quat"][geom] = [np.cos(spin), 0, 0, np.sin(spin)]
        if "books" in v:
            sides = rng.permutation(4)
            for number in range(v["books"]):
                body, title, side = self.around[number], self.flat[number], sides[number % 4]
                size, spin = np.r_[rng.uniform(0.07, 0.09), rng.uniform(0.10, 0.12), rng.uniform(0.01, 0.02)], rng.normal() * 0.25
                x, y = [(rng.uniform(0.15, 0.3), 0.40), (rng.uniform(0.15, 0.3), -0.40), (0.55, rng.uniform(0.08, 0.2)),
                        (0.55, -rng.uniform(0.08, 0.2))][side]                # around the work area, out of the arm's way
                turn = [np.cos(spin / 2), 0, 0, np.sin(spin / 2)]
                f["geom_size"][body], f["geom_pos"][body], f["geom_quat"][body] = size, [x, y, top + size[2]], turn
                f["geom_rgba"][body] = [*[(0.05, 0.06, 0.10), (0.45, 0.10, 0.08), (0.80, 0.76, 0.66), (0.10, 0.25, 0.16)][number % 4], 1]
                f["geom_size"][title] = [size[0] * 0.25, size[1] * 0.8, 0.0003]
                f["geom_pos"][title], f["geom_quat"][title] = [x, y, top + 2 * size[2] + 0.0003], turn
                f["geom_rgba"][title] = [*[(0.85, 0.45, 0.30), (0.9, 0.85, 0.7), (0.2, 0.2, 0.25), (0.85, 0.75, 0.3)][number % 4], 1]
        if "lamp" in v:                                                     # some lamps stand where the real one does, some anywhere around the table
            rng, real = np.random.default_rng([seed, 13]), v["lamp"].get("real", {"share": 0})
            kind, place = rng.random(), None
            if kind < real["share"]:
                place = np.array(real["at"]) + rng.uniform(-1, 1, 3) * real["shift_m"]
            elif kind < real["share"] + v["lamp"].get("around", 0):
                height, across, up = rng.uniform(1.0, 2.1), rng.uniform(-np.pi, np.pi), np.deg2rad(rng.uniform(38, 75))
                place = np.array([0.24 + np.cos(across) * height / np.tan(up), np.sin(across) * height / np.tan(up), height])
            if place is not None:
                aim = np.r_[rng.uniform(0.1, 0.35), rng.uniform(-0.15, 0.15), 0] - place
                f["light_pos"][lamp], f["light_dir"][lamp] = place, aim / np.linalg.norm(aim)
        rng = np.random.default_rng([seed, 11])                             # its own numbers, so the choices above stay as they were
        if rng.random() < v.get("front", {}).get("share", 0):               # a window or lamp behind the camera: cube fronts outshine their tops
            across, up = np.deg2rad(rng.uniform([-75, 8], [75, 40]))
            toward = np.array([np.cos(across) * np.cos(up), np.sin(across) * np.cos(up), np.sin(up)])
            f["light_pos"][second], f["light_dir"][second] = [0.24, 0, top] + 1.5 * toward, -toward
            f["light_diffuse"][second] = rng.uniform(*v["front"]["bright"]) * (1 + rng.uniform(-1, 1, 3) * 0.1)
            ambient, head = rng.uniform(*v["front"]["ambient"]), rng.uniform(0, 0.12)
        if rng.random() < v.get("shade", 0):                                # people, shelves and lamp arms between the lamp and the table
            for geom in self.shades[:rng.integers(1, SHADES + 1)]:
                spot, height = np.r_[rng.uniform([0.12, -0.18], [0.36, 0.18]), top], rng.uniform(0.72, 0.85)
                along, spin = height / max(f["light_pos"][lamp][2], 0.95), rng.uniform(0, np.pi)
                f["geom_pos"][geom] = spot + along * (f["light_pos"][lamp] - spot)
                f["geom_size"][geom] = [rng.uniform(0.005, 0.06), rng.uniform(0.05, 0.25), 0.004]
                f["geom_quat"][geom], f["geom_rgba"][geom] = [np.cos(spin), 0, 0, np.sin(spin)], [0.3, 0.3, 0.3, 1]
        if rng.random() < v.get("wires", 0):
            for geom, part in zip(self.wires, WIRES, strict=True):
                if rng.random() < 0.3:
                    continue
                f["geom_size"][geom, :2] = rng.uniform(0.001, 0.0025), rng.uniform(0.02, 0.06)
                tilt = rng.normal(size=4) * 0.25
                if part == "world":                                         # lying beside the base or along the edge of the work area
                    f["geom_pos"][geom] = [rng.uniform(0.0, 0.35), rng.choice([-1, 1]) * rng.uniform(0.15, 0.35), top + 0.003]
                    f["geom_size"][geom, 1], spin = rng.uniform(0.04, 0.15), rng.uniform(0, np.pi)
                    turn = np.array([1, np.cos(spin), np.sin(spin), 0]) / np.sqrt(2)          # flat, in any direction
                else:
                    middle = {"upper_arm": [-0.06, 0, 0], "lower_arm": [-0.07, 0, 0], "wrist": [0, -0.03, 0], "gripper": [0, 0, 0.02]}[part]
                    f["geom_pos"][geom] = middle + rng.uniform(-1, 1, 3) * [0.03, 0.03, 0.02] + [0, 0, rng.choice([-1, 1]) * 0.03 if part != "gripper" else 0]
                    turn = np.array([1, 0, 1, 0]) / np.sqrt(2) + tilt * (3 if part == "gripper" else 1)
                f["geom_quat"][geom] = turn / np.linalg.norm(turn)
                f["geom_rgba"][geom] = [*[(0.03, 0.03, 0.03), (0.03, 0.03, 0.03), (0.6, 0.05, 0.05), (0.8, 0.8, 0.75), (0.75, 0.6, 0.1)][rng.integers(5)], 1]
            board = m.geom("wristcam_body").id
            f["geom_size"][board, :2] = rng.uniform(0.014, 0.021, 2)
            if rng.random() < 0.5:                                          # its electronics
                f["geom_matid"][board], f["geom_rgba"][board, :3] = m.material(f"print_{rng.integers(PRINTS)}").id, rng.uniform(0.1, 0.4)
        self.looks[seed] = {"fields": f, "ambient": ambient, "head": head}
        if len(self.looks) > 4000:
            self.looks.pop(next(iter(self.looks)))
        return self.looks[seed]

    def paint(self, qpos: np.ndarray, seed: int, table_z: float, sizes: np.ndarray, out: np.ndarray, wrist_qpos=None) -> np.ndarray:
        """`out` is (2, H, W, 3). Returns both camera poses, OpenCV convention, as (2, 3, 4).

        The two cameras lag differently, so each may show its own moment.
        """
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        m, look = self.model, self.look(int(seed))
        for name, value in look["fields"].items():
            getattr(m, name)[:] = value
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = look["ambient"], look["head"]
        change = table_z - m.geom_pos[self.id["table"], 2]
        m.geom_pos[[self.id["table"], *self.around, *self.flat], 2] += change
        for name, size in zip(CUBES, sizes, strict=True):
            m.geom_size[self.id[name]] = size / 2
        poses = np.empty((2, 3, 4))
        for number, camera in enumerate(self.cameras):
            if number == 0 or wrist_qpos is not None:
                self.data.qpos[:] = qpos if number == 0 else wrist_qpos
                mujoco.mj_kinematics(m, self.data)
                mujoco.mj_camlight(m, self.data)
            self.renderer.update_scene(self.data, camera)
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            self.renderer.render(out=out[number])
            poses[number, :, :3] = self.data.cam_xmat[camera].reshape(3, 3) @ CV_TO_GL
            poses[number, :, 3] = self.data.cam_xpos[camera]
        return poses


def _share(shape, dtype, name=None):
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    block = shared_memory.SharedMemory(name=name, create=name is None, size=size)
    return block, np.ndarray(shape, dtype, buffer=block.buf)


def _layout(worlds: int) -> dict:
    return {"images": ((worlds, 2, HEIGHT, WIDTH, 3), np.uint8), "qpos": ((worlds, 2, QPOS), np.float64), "seed": ((worlds,), np.int64),
            "table": ((worlds,), np.float64), "wanted": ((worlds,), np.bool_), "sizes": ((worlds, 3), np.float64), "poses": ((worlds, 2, 3, 4), np.float64)}


def _work(connection, names, worlds, visuals):
    shared = {key: _share(shape, dtype, names[key]) for key, (shape, dtype) in _layout(worlds).items()}
    a = {key: array for key, (_, array) in shared.items()}
    try:
        painter = Painter(visuals)
        connection.send("ready")
        while (job := connection.recv()) is not None:
            for i in range(*job):
                if not a["wanted"][i]:
                    continue
                a["poses"][i] = painter.paint(a["qpos"][i, 0], a["seed"][i], a["table"][i], a["sizes"][i], a["images"][i], a["qpos"][i, 1])
            connection.send("done")
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception as error:                # tell the parent instead of leaving it waiting
        connection.send(repr(error))
        raise


class Studio:
    """Worker processes that draw every world. Start with `start`, collect with `wait`, so physics can run meanwhile."""

    def __init__(self, worlds: int, visuals: dict, processes: int = 8):
        self.worlds, context = worlds, mp.get_context("spawn")
        self.shared = {key: _share(*spec) for key, spec in _layout(worlds).items()}
        self.array = {key: array for key, (_, array) in self.shared.items()}
        names = {key: block.name for key, (block, _) in self.shared.items()}
        edges = np.linspace(0, worlds, processes + 1).astype(int)
        self.parts, self.workers = list(pairwise(edges)), []
        for _ in self.parts:
            ours, theirs = context.Pipe()
            process = context.Process(target=_work, args=(theirs, names, worlds, visuals), daemon=True)
            process.start()
            theirs.close()
            self.workers.append((process, ours))
        self._collect("ready")

    def _collect(self, expected: str) -> None:
        for _, connection in self.workers:
            answer = connection.recv()
            if answer != expected:
                raise RuntimeError(f"render worker failed: {answer}")

    def start(self, qpos: np.ndarray, seeds: np.ndarray, table: np.ndarray, sizes: np.ndarray, wanted=True) -> None:
        """`qpos` is (N, 2, 27): what each camera saw at its own moment. Worlds that are not `wanted` keep their old pictures."""
        for key, value in (("wanted", wanted), ("qpos", qpos), ("seed", seeds), ("table", table), ("sizes", sizes)):
            self.array[key][:] = value
        for part, (_, connection) in zip(self.parts, self.workers, strict=True):
            connection.send(part)

    def wait(self) -> tuple[np.ndarray, np.ndarray]:
        """Images (N, 2, H, W, 3) and camera poses. Both are overwritten by the next `start`."""
        self._collect("done")
        return self.array["images"], self.array["poses"]

    def close(self) -> None:
        for process, connection in self.workers:
            connection.send(None)
            process.join(5)
        self.array.clear()
        for block, _ in self.shared.values():
            block.close()
            block.unlink()
        self.shared.clear()
