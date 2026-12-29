"""Build the calibrated MuJoCo scene: arm, table, three cubes and both real cameras."""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import yaml

from .cameras import CALIBRATION, CV_TO_GL, Lens
from .fit_geometry import ARM_XML
from .fit_servos import JOINTS as ARM_JOINTS

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "twin.yaml"
CUBES = ("cube_0", "cube_1", "cube_2")
HOME = np.array([0.0, -0.9, 0.9, 1.1, np.pi / 2, 0.6])
# Pinch point between the jaw pads in the gripper body frame, for a held 25 mm cube.
PINCH = np.array([0.0035, 0.0, -0.093])


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _quat(rotation: np.ndarray) -> np.ndarray:
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.asarray(rotation, float).ravel())
    return quat


def _add_camera(body, name: str, pose: np.ndarray, lens: Lens):
    """Pinhole camera at the calibrated pose. Lens distortion is applied to the image, not here."""
    width, height = lens.size
    camera = body.add_camera(name=name, pos=pose[:3, 3], quat=_quat(pose[:3, :3] @ CV_TO_GL))
    camera.resolution = [width, height]
    camera.sensor_size = [width * 1e-6, height * 1e-6]
    camera.focal_pixel = [lens.K[0, 0], lens.K[1, 1]]
    camera.principal_pixel = [(width - 1) / 2 - lens.K[0, 2], (height - 1) / 2 - lens.K[1, 2]]
    return camera


def build_spec(config: dict | None = None) -> mujoco.MjSpec:
    config = config or load_config()
    geometry = json.loads((CALIBRATION / "twin_geometry.json").read_text())
    servos = json.loads((CALIBRATION / "servos.json").read_text())["joints"]
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    spec.modelname = "so101_stacking"
    spec.option.timestep = 1 / config["control"]["physics_hz"]

    # The stock camera mount is on the wrong side of the gripper for this arm.
    spec.delete(spec.body("camera_mount"))
    gripper = spec.body("gripper")
    wrist = np.array(geometry["T_gripper_wristcam"])
    _add_camera(gripper, "wristcam", wrist, Lens.load(CALIBRATION / "wristcam_intrinsics.json"))
    behind = wrist[:3, 3] - 0.012 * wrist[:3, 2]
    gripper.add_geom(name="wristcam_body", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.016, 0.016, 0.010], pos=behind,
                     quat=_quat(wrist[:3, :3]), mass=0.020, rgba=[0.1, 0.1, 0.1, 1])
    gripper.add_site(name="pinch", pos=PINCH, size=[0.002] * 3, group=4)

    # Finger meshes are replaced by boxes: cheaper, and stable against flat cube faces.
    for geom in list(spec.geoms):
        if geom.classname is not None and geom.classname.name == "collision_gripper_mesh":
            spec.delete(geom)
    box = {"type": mujoco.mjtGeom.mjGEOM_BOX, "group": 3, "mass": 0, "condim": 6}
    gripper.add_geom(name="fixed_jaw_back", pos=[-0.0225, 0, -0.064], size=[0.0085, 0.008, 0.022], **box)
    spec.body("moving_jaw_so101_v1").add_geom(name="moving_jaw_back", pos=[-0.0030, -0.043, 0.0189],
                                              size=[0.0053, 0.021, 0.008], **box)
    for geom in spec.geoms:
        if geom.name.startswith(("fixed_jaw", "moving_jaw")):
            geom.friction = [config["jaw_friction"], 0.005, 0.0005]
            geom.priority = 1

    world = spec.worldbody
    table = geometry["table_z_in_base_m"]
    cube = config["cube"]
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0.3, 0, table], size=[0.6, 0.6, 0.02],
                   rgba=[0.82, 0.88, 0.84, 1], friction=[cube["friction"], 0.005, 0.0001])
    world.add_light(name="lamp", pos=[0.1, -0.7, 1.2], dir=[0.1, 0.5, -0.85], diffuse=[0.7, 0.7, 0.7])
    _add_camera(world, "topdown", np.array(geometry["T_base_topdown"]), Lens.load(CALIBRATION / "topdown_intrinsics.json"))
    half = cube["size_m"] / 2
    for index, name in enumerate(CUBES):
        body = world.add_body(name=name, pos=[0.22, 0.07 * (index - 1), table + half])
        body.add_freejoint(name=f"{name}_joint")
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[half] * 3, mass=cube["mass_kg"], condim=4,
                      friction=[cube["friction"], 0.005, 0.0001], rgba=cube["rgba"])

    servo = config["servo"]
    for name in (*ARM_JOINTS, "gripper"):
        fitted = servos[name] | {"p": servo["p"], "torque_limit_nm": servo["torque_limit_nm"]} \
            if name in servos else servo["gripper"]
        kp = fitted["kp_per_p"] * fitted["p"] * servo["kp_scale"].get(name, 1.0)
        actuator, joint = spec.actuator(name), spec.joint(name)
        kv = fitted["kv"] * servo["kv_scale"].get(name, 1.0)
        actuator.gainprm[0], actuator.biasprm[1], actuator.biasprm[2] = kp, -kp, -kv
        actuator.delay = servo["delay_s"]
        actuator.nsample = int(np.ceil(servo["delay_s"] / spec.option.timestep)) + 1
        actuator.forcerange = [-fitted["torque_limit_nm"], fitted["torque_limit_nm"]]
        joint.frictionloss = fitted["friction"]
        joint.damping = np.zeros(3)     # MuJoCo 4 takes polynomial damping; the fitted kv covers it
    return spec


def build_model(config: dict | None = None) -> mujoco.MjModel:
    return build_spec(config).compile()


def fill_delay(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Pretend the present command was sent long ago. Without this the servos first chase zeros."""
    for actuator in range(model.nu):
        samples = model.actuator_history[actuator, 0]
        if samples:
            times = data.time + model.opt.timestep * np.arange(-samples, 0)
            mujoco.mj_initCtrlHistory(model, data, actuator, times, np.full(samples, data.ctrl[actuator]))


def reset(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetData(model, data)
    data.qpos[:6] = HOME
    data.ctrl[:] = HOME
    fill_delay(model, data)
    mujoco.mj_forward(model, data)
