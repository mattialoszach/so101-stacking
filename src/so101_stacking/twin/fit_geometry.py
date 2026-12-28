"""Recover the robot base and wrist-camera transforms that the ChArUco session does not contain.

The recorded extrinsics place both cameras relative to the board. The simulator also needs the
robot base in that frame and the wrist camera in the gripper frame. Both follow from CAD holes
on the two jaws and the base feet seen in the same images.

    uv run --extra vision python -m so101_stacking.twin.fit_geometry
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .cameras import CALIBRATION, Lens, invert, load_extrinsics, transform

ARM_XML = Path(__file__).resolve().parents[3] / "assets" / "so101" / "so101.xml"
# Robot frame (x forward, y left, z up) in the board frame (y away from the arm's reach, z into the table).
BOARD_FROM_ROBOT = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
FOOT_DEPTH = 0.0024          # base mesh extends this far below the base frame
PRIOR_SIGMA = np.array([0.02, 0.02, 0.05, 0.001])   # x, y, yaw, foot-pad height


class GeometryFit:
    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(ARM_XML))
        self.data = mujoco.MjData(self.model)
        self.points = yaml.safe_load((CALIBRATION / "keypoints.yaml").read_text())
        self.cameras = load_extrinsics()
        self.lenses = {name: Lens.load(CALIBRATION / f"{name}_intrinsics.json") for name in self.cameras}
        self.geoms = {"fixed_jaw": self._visual("wrist_roll_follower_so101_v1"),
                      "moving_jaw": self._visual("moving_jaw_so101_v1")}
        self.prior = np.array([0.10, 0.4176, 0.0, 0.0])

    def _visual(self, mesh: str) -> int:
        for geom in range(self.model.ngeom):
            if self.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH and self.model.geom_group[geom] == 2 \
                    and self.model.mesh(self.model.geom_dataid[geom]).name == mesh:
                return geom
        raise ValueError(f"no visual geom uses {mesh}")

    def _from_stl(self, geom: int, stl_mm: list) -> np.ndarray:
        """Raw STL coordinates to the robot frame, undoing MuJoCo's mesh recentring."""
        mesh = self.model.geom_dataid[geom]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self.model.mesh_quat[mesh])
        local = (np.array(stl_mm) / 1000 - self.model.mesh_pos[mesh]) @ rotation.reshape(3, 3)
        return local @ self.data.geom_xmat[geom].reshape(3, 3).T + self.data.geom_xpos[geom]

    def board_from_base(self, params: np.ndarray) -> np.ndarray:
        pose = np.eye(4)
        pose[:3, :3] = BOARD_FROM_ROBOT @ Rotation.from_euler("z", params[2]).as_matrix()
        pose[:3, 3] = [params[0], params[1], -FOOT_DEPTH - params[3]]
        return pose

    def errors(self, params: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
        """Pixel errors per (feature, camera). params = base x, y, yaw, lift, then six joints."""
        self.data.qpos[:] = params[4:]
        mujoco.mj_kinematics(self.model, self.data)
        pose = self.board_from_base(params)
        found = {name: self._from_stl(geom, self.points[name]["stl_mm"]) for name, geom in self.geoms.items()}
        found["base_feet"] = np.array(self.points["base_feet"]["base_mm"]) / 1000
        result = {}
        for name, points in found.items():
            for camera in ("topdown", "wristcam"):
                if camera in self.points[name]:
                    seen = transform(invert(self.cameras[camera]) @ pose, points)
                    result[name, camera] = self.lenses[camera].project(seen) - np.array(self.points[name][camera])
        return result

    def residuals(self, params: np.ndarray) -> np.ndarray:
        sigma = self.points["sigma_px"]
        scaled = [error.ravel() / (sigma["feet"] if name == "base_feet" else sigma[camera])
                  for (name, camera), error in self.errors(params).items()]
        return np.concatenate([*scaled, (params[:4] - self.prior) / PRIOR_SIGMA])

    def gripper_from_wristcam(self, params: np.ndarray) -> np.ndarray:
        self.data.qpos[:] = params[4:]
        mujoco.mj_kinematics(self.model, self.data)
        gripper = np.eye(4)
        body = self.model.body("gripper").id
        gripper[:3, :3], gripper[:3, 3] = self.data.xmat[body].reshape(3, 3), self.data.xpos[body]
        return invert(self.board_from_base(params) @ gripper) @ self.cameras["wristcam"]

    def solve(self, restarts: int = 40, seed: int = 0):
        rng = np.random.default_rng(seed)
        low = np.r_[-0.3, 0.2, -0.5, -0.005, self.model.jnt_range[:, 0]]
        high = np.r_[0.4, 0.6, 0.5, 0.005, self.model.jnt_range[:, 1]]
        scale = np.r_[0.01, 0.01, 0.05, 0.001, np.full(6, 0.2)]
        starts = rng.uniform([-0.3, -1.7, 0.3, -0.5, 0.8, -0.1], [0.3, 0, 1.6, 1.6, 2.2, 0.6], (restarts, 6))
        fits = [least_squares(self.residuals, np.r_[self.prior, q], bounds=(low, high), x_scale=scale) for q in starts]
        return min(fits, key=lambda fit: fit.cost)


def main() -> None:
    fit = GeometryFit()
    best = fit.solve()
    dof = len(best.fun) - len(best.x)
    # Residuals exceed pixel noise because of print tolerance and joint play, so scale the covariance by them.
    covariance = np.linalg.inv(best.jac.T @ best.jac) * max(1.0, 2 * best.cost / dof)
    draws = np.random.default_rng(0).multivariate_normal(best.x, covariance, 300)
    nominal = fit.gripper_from_wristcam(best.x)
    spread = [invert(nominal) @ fit.gripper_from_wristcam(draw) for draw in draws]
    base_from_board = invert(fit.board_from_base(best.x))
    result = {
        "source": "extrinsics session 20261227-232543 with keypoints.yaml",
        "T_board_base": fit.board_from_base(best.x).tolist(),
        "T_base_topdown": (base_from_board @ fit.cameras["topdown"]).tolist(),
        "T_gripper_wristcam": nominal.tolist(),
        "table_z_in_base_m": -FOOT_DEPTH - best.x[3],
        "solved_joints_deg": np.rad2deg(best.x[4:]).round(3).tolist(),
        "rms_px": {f"{name}/{camera}": float(np.sqrt((error**2).sum(1).mean()))
                   for (name, camera), error in fit.errors(best.x).items()},
        "sigma": {
            "base_xy_mm": (1000 * np.sqrt(np.diag(covariance))[:2]).round(3).tolist(),
            "base_yaw_deg": float(np.rad2deg(np.sqrt(covariance[2, 2]))),
            "wristcam_mm": (1000 * np.std([s[:3, 3] for s in spread], 0)).round(3).tolist(),
            "wristcam_deg": np.rad2deg(np.std([Rotation.from_matrix(s[:3, :3]).as_rotvec() for s in spread], 0)).round(3).tolist(),
        },
    }
    path = CALIBRATION / "geometry_from_images.json"      # superseded by import_session once poses with encoders exist
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if not key.startswith("T_")}, indent=2))
    print(f"camera approach tilt from vertical: {np.rad2deg(np.arccos(-np.array(result['T_base_topdown'])[2, 2])):.1f} deg")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
