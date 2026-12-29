"""Copy a calibration folder into the project and write the geometry and joint maps the simulator uses.

    uv run python -m so101_stacking.twin.import_session ~/Desktop/SO-101_Calibration_2026 \
        --hand-eye hand_eye_20261227-235813 --topdown topdown_20261228-000832
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from .cameras import CALIBRATION
from .fit_geometry import ARM_XML

# Gripper encoder reading paired with the jaw angle seen by the wrist camera on 2026-12-28 (about +-0.6 deg).
GRIPPER_REFERENCE = {"ticks": 2058, "angle_deg": -8.7}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--hand-eye", required=True)
    parser.add_argument("--topdown", required=True)
    args = parser.parse_args()
    extrinsics = args.folder.expanduser() / "extrinsics"
    robot = json.loads((extrinsics / args.hand_eye / "robot_transforms.json").read_text())
    topdown = json.loads((extrinsics / args.topdown / "extrinsics.json").read_text())
    if robot["model_sha256"] != hashlib.sha256(ARM_XML.read_bytes()).hexdigest():
        raise SystemExit("the hand-eye fit used a different arm model; its joint zeros do not apply here")
    shutil.copy2(extrinsics / args.hand_eye / "robot_transforms.json", CALIBRATION / "robot_transforms.json")
    shutil.copy2(extrinsics / args.topdown / "extrinsics.json", CALIBRATION / "topdown_extrinsics.json")
    geometry = {
        "source": f"{args.hand_eye} (robot, wrist camera), {args.topdown} (top-down camera)",
        "T_board_base": topdown.get("T_board_base", robot["T_board_base"]),      # newer sessions measure the board again
        "T_base_topdown": topdown["T_base_topdown"],
        "T_gripper_wristcam": robot["T_gripper_wristcam"],
        "table_z_in_base_m": robot["T_base_board"][2][3],
    }
    joints = robot["joint_angle_mapping"] | {"gripper_reference": GRIPPER_REFERENCE}
    (CALIBRATION / "twin_geometry.json").write_text(json.dumps(geometry, indent=2) + "\n")
    (CALIBRATION / "joints.json").write_text(json.dumps(joints, indent=2) + "\n")
    if "edge_px" in topdown:                                   # where the arm program expects the far table edge
        edge = {"source": f"{args.topdown}/topdown.png", "columns_px": [1150, 1650], "edge_px": topdown["edge_px"]}
        (CALIBRATION / "topdown_edge.json").write_text(json.dumps(edge, indent=2) + "\n")
    print(f"wrote twin_geometry.json and joints.json to {CALIBRATION}")


if __name__ == "__main__":
    main()
