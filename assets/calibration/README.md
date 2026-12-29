# Calibration

Everything the simulation and the arm need is in this folder. The original sessions and images are in
`~/Desktop/SO-101_Calibration_2026` (own README there; camera settings in `setup/robotics_camera_settings.md`).

| File | Contents | Status |
|---|---|---|
| `topdown_intrinsics.json`, `wristcam_intrinsics.json` | Camera matrix and distortion at 1920 x 1080 | In use |
| `twin_geometry.json` | **The camera poses to use**: top-down camera in the robot base frame, wrist camera in the gripper frame, board and table height | In use |
| `joints.json` | Encoder ticks to joint angles, including the measured zero offsets; read through `twin/joints.py` | In use |
| `servos.json` | Fitted servo gains, damping and friction. Delay, gripper values and play are in `configs/twin.yaml` | In use |
| `my_awesome_follower_arm.json` | LeRobot servo limits and homing offsets | In use |
| `robot_transforms.json`, `topdown_extrinsics.json` | The sessions that `twin_geometry.json` and `joints.json` were made from | Source |
| `extrinsics.json`, `keypoints.yaml` | First table session and hand-picked points | Old; only for `fit_geometry.py` and tests |

## Conventions

- `T_a_b` maps points from frame b to frame a, in metres.
- Robot base: x forward, y left, z up. Board: +Z points **into** the table.
- Cameras: x right, y down, z forward (OpenCV). `twin/cameras.py` converts to MuJoCo.
- MuJoCo renders without lens distortion. Real images have it, so undistort them or distort the rendered ones.
- The intrinsics are for 1920 x 1080. Scale them with the image size.

## Known limits

- The top-down camera has moved about 1 mm since its session. **Redo its pose once the final table is set up.**
- Wrist camera and base: 1.9 mm median error, 6.2 mm in the worst of 14 poses.
- The wrist image lags motion by 56 ms. The top-down delay is not measured.

## After a new session

If only the top-down camera moved, measure it again with `uv run python scripts/calibrate_topdown.py`. The board may lie
anywhere in the work area, because the wrist camera finds it first. On the 14 poses of the old session, 8 random ones put the
board within 0.9 mm of the full fit. Then import it; this also updates the table edge that the arm program checks:

```sh
uv run python -m so101_stacking.twin.import_session ~/Desktop/SO-101_Calibration_2026 \
    --hand-eye hand_eye_20261227-235813 --topdown <new topdown_... folder>
uv run pytest tests/test_twin.py
```

This rewrites `twin_geometry.json` and `joints.json`. If the arm was not re-calibrated, keep the old `--hand-eye`.
New intrinsics or servo files must be copied here by hand.
