# Calibration

Everything the simulation and the arm need is in this folder. The original sessions and images are in
`~/Desktop/SO-101_Calibration_2026` (own README there). Exposure, gain and white balance of the cameras are in `configs/cameras.yaml`.

| File | Contents | Status |
|---|---|---|
| `topdown_intrinsics.json`, `wristcam_intrinsics.json` | Camera matrix and distortion at 1920 x 1080 | In use |
| `topdown_edge.json` | Where the far table edge was in the picture at calibration; shows whether the camera has moved | In use |
| `twin_geometry.json` | **The camera poses to use**: top-down camera in the robot base frame, wrist camera in the gripper frame, board and table height | In use |
| `joints.json` | Encoder ticks to joint angles, including the measured zero offsets; read through `twin/joints.py` | In use |
| `servos.json` | Fitted servo gains, damping and friction. Delay, gripper values and play are in `configs/twin.yaml` | In use |
| `my_awesome_follower_arm.json` | LeRobot servo limits and homing offsets | In use |
| `topdown_until_20261230.json` | Top-down camera before it moved | Only for testing students trained before 30 December 2026 |
| `robot_transforms.json`, `topdown_extrinsics.json` | The sessions that `twin_geometry.json` and `joints.json` were made from | Source |
| `extrinsics.json`, `keypoints.yaml` | First table session and hand-picked points | Old; only for `fit_geometry.py` and tests |

## Conventions

- `T_a_b` maps points from frame b to frame a, in metres.
- Robot base: x forward, y left, z up. Board: +Z points **into** the table.
- Cameras: x right, y down, z forward (OpenCV). `twin/cameras.py` converts to MuJoCo.
- MuJoCo renders without lens distortion. Real images have it, so undistort them or distort the rendered ones.
- The intrinsics are for 1920 x 1080. Scale them with the image size.

## Known limits

- Top-down camera, measured again on 30 December 2026 (`topdown_20261230-002444`): its place is known to 0.9 mm and 0.10°, from 16 arm
  poses. **It must not be moved any more**: a student only works for the camera position it was trained with.
- Wrist camera and base (27 December): 1.9 mm median error, 6.2 mm in the worst of 14 poses.
- The wrist image lags motion by 56 ms. The top-down delay is not measured.

## After a new session

If only the top-down camera moved, measure it again with `uv run python scripts/calibrate_topdown.py`. A person has to do this: it opens
a window and the arm, without power, is held by hand in 16 poses. The board may lie anywhere in the work area, because the wrist camera
finds it first, but it must be flat. Eight poses were not enough: they came out 3-5 mm wrong on the table. Then import it; this also
updates the table edge that the arm program checks. **Afterwards a student has to be trained again**; the arm program refuses older ones.

```sh
uv run python -m so101_stacking.twin.import_session ~/Desktop/SO-101_Calibration_2026 \
    --hand-eye hand_eye_20261227-235813 --topdown <new topdown_... folder>
uv run pytest tests/test_twin.py
```

This rewrites `twin_geometry.json` and `joints.json`. If the arm was not re-calibrated, keep the old `--hand-eye`.
New intrinsics or servo files must be copied here by hand.
