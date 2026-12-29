# What we learned on the real arm

29 December 2026. All runs used the first camera student, `runs/both-wide-s0`. The [plan](plan.md) says what we do about it.

## Results

| | First four runs | Six later runs |
|---|---|---|
| Settings | P = 64, no smoothing, speed 0.75 | P = 32, smoothing 0.5, speed 0.75 (one at 1.0) |
| Strong reversals of the commanded direction | 13-19 % | **0-4 %** |
| Gripper acceleration, RMS | 2.6-3.8 m/s² | **0.7-1.3 m/s²** |
| Outcome | Shaky and aggressive; one tower of two | Sometimes three cubes; still a bit jittery, pushes cubes |

The cameras' exposure and white balance were also corrected between the two groups, so the gain is not from the servo settings alone.

## Why it shook

1. **The student loses cubes that are in plain view.** In training the top of a cube was nearly always brighter than its front. The real lamp
   often makes it the other way round. The estimate then jumps, and the arm changes direction. In the recordings, the
   top-down picture caused 76-88 % of each jerk.

   ![The same cube, real (top) and simulated (bottom)](cube_shading.png)

   A direct test in simulation confirms it. This is how often the first student's top-down map misses a cube in plain view, for the new
   `front` looks:

   | Brightness of the top compared with the front | Missed | Share of cubes in its old training pictures |
   |---|---:|---:|
   | Below 0.8 (dark top) | **29 %** | 0.1 % |
   | 0.8 to 1 | 8 % | 0.2 % |
   | Above 1 (bright top) | 0 % | 99.7 % |

   It had practically never seen a dark top. The new training looks include them. Stacking success hardly shows the problem (96 % under
   `front` light, 97 % with the training looks, 100 scenes each), so check lost cubes and calm motion, not only success.

2. **The real servos amplify it.** At P = 64 they are stiffer and less damped than the simulated ones were, so the same commands gave
   1.4-1.7 times the acceleration. Softer servos and smoothing calm the motion, but do not bring back a lost cube.
3. **Two cubes can be equally good choices.** The first teacher's rule was then ambiguous, and the student sometimes reported the same cube twice.

One of the first runs (`014348`) is only partly explained: correcting the shading of the far cube did not calm it.

**Still open after the softer settings:** in five of the later runs the student was more than 25 mm off for 31-81 % of the cubes that a simple
colour check found. The check is rough and covers only 42-101 sightings per run. Slower motion alone will not fix this; it needs better light in training.

## What it was not

Each was tested in simulation and left the motion calm: camera delay up to 150 ms, servo delay up to 60 ms, camera pose off by up to
3° or 15 mm, picture noise, a white table, exposure.

## Settings to use

| | Value | Where |
|---|---|---|
| Arm stiffness | P = 32 | `hardware/arm.py`, also for the movement test |
| Smoothing | 0.5 | Default in `hardware/stack.py` |
| Gripper torque | 240. Above 25 % load for two seconds the servo trips | `hardware/arm.py` |
| Acceleration register | 254. In simulation, 25-35 made the arm fall too far behind and stop | `hardware/arm.py` |
| Top-down camera | Exposure 10 ms, gain 150, 3450 K | `scripts/set_cameras.py` |
| Wrist camera | Exposure 20 ms, gain 0, 3700 K | `scripts/set_cameras.py` |

The top-down camera has moved about 0.2° since its calibration. That is within what the student was trained for, but it should be measured again.

## Recordings

`outputs/stack/<run>/` (not in git) has every decision in `log.jsonl`, the settings in `summary.json`, and the student's exact inputs in
`seen.npz` for most runs. The earlier reports and scripts are in `outputs/archive/2026-12-29/`, also not in git.
