# What we learned on the real arm

The [plan](plan.md) says what comes next.

## Results of the careful students, 30 December 2026

| Runs | Student | Settings | Outcome |
|---|---|---|---|
| 11:59-12:02, three | Main | As trained | Three cubes stacked, and stacked again after a fall. One run was stopped by a false temperature |
| 12:19-12:20, two | Main | Small goals between two decisions (`ramp`, removed again) | Towers knocked over while placing |
| 12:24-12:27, three | Main | One with `ramp`, two without | No tower lasted |
| 12:35-12:39, five | Main (3), memory (2) | **As trained, goal at most 6 mm below the arm** | **Three towers at the first try. The other two runs also ended with three cubes, one leaning, one let go as time ran out** |
| 13:01-13:04, three | Main | The same, from the window (`hardware/panel.py`), no time limit | One tower in 8.5 s. Two rounds stopped by hand after 31 and 23 s: towers fell several times while placing the third cube |

The gripper's acceleration was 0.45-0.67 m/s², against 0.7-1.3 for the first student with its best settings.

- **Pressing topples towers.** The servos push harder the further the goal is from the arm. With `ramp`, meant against the trembling, the goal was 11 mm
  below the arm on average while placing, against 4-5 mm in the first good runs. In simulation it doubled the peak force on the table, from 10 to 24 N,
  and still stacked every tower, so the simulation did not warn us. The arm program now limits the distance to 6 mm while the jaw is closed
  (`--press`). In simulation the limit changes nothing.
- **The third cube has little margin.** Twice it stood, then tipped over after the arm had let go, because it hung too far over the edge.
  The two failures without `ramp` are not fully explained. Cameras, start pose and grasp positions were the same as in the good runs, and the same
  layout works in simulation.
- **Servos sometimes report a wrong temperature or voltage** for a single reading, even at rest without torque (50 °C from a servo at 34 °C).
  That stopped two runs. A bad value now counts only when most of five readings agree; the limits are unchanged.

## Why the arm still trembled, and smooth motion

Measured in the joint readings of 18 runs on 30 December (`scripts/trembling.py`). Two things overlap:

| | Buzz, 13-17 Hz | Sway, 4-9 Hz |
|---|---|---|
| Where | Elbow and wrist flex most, 0.06-0.08° | Pan most, about 0.09° |
| Cause | Every decision, 15 a second, reached the servos as one jump | A resonance: its frequency is the same at every speed and it does not follow the goals. Pan also ripples in the old step tests, at every stiffness and damping |
| Remedy | Smooth motion | None known in software. Smooth motion does not change it |

**Smooth motion** sends small goals about 100 times a second. Each decision is spread from half a movement before its goal to half a movement
after it, so on average the arm is asked for the same goal at the same time as before. The policy, its speed and the press limit are unchanged.
It does not run past a goal that is close to the table or to the press limit.

In simulation, 52 scenes with less damped servos: 50 towers with and without it, failing on the same two layouts, in the same time. The buzz falls
from 0.09-0.11° to 0.01-0.02° in elbow and wrist flex, the gripper's acceleration from 2.3 to 1.0 m/s².

**On the real arm** (30 December, 15:58-16:07, main student), medians of ten runs each:

| | Jumps, 12:37-14:25 | Smooth motion |
|---|---:|---:|
| Buzz, elbow flex | 0.059° | **0.018°** |
| Buzz, wrist flex | 0.078° | **0.024°** |
| Sway, pan | 0.086° | 0.084° |

Six of the ten rounds with smooth motion ended with a tower, five of them after 8.5-13.3 s and one after 19.4 s. The other four were stopped by hand after 8-17 s.
The rounds before had other layouts and some used the student with memory, so this does not say whether smooth motion changes the success rate.

It differs from `ramp`, which arrived at each goal half a decision late and paused while the student was thinking. Whether `ramp` made the towers
fall is open: by the joint readings those runs did not press harder than the runs without it, and two of those failed as well. The simulation
stacks with a late ramp too, so it cannot tell.

## Results of the first student, 29 December 2026

All these runs used `runs/both-wide-s0`.

| | First four runs | Six later runs |
|---|---|---|
| Settings | P = 64, no smoothing, speed 0.75 | P = 32, smoothing 0.5, speed 0.75 (one at 1.0) |
| Strong reversals of the commanded direction | 13-19 % | **0-4 %** |
| Gripper acceleration, RMS | 2.6-3.8 m/s² | **0.7-1.3 m/s²** |
| Outcome | Shaky and aggressive; one tower of two | Sometimes three cubes; still a bit jittery, pushes cubes |

The cameras' exposure and white balance were also corrected between the two groups, so the gain is not from the servo settings alone.

## Why the first student shook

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
colour check found. The check is rough and covers only 42-101 sightings per run. Slower motion alone would not have fixed this, so the new students were trained with better light.

## What it was not

Each was tested in simulation and left the motion calm: camera delay up to 150 ms, servo delay up to 60 ms, camera pose off by up to
3° or 15 mm, picture noise, a white table, exposure.

## Settings to use

| | Value | Where |
|---|---|---|
| Arm stiffness | P = 32 | `hardware/arm.py`, also for the movement test |
| Smoothing | 0.5 | Default in `hardware/stack.py` |
| Goal below the arm while holding a cube | At most 6 mm | `PRESS` in `hardware/stack.py` |
| Gripper torque | 240. Above 25 % load for two seconds the servo trips | `hardware/arm.py` |
| Acceleration register | 254. In simulation, 25-35 made the arm fall too far behind and stop | `hardware/arm.py` |
| Top-down camera | Exposure 10 ms, gain 134, 3930 K (30 December, noon) | `configs/cameras.yaml` |
| Wrist camera | Exposure 20 ms, gain 0, 4390 K (30 December, noon) | `configs/cameras.yaml` |

Cameras forget their settings when unplugged. `uv run python scripts/set_cameras.py` restores the saved ones and says whether they fit the
light and whether the top-down camera is still in place. In a different light, run it with `--tune`: it finds new values in about 25
seconds and saves them. The night before, the fitting values were 184 and 4270 K (top-down), 6 and 3180 K (wrist), so the light matters.

The top-down camera was calibrated again on 30 December (`topdown_20261230-002444`), after it had moved by about 23 mm and 3.6°. Sixteen
arm poses are 1.6 mm off in the median and 4.5 mm at worst, and place the camera to 0.9 mm and 0.10°. Two halves of the poses agree to
1-2 mm on the table. The table edge, which was not used, agrees with the calibration of 27 December to 1.3 mm and in direction. A first
attempt that day with only eight poses (`topdown_20261230-001725`) was 3-5 mm off on the table and is not used.

Students trained before this date expect the old camera position. The arm program refuses them, because checkpoints now say which camera
position they were trained for. `runs/both-wide-s0` is one of those and only serves for comparison in simulation.

## Recordings

`outputs/stack/<run>/` (not in git) has every decision in `log.jsonl`, the settings in `summary.json`, and the student's exact inputs in
`seen.npz` for most runs. Runs from 12:19 on 30 December also have every joint reading in `trace.npz`. Those from before 30 December show the old position of the top-down camera, 3.6° away, which is more than a student is trained for
(0.8°). They are therefore a harsh test for new students. The earlier reports and scripts are in `outputs/archive/2026-12-29/`, also not in git.
