# Plan: careful three-cube stacking on the SO-101

Status: 30 December 2026. **Next: step 5, the main student.** Everything it needs is ready.

**Goal:** the arm stacks three identical 25 mm blue cubes, using two cameras and a policy trained only in simulation.

**Where we are:** the first camera student (`runs/both-wide-s0`) sometimes stacks all three cubes on the real arm. It still
moves too fast, is a bit jittery, and pushes standing cubes. It can no longer run there, because the top-down camera has moved. [What we learned on the real arm](real_arm.md) has the causes.
We now retrain so that the policy itself is slow and careful. The teacher for that is finished, the camera student is not started.

## What changes in this round

| | First student | Now |
|---|---|---|
| Time for a tower in simulation | about 5 s | about 10 s |
| Largest movement per step | 100 % | 36 % |
| Smoothing | none in training | half of the previous movement is kept, in training and on the arm |
| Servo stiffness P | 64 | 32, with simulated servos refitted to ten real runs |
| Order of the cubes | a rule with hidden memory, often a near-tie | from near to far; cubes in the tower and in the gripper come first |
| Fingertips on the way down | slide along the cube, often touching its top | 4-9 mm of room |
| Near other cubes | full speed | slower, carried higher, and a cost for moving or grazing them |
| Light | the top of a cube is nearly always its brightest side | also light from the front, hard shadows from above, cables, a bare camera board |

## Steps

| # | Step | Where | State |
|---|---|---|---|
| 1 | Careful teacher: imitate the script, then short PPO runs (`configs/train/careful.yaml`, `fingers.yaml`) | Mac | **Done:** `runs/careful-v3/best.pt`, 99.8 % in 9.5 s |
| 2 | Measure the top-down camera again (`scripts/calibrate_topdown.py`) | Real setup | **Done** on 30 December, known to 0.9 mm and 0.10° |
| 3 | More realistic pictures: front light, arm shadows, exposure, cables, camera board | Mac | **Done:** see [the check](real_arm.md#why-it-shook) |
| 4 | The arm program takes speed and smoothing from the checkpoint, so `--speed 1.0` means "as trained" | Mac | **Done** |
| 5 | **Main student (priority 1):** `both` design, one camera picture at a time | Modal, about $6 | **Next**, see below |
| 6 | **Student with memory (priority 2):** continues from the main student | Modal, about $4-5 | After 5. The arm program already carries the memory. Loading the main student's weights into a student with memory is not written yet |
| 7 | **Side comparison:** cube positions from classical vision, a high-level choice of cube and target, and the state teacher | Mac | After 5 |

The careful teacher against the others, 1,000 new scenes with exact positions:

| | Success | Cubes toppled | Median time | Gripper acceleration | Success, wide physics |
|---|---:|---:|---:|---:|---:|
| First teacher | 99.9 % | 1.5 % | 5.1 s | 1.54 m/s² | not run |
| Careful script | 99.3 % | 2.0 % | 12.2 s | 0.53 m/s² | 98.0 % |
| **Careful teacher, 3 M steps** | **99.9 %** | **0.2 %** | **10.1 s** | **0.48 m/s²** | **99.3 %** |
| The same after 8 M steps, too fast | 100 % | 0.4 % | 8.1 s | 0.55 m/s² | 99.3 % |

The careful teacher's rigid finger came down along the cube's face, often onto its top. More training with a target of 6 mm of room and with
wrong cube positions fixed that (`runs/careful-v3`):

| | Before (`careful-rl`) | **Now (`careful-v3`)** |
|---|---:|---:|
| Room beside the cube, middle 90 % of descents | -1.7 to 1.5 mm | **4.0 to 8.9 mm** |
| Empty gripper's rigid finger on a cube's top, exact positions | 57.5 % of scenes | **1.0 %** |
| Success, 2,000 fresh scenes | not run | 99.8 % |
| Median time, gripper acceleration | 10.1 s, 0.48 m/s² | 9.5 s, 0.36 m/s² |

Before: 200 scenes. Now: 500 fresh ones, checked at every moment of the motion. With cube positions up to 4 mm wrong, the finger lands on a top in 2.0 % of
scenes. Cubes topple in 0.45 % of 2,000 scenes. While placing, the fingertips sometimes brush the lower cube for a moment.

The teacher sees exact positions and no pictures, so the camera position does not affect it.

## Step 5: how to train the main student

```sh
uv run modal billing summary                              # check the credit first
uv run modal run --detach scripts/modal_student.py --jobs "careful-both-s0: distill.minutes=110"
uv run modal volume get so101-stacking-runs careful-both-s0 runs/
```

About two hours and $6 on one L40S. Settings are in `configs/train/student.yaml`; the script takes `runs/careful-v3/best.pt` along as the
teacher. Watch the first evaluations and stop the run if success does not rise. Tests and everything small run on the Mac.

**Money:** $30 of Modal credit. Say the expected cost before each start, run one job at a time, and keep at least $12 in reserve.

## Before a new student runs on the arm

It has to pass these in simulation or on recordings:

1. `evaluate_student.py`: three cubes in at least 95 % of 200 unseen scenes, with a median time of about 10 s (the teacher needs 9.5 s).
2. Fewer toppled or pushed cubes and less gripper acceleration than the first student, on the same scenes.
3. `scripts/missed_cubes.py` with `front` looks: far fewer missed cubes with a dark top than the first student's 23 %.
4. Still calm with light from the front (`front` looks), with a cube hidden in half of the pictures, and with stiffer, less damped servos.
5. It finds the cubes in real pictures (`scripts/real_photos.py`, `stack look`). **Real pictures are only for testing, never for training.**
   Those from before 30 December show the old camera position.

Then, on the arm, **always started by a person, never by an agent**: run `scripts/set_cameras.py`, rehearse with `stack sim`, check with `stack look`, and
only then `stack arm` with someone present.

## Why these designs

- **`both`** gives the policy image features and estimated cube positions. It was the best of five designs, but each was trained
  once and only for a quarter of the planned time. It is the best-supported choice, not a proven one.

  | Design, 200 unseen scenes | Usual looks | Harder looks |
  |---|---:|---:|
  | **`both`** | **87.5 %** | **74.0 %** |
  | Positions only | 80.5 % | 55.0 % |
  | Image features only | 78.5 % | 62.5 % |
  | `both`, small network from scratch | 78.0 % | 53.5 % |
  | `both` with memory | 69.5 % | 46.0 % |
  | `both`, trained four times longer (the first student) | 99.5 % | 96.5 % |

- **Memory** did worst in that short test. It gets a second chance because on the real arm a cube is often lost for a moment.
- **The teacher is a script, then PPO.** PPO from scratch never learned to stack from scattered cubes.
- **High success in simulation is not enough.** The first student had 99.5 % and still shook on the arm. That is why the checks above
  include disturbed light, hidden cubes and different servos.

## Fixed decisions

- Success means three cubes stacked and released, with the gripper at least 40 mm away, still for one second.
- Any order of the cubes counts. The order only sorts the teacher's inputs.
- The policy decides 15 times a second: `(dx, dy, dz, tilt, turn, gripper)`. Tilt is needed because the gripper cannot always point
  straight down.
- No recorded demonstrations in training. Recorded motion is used only to fit the servos.
- Every comparison includes the script as a baseline.

## Not measured

Friction of cubes and jaws, and the delay of the top-down camera (assumed equal to the wrist camera's 56 ms). Training varies the friction
and both delays. Measured values are in [twin.yaml](../configs/twin.yaml) and the [calibration notes](../assets/calibration/README.md).
