# Plan: careful three-cube stacking on the SO-101

Status: 30 December 2026. **All steps are done: both new students stack three cubes on the real arm.** Next is more margin for the third cube.

**Goal:** the arm stacks three identical 25 mm blue cubes, using two cameras and a policy trained only in simulation.

**Where we are:** the main student and the one with memory stack three cubes on the real arm and start again when a tower falls. They are slower
and calmer than the first student (`runs/both-wide-s0`), which can no longer run there because the top-down camera has moved.
[What we learned on the real arm](real_arm.md) has the results and causes.

## What is next

1. **Straighten the top-down camera.** It has tilted by about 0.3°, which is about 5 mm on the table. Tilt it slightly up towards the arm's base until
   `scripts/set_cameras.py --show` reports less than 5 pixels. No new calibration or training is needed.
2. **Count towers** over at least 20 runs per student with mixed layouts. The window (`hardware/panel.py`, "Keep going") does this and saves each round. So far there are only a few runs, too few to say which student is better.
3. **Sway of the pan joint.** The trembling at the rhythm of the decisions is gone with [smooth motion](real_arm.md#why-the-arm-still-trembled-and-smooth-motion),
   now the default. What is left is a slower sway of about 0.09° that looks mechanical: check the clamp of the base and the play of the joint.

## What changed in this round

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
| 3 | More realistic pictures: front light, arm shadows, exposure, cables, camera board | Mac | **Done:** see [the check](real_arm.md#why-the-first-student-shook) |
| 4 | The arm program takes speed and smoothing from the checkpoint, so `--speed 1.0` means "as trained" | Mac | **Done** |
| 5 | **Main student:** `both` design, one camera picture at a time | Modal | **Done:** `runs/careful-both-s0/best.pt` |
| 6 | **Student with memory:** continues from the main student | Modal | **Done:** `runs/careful-memory-s0/best.pt`, no clear gain |
| 7 | **Side comparison:** cube positions from classical vision, a written choice of cube and target, and the state teacher (`classical.py`) | Mac | **Done**, see below |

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

## Steps 5 and 6: how to train the students

```sh
modal billing summary                                     # check the credit first
modal deploy scripts/modal_student.py                     # upload the code; the jobs then need no computer
modal run scripts/modal_student.py --jobs "careful-both-s0; careful-memory-s0: student.memory=256 distill.minutes=60 distill.rate=2.5e-4"
modal volume get so101-stacking-runs careful-both-s0 runs/
modal volume get so101-stacking-runs careful-memory-s0 runs/
```

Done in the night of 30 December. The jobs run one after the other in the cloud, so the Mac can be off. The student with memory starts from the
main student's weights, and only if that one reached 93 %. That night cost about $14 with tests and restarts, at $3.90 per hour. A run ends by itself when success stays low
(`give_up` in `configs/train/student.yaml`), and its container ends with it.

**Light:** a picture of the real table (30 December, 00:50) was rebuilt in simulation. The lamp that explains its shadows stands behind the arm on
the left, at (-0.73, -1.23, 1.92) m. Only 17 % of the training looks had light within 10° of it, and none had light from the other side of the
table. Now 25 % of the lamps stand near the real one and 30 % anywhere around the table: 35 % come within 10°, and 14 % light from the other side.

**Money:** $30 of Modal credit, $15.65 used by 30 December. Say the expected cost before each start, run one job at a time, and keep at least $12 in reserve.

## Results of the checks

200 unseen scenes per row, the same for every student. The first student is tested with the camera position it was trained for.

| Three cubes stacked | First student | **Main student** | With memory |
|---|---:|---:|---:|
| Usual looks | 97.0 % | **98.5 %** | 98.5 % |
| Light from the front | 87.0 % | **98.5 %** | 97.0 % |
| Harder looks than in training | 86.5 % | **96.0 %** | 95.0 % |
| One cube hidden in half of the top-down pictures | 93.0 % | **97.5 %** | 96.5 % |
| Stiffer, less damped servos than in training | 89.5 % | **98.5 %** | 97.5 % |

| Usual looks | First student | **Main student** | With memory |
|---|---:|---:|---:|
| Median time | 5.4 s | 9.6 s | 9.7 s |
| Gripper acceleration, RMS | 1.69 m/s² | 0.36 m/s² | 0.37 m/s² |
| Scenes with a toppled cube | 4.0 % | 0.0 % | 0.5 % |
| Scenes with a cube pushed more than 4 mm before it was held | 44.0 % | 21.5 % | 10.5 % |
| Cubes with a dark top that are missed, `front` looks | 22 % | 0 % | 0 % |

The 95 % intervals are about 2 points up and 4 down, so the two new students cannot be told apart by success.

**Real picture** (`outputs/real/20261230-0050`): both find all three cubes in the top-down view. With the arm folded in its resting pose their positions are 7-30 mm off,
and about as much in a simulated copy of the scene, so this is the unfamiliar pose. In the copy with the arm at its start pose they are 2-8 mm off.

**When the main student fails, it mostly never starts.** It then hovers about 5 cm above the table between cubes. In 400 scenes this happened in 12 of the 116 in
which the two cubes nearest to the arm's base differ by less than 20 mm in distance, and in none of the other 284. On the arm: if it hovers, move one cube.

**Side comparison**, 200 fresh scenes that no method was tuned on:

| Three cubes stacked | Looks like the real setup | Random training looks |
|---|---:|---:|
| Main student | 96.0 % | 97.5 % |
| With memory | 98.0 % | 99.5 % |
| Classical vision, top-down camera only, with the state teacher | 93.5 % | 42.0 % |

Classical vision needs no training and finds the cubes of the real picture to about 1 mm of the fitted scene, but it depends on the blue staying blue.
It is a fallback for steady light, not a replacement.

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
