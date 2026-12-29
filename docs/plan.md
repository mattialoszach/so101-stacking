# Plan: zero-shot three-cube stacking on the SO-101

Status, 29 December 2026: stage 0 (digital twin, reward, solvability) is done, and two powered tests on the arm
have supplied servo, gripper and wrist camera timing. The three-cube state teacher and a camera student are done in
simulation (see Results). The student has driven the real arm three times: it built a tower of two, but the arm was **shaky and
aggressive**. The cause is not settled; see [First real runs](first_real_runs.md).

## What the existing calibration does and does not contain

| Item | State | Consequence |
|---|---|---|
| Camera intrinsics, camera-to-board poses | Good. Redetected corners reproject at 0.19 px RMS | Used as is |
| "Top-down" camera | Tilted 35.5° from vertical | Rendered at its true pose; it sees cube height as well as position |
| Robot base and wrist camera | Fitted from 14 still poses with encoders | Cross-validated at 1.9 mm median, 6.2 mm worst pose; 1.9 mm on a later live pose no fit had used |
| Encoder zeros | Pan +4.7°, lift -3.0°, elbow -6.9°, wrist flex -2.2°, wrist roll +16.0° | Applied by `twin/joints.py`; required for any deployment |
| Gripper angle | Tick 2058 is -8.7°, ±1° | Held 25 mm cubes stop the jaws at 7.6° in 60 recordings; CAD predicts 6.8° |
| Arm servos | Step logs from Dec 24 (P = 48, 64, 96) | Fitted to 1.3-3 encoder ticks; the public model is off by 5-12 |
| Arm servos, second check | Steps on Dec 28 | Commands take effect after 20 ms; lift and elbow are 40% less damped than the Dec 24 fit |
| Gripper servo | Squeezed a cube on Dec 28 | 0.13 Nm per degree at P = 16, if full load is 2.94 Nm. Free steps fit the same value |
| Joint play | Pan 0.4°, lift 0.6°, elbow 0.8°, wrist 0.1° or less | Up to 3 mm at the tip, invisible to the encoders. Simulated and varied per robot |
| Cube mass | Weighed, about 6 g | Used as is |
| Wrist camera delay | 56 ms from motion to frame in memory (48-62 ms per step) | To be simulated for the vision policies |
| Friction, top-down camera delay | **Not measured** | Assumed values, marked in `configs/twin.yaml` |

![Wrist camera: real photo, simulation, and a blend of both](twin_vs_real.png)

The render predates the 14-pose calibration and moving the lamp to the correct side. The pose error left after
fitting (0.5° median, 1.1° worst) does not follow gravity, and matches the joint play measured since.

## What breaks stacking

A scripted stacker with perfect state succeeds on 86.5% of 600 scenes (median about 15 s). It scored 95%
before the measured damping and gripper values went in. It acts open loop during each transfer, so these
figures show what a policy has to correct, not a ceiling for it. Each row uses the same 300 scenes; differences
under about 6 points are noise. Reproduce with `uv run python scripts/sensitivity.py`.

| One change at a time | Three-cube success |
|---|---:|
| Nominal (P = 64, 6 g cubes) | 88.7% |
| LeRobot's default P = 16 / P = 32 | 42.0% / 61.0% |
| Encoder zero error, 0.5° / 1° / 2° SD per joint | 67.7% / 52.7% / 30.0% |
| Cube position error, 2 / 4 / 6 mm SD | 57.0% / 36.7% / 17.0% |
| Jaw friction 0.3 / 0.5 / 1.3 | 93.7% / 95.3% / 80.3% |
| Cube friction 0.3 / 1.0 | 84.0% / 94.3% |
| Cube mass 5 g / 30 g | 84.0% / 42.3% |

Randomization should therefore concentrate on joint zeros, joint play, camera pose, servo gain and jaw friction.
The measured play alone is as large as the 0.5° row, so a policy has to correct from the cameras.

## Results: state teacher

3,000 scenes that no training or tuning used, except the first row (2,000). One training seed. All rows use exact cube positions.

| Three cubes stacked and released | Measured randomization | Wide randomization | Median time (measured) |
|---|---:|---:|---:|
| Reactive script (`expert.py`) | 95.5% | 83.6% | 6.5 s |
| Imitation, then 3 M steps of PPO | 99.9% | 99.2% | 5.6 s |
| Imitation, then 5 M steps of PPO (**teacher**) | 99.9% | 99.8% | 5.1 s |
| Imitation, then 15 M steps of PPO | 100.0% | 99.8% | 4.3 s |

The 5 M policy is the teacher: equally reliable and less hurried than the 15 M one. PPO from scratch lifted cubes in
99-100% of scenes but never stacked from scattered cubes in runs of up to 30 M steps, partly because of reward gaps that
were fixed along the way. It has not had a full-length run with the final reward.

Skipped for speed: the comparisons in 1b and 1c. The teacher leaves them no room to show a difference.
Its cube order comes from a fixed rule on reach and distance, so the order is not a free choice of the policy.

### Camera student

It learns from the state teacher by DAgger, in simulation only. Five designs were trained on 0.49 M picture pairs each, one seed
per design, and tested on the same 200 held-out scenes (`measured` physics; three cubes stacked and released):

| Student | Usual random looks | `shifted` looks, beyond training |
|---|---|---|
| Image features and estimated cube positions (`both`) | **87.5%** | **74.0%** |
| Estimated cube positions only | 80.5% | 55.0% |
| Image features only | 78.5% | 62.5% |
| `both` with a small network trained from scratch | 78.0% | 53.5% |
| `both` with memory (GRU) | 69.5% | 46.0% |
| **`both`, continued for 1.97 M more pairs with wider colours** (`both-wide-s0`) | **99.5%** [97.2, 99.9] | **96.5%** [93.0, 98.3] |

The five designs were stopped at a quarter of the planned training to save money, so their order is provisional.
The final student's estimate of the cube near the gripper is 1.7 mm off (median) with the usual looks and 2.5 mm with the shifted ones.

With the `home` look, an imitation of the real setup with steady cameras, a white table and books, it stacks 99.0% [96.4, 99.7]
of the same scenes. Its camera colours are fitted to two real photos and are only used for demos and tests.

On real photos, which are never used for training, it finds the cubes on the clean table in both views and is 1.1 mm off on the
one cube with a known position. It still misses a cube right beside blue tape. In real runs it lost cubes that were in plain view.

Rehearsals of the arm program on the simulated arm, by `--speed`: 1.0 stacked 20 of 20, 0.75 30 of 30, 0.6 29 of 30, 0.5 only 7 of 10.
In the failures at 0.5 the arm stood still with its jaw open and the cubes correctly seen, and more time did not help. These rehearsals
left out the 20 ms servo delay, and they did not predict the shaking seen on the real arm.

## Assumptions worth changing

1. **Transfer "without any problems" cannot be promised.** The measurable goal is a small, explained gap
   between simulated and real success on the same scenes.
2. **The gripper cannot always point straight down.** Vertical placement of the third cube with clearance
   is reachable only close to the base. The action space needs tilt: `(dx, dy, dz, tilt, yaw, gripper)`
   maps one-to-one onto the five arm joints. Joint-space deltas are the ablation.
3. **Random cube order alone does not make an MLP invariant.** It only encourages it. Add one arm with a
   shared per-cube encoder and max pooling. It is exactly invariant, has no attention, and is small.
4. **The teacher must be invariant too.** The cubes look identical, so a student cannot copy a decision
   that depends on a cube's index. The main teacher therefore gets its cubes sorted by a geometric rule
   (tower base, next cube, last cube; chosen by distance and reach, with hysteresis). The rule only orders
   the inputs, and the reward still treats all six orders alike. The shared encoder is the comparison.
5. **Plain PPO is unlikely to find a third stack by exploration.** Start some episodes with cubes already
   grasped or stacked. These are simulator resets, not demonstrations, and also train recovery.
6. **Recorded teleoperation stays out of training.** Only motor step logs are used, to fit servo physics.
7. **The scene contains distractors.** Remove the blue tape, the ChArUco sheet and the laptop. The tape is
   close to the cube colour.
8. **A scripted baseline belongs in every table.** Learning is only justified where it beats the script.

## Architecture

| Part | Choice |
|---|---|
| Physics | MuJoCo on CPU threads. This Mac reaches about 160,000 control steps/s with random actions, before observation, reward and learning costs |
| Rendering (phase 2) | On this Mac: about 4,300 images/s at 224x126 with shadows, once arm meshes are reduced from 348,000 to 34,000 faces |
| Control | 15 Hz, every second camera frame; targets sent to the servos at P = 64 |
| Observations | Named groups (joints, previous actions, cubes, images). Each group is marked deployable or simulation-only, and actors refuse simulation-only groups in phase 2 |
| Reward | `rewards.py`: best of all six cube orders, paid as the change in potential, plus success and collapse terms. The discounted textbook form taught the policy to sit still |
| Training | One PPO implementation; memory type, encoder and critic inputs are configuration |
| Randomization | Named presets (`none`, `measured`, `wide`), so each one can be ablated |

**Success:** three cubes stacked, released, gripper at least 40 mm clear, still for one second. The tests
check all six labellings, reward loops, held towers, floating towers and overhangs.

## Experiments

Each comparison changes one factor, uses the same step budget, five training seeds, and the same 1,000
held-out scenes. Report the mean across seeds with 95% bootstrap intervals. Tune on separate scenes.

| Stage | Question | Arms | Gate to continue |
|---|---|---|---|
| 1a | Does the PPO setup work? | One cube lift, then two cubes, then three; MLP, no randomization | Two-cube success ≥ 90%, three-cube ≥ 70% |
| 1b | How should cubes be represented? | Rule-sorted (main), fixed order, random order, shared encoder with pooling; absolute or relative | Best arm chosen; success drop under relabelling reported |
| 1c | Does memory help? | MLP, MLP with history, GRU; with and without latency and randomization | Memory kept only if its interval clears the MLP's |
| 1d | What does randomization cost and buy? | `none`, `measured`, `wide`, each tested on perturbed dynamics | Teacher ≥ 85% under `measured` |
| 2a | Can a student copy the teacher from images? | BC, DAgger; top-down, wrist, both cameras | Student ≥ 70% under visual randomization |
| 2b | Is direct visual PPO competitive? | Asymmetric critic, same encoder and total GPU hours as 2a | Reported either way |
| 3 | What transfers? | Script, best of 2a, best of 2b; 30 real scenes each, matched in simulation | Gap reported per failure type |

Memory is most likely to matter in 1c when latency and unknown servo gains are present, so testing it only
in a clean simulator would bias the result against it.

## Before anything runs on the arm

1. Lock the top-down camera's colour settings and check them at every start. They drifted once, on 27-28 December,
   and are neutral again. **Redo its board calibration** once the final scene is set up: it has moved about 1 mm.
2. Clear the table: tape, ChArUco sheet, laptop and cables. Photograph the empty scene and the cubes.
3. Set the gripper's torque register to 240 at every start. Above 25% load for two seconds the servo trips and
   goes weak, which ended the first powered test. At 240 it held a cube for 6 s without tripping.
4. Find the angle at which one slides on another, on the table and on a jaw.
5. Measure the top-down camera's delay. The wrist camera's is 56 ms.
6. Raise the arm servos from P = 16 to P = 64 at the start of every run; they are at 16 now.

Training can start without these. Deployment cannot.
