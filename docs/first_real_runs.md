# First real runs of the camera student: shaky and aggressive

29 December 2026. Written for someone looking at this for the first time. Observations, measurements and guesses are kept apart,
because the root cause is **not settled**. Please question the interpretation as well as the numbers.

## What happened

The camera student `runs/both-wide-s0/best.pt` (trained in simulation only) drove the real arm three times at `--speed 0.75`,
with three blue 25 mm cubes on a white table.

**The arm was shaky and aggressive.** It moved fast and jerkily and was never settled, and it pushed cubes away while stacking.
The operator describes the intention as right (it goes for a cube, grips it, carries it to another one), but the motion as
completely different from the simulation, where the same student moves calmly.

| Run (`outputs/stack/`) | Length | What it did |
|---|---|---|
| `20261229-004824-arm` | 3 s | Gripped a cube, tried to place it on another, oscillated heavily. No pictures were saved |
| `20261229-005653-arm` | 3 s | Gripped the middle cube, then swung left and right between the other two |
| `20261229-010245-arm` | 8 s | Dropped the first cube and pushed the base cube, gripped again, **built a tower of two after about 5 s**, then shook with an empty gripper until the end |

No run finished a tower of three. No safety stop triggered.

## The motion in numbers

Whole runs, joint encoders read at 15 Hz. Simulation: four rehearsals of the same arm program, first 8 s.

| | Real, three runs | Simulation |
|---|---|---|
| Mean gripper speed | 137, 166, 161 mm/s | 105-149 mm/s |
| Gripper acceleration, RMS | **2.6, 3.8, 3.4 m/s²** | 1.1-1.6 m/s² |
| Strong reversals of the x, y, z commands (both steps above 0.1) | **19, 14, 15 %** | 0.6-4.2 % |
| Largest change of any cube estimate from one step to the next, median | **31, 35, 18 mm** | 1.3-2.0 mm |

So it is only slightly faster on average. The difference is constant changes of direction. While nothing moves, the estimates on the
real table are steady to within 1 mm.

## What the measurements support

**1. The commands shake, and the servos follow them.** Replaying the logged goals on the simulated servos (20 ms delay) gives the same
joint motion to about 9 encoder ticks RMS (0.8°) or better. In the first run the joints shook 0.8 to 1.06 times as much as the commands, so the
servos hardly amplify. The loop kept its 66.7 ms period (worst 68.5 ms). Settings during a run: P = 64, D = 32, I = 0.

**2. The student's trouble comes in through the top-down picture.** For the last 2.7 s of the third run (40 steps, no cube moving) the
scene was redrawn in simulation. The student got real or drawn pictures, with all joint and command inputs unchanged:

| Top-down | Wrist | Error of the third cube, median | Largest estimate change per step |
|---|---|---|---|
| real | real | 100 mm | 55 mm |
| **drawn** | real | **4 mm** | **3 mm** |
| real | drawn | 107 mm | 55 mm |
| drawn | drawn | 4 mm | 3 mm |

![Same moments, real (upper two rows) and drawn (lower two rows)](first_real_runs_views.png)

**3. It loses a cube that is in plain view.** The third cube was unobstructed in all 40 top-down pictures, but the student's
cube-centre map missed it (score below 0.3) in 72 % of them. Replacing only the patch around that cube with a drawn one fixes the
estimate (2 mm). So does replacing only the arm (6 mm). It seems to take the real cube *and* the real arm together.

**4. Losing a cube makes the simulated arm shake too.** Started from the same situation, with the third cube painted out of random
top-down pictures (four scenes each):

| Cube hidden in | Strong reversals | Acceleration | Towers of three |
|---|---|---|---|
| 0 % of pictures | 1.3 % | 1.2 m/s² | 4 of 4 |
| 25 % | 15 % | 2.0 m/s² | 4 of 4 |
| 50 % | 33 % | 2.7 m/s² | 2 of 4 |
| Real arm, same moment | 21 % | **4.3 m/s²** | |

The mechanism fits, but **the real arm still jerks harder than any of these simulations.** Something may be missing.

## Ideas for the reason (not proven)

- **The student has no memory.** It decides from the newest pictures only, so an estimate that flickers changes its plan 15 times a second.
- **It cannot settle ties.** The teacher keeps its choice of base cube until another is clearly better; the student cannot know the earlier
  choice. In the second run the estimated base jumped between the two cubes on the table. In simulation, two equally good base cubes gave
  estimate jumps of up to 71 mm and only 3 of 6 towers.
- **Real cubes look different from above.** In the arm's shadow the real top face is darker than the front (brightness ratio 0.68). The
  drawn cubes have it the other way round (1.88). See the picture below: real above, drawn below.
- **The real arm looks different.** It has cables and a bare camera board, which the drawn arm lacks.
- **Feedback of its own commands.** The student sees its last action and the distance to its goals, so shaking may feed itself.

![The third cube, real (top) and drawn (bottom)](first_real_runs_cube.png)

## What was tried and did not explain it

All in simulation with the full arm program or on the recorded pictures. "Calm" means close to the normal simulated motion.

| Suspect | Result |
|---|---|
| Late cameras (top-down to 220 ms, wrist to 120 ms) | Calm. Matching pictures to encoders gives about 60 and 40 ms; 56 ms is assumed |
| Picture noise, random colour and blur | Calm |
| Wrist camera turned 4° or moved 6 mm, joint zeros off by 2° (SD) | Calm |
| Top-down camera turned 1.5° / 3° | Calm / slightly worse, 3 of 4 towers |
| Top-down calibration (about 2 view pixels off, 4 mm on the table) | Shifting drawn pictures by 4 pixels changes nothing. Shifting the real ones changes the error a lot, in both directions |
| Motion blur | Present, mostly in the wrist view. Smearing drawn top-down pictures by 9 pixels changes nothing |
| Lighting alone, with lamp position and cube shading matched to the photos | Calm (1.3-1.8 % reversals, 4 of 4 towers) |
| No shadows at all | Slightly worse: 6.6 % reversals, 3 of 4 towers |

## Weak points of this analysis

- The picture swap is open loop and covers one stretch of one run. The first second of two runs gave mixed results: drawn pictures were
  calmer, but swapping parts did not point to one clear cause.
- The servo replay compares encoders. It cannot show play behind the encoders, a flexing arm, or a wobbling base, table or camera mount.
- Camera movement *during* a run was not checked. The simulated cameras never shake.
- Encoder data is only 15 Hz, so faster vibration is invisible.
- Simulated comparisons use 4 to 6 scenes each, and there is only one trained student (one seed).
- The high simulated success rates (99.5 %) did not predict any of this, so they are a poor test of readiness.
- Rehearsals before commit `e6fd07f` left out the 20 ms servo delay. That includes the comparison of `--speed` values in the [plan](plan.md).

## Questions for a second look

1. Is there a control or timing fault that the replay and the swap would both miss?
2. Does the top-down camera or the table shake while the arm moves? The table's fixed marks in `seen.npz` could show it.
3. What exactly makes the student miss a clearly visible cube?
4. Why does the real arm accelerate harder than the simulated one with a hidden cube?
5. Is the student too aggressive by design? The teacher was never rewarded for smooth motion on a real arm, and commands are often near the limit.

## Proposed next steps (nothing started)

1. Train on more varied cube shading and light, a more realistic arm (cables, camera board), and cubes that vanish from some pictures.
2. Give the student a small memory, and train on many more ties between cubes.
3. Consider smoother motion: a penalty on command changes, or a filter on the arm, checked against the extra delay it adds.
4. Before the next real run, require that the student recognises the cubes in the recorded pictures and stays calm in simulation with a cube
   hidden half the time. The recordings are for testing only, never for training.

Until then, this version should not be run on the arm again.

## Where to find things

`outputs/` is not in git, so these files exist only on the Mac used for the runs.

- `outputs/stack/<run>/log.jsonl`: every decision with encoders, goals, action and cube estimates. `summary.json`: settings and outcome.
- `outputs/stack/<run>/seen.npz` (second and third run): exactly what the student was given. Its decisions can be repeated without any difference.
- `outputs/stack/analysis/`: the scripts behind this page. They are quick experiments, not maintained code. Start with `swap.py` (picture swap),
  `replay.py` (servo replay), `blind.py` (hidden cube), `compare.py` (motion numbers), `again.py` (repeat a run's decisions).
- [stack.py](../src/so101_stacking/hardware/stack.py): the program that drives the arm. [student.py](../src/so101_stacking/student.py),
  [eyes.py](../src/so101_stacking/eyes.py): training and network. [render.py](../src/so101_stacking/render.py): the drawn pictures.
