# so101-stacking
Zero-shot Sim2Real RL for autonomous cube stacking with SO-101

Three identical 25 mm cubes, one SO-101 arm, two RGB cameras, trained only in simulation. Two camera students stack all three cubes
on the real arm and start again when a tower falls. The arm moves smoothly apart from a slight sway of its base joint, and the third cube has little margin.
**Start with the [plan](docs/plan.md)**; it says what is done and what comes next. See also [what we learned on the real arm](docs/real_arm.md).

```sh
uv sync --all-extras
uv run pytest
uv run python -m so101_stacking.oracle --episodes 100      # scripted stacker
uv run python scripts/sensitivity.py                       # which errors break stacking
uv run python -m so101_stacking.imitate configs/train/careful.yaml --name im          # results go to runs/
uv run python -m so101_stacking.train configs/train/careful.yaml --name rl --start runs/im/best.pt
uv run python -m so101_stacking.evaluate runs/rl/best.pt --teacher
uv run mjpython -m so101_stacking.demo                       # the careful teacher in random scenes (macOS)
uv run mjpython -m so101_stacking.demo runs/<student>/best.pt --looks home    # a camera student in a copy of the real setup
uv run mjpython -m so101_stacking.demo runs/careful-both-s0/best.pt runs/careful-v3/best.pt    # keys 6 to 9 switch between policies
uv run python -m so101_stacking.classical                    # side comparison: classical vision with the state teacher
uv run mjpython -m so101_stacking.watch runs/<name>         # live view of the newest policy (macOS)
uv run python -m so101_stacking.hardware.motion_test sim    # rehearse the attended arm test
uv run python -m so101_stacking.hardware.stack sim runs/<student>/best.pt    # rehearse a camera student
uv run python -m so101_stacking.hardware.panel              # the real arm in a window: stack, keep going, rest, record; someone beside it
uv run python -m so101_stacking.hardware.panel --sim        # the same window with a simulated arm
uv run python -m so101_stacking.hardware.stack arm runs/<student>/best.pt    # one timed run from the terminal, without the window
uv run python scripts/missed_cubes.py runs/<student>/best.pt                  # does it lose cubes in plain view?
uv run python scripts/real_photos.py runs/<student>/best.pt                   # does it find cubes in real photos?
uv run python scripts/calibrate_topdown.py                  # measure the top-down camera's pose again (arm moved by hand)
uv run python scripts/set_cameras.py                        # restore the camera settings, check the position; --tune for new light
```

| Path | Contents |
|---|---|
| `src/so101_stacking/twin/` | Camera geometry, base and wrist-camera fit, servo fit, MuJoCo scene |
| `src/so101_stacking/rewards.py` | Permutation-invariant reward and success test |
| `src/so101_stacking/oracle.py` | Scripted baseline |
| `src/so101_stacking/env.py` | Batched environment: actions, observations, start states |
| `src/so101_stacking/expert.py` | Reactive scripted teacher |
| `src/so101_stacking/policy.py`, `imitate.py`, `train.py`, `evaluate.py` | Networks, imitation, PPO, held-out test |
| `src/so101_stacking/render.py`, `twin/views.py` | Randomized camera pictures, cut into the same two views as the real ones |
| `src/so101_stacking/eyes.py`, `student.py`, `evaluate_student.py` | Camera student, its training from the teacher, test on unseen looks |
| `src/so101_stacking/classical.py` | Side comparison: cubes from colour, a written choice of cube and target, the teacher's movements |
| `src/so101_stacking/hardware/` | Guarded servo access, the attended movement test, `stack.py`, which runs a student on the arm. `panel.py` is the window for it, on top of `session.py` (rounds, rest, stop) and `video.py` |
| `assets/calibration/` | Measured inputs and fitted results; start with its [README](assets/calibration/README.md) |
| `configs/twin.yaml` | Nominal scene; assumed values are marked |
| `configs/cameras.yaml` | Exposure, gain and white balance of the real cameras, written by `scripts/set_cameras.py --tune` |
| `configs/visuals.yaml` | How much the simulated pictures vary, in training and in the harder test |
| `configs/train/` | Training settings: `careful.yaml` for the teacher, `student.yaml` for the student |

The arm model in `assets/so101/` comes from MuJoCo Menagerie (Apache 2.0, see its `LICENSE`).
