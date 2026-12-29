# so101-stacking
Zero-shot Sim2Real RL for autonomous cube stacking with SO-101

Three identical 25 mm cubes, one SO-101 arm, two RGB cameras, trained only in simulation. The calibrated
digital twin, a state-based teacher and a camera student that stacks all three cubes in simulation are in place. In its first runs on
the real arm the student was shaky and aggressive: see [First real runs](docs/first_real_runs.md) and the [plan](docs/plan.md).

```sh
uv sync --all-extras
uv run pytest
uv run python -m so101_stacking.oracle --episodes 100      # scripted stacker
uv run python scripts/sensitivity.py                       # which errors break stacking
uv run python scripts/benchmark_cpu.py
uv run python -m so101_stacking.imitate configs/train/stack.yaml --name im            # results go to runs/
uv run python -m so101_stacking.train configs/train/stack.yaml --name rl --start runs/im/best.pt
uv run python -m so101_stacking.evaluate runs/rl/best.pt --teacher
uv run mjpython -m so101_stacking.demo runs/rl/best.pt       # click through random scenes (macOS)
uv run mjpython -m so101_stacking.demo runs/both-wide-s0/best.pt --looks home    # a camera student in a copy of the real setup
uv run mjpython -m so101_stacking.watch runs/<name>         # live view of the newest policy (macOS)
uv run python -m so101_stacking.hardware.motion_test sim    # rehearse the attended arm test
uv run python -m so101_stacking.hardware.stack sim runs/both-wide-s0/best.pt --speed 0.75    # rehearse a camera student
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
| `src/so101_stacking/hardware/` | Guarded servo access, the attended movement test, and `stack.py`, which runs a student on the arm |
| `assets/calibration/` | Measured inputs and fitted results; start with its [README](assets/calibration/README.md) |
| `configs/twin.yaml` | Nominal scene; assumed values are marked |
| `configs/visuals.yaml` | How much the simulated pictures vary, in training and in the harder test |
| `configs/train/` | Training settings |

The arm model in `assets/so101/` comes from MuJoCo Menagerie (Apache 2.0, see its `LICENSE`).
