# so101-stacking
Zero-shot Sim2Real RL for autonomous cube stacking with SO-101

Three identical 25 mm cubes, one SO-101 arm, two RGB cameras, trained only in simulation. The calibrated
digital twin, reward and PPO training are in place; the first policies are being trained. See the [plan](docs/plan.md).

```sh
uv sync --all-extras
uv run pytest
uv run python -m so101_stacking.oracle --episodes 100      # scripted stacker
uv run python scripts/sensitivity.py                       # which errors break stacking
uv run python scripts/benchmark_cpu.py
uv run python -m so101_stacking.train configs/train/two_cubes.yaml --seed 0    # results go to runs/
uv run mjpython -m so101_stacking.watch runs/<name>         # live view of the newest policy (macOS)
uv run python -m so101_stacking.hardware.motion_test sim    # rehearse the attended arm test
```

| Path | Contents |
|---|---|
| `src/so101_stacking/twin/` | Camera geometry, base and wrist-camera fit, servo fit, MuJoCo scene |
| `src/so101_stacking/rewards.py` | Permutation-invariant reward and success test |
| `src/so101_stacking/oracle.py` | Scripted baseline |
| `src/so101_stacking/env.py` | Batched environment: actions, observations, start states |
| `src/so101_stacking/policy.py`, `train.py` | Networks and PPO |
| `src/so101_stacking/hardware/` | Guarded servo access and the attended movement test |
| `assets/calibration/` | Measured inputs and fitted results |
| `configs/twin.yaml` | Nominal scene; assumed values are marked |
| `configs/train/` | Training settings |

The arm model in `assets/so101/` comes from MuJoCo Menagerie (Apache 2.0, see its `LICENSE`).
