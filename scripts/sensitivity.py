"""Which modelling and sensing errors break stacking? Runs the open-loop oracle under one error at a time.

    uv run python scripts/sensitivity.py --episodes 300
"""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from so101_stacking.oracle import Oracle
from so101_stacking.twin.scene import load_config

GRID = [("nominal", 0)] + [("servo_p", v) for v in (16, 32, 48, 96)] + [("zero_offset_deg", v) for v in (0.5, 1, 2)] \
    + [("cube_xy_mm", v) for v in (2, 4, 6)] + [("jaw_friction", v) for v in (0.3, 0.5, 1.3)] \
    + [("cube_friction", v) for v in (0.3, 1.0)] + [("cube_mass", v) for v in (0.005, 0.03)]
CONFIG_KEYS = {"servo_p": ("servo", "p"), "cube_friction": ("cube", "friction"), "cube_mass": ("cube", "mass_kg")}


def run(task):
    seed, kind, value = task
    config = copy.deepcopy(load_config())
    if kind == "jaw_friction":
        config[kind] = value
    elif kind in CONFIG_KEYS:
        section, key = CONFIG_KEYS[kind]
        config[section][key] = value
    oracle, rng = Oracle(seed, config), np.random.default_rng(10_000 + seed)
    if kind == "zero_offset_deg":          # constant encoder-zero error the controller does not know about
        offset = rng.normal(size=5) * np.deg2rad(value)

        def step(joints, gripper):
            oracle.data.ctrl[:5], oracle.data.ctrl[5] = joints + offset, gripper
            mujoco.mj_step(oracle.model, oracle.data, oracle.substeps)
            oracle.steps += 1
            oracle.data.ctrl[:5] = joints
        oracle.step = step
    elif kind == "cube_xy_mm":             # fixed localisation error per cube, never corrected
        error, cubes, transfer = rng.normal(size=(3, 2)) * value / 1000, oracle.cubes, oracle.transfer

        def noisy():
            seen = cubes().copy()
            seen[:, :2] += error
            return seen

        def blind_transfer(cube, xy, z):
            oracle.cubes = noisy
            result = transfer(cube, xy + error[0], z)
            oracle.cubes = cubes
            return result
        oracle.transfer = blind_transfer
    height, _, _, spread = oracle.episode()
    return height, spread


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=300)
    args = parser.parse_args()
    with ProcessPoolExecutor() as pool:
        for kind, value in GRID:
            tasks = [(seed, kind, value) for seed in range(1000, 1000 + args.episodes)]
            result = np.array(list(pool.map(run, tasks, chunksize=5)))
            print(f"{kind:16}{value:<7} three-cube {np.mean(result[:, 0] == 3):6.1%}  two-cube {np.mean(result[:, 0] >= 2):6.1%}",
                  flush=True)


if __name__ == "__main__":
    main()
