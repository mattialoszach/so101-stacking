"""Replays the scripted stacker through the reward and lists stretches where its progress earns nothing.

    uv run python scripts/reward_along_script.py --episodes 40

Run this after changing the reward. A policy tends to stop exactly where such a stretch begins.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from so101_stacking.env import quat_to_mat
from so101_stacking.oracle import Oracle
from so101_stacking.rewards import RewardConfig, StackState, potential

STAGES = ("rise", "over", "down", "close", "lift", "carry", "lower", "open", "retreat")


def replay(seed: int):
    oracle, rows, now = Oracle(seed), [], {"stage": 0, "cube": 0}
    model, data = oracle.model, oracle.data
    cubes = [model.body(f"cube_{i}").id for i in range(3)]
    jaws = [model.body(n).id for n in ("gripper", "moving_jaw_so101_v1")]
    step, move, transfer = oracle.step, oracle.move, oracle.transfer

    def recorded(joints, gripper):
        step(joints, gripper)
        bodies = model.geom_bodyid[data.contact.geom]
        touch = [all(any({c, j} == set(pair) for pair in bodies.tolist()) for j in jaws) for c in cubes]
        rows.append((now["cube"], now["stage"], data.qpos[6:27].copy(), data.site("pinch").xpos.copy(), touch))

    def next_move(*args):
        move(*args)
        now["stage"] += 1

    def next_transfer(*args):
        now["stage"] = 0
        result = transfer(*args)
        now["cube"] += 1
        return result
    oracle.step, oracle.move, oracle.transfer = recorded, next_move, next_transfer
    height = oracle.episode()[0]
    pose = torch.as_tensor(np.array([r[2] for r in rows])).float().reshape(-1, 3, 7)
    task = StackState(pose[..., :3], quat_to_mat(pose[..., 3:]), torch.zeros(len(rows), 3),
                      torch.as_tensor(np.array([r[3] for r in rows])).float(), torch.tensor([r[4] for r in rows]), oracle.table)
    phi = potential(task, RewardConfig()).numpy()
    return height, [(r[0], r[1], p) for r, p in zip(rows, phi, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=40)
    args = parser.parse_args()
    with ProcessPoolExecutor() as pool:
        good = [track for height, track in pool.map(replay, range(args.episodes)) if height == 3]
    print(f"{len(good)} complete episodes. Median potential after each stage (first cube moved, second cube moved)")
    for stage, name in enumerate(STAGES):
        ends = [[[p for c, s, p in track if (c, s) == (cube, stage)][-1] for track in good] for cube in (0, 1)]
        print(f"  {name:8} {np.median(ends[0]):.2f}   {np.median(ends[1]):.2f}")


if __name__ == "__main__":
    main()
