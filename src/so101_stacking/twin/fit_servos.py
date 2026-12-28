"""Identify STS3215 position-loop parameters from logged step tests on this arm.

Input: `ticks.jsonl` recorded by so101-pingpong's supervised step test (235 Hz encoders, steps of
16 ticks at several P/D register settings, 112 g paddle in the gripper). No policy or camera data
is used. For each joint the whole arm is simulated with the logged goals, and stiffness per unit P,
damping, dry friction and command latency are fitted to the absolute encoder trace, sag included.

    uv run python -m so101_stacking.twin.fit_servos LOG [--output assets/calibration/servos.json]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import differential_evolution

from .cameras import CALIBRATION
from .fit_geometry import ARM_XML

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TICK = 2 * np.pi / 4096
STEP = 0.002
PADDLE = {"mass": 0.112, "pos": [0.0, 0.0, -0.17], "inertia": [4e-4, 4e-4, 2e-4]}   # approximate payload during the test
BOUNDS = {"kp_per_p": (0.05, 3.0), "kv": (0.05, 6.0), "friction": (0.005, 0.8), "latency": (0.0, 0.045)}


def zero_ticks() -> np.ndarray:
    raw = json.loads((CALIBRATION / "my_awesome_follower_arm.json").read_text())
    return np.array([(raw[j]["range_min"] + raw[j]["range_max"]) / 2 for j in JOINTS])


def load(path: Path) -> dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Per joint and (P, D) setting: time, encoder and goal angles of all five joints."""
    grouped = defaultdict(lambda: defaultdict(list))
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["state"] == "Step test" and row.get("setting"):
            grouped[row["joint"]][tuple(row["setting"])].append(row)
    zero = zero_ticks()
    result = {}
    for joint, settings in grouped.items():
        result[joint] = {}
        for setting, rows in settings.items():
            time = np.array([row["time_s"] for row in rows])
            angles = [(np.array([[row[key][j] for j in JOINTS] for row in rows]) - zero) * TICK
                      for key in ("ticks", "goal_ticks")]
            result[joint][setting] = (time - time[0], *angles)
    return result


class ServoSim:
    def __init__(self) -> None:
        spec = mujoco.MjSpec.from_file(str(ARM_XML))
        spec.option.timestep = STEP
        body = spec.body("gripper").add_body(name="payload", pos=PADDLE["pos"])
        body.mass, body.inertia, body.explicitinertial = PADDLE["mass"], PADDLE["inertia"], True
        for geom in spec.geoms:
            geom.contype = geom.conaffinity = 0
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

    def run(self, joint: int, p: int, params: np.ndarray, time, ticks, goals) -> np.ndarray:
        """Simulated angle of `joint` at the logged sample times."""
        kp_per_p, kv, friction, latency = params
        model, data = self.model, self.data
        model.actuator_gainprm[:5, 0], model.actuator_biasprm[:5, 1] = 500, -500      # other joints: stiff hold
        model.actuator_biasprm[:5, 2] = -5
        model.actuator_gainprm[joint, 0], model.actuator_biasprm[joint, 1] = kp_per_p * p, -kp_per_p * p
        model.actuator_biasprm[joint, 2] = -kv
        model.dof_frictionloss[joint], model.dof_damping[joint] = friction, 0.0
        mujoco.mj_resetData(model, data)
        data.qpos[:5] = ticks[0]
        hold = ticks[0].copy()
        index = np.searchsorted(time, np.arange(0, time[-1] + STEP, STEP) - latency, side="right") - 1
        trace = np.empty(len(index))
        for step, source in enumerate(index):
            data.ctrl[:5] = hold
            data.ctrl[joint] = goals[max(source, 0), joint]
            mujoco.mj_step(model, data)
            trace[step] = data.qpos[joint]
        return np.interp(time, np.arange(len(index)) * STEP, trace)


def fit_joint(sim: ServoSim, joint: str, settings: dict, seed: int = 0) -> dict:
    index = JOINTS.index(joint)

    def error(params: np.ndarray, detail: bool = False):
        rms = {}
        for (p, d), (time, ticks, goals) in settings.items():
            simulated = np.round(sim.run(index, p, params, time, ticks, goals) / TICK) * TICK
            rms[f"P{p}/D{d}"] = float(np.sqrt(np.mean((simulated - ticks[:, index]) ** 2)) / TICK)
        return rms if detail else float(np.mean(list(rms.values())))

    best = differential_evolution(error, list(BOUNDS.values()), maxiter=18, popsize=8, seed=seed, tol=1e-3, polish=False)
    stock = np.array([998.22 / 64, 2.731, 0.052, 0.0])
    return dict(zip(BOUNDS, best.x.round(5).tolist())) | {"rms_ticks": error(best.x, True), "stock_model_rms_ticks": error(stock)}


def _worker(args):
    return args[1], fit_joint(ServoSim(), args[1], load(args[0])[args[1]])


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, default=CALIBRATION / "servos.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(len(JOINTS)) as pool:
        joints = dict(pool.map(_worker, [(args.log, joint) for joint in JOINTS]))
    args.output.write_text(json.dumps({"source": str(args.log.parent.name), "joints": joints}, indent=2) + "\n")
    for joint, values in joints.items():
        print(joint, json.dumps(values))


if __name__ == "__main__":
    main()
