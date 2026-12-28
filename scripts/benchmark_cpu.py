"""Physics throughput of the stacking scene on this machine (control steps per second)."""
import os
import time

import mujoco
import numpy as np
from mujoco import rollout

from so101_stacking.twin.scene import build_model, reset

model = build_model()
data = mujoco.MjData(model)
reset(model, data)
size = mujoco.mjtState.mjSTATE_FULLPHYSICS
state = np.empty(mujoco.mj_stateSize(model, size))
mujoco.mj_getState(model, data, state, size)
rng = np.random.default_rng(0)
for threads in (6, os.cpu_count()):
    worlds, steps = 512, 480
    control = data.ctrl + np.repeat(rng.uniform(-0.3, 0.3, (worlds, steps // 16, model.nu)), 16, axis=1)
    pool = [mujoco.MjData(model) for _ in range(threads)]
    start = time.perf_counter()
    rollout.rollout(model, pool, np.tile(state, (worlds, 1)), control)
    rate = worlds * steps / (time.perf_counter() - start)
    print(f"{threads} threads: {rate:,.0f} physics steps/s = {rate / 16:,.0f} control steps/s")
