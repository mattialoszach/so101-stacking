"""Train camera students on Modal. Results land in the volume `so101-stacking-runs`.

    uv run modal run --detach scripts/modal_student.py --jobs "careful-both-s0: distill.minutes=110"      # about $6
    # several jobs are separated by ";" and run, and cost, at the same time
    # --start both-s0/last.pt continues from a checkpoint in the volume; distill.minutes limits the cost
    modal volume get so101-stacking-runs careful-both-s0 runs/
"""
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1] if len(Path(__file__).resolve().parents) > 1 else Path("/w")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libgles2", "libglvnd0")
    .pip_install("mujoco==4.2.0", "numpy>=2", "pyyaml", "scipy", "torch==2.16.0", "torchvision", "opencv-python-headless")
    .run_commands("python -c 'from torchvision.models import resnet18, ResNet18_Weights as W; resnet18(weights=W.DEFAULT)'")
    .env({"MUJOCO_GL": "egl", "NVIDIA_DRIVER_CAPABILITIES": "all", "PYTHONPATH": "/w/src", "OMP_NUM_THREADS": "4"})
    .workdir("/w")
    .add_local_dir(HERE / "src", "/w/src")
    .add_local_dir(HERE / "configs", "/w/configs")
    .add_local_dir(HERE / "assets", "/w/assets")
    .add_local_file(HERE / "runs/careful-v3/best.pt", "/w/runs/careful-v3/best.pt")
)
HOURS = 2.2                               # containers are killed after this; about $3.10 per hour
app = modal.App("so101-stacking", image=image)
volume = modal.Volume.from_name("so101-stacking-runs", create_if_missing=True)


@app.function(gpu="L40S", cpu=16, memory=49152, timeout=int(HOURS * 3600), volumes={"/runs": volume})
def train(name: str, overrides: list[str], seed: int = 0, config: str = "configs/train/student.yaml", start: str = "") -> dict:
    from so101_stacking.student import run
    try:
        return run(config, overrides, seed, name, Path("/runs"), volume.commit, Path("/runs") / start if start else None)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(jobs: str, seed: int = 0, config: str = "configs/train/student.yaml", start: str = ""):
    calls = []
    for job in jobs.split(";"):
        name, _, settings = job.partition(":")
        calls.append((name.strip(), train.spawn(name.strip(), settings.split(), seed, config, start)))
    for name, call in calls:
        print(name, call.get())
