"""Train camera students on Modal. Results land in the volume `so101-stacking-runs`.

    modal deploy scripts/modal_student.py                                                                 # upload the present code
    modal run scripts/modal_student.py --jobs "careful-both-s0"                                            # the main student, about $7.50
    modal run scripts/modal_student.py --jobs "careful-both-s0; careful-memory-s0: student.memory=256 distill.minutes=60"
    modal app logs so101-stacking                                                                         # progress
    modal app stop so101-stacking                                                                         # end everything at once
    modal volume get so101-stacking-runs careful-both-s0 runs/

Jobs are separated by ";" and run one after the other. Each later job continues from the best checkpoint of the first one, and only runs
if that one reached --least success. --start careful-both-s0/best.pt does the same from a checkpoint already in the volume.
The jobs belong to the deployed app, so the computer that started them can be switched off at once. (`modal run --detach` is not enough: its
calls end a few minutes after the computer is gone.) Containers end with their job, and a deployed app without containers costs nothing.
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1] if len(Path(__file__).resolve().parents) > 1 else Path("/w")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libgles2", "libglvnd0")
    .pip_install("mujoco==4.2.0", "numpy>=2", "pyyaml", "scipy", "torch==2.16.0", "torchvision", "opencv-python-headless")
    .run_commands("python -c 'from torchvision.models import resnet18, ResNet18_Weights as W; resnet18(weights=W.DEFAULT)'")
    .env({"MUJOCO_GL": "egl", "NVIDIA_DRIVER_CAPABILITIES": "all", "PYTHONPATH": "/w/src", "OMP_NUM_THREADS": "4", "LP_NUM_THREADS": "0"})
    .workdir("/w")
    .add_local_dir(HERE / "src", "/w/src")
    .add_local_dir(HERE / "configs", "/w/configs")
    .add_local_dir(HERE / "assets", "/w/assets")
    .add_local_file(HERE / "runs/careful-v3/best.pt", "/w/runs/careful-v3/best.pt")
)
HOURS = 2.0                               # containers are killed after this; about $3.90 per hour
# Modal has no NVIDIA graphics driver, so pictures are drawn on the CPU: 268 per second with 12 processes on 16 cores, 1,243 with 48 on 32
# and one thread each (LP_NUM_THREADS=0).
PROCESSES = 48
app = modal.App("so101-stacking", image=image)
volume = modal.Volume.from_name("so101-stacking-runs", create_if_missing=True)


@app.function(gpu="L40S", cpu=32, memory=49152, timeout=int(HOURS * 3600), max_containers=1, single_use_containers=True, volumes={"/runs": volume})
def train(name: str, overrides: list[str], seed: int = 0, config: str = "configs/train/student.yaml", start: str = "") -> dict:
    """Modal may move a job to another machine. It then goes on from its last checkpoint."""
    from so101_stacking.student import run
    volume.reload()
    finished = Path("/runs") / name / "done.json"
    if finished.exists():
        return json.loads(finished.read_text())
    try:
        run(config, [f"render.processes={PROCESSES}", *overrides], seed, name, Path("/runs"), volume.commit, Path("/runs") / start if start else None, resume=True)
        rows = [json.loads(line) for line in (Path("/runs") / name / "eval.jsonl").read_text().splitlines()]
        best = max(rows, key=lambda row: row["success"])
        finished.write_text(json.dumps(best))
        return best
    finally:
        volume.commit()


@app.function(cpu=0.125, memory=256, timeout=24 * 3600, nonpreemptible=True, scaledown_window=10)
def queue(jobs: list[tuple[str, list[str]]], seed: int, config: str, start: str, least: float) -> dict:
    results = {}
    for number, (name, overrides) in enumerate(jobs):
        results[name] = train.remote(name, overrides, seed, config, start)
        print(name, results[name], flush=True)
        if number == 0 and len(jobs) > 1:
            if results[name]["success"] < least:
                print(f"{name} reached {results[name]['success']:.1%}, less than {least:.0%}: the other jobs are not started", flush=True)
                break
            start = f"{name}/best.pt"
    return results


@app.local_entrypoint()
def main(jobs: str, seed: int = 0, config: str = "configs/train/student.yaml", start: str = "", least: float = 0.93):
    parts = [job.partition(":") for job in jobs.split(";")]
    call = modal.Function.from_name("so101-stacking", "queue").spawn(
        [(name.strip(), settings.split()) for name, _, settings in parts], seed, config, start, least)
    print(f"started {call.object_id}; this computer is no longer needed")
