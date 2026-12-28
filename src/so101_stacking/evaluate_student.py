"""Test saved camera students on scenes and looks that training has not used.

    uv run python -m so101_stacking.evaluate_student runs/both/best.pt --visuals train shifted

Every student gets the same scenes, robots and looks. Intervals are 95 % Wilson intervals over scenes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .env import Physics
from .evaluate import HELD_OUT, wilson
from .student import VisionEvaluator, make_student
from .train import pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--visuals", nargs="+", default=["train", "shifted"], help="presets in configs/visuals.yaml")
    parser.add_argument("--randomize", default="measured", help="physics preset")
    parser.add_argument("--scenes", type=int, default=256)
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device, rows = pick_device(), []
    saved = {str(path): torch.load(path, weights_only=False, map_location="cpu") for path in args.checkpoints}
    config = next(iter(saved.values()))["config"]
    config["render"]["processes"] = args.processes
    physics = Physics(8)
    print(f"{'student':32}{'looks':9}{'three cubes, released':>26}{'two':>8}{'toppled':>9}{'near mm':>9}{'p90':>7}{'seconds':>9}", flush=True)
    for visuals in args.visuals:
        evaluate = VisionEvaluator(config, physics, visuals, args.randomize, args.scenes, HELD_OUT)
        for name, item in saved.items():
            student = make_student(item["config"], *item["sizes"]).to(device)
            student.load_state_dict(item["student"])
            r = evaluate(student, device)
            low, high = wilson(r["success"], args.scenes)
            print(f"{name[-31:]:32}{visuals:9}{r['success']:>10.1%} [{low:.1%}, {high:.1%}]{r['two']:>8.1%}{r['toppled']:>9.1%}"
                  f"{r['near_mm']:>9.1f}{r['near_p90_mm'] or float('nan'):>7.1f}{r['seconds'] or float('nan'):>9.1f}", flush=True)
            rows.append({"student": name, "visuals": visuals, "physics": args.randomize, "scenes": args.scenes, "low": low, "high": high} | r)
        evaluate.cameras.studio.close()
    if args.save:
        args.save.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
