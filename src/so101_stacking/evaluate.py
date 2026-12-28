"""Final test of saved policies on scenes that neither training nor model selection has used.

    uv run python -m so101_stacking.evaluate runs/im-s0/best.pt runs/rl-s0/best.pt --teacher

Every policy gets the same scenes and the same robots. Intervals are 95 % Wilson intervals over scenes.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from .env import Physics
from .expert import Expert
from .train import Evaluator, make_policy

HELD_OUT = 50_000


def wilson(share: float, n: int, z: float = 1.96) -> tuple[float, float]:
    middle, spread = share + z * z / (2 * n), z * (share * (1 - share) / n + z * z / (4 * n * n)) ** 0.5
    return (middle - spread) / (1 + z * z / n), (middle + spread) / (1 + z * z / n)


class Script:
    """The reactive teacher behind the policy interface."""

    def __init__(self, env):
        self.expert = Expert(env)

    def act(self, _obs):
        return self.expert.act()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--teacher", action="store_true", help="also score the scripted teacher")
    parser.add_argument("--randomize", nargs="+", default=["none", "measured", "wide"])
    parser.add_argument("--scenes", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    saved = {str(path): torch.load(path, weights_only=False) for path in args.checkpoints}
    base = next(iter(saved.values()))["config"]
    physics, rows = Physics(args.threads), []
    print(f"{'policy':28}{'physics':10}{'three cubes, released':>26}{'two':>8}{'dropped':>9}{'recovered':>11}{'seconds':>9}")
    for preset in args.randomize:
        config = copy.deepcopy(base)
        config["env"]["randomize"], config["eval"]["scenes"] = preset, args.scenes
        evaluate = Evaluator(config, physics, HELD_OUT)
        policies = {}
        for name, item in saved.items():
            policies[name] = make_policy(item["config"], evaluate.env)
            policies[name].load_state_dict(item["policy"])
        if args.teacher:
            policies["scripted teacher"] = Script(evaluate.env)
        for name, policy in policies.items():
            r = evaluate(policy)
            low, high = wilson(r["success"], args.scenes)
            print(f"{name[-27:]:28}{preset:10}{r['success']:>10.1%} [{low:.1%}, {high:.1%}]{r['two']:>8.1%}{r['toppled']:>9.1%}"
                  f"{r.get('recovered', float('nan')):>11.1%}{r['seconds'] or float('nan'):>9.1f}", flush=True)
            rows.append({"policy": name, "physics": preset, "scenes": args.scenes, "low": low, "high": high} | r)
    if args.save:
        args.save.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
