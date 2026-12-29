"""Copy the reactive script into a network, so that reinforcement learning starts from a policy that stacks.

    uv run python -m so101_stacking.imitate configs/train/careful.yaml --seed 0

The network soon drives most worlds itself while the script labels every state it reaches (DAgger). That way it
also learns what to do after its own mistakes. All data is simulated.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import yaml

from .env import ACTIONS, EnvConfig, StackEnv
from .expert import Expert
from .rewards import RewardConfig
from .train import Evaluator, load, make_policy, pick_device, save


def imitate(config: dict, seed: int, folder: Path) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    cfg, device = config["imitation"], pick_device()
    env = StackEnv(EnvConfig(**config["env"]), RewardConfig(**config["reward"]), seed)
    evaluate, expert = Evaluator(config, env.physics), Expert(env)
    policy = make_policy(config, env)
    learner = copy.deepcopy(policy).to(device)
    optimizer = torch.optim.Adam(learner.actor.parameters(), lr=cfg["rate"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["rounds"], cfg["rate"] / 10)
    n, length, keep = env.cfg.worlds, cfg["rollout"], cfg["keep"]
    store = {k: torch.empty(keep, length, *v.shape, device=device) for k, v in env.observe().items() if k != "hidden"}
    labels = torch.empty(keep, length, n, ACTIONS, device=device)
    env.clock = torch.randint(env.horizon, (n,))
    obs, began, result, best = env.observe(), time.perf_counter(), {}, -1.0
    for round_ in range(cfg["rounds"]):
        share = max(cfg["least_expert"], 1 - round_ / cfg["handover"])       # of worlds driven by the script
        driven = torch.rand(n) < share
        steps, wanted = [], []
        with torch.no_grad():
            for _ in range(length):
                label = expert.act()
                steps.append(obs)
                wanted.append(label)
                action = torch.where(driven[:, None], label, policy.act(obs))
                action[:, :5] += cfg["noise"] * torch.randn(n, 5)
                obs = env.step(action)[0]
        slot = round_ % keep
        batch = {k: torch.stack([s[k] for s in steps]) for k in obs}
        for name, kept in store.items():
            kept[slot] = batch[name].to(device)
        labels[slot] = torch.stack(wanted).to(device)
        if round_ < cfg["settle_norms"]:
            learner.update_norms({k: v.to(device) for k, v in batch.items()})
        filled = min(round_ + 1, keep)
        flat = {k: v[:filled].flatten(0, 2) for k, v in store.items()}
        target = labels[:filled].flatten(0, 2)
        for _ in range(cfg["updates"]):
            index = torch.randint(len(target), (cfg["batch"],), device=device)
            loss = torch.nn.functional.smooth_l1_loss(learner.act({k: v[index] for k, v in flat.items()}), target[index], beta=0.1)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learner.actor.parameters(), 1.0)
            optimizer.step()
        schedule.step()
        policy.load_state_dict(learner.state_dict())
        if (round_ + 1) % cfg["eval_every"] == 0 or round_ + 1 == cfg["rounds"]:
            result = evaluate(policy) | {"steps": (round_ + 1) * n * length, "loss": round(loss.item(), 5),
                                         "minutes": round((time.perf_counter() - began) / 60, 2)}
            best = save(folder, policy, config, seed, result, best)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    parser.add_argument("--name")
    args = parser.parse_args()
    config = load(args.config, args.set)
    folder = Path("runs") / (args.name or f"imitate-{args.config.stem}-s{args.seed}-{time.strftime('%Y%m%d-%H%M%S')}")
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(folder, flush=True)
    print(json.dumps(imitate(config, args.seed, folder)))


if __name__ == "__main__":
    main()
