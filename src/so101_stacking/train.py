"""PPO on the batched environment.

    uv run python -m so101_stacking.train configs/train/careful.yaml --start runs/<imitated>/best.pt
    uv run python -m so101_stacking.train configs/train/careful.yaml --seed 1 --start runs/<imitated>/best.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .env import ACTIONS, EnvConfig, Physics, StackEnv
from .policy import ActorCritic
from .rewards import RewardConfig


def load(path: Path, overrides=()) -> dict:
    """One YAML file on top of its `base`, then key=value overrides."""
    raw = yaml.safe_load(Path(path).read_text())
    if "base" in raw:
        config = load(Path(path).parent / raw.pop("base"))
        for section, values in raw.items():
            config[section].update(values)
    else:
        config = raw
    for item in overrides:
        key, _, text = item.partition("=")
        section, _, name = key.partition(".")
        if name not in config[section] and section != "reward":
            raise KeyError(f"unknown setting {key}")
        config[section][name] = yaml.safe_load(text)
    return config


def make_policy(config: dict, env: StackEnv) -> ActorCritic:
    sizes = {name: value.shape[-1] for name, value in env.observe().items()}
    return ActorCritic(sizes, ACTIONS, **config["policy"])


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def save(folder: Path, policy, config: dict, seed: int, result: dict, best: float) -> float:
    """Write last.pt, and best.pt when success improved. Returns the best success so far."""
    with (folder / "eval.jsonl").open("a") as file:
        file.write(json.dumps(result) + "\n")
    saved = {"policy": policy.state_dict(), "config": config, "seed": seed, "result": result}
    torch.save(saved, folder / "last.pt")
    if result["success"] > best:
        torch.save(saved, folder / "best.pt")
    print(json.dumps(result), flush=True)
    return max(best, result["success"])


class Evaluator:
    """The same scattered scenes every time, one episode each, mean actions."""

    def __init__(self, config: dict, physics: Physics, seed: int | None = None):
        scenes = config["eval"]["scenes"]
        settings = config["env"] | {"worlds": scenes, "bank": scenes, "starts": {"scatter": 1.0}}
        self.seed = config["eval"]["seed"] if seed is None else seed
        self.env = StackEnv(EnvConfig(**settings), RewardConfig(**config["reward"]), self.seed, physics)

    @torch.no_grad()
    def __call__(self, policy) -> dict:
        env, n = self.env, self.env.cfg.worlds
        env.rng = np.random.default_rng(self.seed)
        env._restart(torch.ones(n, dtype=torch.bool), np.arange(n))
        obs, running = env.observe(), torch.ones(n, dtype=torch.bool)
        facts = {name: torch.zeros(n, dtype=torch.bool) for name in ("lifted", "two", "three", "success", "lost", "toppled")}
        steps, best = torch.full((n,), env.horizon), torch.ones(n, dtype=torch.long)
        for _ in range(env.horizon):
            obs, _, ended, cut, info = env.step(policy.act(obs))
            facts["lifted"] |= running & info["lifted"]
            facts["two"] |= running & (info["height"] >= 2)
            facts["three"] |= running & (info["height"] == 3)
            facts["toppled"] |= running & (info["terms"]["collapse"] < 0)
            facts["success"] |= running & info["success"]
            facts["lost"] |= running & info["lost"]
            best = torch.where(running, torch.maximum(best, info["height"]), best)
            steps = torch.where(running & info["success"], info["steps"], steps)
            running &= ~(ended | cut)
        won = facts["success"]
        result = {name: float(value.float().mean()) for name, value in facts.items()}
        hz = env.physics.config["control"]["hz"]
        if facts["toppled"].any():                      # still finished after the tower lost a cube on the way
            result["recovered"] = float(won[facts["toppled"]].float().mean())
        return result | {"seconds": float(steps[won].float().median()) / hz if won.any() else None}


def train(config: dict, seed: int, folder: Path, start: Path | None = None) -> dict:
    from torch.utils.tensorboard import SummaryWriter

    torch.manual_seed(seed)
    torch.set_num_threads(6)
    ppo, reward = config["ppo"], RewardConfig(**config["reward"])
    env = StackEnv(EnvConfig(**config["env"]), reward, seed)
    evaluate = Evaluator(config, env.physics)
    policy = make_policy(config, env)
    if start:
        policy.load_state_dict(torch.load(start, weights_only=False)["policy"])
        with torch.no_grad():
            policy.log_std.fill_(np.log(config["policy"]["start_std"]))
    # Worlds and action choice stay on the CPU; only the gradient steps use the GPU.
    device = pick_device()
    learner = copy.deepcopy(policy).to(device)
    optimizer = torch.optim.Adam(learner.parameters(), lr=ppo["rate"], eps=1e-5)
    rate, actor = ppo["rate"], [*learner.actor.parameters(), learner.log_std]
    writer = SummaryWriter(folder)
    n, length = env.cfg.worlds, ppo["rollout"]
    # Spread the clocks so that episodes do not all time out together.
    env.clock = torch.randint(env.horizon, (n,))
    obs = env.observe()
    if not start:
        policy.update_norms(obs)
        learner.update_norms({name: value.to(device) for name, value in obs.items()})
    done_steps, next_eval, began, result, best = 0, 0, time.perf_counter(), {}, -1.0
    recent: dict[str, list] = {}

    def check() -> None:
        nonlocal best, result
        result = evaluate(policy) | {"steps": done_steps, "minutes": round((time.perf_counter() - began) / 60, 2)}
        for name, value in result.items():
            if value is not None:
                writer.add_scalar(f"eval/{name}", value, done_steps)
        best = save(folder, policy, config, seed, result, best)
        shutil.copy(folder / "last.pt", folder / f"step_{done_steps / 1e6:.1f}M.pt")      # success alone does not tell which one is calmest

    while done_steps < ppo["steps"]:
        if done_steps >= next_eval:
            check()
            next_eval += config["eval"]["every"]
        batch = {name: torch.empty(length, *value.shape) for name, value in obs.items()}
        actions, logs, values, rewards, nexts, ends, stops = (torch.empty(length, n, *shape) for shape in
                                                              ((ACTIONS,), (), (), (), (), (), ()))
        with torch.no_grad():
            for t in range(length):
                for name, value in obs.items():
                    batch[name][t] = value
                dist = policy.distribution(obs)
                action = dist.sample()
                actions[t], logs[t], values[t] = action, dist.log_prob(action).sum(-1), policy.value(obs)
                obs, rewards[t], ended, cut, info = env.step(action)
                # A cut-off episode is valued at its true last state, not at the fresh one after the reset.
                nexts[t] = policy.value(obs)
                finished = ended | cut
                if cut.any():
                    nexts[t][cut] = policy.value({k: v[cut] for k, v in info["final"].items()})
                ends[t], stops[t] = ended.float(), finished.float()
                for name in ("success", "lost"):
                    recent.setdefault(name, []).append(info[name][finished].float())
                for name, value in info["terms"].items():
                    recent.setdefault(f"term/{name}", []).append(value.float().mean()[None])
            advantage, carry = torch.empty(length, n), torch.zeros(n)
            for t in reversed(range(length)):
                delta = rewards[t] + reward.gamma * nexts[t] * (1 - ends[t]) - values[t]
                carry = delta + reward.gamma * ppo["gae"] * (1 - stops[t]) * carry
                advantage[t] = carry
            returns = (advantage + values).flatten()
        done_steps += n * length
        flat = {name: value.flatten(0, 1).to(device) for name, value in batch.items()}
        actions, logs, advantage, returns = (x.to(device) for x in (actions.flatten(0, 1), logs.flatten(),
                                                                    advantage.flatten(), returns))
        with torch.no_grad():
            before = learner.distribution(flat)
            old_mean, old_std = before.loc, before.scale
        kls, frozen = [], done_steps <= ppo["critic_first"] * n * length
        for _ in range(ppo["epochs"]):
            for index in torch.randperm(n * length).to(device).chunk(ppo["minibatches"]):
                part = {name: value[index] for name, value in flat.items()}
                dist = learner.distribution(part)
                ratio = (dist.log_prob(actions[index]).sum(-1) - logs[index]).exp()
                gain = advantage[index]
                gain = (gain - gain.mean()) / (gain.std() + 1e-8)
                loss = -torch.minimum(ratio * gain, ratio.clamp(1 - ppo["clip"], 1 + ppo["clip"]) * gain).mean()
                error = torch.nn.functional.smooth_l1_loss(learner.value(part), returns[index])
                entropy = dist.entropy().sum(-1).mean()
                optimizer.zero_grad()
                # Means far outside [-1, 1] act the same after clamping but stop the noise from trying anything else.
                outside = (dist.loc.abs() - 1.1).clamp(min=0).square().sum(-1).mean()
                (loss + ppo["value"] * error - ppo["entropy"] * entropy + ppo["bound"] * outside).backward()
                if frozen:
                    # None, not zero: with zeros Adam keeps counting steps, and the actor's first real updates
                    # come out several times too large. That once wrecked an imitated policy within six rounds.
                    for parameter in actor:
                        parameter.grad = None
                torch.nn.utils.clip_grad_norm_(actor, ppo["grad_norm"])
                torch.nn.utils.clip_grad_norm_(learner.critic.parameters(), ppo["grad_norm"])
                optimizer.step()
                with torch.no_grad():
                    kl = (torch.log(dist.scale / old_std[index]) + (old_std[index]**2 + (old_mean[index] - dist.loc) ** 2)
                          / (2 * dist.scale**2) - 0.5).sum(-1).mean().item()
                kls.append(kl)
                if frozen:
                    continue
                rate = max(rate / 1.5, 1e-5) if kl > 2 * ppo["target_kl"] else min(rate * 1.5, ppo["max_rate"]) if kl < ppo["target_kl"] / 2 else rate
                for group in optimizer.param_groups:
                    group["lr"] = rate
            if max(kls) > 4 * ppo["target_kl"]:
                break
        # Input scaling changes only here, after the update that used the old scaling. An imitated policy keeps its own.
        if not start:
            learner.update_norms(flat)
        with torch.no_grad():
            learner.log_std.clamp_(-3, 0.3)
        policy.load_state_dict(learner.state_dict())
        if (done_steps // (n * length)) % 10 == 0:
            for name, chunks in recent.items():
                joined = torch.cat(chunks)
                if len(joined):
                    writer.add_scalar(f"train/{name}", joined.mean(), done_steps)
            recent.clear()
            for name, value in {"kl": np.mean(kls), "largest_kl": np.max(kls), "rate": rate, "std": policy.log_std.exp().mean().item(), "value_loss": error.item(),
                                "steps_per_second": done_steps / (time.perf_counter() - began)}.items():
                writer.add_scalar(f"ppo/{name}", value, done_steps)
    check()
    writer.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    parser.add_argument("--name", help="run folder below runs/")
    parser.add_argument("--start", type=Path, help="policy to continue from, such as an imitated one")
    args = parser.parse_args()
    config = load(args.config, args.set)
    folder = Path("runs") / (args.name or f"{args.config.stem}-s{args.seed}-{time.strftime('%Y%m%d-%H%M%S')}")
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(folder, flush=True)
    train(config, args.seed, folder, args.start)


if __name__ == "__main__":
    main()
