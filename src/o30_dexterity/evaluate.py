"""Evaluate a saved PPO policy on a task and report success/drop statistics."""

import argparse
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

from o30_dexterity.env import O30Env
from o30_dexterity.paths import default_urdf


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["cube", "pen", "plate"], required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, default=None)
    parser.add_argument("--side", choices=["left", "right"], default="right")
    parser.add_argument("--home", choices=("open", "pinch"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    urdf = (args.urdf or default_urdf(args.side)).resolve()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    env = O30Env(urdf, args.task, home=args.home)
    model = PPO.load(args.model, device=args.device)
    returns, lengths, successes, drops, errors = [], [], [], [], []
    try:
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            done, total, steps = False, 0.0, 0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                steps += 1
                done = terminated or truncated
            returns.append(total); lengths.append(steps)
            successes.append(info["success"])
            drops.append(info["lost"])
            errors.append(info["task_error"])
    finally:
        env.close()
    print({
        "task": args.task, "episodes": args.episodes,
        "success_rate": float(np.mean(successes)), "drop_rate": float(np.mean(drops)),
        "mean_return": float(np.mean(returns)), "mean_episode_steps": float(np.mean(lengths)),
        "mean_terminal_error": float(np.nanmean(errors)),
    })


if __name__ == "__main__":
    main()
