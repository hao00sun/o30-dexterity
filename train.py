"""Train one O30 manipulation task with Stable-Baselines3 PPO."""

import argparse
from pathlib import Path

from o30_env import O30Env, TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.rollout_steps < 64 or args.rollout_steps % 64:
        parser.error("--steps must be positive and --rollout-steps must be a positive multiple of 64")
    output = args.output or Path(__file__).parent / "runs" / args.task / f"ppo_seed_{args.seed}.zip"
    if output.suffix != ".zip":
        parser.error("--output requires a .zip filename")
    if output.exists():
        parser.error(f"checkpoint already exists: {output}")

    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    env = Monitor(O30Env(args.urdf, args.task))
    try:
        model = PPO(
            "MlpPolicy", env, n_steps=args.rollout_steps, batch_size=64, seed=args.seed,
            device="cpu", verbose=1,
        )
        model.learn(total_timesteps=args.steps)
        output.parent.mkdir(parents=True, exist_ok=True)
        model.save(output)
        print(f"Saved {model.num_timesteps} training steps to {output}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
