"""Train O30 PPO with MuJoCo CPU workers or batched MuJoCo Warp worlds."""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from o30_dexterity.env import O30Env
from o30_dexterity.paths import default_urdf, project_root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["cube", "pen", "plate"], required=True)
    parser.add_argument("--urdf", type=Path, default=None)
    parser.add_argument("--side", choices=["left", "right"], default="right")
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--backend", choices=("cpu", "warp"), default="cpu")
    parser.add_argument("--home", choices=("open", "pinch"))
    parser.add_argument("--num-envs", type=int, help="total worlds; default 8 on CPU, 256 per Warp device")
    parser.add_argument("--warp-devices", nargs="+", default=["cuda:0"],
                        help="e.g. cuda:0 cuda:1; use cpu for backend debugging")
    parser.add_argument("--warp-contacts", type=int, default=192)
    parser.add_argument("--warp-constraints", type=int, default=384)
    parser.add_argument("--n-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--eval-freq", type=int, default=20_000)
    args = parser.parse_args(argv)
    if args.num_envs is None:
        args.num_envs = 8 if args.backend == "cpu" else 256 * len(args.warp_devices)
    if args.total_timesteps < 1 or args.num_envs < 1 or args.n_steps < 1:
        parser.error("timesteps, num-envs and n-steps must be positive")
    if args.batch_size < 2 or (args.n_steps * args.num_envs) % args.batch_size:
        parser.error("batch-size must be at least two and divide n-steps * num-envs")
    if args.home == "pinch" and args.task != "cube":
        parser.error("pinch Home is available for the cube task")
    if args.eval_freq < 1 or min(args.warp_contacts, args.warp_constraints) < 1:
        parser.error("evaluation frequency and Warp capacities must be positive")
    if args.backend == "warp" and (len(set(args.warp_devices)) != len(args.warp_devices)
                                   or len(args.warp_devices) > args.num_envs):
        parser.error("Warp needs distinct devices and at least one world per device")
    urdf = (args.urdf or default_urdf(args.side)).resolve()
    if not urdf.is_file():
        parser.error(f"O30 URDF not found: {urdf}; run scripts/fetch_o30_assets.py first")
    run_dir = (args.output or project_root() / "runs" / args.task / f"seed_{args.seed}").resolve()
    if (run_dir / "final_model.zip").exists():
        parser.error("output already contains a final model; specify a new --output directory")
    run_dir.mkdir(parents=True, exist_ok=True)
    def make_env():
        return O30Env(urdf, args.task, home=args.home)

    if args.backend == "warp":
        try:
            from o30_dexterity.warp_vec import WarpVecEnv
        except ImportError as exc:
            parser.error(f"install the Warp extra with pip install -e .[warp]: {exc}")
        template = make_env()
        template.reset(seed=args.seed)
        env = VecMonitor(WarpVecEnv(template, args.num_envs, args.warp_devices,
                                    args.warp_contacts, args.warp_constraints),
                         filename=str(run_dir / "monitor.csv"))
        env.seed(args.seed)
    else:
        vec_cls = SubprocVecEnv if args.num_envs > 1 else DummyVecEnv
        vec_kwargs = {"start_method": "spawn"} if args.num_envs > 1 else {}
        env = make_vec_env(make_env, n_envs=args.num_envs, seed=args.seed,
                           monitor_dir=str(run_dir / "monitor"), vec_env_cls=vec_cls, vec_env_kwargs=vec_kwargs)
    eval_env = make_vec_env(make_env, n_envs=1, seed=args.seed + 10_000)
    checkpoint = CheckpointCallback(save_freq=max(1, 100_000 // args.num_envs),
                                    save_path=str(run_dir / "checkpoints"),
                                    name_prefix=f"{args.task}_ppo")
    evaluate = EvalCallback(eval_env, best_model_save_path=str(run_dir / "best"),
                            log_path=str(run_dir / "eval"), eval_freq=max(1, args.eval_freq // args.num_envs),
                            n_eval_episodes=10, deterministic=True)
    callbacks = [checkpoint, evaluate]
    try:
        if args.resume:
            model = PPO.load(args.resume, env=env, device=args.device, n_steps=args.n_steps,
                             batch_size=args.batch_size, tensorboard_log=str(run_dir / "tensorboard"))
        else:
            model = PPO("MlpPolicy", env, n_steps=args.n_steps, batch_size=args.batch_size,
                        seed=args.seed, device=args.device, verbose=1,
                        tensorboard_log=str(run_dir / "tensorboard"))
        model.learn(total_timesteps=args.total_timesteps, callback=callbacks,
                    reset_num_timesteps=not args.resume, tb_log_name=args.task)
        model.save(run_dir / "final_model")
        print(f"Saved model to {run_dir / 'final_model.zip'}")
    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
