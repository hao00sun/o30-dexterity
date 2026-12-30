"""Run headless physics, joint tracking and contact checks for the O30 tasks."""

import argparse
import json
from pathlib import Path

import numpy as np

from o30_env import O30Env, TASKS
from o30_model import JOINT_COUNT


def check_task(urdf, task, steps, seed):
    env = O30Env(urdf, task)
    obs, _ = env.reset(seed=seed)
    rest = env.data.qpos[env.qpos_ids].copy()
    offsets = np.linspace(0.0, 2 * np.pi, JOINT_COUNT, endpoint=False)
    movement = 0.0
    contact_steps = 0
    resets = 0
    max_drift = 0.0
    for step in range(steps):
        if not env.observation_space.contains(obs) or not np.isfinite(obs).all():
            raise RuntimeError(f"{task}: invalid observation at step {step}")
        # Move around the open pose, allowing the unactuated prop to contact the hand.
        action = env.rest_action + 0.10 * (1 + np.sin(0.08 * step + offsets))
        obs, reward, done, timeout, info = env.step(np.clip(action, -1.0, 1.0))
        if not np.isfinite(reward) or any(warning.number for warning in env.data.warning):
            raise RuntimeError(f"{task}: invalid reward or physics warning at step {step}")
        movement = max(movement, float(np.max(np.abs(env.data.qpos[env.qpos_ids] - rest))))
        max_drift = max(max_drift, float(np.linalg.norm(env.data.xpos[env.prop] - env.spawn)))
        contact_steps += bool(info["hand_contacts"])
        if done or timeout:
            obs, _ = env.reset()
            resets += 1
    if not env.observation_space.contains(obs) or not np.isfinite(obs).all():
        raise RuntimeError(f"{task}: invalid final observation")
    if movement < 0.01 or contact_steps == 0:
        raise RuntimeError(f"{task}: missing joint motion or hand contact")
    env.close()
    return {
        "task": task, "steps": steps, "joints": env.model.nu, "observation_size": obs.size,
        "max_joint_motion_rad": round(movement, 5), "max_prop_displacement_m": round(max_drift, 5),
        "hand_contact_steps": contact_steps, "episode_resets": resets,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--task", choices=(*TASKS, "all"), default="all")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 20:
        parser.error("--steps must be at least 20")
    for task in TASKS if args.task == "all" else (args.task,):
        print(json.dumps(check_task(args.urdf, task, args.steps, args.seed)))


if __name__ == "__main__":
    main()
