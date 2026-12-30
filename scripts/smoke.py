"""Check O30 stepping and verify the cube Home has five loaded fingertip contacts."""

import argparse
from itertools import combinations
from pathlib import Path

import mujoco
import numpy as np

from o30_dexterity.env import O30Env
from o30_dexterity.paths import default_urdf

GRIP_TIPS = {"thumb_distal", "index_distal", "middle_distal"}
SIDE_TIPS = {"ring_distal", "pinky_distal"}
FINGERTIPS = GRIP_TIPS | SIDE_TIPS
TASKS = ("cube", "pen", "plate")


def check_finite(env, obs, reward):
    if not env.observation_space.contains(obs) or not np.isfinite(obs).all() or not np.isfinite(reward):
        raise RuntimeError(f"{env.task.name}: non-finite or invalid observation or reward")
    if any(warning.number for warning in env.data.warning):
        raise RuntimeError(f"{env.task.name}: MuJoCo warning during stepping")


def check_pinch(env, seed):
    obs, _ = env.reset(seed=seed)
    check_finite(env, obs, 0.0)
    start = env.data.xpos[env.prop].copy()
    min_force = {name: float("inf") for name in FINGERTIPS}
    max_drift = 0.0
    steps = int(round(5.0 / (env.timestep * env.substeps)))
    force = np.empty(6)
    side_sign = 1 if env.side == "right" else -1
    cube_half_extent = env.task.object["half_extents_m"][1]
    tip_geoms = [geom for geom, body in enumerate(env.model.geom_bodyid)
                 if env.model.body(body).name in FINGERTIPS]
    tip_pairs = list(combinations(tip_geoms, 2))
    clearance = 0.02
    for _ in range(steps):
        obs, reward, _, _, info = env.step(env.rest_action)
        check_finite(env, obs, reward)
        load = {}
        side_support = set()
        cube_position = env.data.xpos[env.prop]
        toward_braces = env.data.xmat[env.prop].reshape(3, 3)[:, 1] * side_sign
        for i, contact in enumerate(env.data.contact):
            if contact.geom1 in env.prop_geom_ids:
                other = contact.geom2
            elif contact.geom2 in env.prop_geom_ids:
                other = contact.geom1
            else:
                continue
            mujoco.mj_contactForce(env.model, env.data, i, force)
            name = env.model.body(env.model.geom_bodyid[other]).name
            if force[0] > 0:
                load[name] = load.get(name, 0.0) + float(force[0])
                near_side = (contact.pos - cube_position) @ toward_braces >= cube_half_extent - 0.003
                if name in SIDE_TIPS and near_side:
                    side_support.add(name)
        drift = float(np.linalg.norm(cube_position - start))
        max_drift = max(max_drift, drift)
        if (info["lost"] or set(load) != FINGERTIPS or side_support != SIDE_TIPS
                or min(load[name] for name in GRIP_TIPS) < 0.1
                or min(load[name] for name in SIDE_TIPS) < 0.02 or drift > 0.01):
            raise RuntimeError(f"Home lost the expected grip or side support: {load}, {drift:.5f} m")
        for name in min_force:
            min_force[name] = min(min_force[name], load[name])
        clearance = min(clearance, *(
            mujoco.mj_geomDistance(env.model, env.data, first, second, 0.02, None)
            for first, second in tip_pairs
        ))
        if clearance < 0:
            raise RuntimeError(f"Home fingertip collision hulls overlap by {-clearance:.5f} m")
    print(f"{env.side} five-finger Home: PASS, 5 s, drift={max_drift * 1000:.2f} mm, "
          f"fingertip clearance={clearance * 1000:.2f} mm, "
          f"minimum normal forces (N)={dict(sorted((n, round(f, 3)) for n, f in min_force.items()))}")


def check_task(env, steps, seed):
    obs, _ = env.reset(seed=seed)
    rest = env.data.qpos[env.qpos_ids].copy()
    offsets = np.linspace(0, 2 * np.pi, env.action_space.shape[0], endpoint=False)
    contacts = 0
    movement = 0.0
    for step in range(steps):
        action = np.clip(env.rest_action + 0.10 * (1 + np.sin(0.08 * step + offsets)), -1, 1)
        obs, reward, terminated, truncated, info = env.step(action)
        check_finite(env, obs, reward)
        movement = max(movement, float(np.max(np.abs(env.data.qpos[env.qpos_ids] - rest))))
        contacts += bool(info["hand_contacts"])
        if terminated or truncated:
            obs, _ = env.reset()
    if contacts == 0 or movement < 0.01:
        raise RuntimeError(f"{env.task.name}: missing hand contact or joint movement")
    print(f"{env.side} {env.task.name}: PASS, {steps} steps, {contacts} contact steps, "
          f"max joint movement={movement:.3f} rad")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--task", choices=("all", *TASKS), default="all")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wrist-mesh", type=Path)
    args = parser.parse_args()
    if args.steps < 20:
        parser.error("--steps must be at least 20")
    for name in TASKS if args.task == "all" else (args.task,):
        env = O30Env(args.urdf or default_urdf(args.side), name, wrist_mesh=args.wrist_mesh)
        try:
            if name == "cube":
                check_pinch(env, args.seed)
            check_task(env, args.steps, args.seed)
        finally:
            env.close()


if __name__ == "__main__":
    main()
