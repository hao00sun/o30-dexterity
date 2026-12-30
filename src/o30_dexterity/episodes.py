"""Shared O30 task state, observations and scoring for both physics backends."""

import math

import numpy as np


def quat_multiply(a, b):
    a, b = np.broadcast_arrays(a, b)
    scalar = a[..., :1] * b[..., :1] - np.sum(a[..., 1:] * b[..., 1:], axis=-1, keepdims=True)
    vector = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])
    return np.concatenate((scalar, vector), axis=-1)


def yaw_quaternion(angle):
    angle = np.asarray(angle) / 2
    zero = np.zeros_like(angle)
    return np.stack((np.cos(angle), zero, zero, np.sin(angle)), axis=-1)


def yaw(quat):
    w, x, y, z = quat.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


OBSERVATION_SIZE = 99


class Episodes:
    def __init__(self, env, size):
        self.task = env.task
        self.horizon = env.horizon
        self.dt = env.timestep * env.substeps
        self.speed = env.target_speed
        self.center = env.center
        self.half_range = env.half_range
        self.initial_quat = env._initial_quaternion()
        self.steps = np.zeros(size, dtype=int)
        self.consecutive = np.zeros(size, dtype=int)
        self.pen_targets = np.zeros(size, dtype=int)
        self.rotation = np.zeros(size)
        self.direction = np.ones(size)
        self.goal = np.zeros((size, 4))
        self.spawn = np.zeros((size, 3))
        self.targets = np.zeros((size, env.center.size))
        self.previous_action = np.zeros_like(self.targets)
        self.last_yaw = np.zeros(size)

    def reset(self, indices, qpos, ctrl, rngs):
        task = self.task
        self.steps[indices] = self.consecutive[indices] = self.pen_targets[indices] = 0
        self.rotation[indices] = 0.0
        self.spawn[indices] = qpos[:, :3]
        self.last_yaw[indices] = yaw(qpos[:, 3:7])
        self.targets[indices] = ctrl
        self.previous_action[indices] = np.clip((ctrl - self.center) / self.half_range, -1, 1)
        directions = np.array([rng.choice((-1, 1)) for rng in rngs])
        self.direction[indices] = directions
        if task.name == "cube":
            axis = np.array([rng.integers(1, 4) for rng in rngs])
            delta = np.zeros((len(indices), 4))
            half = float(task.task["target_rotation_rad"]) / 2
            delta[:, 0] = math.cos(half)
            delta[np.arange(len(indices)), axis] = directions * math.sin(half)
            self.goal[indices] = quat_multiply(delta, qpos[:, 3:7])
        elif task.name == "pen":
            self._pen_goal(indices)
        else:
            self.goal[indices] = yaw_quaternion(directions * math.pi / 2)

    def _pen_goal(self, indices):
        angles = self.direction[indices] * (self.pen_targets[indices] + 1) * self.task.task["target_step_rad"]
        self.goal[indices] = quat_multiply(yaw_quaternion(angles), self.initial_quat)

    def control(self, action):
        if action.shape != self.targets.shape or not np.isfinite(action).all():
            raise ValueError(f"expected finite normalized actions with shape {self.targets.shape}")
        desired = self.center + self.half_range * np.clip(action, -1, 1)
        max_change = self.dt * self.speed
        self.targets += np.clip(desired - self.targets, -max_change, max_change)
        return self.targets

    def observation(self, joint_pos, joint_vel, prop_pose, prop_vel):
        quat = prop_pose[:, 3:7]
        quat = np.where(quat[:, :1] < 0, -quat, quat)
        if self.task.name == "pen":
            progress = self.pen_targets / self.task.task["target_count"]
        elif self.task.name == "plate":
            progress = self.rotation / self.task.task["target_rotation_rad"]
        else:
            progress = self.consecutive / self.task.task["consecutive_success_steps"]
        return np.column_stack((
            (joint_pos - self.center) / self.half_range,
            joint_vel / self.speed,
            (prop_pose[:, :3] - self.spawn) / 0.1,
            quat, prop_vel, self.goal, self.previous_action,
            (self.targets - self.center) / self.half_range,
            progress, self.consecutive / 5.0,
        )).astype(np.float32)

    def transition(self, action, pose, hand_contacts, floor):
        cfg = self.task.task
        self.steps += 1
        quat = pose[:, 3:7]
        drift = np.linalg.norm(pose[:, :2] - self.spawn[:, :2], axis=1)
        max_drift = self.task.fixture["max_xy_drift_m"]
        lost = floor | (drift > max_drift)
        touches = hand_contacts > 0
        w, x, y, z = quat.T
        if self.task.name == "cube":
            alignment = np.abs(np.sum(quat * self.goal, axis=1))
            error = 2 * np.arccos(np.clip(alignment, 0, 1))
            reward = np.exp(-error)
            reached = error < cfg["orientation_tolerance_rad"]
        elif self.task.name == "pen":
            angle = self.direction * (self.pen_targets + 1) * cfg["target_step_rad"]
            alignment = 2 * (x * z + w * y) * np.cos(angle) + 2 * (y * z - w * x) * np.sin(angle)
            error = np.arccos(np.clip(alignment, -1, 1))
            reward = np.exp(-error)
            reached = error < cfg["orientation_tolerance_rad"]
        else:
            heading = yaw(quat)
            delta = (((heading - self.last_yaw + math.pi) % (2 * math.pi)) - math.pi) * self.direction
            self.last_yaw = heading
            error = np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))
            level = error < cfg["max_tilt_rad"]
            self.rotation += np.where(level, delta, 0.0)
            reward = np.clip(delta / (self.dt * 2), -1, 1) - 0.5 * error
            reached = (self.rotation >= cfg["target_rotation_rad"]) & level

        self.consecutive[:] = np.where(reached & touches & ~lost, self.consecutive + 1, 0)
        if self.task.name == "pen":
            hit = self.consecutive >= cfg["consecutive_success_steps"]
            self.pen_targets += hit
            self.consecutive[hit] = 0
            reward += 0.5 * hit
            success = self.pen_targets >= cfg["target_count"]
            self._pen_goal(np.flatnonzero(hit & ~success))
        elif self.task.name == "cube":
            success = self.consecutive >= cfg["consecutive_success_steps"]
        else:
            success = reached & touches & ~lost

        action = np.clip(action, -1.0, 1.0)
        reward += 0.08 * touches - 0.25 * (drift / max_drift)
        reward -= 0.02 * np.mean((action - self.previous_action) ** 2, axis=1)
        reward += 2 * success - 2 * lost
        self.previous_action[:] = action
        terminated = lost | success
        truncated = (self.steps >= self.horizon) & ~terminated
        info = {"task_error": error, "xy_drift_m": drift, "rotation_rad": self.rotation,
                "pen_subgoals": self.pen_targets, "episode_steps": self.steps,
                "lost": lost, "success": success, "hand_contacts": hand_contacts}
        return reward, terminated, truncated, info
