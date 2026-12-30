"""MuJoCo simulation of cube reorientation, pen rotation and plate spinning."""

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from o30_model import JOINT_COUNT, load_simulation_urdf


@dataclass(frozen=True)
class Task:
    shape: str
    size: tuple[float, ...]
    mass: float
    palm_x: float
    max_drift: float


TASKS = {
    "cube": Task("box", (0.017, 0.017, 0.017), 0.025, 0.112, 0.075),
    "pen": Task("capsule", (0.006, 0.043), 0.012, 0.092, 0.085),
    "plate": Task("box", (0.043, 0.035, 0.0018), 0.024, 0.127, 0.085),
}

TIMESTEP = 0.002
SUBSTEPS = 10
SIM_EFFORT = 0.65  # N m, generic simulation fixture
SIM_TARGET_SPEED = 2.5  # rad/s, generic simulation fixture


def model_for_task(urdf: Path, task: Task):
    xml, assets, configuration = load_simulation_urdf(urdf)
    spec = mujoco.MjSpec.from_string(xml, assets=assets)
    spec.compile()
    scene = ET.fromstring(spec.to_xml())
    compiler = scene.find("compiler")
    compiler.set("angle", "radian")
    world = scene.find("worldbody")
    mount = ET.Element("body", name="o30_mount", pos="0 0 0.08", xyaxes="0 0 1 0 -1 0")
    for element in list(world):
        if element.tag in {"body", "geom", "site", "camera"}:
            world.remove(element)
            mount.append(element)
    world.append(mount)
    for geom in mount.iter("geom"):
        geom.attrib.update(contype="1", conaffinity="2", friction="1.2 0.006 0.0001")
    for joint in mount.iter("joint"):
        joint.attrib.pop("actuatorfrcrange", None)
        joint.attrib.pop("actuatorfrclimited", None)
        joint.attrib.update(damping="0.12", armature="0.001")

    option = scene.find("option")
    if option is None:
        option = ET.SubElement(scene, "option")
    option.attrib.update(timestep=str(TIMESTEP), integrator="implicitfast", cone="elliptic")
    ET.SubElement(world, "light", pos="0 0 0.5", dir="0 0 -1")
    ET.SubElement(
        world, "geom", name="floor", type="plane", size="0.5 0.5 0.01",
        rgba="0.2 0.25 0.3 1", contype="1", conaffinity="2",
    )
    obj = ET.SubElement(world, "body", name="prop", pos=f"{task.palm_x} 0 0.18")
    ET.SubElement(obj, "freejoint", name="prop_free")
    geometry = {
        "name": "prop_surface", "type": task.shape, "mass": str(task.mass),
        "rgba": "0.1 0.55 0.85 1", "friction": "0.9 0.005 0.0001",
        "contype": "2", "conaffinity": "1",
    }
    if task.shape == "capsule":
        radius, half_length = task.size
        geometry.update(size=str(radius), fromto=f"{-half_length} 0 0 {half_length} 0 0")
        marker = f"{half_length} 0 0"
    else:
        geometry["size"] = " ".join(map(str, task.size))
        marker = f"{0.55 * task.size[0]} 0 {task.size[2]}"
    ET.SubElement(obj, "geom", **geometry)
    ET.SubElement(
        obj, "site", name="orientation_mark", pos=marker, size="0.003",
        rgba="1 0.77 0.18 1",
    )

    actuators = ET.SubElement(scene, "actuator")
    for joint in configuration["joints"]:
        ET.SubElement(
            actuators, "position", name=joint["name"], joint=joint["name"],
            kp="8", kv="0.25", ctrlrange=f"{joint['lower_rad']} {joint['upper_rad']}",
            forcerange=f"{-SIM_EFFORT} {SIM_EFFORT}",
        )
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets)
    return model, configuration


def yaw_quaternion(angle):
    return np.array([math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)])


class O30Env(gym.Env):
    """A fixed, palm-up O30 with one simulated position actuator per URDF joint."""

    def __init__(self, urdf: Path, task: str, *, horizon: int = 250):
        super().__init__()
        if horizon < 1:
            raise ValueError("horizon must be positive")
        self.task_name = task
        self.task = TASKS[task]
        self.horizon = horizon
        self.model, configuration = model_for_task(Path(urdf), self.task)
        self.data = mujoco.MjData(self.model)
        self.joint_names = tuple(joint["name"] for joint in configuration["joints"])
        joint_ids = np.array([self.model.joint(name).id for name in self.joint_names])
        self.qpos_ids = self.model.jnt_qposadr[joint_ids].copy()
        self.qvel_ids = self.model.jnt_dofadr[joint_ids].copy()
        self.actuator_ids = np.array([self.model.actuator(name).id for name in self.joint_names])
        limits = self.model.actuator_ctrlrange[self.actuator_ids]
        self.lower, self.upper = limits.T.copy()
        self.center = (self.upper + self.lower) / 2
        self.half_range = (self.upper - self.lower) / 2
        self.prop = self.model.body("prop").id
        self.prop_qpos = int(self.model.joint("prop_free").qposadr[0])
        self.prop_dof = int(self.model.joint("prop_free").dofadr[0])
        self.prop_geom = self.model.geom("prop_surface").id
        self.floor_geom = self.model.geom("floor").id
        self.action_space = spaces.Box(-1.0, 1.0, (JOINT_COUNT,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (4 * JOINT_COUNT + 19,), dtype=np.float32)

    def _support_height(self):
        """Sample the actual collision hull under the prop before releasing it."""
        x_radius = self.task.size[1] * 0.75 if self.task_name == "pen" else self.task.size[0] * 0.7
        y_radius = self.task.size[0] * 0.55 if self.task_name == "pen" else self.task.size[1] * 0.7
        height = 0.0
        for x in (self.task.palm_x - x_radius, self.task.palm_x, self.task.palm_x + x_radius):
            for y in (-y_radius, 0.0, y_radius):
                geom = np.empty(1, dtype=np.int32)
                distance = mujoco.mj_ray(
                    self.model, self.data, np.array([x, y, 0.4]), np.array([0.0, 0.0, -1.0]),
                    None, True, self.prop, geom,
                )
                if distance >= 0:
                    height = max(height, 0.4 - distance)
        return height

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        del options
        mujoco.mj_resetData(self.model, self.data)
        self.steps = 0
        self.success_steps = 0
        self.rotation = 0.0
        self.pen_targets = 0
        self.direction = float(self.np_random.choice((-1, 1)))
        rest = np.clip(np.zeros(JOINT_COUNT), self.lower, self.upper)
        self.data.qpos[self.qpos_ids] = rest
        self.data.ctrl[self.actuator_ids] = rest
        self.targets = rest.copy()
        self.rest_action = (rest - self.center) / self.half_range
        self.previous_action = self.rest_action.copy()
        mujoco.mj_forward(self.model, self.data)
        half_height = self.task.size[0] if self.task_name == "pen" else self.task.size[2]
        height = self._support_height() + half_height + 0.002
        self.spawn = np.array([self.task.palm_x, 0.0, height])
        self.data.qpos[self.prop_qpos:self.prop_qpos + 3] = self.spawn
        self.data.qpos[self.prop_qpos + 3:self.prop_qpos + 7] = (1.0, 0.0, 0.0, 0.0)
        self.goal = yaw_quaternion(self.direction * math.pi / 2)
        if self.task_name == "cube":
            axis = int(self.np_random.integers(1, 4))
            self.goal = np.zeros(4)
            self.goal[0] = math.sqrt(0.5)
            self.goal[axis] = self.direction * math.sqrt(0.5)
        if self.task_name == "plate":
            self.goal = np.array([self.direction, 0.0, 0.0, 0.0])
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), {}

    def _observation(self):
        quat = self.data.xquat[self.prop]
        return np.concatenate((
            (self.data.qpos[self.qpos_ids] - self.center) / self.half_range,
            self.data.qvel[self.qvel_ids] / SIM_TARGET_SPEED,
            (self.data.xpos[self.prop] - self.spawn) / 0.1,
            quat if quat[0] >= 0 else -quat,
            self.data.qvel[self.prop_dof:self.prop_dof + 6],
            self.goal, self.previous_action, (self.targets - self.center) / self.half_range,
            [self.pen_targets / 4 if self.task_name == "pen" else self.rotation / (2 * math.pi),
             self.success_steps / 5],
        )).astype(np.float32)

    def _contact(self):
        hand_contacts = 0
        floor = False
        for contact in self.data.contact:
            if self.prop_geom not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == self.prop_geom else contact.geom1
            if other == self.floor_geom:
                floor = True
            else:
                hand_contacts += 1
        return hand_contacts, floor

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"Expected {JOINT_COUNT} finite action values")
        action = np.clip(action, -1.0, 1.0)
        desired = self.center + self.half_range * action
        max_change = SUBSTEPS * TIMESTEP * SIM_TARGET_SPEED
        self.targets += np.clip(desired - self.targets, -max_change, max_change)
        self.data.ctrl[self.actuator_ids] = self.targets

        old_rotation = self.data.xmat[self.prop].reshape(3, 3).copy()
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        position = self.data.xpos[self.prop]
        rotation = self.data.xmat[self.prop].reshape(3, 3)
        drift = float(np.linalg.norm(position[:2] - self.spawn[:2]))
        contacts, floor = self._contact()
        lost = bool(floor or drift > self.task.max_drift)
        previous = self.previous_action
        self.previous_action = action
        reward, reached, metric = self._task_reward(rotation, old_rotation)
        if reached and contacts and not lost:
            self.success_steps += 1
        else:
            self.success_steps = 0
        success = self.success_steps >= 5
        if success and self.task_name == "pen":
            self.pen_targets += 1
            reward += 0.5
            success = self.pen_targets == 4
            if not success:
                self.goal = yaw_quaternion(self.direction * (self.pen_targets + 1) * math.pi / 2)
                self.success_steps = 0
        reward += 0.08 * bool(contacts) - 0.25 * (drift / self.task.max_drift)
        reward -= 0.02 * float(np.mean((action - previous) ** 2))
        reward += 2.0 * success - 2.0 * lost
        info = {"success": success, "lost": lost, "hand_contacts": contacts, "task_error_rad": metric}
        terminated = lost or success
        truncated = self.steps >= self.horizon and not terminated
        return self._observation(), float(reward), terminated, truncated, info

    def _task_reward(self, rotation, old_rotation):
        if self.task_name == "cube":
            alignment = float(abs(self.data.xquat[self.prop] @ self.goal))
            error = 2 * math.acos(np.clip(alignment, 0, 1))
            return math.exp(-error), error < 0.25, error
        if self.task_name == "pen":
            angle = self.direction * (self.pen_targets + 1) * math.pi / 2
            direction = np.array([math.cos(angle), math.sin(angle), 0.0])
            error = math.acos(np.clip(float(rotation[:, 0] @ direction), -1, 1))
            return math.exp(-error), error < 0.25, error
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        old_yaw = math.atan2(old_rotation[1, 0], old_rotation[0, 0])
        delta = math.remainder(yaw - old_yaw, 2 * math.pi) * self.direction
        tilt = math.acos(np.clip(rotation[2, 2], -1, 1))
        if tilt < 0.4:
            self.rotation += delta
        reward = np.clip(delta / (SUBSTEPS * TIMESTEP * 2), -1, 1) - 0.5 * tilt
        return float(reward), self.rotation >= 2 * math.pi and tilt < 0.4, tilt
