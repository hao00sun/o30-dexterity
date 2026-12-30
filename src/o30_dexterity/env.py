"""O30 MuJoCo/Gymnasium environment for cube, pen and plate manipulation."""

from pathlib import Path
import xml.etree.ElementTree as ET

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import yaml

from o30_dexterity.episodes import Episodes, OBSERVATION_SIZE
from o30_dexterity.model import JOINT_COUNT, load_simulation_urdf
from o30_dexterity.paths import config_root
from o30_dexterity.tasks import load_task_config


def _numbers(values):
    return " ".join(f"{float(x):.12g}" for x in values)


def _add_object_geoms(body, task, defaults):
    obj = task.object
    friction = _numbers(obj.get("friction", defaults["geom_friction"]))
    common = {"friction": friction, "contype": "2", "conaffinity": "1",
              "condim": str(defaults["contact_dim"]), "rgba": "0.10 0.55 0.85 1"}
    names = []
    if task.name == "cube":
        geom = ET.SubElement(body, "geom", name="prop_surface", type="box",
                             size=_numbers(obj["half_extents_m"]), mass=str(obj["mass_kg"]), **common)
        names.append(geom.get("name"))
    elif task.name == "pen":
        shaft = ET.SubElement(body, "geom", name="prop_shaft", type="capsule",
                              size=str(obj["shaft_radius_m"]),
                              fromto=f"0 0 {-obj['shaft_half_length_m']} 0 0 {obj['shaft_half_length_m']}",
                              mass=str(obj["shaft_mass_kg"]), **common)
        names.append(shaft.get("name"))
    elif task.name == "plate":
        geom = ET.SubElement(body, "geom", name="prop_surface", type="box",
                             size=_numbers(obj["half_extents_m"]), mass=str(obj["mass_kg"]), **common)
        names.append(geom.get("name"))
    else:
        raise ValueError(task.name)
    ET.SubElement(body, "site", name="orientation_mark", pos=_numbers(obj["visual_mark_m"]),
                  size="0.003", rgba="1 0.77 0.18 1")
    return names


def model_for_task(urdf: Path, task, sim: dict, wrist_mesh: Path | None = None):
    xml, assets, configuration = load_simulation_urdf(urdf)
    spec = mujoco.MjSpec.from_string(xml, assets=assets)
    spec.compile()
    scene = ET.fromstring(spec.to_xml())
    compiler = scene.find("compiler")
    compiler.set("angle", "radian")
    world = scene.find("worldbody")
    hand = ET.Element("body", name="o30_mount", pos=_numbers(sim["hand"]["mount_position_m"]),
                      xyaxes=_numbers(sim["hand"]["mount_xyaxes"]))
    for element in list(world):
        if element.tag in {"body", "geom", "site", "camera"}:
            world.remove(element)
            hand.append(element)
    world.append(hand)
    if wrist_mesh is not None:
        asset = scene.find("asset")
        assets["wuji_docking.stl"] = Path(wrist_mesh).read_bytes()
        ET.SubElement(asset, "mesh", name="wuji_docking_mesh", file="wuji_docking.stl")
        wrist = sim["wrist_visual"]
        dock = ET.SubElement(hand, "body", name="wuji_dock_fit",
                             pos=_numbers(wrist["position_in_o30_mount_m"]),
                             quat=_numbers(wrist["quaternion_in_o30_mount_wxyz"]))
        ET.SubElement(dock, "geom", name="wuji_dock_visual", type="mesh", mesh="wuji_docking_mesh",
                      rgba="0.40 0.47 0.54 1", contype="0", conaffinity="0", group="2")
    hand_friction = _numbers(sim["hand"]["geom_friction"])
    for geom in hand.iter("geom"):
        if geom.get("name") != "wuji_dock_visual":
            geom.attrib.update(contype="1", conaffinity="2", friction=hand_friction)
    for joint in hand.iter("joint"):
        joint.attrib.pop("actuatorfrcrange", None)
        joint.attrib.pop("actuatorfrclimited", None)
        joint.attrib.update(damping="0.12", armature="0.001")

    option = scene.find("option")
    if option is None:
        option = ET.SubElement(scene, "option")
    option.attrib.update(timestep=str(sim["physics"]["timestep_s"]),
                         integrator=sim["physics"]["integrator"], cone=sim["physics"]["cone"])
    ET.SubElement(world, "light", pos="0 0 0.5", dir="0 0 -1")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0.5 0.5 0.01",
                   rgba="0.2 0.25 0.3 1", contype="1", conaffinity="2")
    obj_body = ET.SubElement(world, "body", name="prop", pos=f"{task.fixture['object_spawn_x_m']} 0 0.18")
    ET.SubElement(obj_body, "freejoint", name="prop_free")
    prop_names = _add_object_geoms(obj_body, task, sim["object_defaults"])

    actuators = ET.SubElement(scene, "actuator")
    actuator = sim["actuator"]
    for joint in configuration["joints"]:
        ET.SubElement(actuators, "position", name=joint["name"], joint=joint["name"],
                      kp=str(actuator["position_kp"]), kv=str(actuator["position_kv"]),
                      ctrlrange=f"{joint['lower_rad']} {joint['upper_rad']}",
                      forcerange=f"{-actuator['effort_limit_nm']} {actuator['effort_limit_nm']}")
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets)
    return model, configuration, prop_names


class O30Env(gym.Env):
    """Fixed palm-up O30 simulation. Actions are 20 normalized joint targets."""

    metadata = {"render_modes": []}

    def __init__(self, urdf: Path, task: str, *, horizon: int = 250,
                 sim_config: Path | None = None, task_config_dir: Path | None = None,
                 home: str | None = None, wrist_mesh: Path | None = None):
        super().__init__()
        if horizon < 1:
            raise ValueError("horizon must be positive")
        self.task = load_task_config(task, task_config_dir)
        urdf = Path(urdf).resolve()
        sim_path = sim_config or config_root() / "robot" / "o30_sim.yaml"
        self.sim = yaml.safe_load(Path(sim_path).read_text(encoding="utf-8"))
        self.home = home or ("pinch" if task == "cube" else "open")
        if self.home not in ("open", "pinch") or (self.home == "pinch" and task != "cube"):
            raise ValueError("pinch Home is available for the cube task")
        self.horizon = int(horizon)
        self.timestep = float(self.sim["physics"]["timestep_s"])
        self.substeps = int(self.sim["physics"]["substeps"])
        self.target_speed = float(self.sim["actuator"]["target_slew_rate_rad_s"])
        self.model, configuration, prop_names = model_for_task(urdf, self.task, self.sim, wrist_mesh)
        self.data = mujoco.MjData(self.model)
        self.joint_names = tuple(j["name"] for j in configuration["joints"])
        joint_ids = np.array([self.model.joint(name).id for name in self.joint_names])
        self.qpos_ids = self.model.jnt_qposadr[joint_ids].copy()
        self.qvel_ids = self.model.jnt_dofadr[joint_ids].copy()
        self.actuator_ids = np.array([self.model.actuator(name).id for name in self.joint_names])
        limits = self.model.actuator_ctrlrange[self.actuator_ids]
        self.lower, self.upper = limits.T.copy()
        self.center = (self.upper + self.lower) / 2
        self.half_range = (self.upper - self.lower) / 2
        self.side = "left" if "left" in configuration["urdf_robot"].lower() else "right"
        self.home_pose = self._load_home()
        self.prop = self.model.body("prop").id
        self.prop_qpos = int(self.model.joint("prop_free").qposadr[0])
        self.prop_dof = int(self.model.joint("prop_free").dofadr[0])
        self.prop_geom_ids = {self.model.geom(name).id for name in prop_names}
        self.floor_geom = self.model.geom("floor").id
        self.action_space = spaces.Box(-1.0, 1.0, (JOINT_COUNT,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBSERVATION_SIZE,), dtype=np.float32)
        self.episodes = Episodes(self, 1)

    def _load_home(self):
        filename = "o30_pinch_home.yaml" if self.home == "pinch" else f"o30_home_{self.side}.yaml"
        path = config_root() / "robot" / filename
        pose = yaml.safe_load(path.read_text(encoding="utf-8"))
        if self.home == "pinch" and not np.allclose(
            self.task.object["half_extents_m"], pose["cube_half_extent_m"], atol=1e-8, rtol=0,
        ):
            raise ValueError("pinch Home requires the configured 34 mm cube")
        return pose

    def _support_height(self):
        ex, ey = self.task.fixture["support_extent_xy_m"]
        height = 0.0
        geom_groups = np.array([1, 1, 0, 1, 1, 1], dtype=np.uint8)
        for x in (self.task.fixture["object_spawn_x_m"] - ex, self.task.fixture["object_spawn_x_m"],
                  self.task.fixture["object_spawn_x_m"] + ex):
            for y in (-ey, 0.0, ey):
                geom = np.empty(1, dtype=np.int32)
                distance = mujoco.mj_ray(self.model, self.data, np.array([x, y, 0.4]),
                                         np.array([0.0, 0.0, -1.0]), geom_groups, True, self.prop, geom)
                if distance >= 0:
                    height = max(height, 0.4 - distance)
        return height

    def _initial_quaternion(self):
        return np.asarray(self.task.fixture["initial_quat_wxyz"], dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        del options
        mujoco.mj_resetData(self.model, self.data)
        home = self.home_pose.get("joint_positions_rad", {})
        rest = np.array([float(home.get(name, 0.0)) for name in self.joint_names], dtype=np.float64)
        rest = np.clip(rest, self.lower, self.upper)
        hold = self.home_pose.get("joint_targets_rad", {})
        targets = np.clip(
            [float(hold.get(name, value)) for name, value in zip(self.joint_names, rest)],
            self.lower, self.upper,
        )
        self.data.qpos[self.qpos_ids] = rest
        self.data.ctrl[self.actuator_ids] = targets
        self.rest_action = np.clip((targets - self.center) / self.half_range, -1.0, 1.0)
        mujoco.mj_forward(self.model, self.data)
        if self.home == "pinch":
            position = np.array(self.home_pose["cube_position_right_m"], dtype=np.float64)
            quat = np.array(self.home_pose["cube_quaternion_right_wxyz"], dtype=np.float64)
            if self.side == "left":
                position[1] *= -1
                quat[[1, 3]] *= -1
        else:
            height = self._support_height() + float(self.task.fixture["support_half_height_m"]) + 0.002
            position = np.array([float(self.task.fixture["object_spawn_x_m"]), 0.0, height])
            quat = self._initial_quaternion()
        self.data.qpos[self.prop_qpos:self.prop_qpos + 3] = position
        self.data.qpos[self.prop_qpos + 3:self.prop_qpos + 7] = quat
        if self.home == "pinch":
            mujoco.mj_step(self.model, self.data, nstep=int(self.home_pose["settle_substeps"]))
        mujoco.mj_forward(self.model, self.data)
        self.episodes.reset(np.array([0]), self._prop_pose(), targets[None], [self.np_random])
        return self._observation(), {"task": self.task.name, "home": self.home}

    def _prop_pose(self):
        return self.data.qpos[None, self.prop_qpos:self.prop_qpos + 7]

    def _observation(self):
        return self.episodes.observation(
            self.data.qpos[None, self.qpos_ids], self.data.qvel[None, self.qvel_ids],
            self._prop_pose(), self.data.qvel[None, self.prop_dof:self.prop_dof + 6],
        )[0]

    def _contact(self):
        hand_contacts = 0
        floor = False
        for contact in self.data.contact:
            if contact.geom1 not in self.prop_geom_ids and contact.geom2 not in self.prop_geom_ids:
                continue
            other = contact.geom2 if contact.geom1 in self.prop_geom_ids else contact.geom1
            if other == self.floor_geom:
                floor = True
            else:
                hand_contacts += 1
        return hand_contacts, floor

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)[None]
        self.data.ctrl[self.actuator_ids] = self.episodes.control(action)[0]
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        mujoco.mj_forward(self.model, self.data)
        contacts, floor = self._contact()
        reward, terminated, truncated, metrics = self.episodes.transition(
            action, self._prop_pose(), np.array([contacts]), np.array([floor]),
        )
        info = {"task": self.task.name, **{key: value[0].item() for key, value in metrics.items()}}
        return self._observation(), float(reward[0]), bool(terminated[0]), bool(truncated[0]), info

    def close(self):
        self.data = None
