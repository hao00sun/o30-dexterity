"""Load and validate the vendor O30i URDF for MuJoCo."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

JOINT_COUNT = 20
URDF_ROBOTS = {"linkerhand_O30i_left.urdf", "linkerhand_O30i_right.urdf"}


def joint_configuration(robot: ET.Element) -> dict:
    if robot.tag != "robot" or not robot.get("name", "").strip():
        raise ValueError("expected a named robot URDF")
    links = {link.get("name") for link in robot.findall("link") if link.get("name")}
    names = set()
    joints = []
    for joint in robot.findall("joint"):
        name = joint.get("name")
        if not name or name in names:
            raise ValueError(f"joint name missing or duplicated: {name!r}")
        names.add(name)
        if joint.get("type") == "fixed":
            continue
        if joint.get("type") != "revolute" or joint.find("mimic") is not None:
            raise ValueError(f"{name} must be an independent revolute joint")
        parent, child = joint.find("parent"), joint.find("child")
        if (parent is None or parent.get("link") not in links or child is None
                or child.get("link") not in links or parent.get("link") == child.get("link")):
            raise ValueError(f"{name} has invalid parent/child links")
        limit = joint.find("limit")
        if limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib:
            raise ValueError(f"{name} is missing finite angular limits")
        lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError(f"{name} has invalid angular limits")
        joints.append({"name": name, "lower_rad": lower, "upper_rad": upper})
    if len(joints) != JOINT_COUNT:
        raise ValueError(f"O30 requires {JOINT_COUNT} independent revolute joints; found {len(joints)}")
    return {"target_model": "Linker Hand O30", "urdf_robot": robot.attrib["name"], "joints": joints}


def read_joint_configuration(path: Path) -> dict:
    return joint_configuration(ET.parse(path).getroot())


def load_simulation_urdf(path: Path):
    path = Path(path).resolve()
    robot = ET.parse(path).getroot()
    configuration = joint_configuration(robot)
    if configuration["urdf_robot"] not in URDF_ROBOTS:
        raise ValueError("expected the pinned O30i 0803 left or right URDF")
    assets = {}
    mesh_paths = {}
    for mesh in robot.iter("mesh"):
        filename = Path(mesh.attrib["filename"])
        source = (path.parent / filename).resolve()
        if not source.is_file() and path.parent.name == "urdf":
            source = (path.parent.parent / filename).resolve()
        asset_root = path.parent.parent if path.parent.name == "urdf" else path.parent
        if filename.is_absolute() or not source.is_relative_to(asset_root):
            raise ValueError(f"mesh path must remain inside the O30 model package: {filename}")
        if source.name in mesh_paths and mesh_paths[source.name] != source:
            raise ValueError(f"duplicate mesh basename in this URDF package: {source.name}")
        if source.name not in assets:
            mesh_paths[source.name] = source
            assets[source.name] = source.read_bytes()
        mesh.set("filename", source.name)
    physics = ET.SubElement(robot, "mujoco")
    ET.SubElement(physics, "compiler", discardvisual="true", fusestatic="false", balanceinertia="true")
    return ET.tostring(robot, encoding="unicode"), assets, configuration
