"""从本地 Linker Hand O30 URDF 读取仿真关节和位置限位。"""

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


JOINT_COUNT = 20
URDF_ROBOTS = {"linkerhand_O30i_left.urdf", "linkerhand_O30i_right.urdf"}


def joint_configuration(robot):
    if robot.tag != "robot" or not robot.get("name", "").strip():
        raise ValueError("需要包含机器人名称的 URDF")

    links = {link.get("name") for link in robot.findall("link") if link.get("name")}
    names = set()
    joints = []
    for joint in robot.findall("joint"):
        name = joint.get("name")
        if not name or name in names:
            raise ValueError(f"关节名称缺失或重复 {name!r}")
        names.add(name)
        if joint.get("type") == "fixed":
            continue
        if joint.get("type") != "revolute" or joint.find("mimic") is not None:
            raise ValueError(f"{name} 需要是独立的有限位转动关节")

        parent = joint.find("parent")
        child = joint.find("child")
        if (
            parent is None or parent.get("link") not in links
            or child is None or child.get("link") not in links
            or parent.get("link") == child.get("link")
        ):
            raise ValueError(f"{name} 缺少有效的父子连杆")

        limit = joint.find("limit")
        if limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib:
            raise ValueError(f"{name} 缺少角度限位")
        try:
            lower = float(limit.attrib["lower"])
            upper = float(limit.attrib["upper"])
        except ValueError as error:
            raise ValueError(f"{name} 的角度限位需要是数值") from error
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError(f"{name} 的角度限位无效")
        joints.append({"name": name, "lower_rad": lower, "upper_rad": upper})

    if len(joints) != JOINT_COUNT:
        raise ValueError(f"O30 需要 {JOINT_COUNT} 个独立转动关节，当前 URDF 包含 {len(joints)} 个")
    return {"target_model": "Linker Hand O30", "urdf_robot": robot.attrib["name"], "joints": joints}


def read_joint_configuration(path):
    return joint_configuration(ET.parse(path).getroot())


def load_simulation_urdf(path):
    path = path.resolve()
    robot = ET.parse(path).getroot()
    configuration = joint_configuration(robot)
    if configuration["urdf_robot"] not in URDF_ROBOTS:
        raise ValueError("仿真需要厂商发布的 O30i 0803 左手或右手 URDF")

    # Both released packages place their referenced meshes in the package's meshes directory.
    assets = {}
    for mesh in robot.iter("mesh"):
        filename = Path(mesh.attrib["filename"])
        source = (path.parent / filename).resolve()
        if not source.is_file() and path.parent.name == "urdf":
            source = (path.parent.parent / filename).resolve()
        asset_root = path.parent.parent if path.parent.name == "urdf" else path.parent
        if filename.is_absolute() or not source.is_relative_to(asset_root):
            raise ValueError(f"URDF 网格需要位于模型包内：{filename}")
        if source.name not in assets:
            assets[source.name] = source.read_bytes()
        mesh.set("filename", source.name)

    physics = ET.SubElement(robot, "mujoco")
    ET.SubElement(physics, "compiler", discardvisual="true", fusestatic="false", balanceinertia="true")
    return ET.tostring(robot, encoding="unicode"), assets, configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path, help="本地 O30 URDF 路径")
    args = parser.parse_args()
    try:
        configuration = read_joint_configuration(args.urdf)
    except (OSError, ET.ParseError, ValueError) as error:
        parser.exit(1, f"模型检查失败：{error}\n")
    print(json.dumps(configuration, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
