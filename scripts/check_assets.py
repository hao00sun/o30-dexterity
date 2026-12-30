"""Validate the downloaded O30 URDF, mesh references, and joint mapping."""

import argparse
import json
from pathlib import Path

from o30_dexterity.paths import config_root, default_urdf
from o30_dexterity.model import load_simulation_urdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=["left", "right"], default="right")
    parser.add_argument("--urdf", type=Path, default=None)
    args = parser.parse_args()
    urdf = (args.urdf or default_urdf(args.side)).resolve()
    if not urdf.is_file():
        raise SystemExit(f"URDF missing: {urdf}; run scripts/fetch_o30_assets.py")
    _, meshes, config = load_simulation_urdf(urdf)
    mapping = json.loads((config_root() / "robot" / "o30_joint_map.json").read_text(encoding="utf-8"))
    urdf_names={j["name"] for j in config["joints"]}
    mapped={j["urdf"] for j in mapping["urdf_to_sdk"]}
    sdk={j["sdk"] for j in mapping["urdf_to_sdk"]}
    if urdf_names != mapped:
        raise SystemExit(f"URDF/mapping mismatch; unmapped={sorted(urdf_names-mapped)}, stale={sorted(mapped-urdf_names)}")
    if len(sdk)!=20 or sdk != set(mapping["sdk_joint_order"]):
        raise SystemExit("SDK joint mapping is not one-to-one")
    print(json.dumps({
        "urdf": str(urdf), "robot": config["urdf_robot"], "joint_count": len(config["joints"]),
        "unique_meshes": len(meshes), "status": "PASS",
    }, indent=2))


if __name__ == "__main__":
    main()
