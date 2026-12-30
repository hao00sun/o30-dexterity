import json
from o30_dexterity.paths import config_root


def test_o30_joint_mapping_is_bijective():
    cfg = json.loads((config_root() / "robot" / "o30_joint_map.json").read_text(encoding="utf-8"))
    pairs=cfg["urdf_to_sdk"]
    assert len(pairs)==20
    assert len({p["urdf"] for p in pairs})==20
    assert len({p["sdk"] for p in pairs})==20
    assert set(p["sdk"] for p in pairs)==set(cfg["sdk_joint_order"])
    assert all(p["sign"] is None and p["offset_rad"] is None for p in pairs)
