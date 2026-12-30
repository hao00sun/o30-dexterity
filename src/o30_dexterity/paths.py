from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def config_root() -> Path:
    return Path(__file__).resolve().parent / "configs"


def default_urdf(side: str = "right") -> Path:
    if side not in {"left", "right"}:
        raise ValueError("side must be 'left' or 'right'")
    root = project_root() / "assets" / "vendor" / "linkerhand-urdf" / "O30"
    return root / f"urdf_0803-{side}" / "src" / f"linkerhand_O30i_{side}.urdf" / f"linkerhand_O30i_{side}-0803.urdf"
