"""Fetch the public Wuji docking link and its license for simulation previews."""

from pathlib import Path
from urllib.request import urlopen

REVISION = "bbc2f64eec834aae616eacc2db1f69016f860c2d"
BASE = f"https://raw.githubusercontent.com/wuji-technology/wuji-hand-description/{REVISION}"
DEST = Path(__file__).resolve().parents[1] / "assets" / "vendor" / "wuji-wrist"
MESH = "docking/meshes/hand_docking_link.STL"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for source in (MESH, "LICENSE"):
        with urlopen(f"{BASE}/{source}", timeout=30) as response:
            content = response.read()
        (DEST / Path(source).name).write_bytes(content)
    print(DEST / Path(MESH).name)


if __name__ == "__main__":
    main()
