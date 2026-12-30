"""Sparse-checkout the official O30i 0803 URDF and meshes at a pinned revision."""

from pathlib import Path
import argparse
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/linker-bot/linkerhand-urdf.git"
REVISION = "49f26021b0a91ff5c33150df22970c07bb548672"
DEST = ROOT / "assets" / "vendor" / "linkerhand-urdf"


def run(cmd):
    print("+", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="remove an existing local checkout")
    args = parser.parse_args()
    if DEST.exists():
        if not args.force:
            raise SystemExit(f"{DEST} already exists; use --force to replace it")
        import shutil
        shutil.rmtree(DEST)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "--filter=blob:none", "--no-checkout", REPO_URL, DEST])
    run(["git", "-C", DEST, "sparse-checkout", "init", "--cone"])
    run(["git", "-C", DEST, "sparse-checkout", "set", "O30"])
    run(["git", "-C", DEST, "checkout", REVISION])
    expected = [
        DEST / "O30/urdf_0803-right/src/linkerhand_O30i_right.urdf/linkerhand_O30i_right-0803.urdf",
        DEST / "O30/urdf_0803-left/src/linkerhand_O30i_left.urdf/linkerhand_O30i_left-0803.urdf",
        DEST / "LICENSE",
    ]
    missing = [str(p) for p in expected if not p.is_file()]
    if missing:
        raise SystemExit("asset checkout incomplete:\n" + "\n".join(missing))
    print("O30i assets ready. Keep the upstream LICENSE file with the model assets.")


if __name__ == "__main__":
    main()
