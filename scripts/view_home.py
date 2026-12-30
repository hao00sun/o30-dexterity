"""Open the side-braced fingertip Home in the MuJoCo viewer, or render a PNG."""

import argparse
from pathlib import Path

import mujoco
from mujoco import viewer

from o30_dexterity.env import O30Env
from o30_dexterity.paths import default_urdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--wrist-mesh", type=Path)
    parser.add_argument("--png", type=Path)
    args = parser.parse_args()
    env = O30Env(args.urdf or default_urdf(args.side), "cube", wrist_mesh=args.wrist_mesh)
    try:
        env.reset(seed=0)
        if args.png is None:
            viewer.launch(env.model, env.data)
            return

        from PIL import Image

        env.model.vis.global_.offwidth = 960
        env.model.vis.global_.offheight = 720
        camera = mujoco.MjvCamera()
        camera.lookat[:] = (0.090, 0.0, 0.106)
        camera.distance = 0.30
        camera.azimuth = 135 if env.side == "right" else 225
        camera.elevation = -47
        with mujoco.Renderer(env.model, width=960, height=720) as renderer:
            renderer.update_scene(env.data, camera=camera)
            Image.fromarray(renderer.render()).save(args.png)
    finally:
        env.close()


if __name__ == "__main__":
    main()
