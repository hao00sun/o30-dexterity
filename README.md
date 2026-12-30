# O30 Dexterity

MuJoCo simulation and PPO training for the Linker Hand O30i. [简体中文](README_zh.md)

| Task | Objective |
| --- | --- |
| Cube | Start from a fingertip grasp and rotate the cube 90° about the selected axis. |
| Pen | Align the marked end of the pen with four successive 90° targets. |
| Plate | Rotate a level plate through one full turn in the selected direction. |

## Set up and run

Use Python 3.10–3.12 and Git. Create and activate a virtual environment, then run these commands from the repository root.

```sh
python -m pip install -e ".[preview,test]"
python scripts/fetch_o30_assets.py
python scripts/check_assets.py --side right
python scripts/smoke.py --side right
python scripts/smoke.py --side left
python -m pytest
```

Use `--urdf /path/to/model.urdf` if you already have a local copy of the O30i 0803 assets. Set `--side left` to use the pinned left model.

```sh
python scripts/view_home.py --side right
python scripts/fetch_wuji_wrist.py
python scripts/view_home.py --side right --wrist-mesh assets/vendor/wuji-wrist/hand_docking_link.STL
```

The 34 mm cube starts in a three-point thumb, index and middle grip with the ring and little fingers bracing the side and lower side edge. Training and evaluation accept `--home open` for the palm-up start. The Wuji docking geometry is mounted with a nominal transform for preview. See [fit and sources](hardware/o30_mount/README.md).

## Parallel PPO training

```sh
python scripts/train.py --task cube --total-timesteps 1000000
python scripts/train.py --task pen --total-timesteps 1000000
python scripts/train.py --task plate --total-timesteps 1000000
```

The default uses eight MuJoCo CPU workers. Set `--num-envs 1` for an in-process run. Set `--device cpu` or `--device cuda` to choose where SB3 updates the policy. For batched GPU physics, install the Warp extra on a compatible NVIDIA machine:

```sh
python -m pip install -e ".[warp]"
python scripts/train.py --task cube --backend warp --warp-devices cuda:0 cuda:1 --num-envs 512 --device cpu
```

This command assigns 256 physics worlds per GPU and trains one shared policy. `--num-envs` counts all worlds across devices. Start with a smaller count on a new machine. See [the architecture and validation status](docs/architecture.md) for what was exercised on Windows.

## Evaluate, resume and export

```sh
python scripts/evaluate.py --task cube --model runs/cube/seed_42/final_model.zip
python scripts/train.py --task cube --resume runs/cube/seed_42/final_model.zip --output runs/cube/resumed
python -m pip install -e ".[export]"
python scripts/export_onnx.py --model runs/cube/seed_42/final_model.zip --output runs/cube/actor.onnx
```

ONNX is a portable neural-network format. The exporter checks that ONNX Runtime and SB3 produce the same bounded deterministic actions for a test batch. Policy input is the [99-value simulation observation](docs/architecture.md) and output is 20 normalized joint targets in URDF order. All entry points here operate on simulated state.

## Model and fitting

Joint names, axes and limits come from the pinned official URDF. The Home, scene placement and actuator parameters are nominal simulation fits. See [official sources](docs/o30_official_specs.md), [fitting details](docs/sim2real.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
