# 灵心巧手 O30 灵巧操作仿真

使用官方 O30i 模型，在 MuJoCo 中运行和训练三项任务。[English](README.md)

| 任务 | 目标 |
| --- | --- |
| 转方块 `cube` | 从指尖夹持 Home 起步，沿指定轴转动方块 90°。 |
| 转笔 `pen` | 让带标记的一端依次对准四个相隔 90° 的方向。 |
| 旋薄板 `plate` | 保持薄板近水平，沿指定方向旋转一圈。 |

## 安装与验证

需要 Python 3.10–3.12 和 Git。进入仓库根目录，激活虚拟环境后运行。

```powershell
python -m pip install -e ".[preview,test]"
python scripts/fetch_o30_assets.py
python scripts/check_assets.py --side right
python scripts/smoke.py --side right
python scripts/smoke.py --side left
python -m pytest
```

如果本机已有官方 O30i 0803 模型，可直接传入 `--urdf <文件路径>`。用 `--side left` 选择左手。

```powershell
python scripts/view_home.py --side right
python scripts/fetch_wuji_wrist.py
python scripts/view_home.py --side right --wrist-mesh assets/vendor/wuji-wrist/hand_docking_link.STL
```

转方块默认使用指尖夹持 Home。拇指、食指、中指夹住 34 毫米方块，无名指和小指向内合拢，扶住侧棱和侧下缘。训练和评估可用 `--home open` 选择张手起步。腕部预览复用 Wuji 官方公开的 docking 支架，相对 O30 的位姿是仿真拟合值。参见[安装说明](hardware/o30_mount/README.md)。

## 并行训练

```powershell
python scripts/train.py --task cube --total-timesteps 1000000
python scripts/train.py --task pen --total-timesteps 1000000
python scripts/train.py --task plate --total-timesteps 1000000
```

默认开启 8 个 MuJoCo CPU 环境，`--num-envs 1` 可在单进程内调试。用 `--device` 单独选择 PPO 更新运行在 CPU 还是 CUDA。带兼容 NVIDIA 驱动的工作站可以运行 Warp 批量物理：

```powershell
python -m pip install -e ".[warp]"
python scripts/train.py --task cube --backend warp --warp-devices cuda:0 cuda:1 --num-envs 512 --device cpu
```

此命令将 512 个物理环境均分到两块卡，并汇总到一个 PPO 策略。环境数量可按显存调整。详见[架构和验证范围](docs/architecture.md)。

## 评估、续训与导出

```powershell
python scripts/evaluate.py --task cube --model runs/cube/seed_42/final_model.zip
python scripts/train.py --task cube --resume runs/cube/seed_42/final_model.zip --output runs/cube/resumed
python -m pip install -e ".[export]"
python scripts/export_onnx.py --model runs/cube/seed_42/final_model.zip --output runs/cube/actor.onnx
```

ONNX 是通用的神经网络交换格式，用于在不同推理框架里运行同一个策略。导出脚本用 ONNX Runtime 对照训练框架校验动作输出。输入为 [99 维仿真观测](docs/architecture.md)，输出为按 URDF 关节顺序排列的 20 维归一化位置目标。仓库中的入口都使用仿真状态。

## 官方资料和仿真拟合

官方 URDF 提供关节名、轴和几何限位。Home、腕部安装位姿和执行器参数使用标注过的仿真拟合值。参见[官方规格与资料](docs/o30_official_specs.md)、[拟合范围](docs/sim2real.md)和[第三方资产说明](THIRD_PARTY_NOTICES.md)。
