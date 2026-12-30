# 灵心巧手 O30 灵巧操作仿真 / Linker Hand O30 Dexterous Manipulation

使用灵心巧手 O30i 官方 URDF，在 MuJoCo 中运行单手转方块、转笔和薄板旋转。每个任务都使用固定的掌心朝上安装，物体由重力、摩擦和手部接触驱动。

This project uses the official Linker Hand O30i URDF in MuJoCo for single-hand cube reorientation, pen spinning, and plate spinning. The hand is fixed palm-up in each task. Gravity, friction, and contact with the hand drive the object's motion.

## 任务 / Tasks

| 任务 / Task | 中文目标 | English objective |
| --- | --- | --- |
| `cube` | 围绕指定轴将方块转动 90°，到达目标姿态后维持接触。 | Rotate the cube 90° about the specified axis, then maintain contact at the target orientation. |
| `pen` | 沿指定方向依次对准四个相隔 90° 的目标，按带标记的笔端区分方向。 | Align the marked end of the pen with four successive targets spaced 90° apart in the specified direction. |
| `plate` | 维持薄板近水平，在手上沿指定方向累计旋转一圈。 | Keep the plate nearly level while spinning it one full revolution in the specified direction. |

## 安装和获取模型 / Setup and model assets

已在 Python 3.12 下验证。仿真使用 `requirements.txt`，训练使用 `requirements-train.txt`。

Tested with Python 3.12. Install `requirements.txt` for simulation only or `requirements-train.txt` for training.

```powershell
python -m pip install -r requirements-train.txt
git clone --filter=blob:none --sparse https://github.com/linker-bot/linkerhand-urdf.git assets/linkerhand-urdf
git -C assets/linkerhand-urdf checkout --detach 49f26021b0a91ff5c33150df22970c07bb548672
git -C assets/linkerhand-urdf sparse-checkout set O30
$urdf = 'assets/linkerhand-urdf/O30/urdf_0803-right/src/linkerhand_O30i_right.urdf/linkerhand_O30i_right-0803.urdf'
```

左手使用同一版本 `O30/urdf_0803-left/src/linkerhand_O30i_left.urdf/linkerhand_O30i_left-0803.urdf`。保留 URDF 与网格的包目录结构。模型由厂商单独提供，许可随上游仓库分发。

For the left hand, point `$urdf` to `O30/urdf_0803-left/src/linkerhand_O30i_left.urdf/linkerhand_O30i_left-0803.urdf` within the same checkout. Preserve the relative paths between the URDF and its meshes. The manufacturer distributes the models and their license in the upstream repository.

[官方 O30i 模型 / Official O30i models](https://github.com/linker-bot/linkerhand-urdf/tree/49f26021b0a91ff5c33150df22970c07bb548672/O30) · [上游许可 / Upstream license](https://github.com/linker-bot/linkerhand-urdf/blob/49f26021b0a91ff5c33150df22970c07bb548672/LICENSE)

## 检查模型和运行仿真 / Model checks and simulation

```powershell
python o30_model.py $urdf
python smoke.py --urdf $urdf --task all --steps 300
```

`o30_model.py` 输出官方关节名和弧度限位。`smoke.py` 检查模型是否能完成步进、执行器是否驱动关节、物体是否和手部发生接触，以及观测、奖励和物理状态是否稳定。

`o30_model.py` prints the official joint names and limits in radians. `smoke.py` checks simulation stepping, actuator-driven joint motion, object contact with the hand, and the stability of observations, rewards, and physics.

## 训练 / Training

```powershell
python train.py --urdf $urdf --task cube --steps 1000000
python train.py --urdf $urdf --task pen --steps 1000000
python train.py --urdf $urdf --task plate --steps 1000000
```

默认在各任务的 `runs/` 子目录保存 PPO 检查点。`--output` 可指定新的 ZIP 文件名，`--seed` 可设置训练种子。

PPO checkpoints are saved to a task-specific subdirectory under `runs/` by default. Use `--output` to set a ZIP filename and `--seed` to set the training seed.

## 动作和观测 / Actions and observations

- 动作空间是按 URDF 关节顺序排列的 20 维 `[-1, 1]` 数组。每一维线性映射到对应关节的官方弧度限位，仿真位置目标按设定速率变化。

  The action space is a 20-dimensional array in URDF joint order with values in `[-1, 1]`. Each value maps linearly to the official angular limits for its joint. Simulated position targets change at a configured rate.

- 99 维观测包含关节位置和速度、物体位置及朝向、物体速度、当前目标、上一步动作、执行器目标及任务进度。

  The 99-dimensional observation contains joint positions and velocities, object position and orientation, object velocity, the current goal, the previous action, actuator targets, and task progress.

- 安装姿态、测试物体、驱动增益、力矩上限和目标变化率是此仿真的配置。仿真保留物体与手的碰撞，关闭指间自碰撞。左右手所用几何和关节轴来自各自的 URDF。

  Mounting pose, props, actuator gains, torque limits, and target slew rates are simulation settings. Hand–object collisions are enabled and inter-finger self-collisions are disabled. Each hand uses the geometry and joint axes from its own URDF.

- 真机联调需要另行验证关节名称、顺序和单位。仿真入口没有真机驱动依赖。

  Verify joint names, ordering, and units before integrating real hardware. The simulation entry points run without a hardware driver.

[O30 ROS 2 开发指南 / O30 ROS 2 developer guide](https://github.com/linker-bot/linkerbot-hand-ros2-sdk/blob/main/linkerbot_hand_ros/docs/o30.md)
