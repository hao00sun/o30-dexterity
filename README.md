# Linker Hand O30 灵巧操作仿真

使用灵心巧手 O30i 官方 URDF，在 MuJoCo 中运行单手转方块、转笔和薄板旋转。每个任务都使用固定的掌心朝上安装，物体由重力、摩擦和手部接触驱动。

| 任务 | 目标 |
| --- | --- |
| `cube` | 围绕指定轴将方块转动 90°，到达目标姿态后维持接触。 |
| `pen` | 沿指定方向依次对准四个相隔 90° 的目标，按带标记的笔端区分方向。 |
| `plate` | 维持薄板近水平，在手上沿指定方向累计旋转一圈。 |

## 安装和获取模型

已在 Python 3.12 下验证。仿真使用 `requirements.txt`，训练使用 `requirements-train.txt`。

```powershell
python -m pip install -r requirements-train.txt
git clone --filter=blob:none --sparse https://github.com/linker-bot/linkerhand-urdf.git assets/linkerhand-urdf
git -C assets/linkerhand-urdf checkout --detach 49f26021b0a91ff5c33150df22970c07bb548672
git -C assets/linkerhand-urdf sparse-checkout set O30
$urdf = 'assets/linkerhand-urdf/O30/urdf_0803-right/src/linkerhand_O30i_right.urdf/linkerhand_O30i_right-0803.urdf'
```

左手使用同一版本 `O30/urdf_0803-left/src/linkerhand_O30i_left.urdf/linkerhand_O30i_left-0803.urdf`。保留 URDF 与网格的包目录结构。模型由厂商单独提供，许可随上游仓库分发。[官方 O30i 模型](https://github.com/linker-bot/linkerhand-urdf/tree/49f26021b0a91ff5c33150df22970c07bb548672/O30) · [上游许可](https://github.com/linker-bot/linkerhand-urdf/blob/49f26021b0a91ff5c33150df22970c07bb548672/LICENSE)

## 检查模型和运行仿真

```powershell
python o30_model.py $urdf
python smoke.py --urdf $urdf --task all --steps 300
```

`o30_model.py` 输出官方关节名和弧度限位。`smoke.py` 检查模型是否能完成步进、执行器是否驱动关节、物体是否和手部发生接触，以及观测、奖励和物理状态是否稳定。

## 训练

```powershell
python train.py --urdf $urdf --task cube --steps 1000000
python train.py --urdf $urdf --task pen --steps 1000000
python train.py --urdf $urdf --task plate --steps 1000000
```

默认在各任务的 `runs/` 子目录保存 PPO 检查点。`--output` 可指定新的 ZIP 文件名，`--seed` 可设置训练种子。

## 动作和观测

- 动作空间是按 URDF 关节顺序排列的 20 维 `[-1, 1]` 数组。每一维线性映射到对应关节的官方弧度限位，仿真位置目标按设定速率变化。
- 99 维观测包含关节位置和速度、物体位置及朝向、物体速度、当前目标、上一步动作、执行器目标及任务进度。
- 安装姿态、测试物体、驱动增益、力矩上限和目标变化率是此仿真的配置。仿真保留物体与手的碰撞，关闭指间自碰撞。左右手所用几何和关节轴来自各自的 URDF。
- 真机联调需要另行验证关节名称、顺序和单位。仿真入口没有真机驱动依赖。[O30 ROS 2 开发指南](https://github.com/linker-bot/linkerbot-hand-ros2-sdk/blob/main/linkerbot_hand_ros/docs/o30.md)
