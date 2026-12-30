# Architecture and observations / 架构与观测

The environment compiles the official O30i URDF, builds one position actuator per revolute joint and adds a free object. Both runners use the same task logic and the same 20-joint action and 99-value observation contract.

## Observation layout / 观测顺序

Indices are zero-based. The PPO actor and critic both receive this vector once per 20 ms control step.

| Index | Size | Field / 字段 |
| --- | ---: | --- |
| 0–19 | 20 | Joint positions normalized to URDF limits / 关节位置，按 URDF 限位归一化 |
| 20–39 | 20 | Joint velocities divided by target slew rate / 关节速度，除以目标变化速率 |
| 40–42 | 3 | Object position relative to spawn, divided by 0.1 m / 物体相对起点的位置 |
| 43–46 | 4 | Object orientation, wxyz quaternion / 物体朝向四元数 |
| 47–52 | 6 | MuJoCo free-joint velocity / 物体自由关节线速度与角速度 |
| 53–56 | 4 | Target quaternion; for plate, its yaw sign encodes spin direction / 目标四元数，薄板任务用其偏航符号表示方向 |
| 57–76 | 20 | Previous clipped action / 上一步裁剪后的动作 |
| 77–96 | 20 | Current actuator targets normalized to URDF limits / 当前归一化执行器位置目标 |
| 97 | 1 | Task progress / 任务进度 |
| 98 | 1 | Consecutive successful control steps divided by 5 / 连续达标步数除以 5 |

Object pose and velocity come from simulator state. Contact and floor detection contribute to reward and termination. Fingertip contact forces are used by the Home smoke check. The policy vector contains neither contact forces nor tactile sensor readings. Some O30 hardware configurations have optional fingertip tactile arrays. See the [O30 ROS 2 SDK](https://github.com/linker-bot/linkerhand-o30-ros2).

## Parallel physics / 并行物理

The CPU backend uses MuJoCo with subprocess workers. Warp batches worlds per device and sends all rollout samples to one SB3 PPO learner. `--warp-devices cuda:0 cuda:1` places physics on both cards, while `--device` selects the learner device. This path uses standalone MuJoCo Warp with the same environment model and scoring as the CPU path. Host-side observation and reward logic remains shared. CPU evaluation uses the native MuJoCo runner.

Warp's `--warp-contacts` and `--warp-constraints` set buffer capacities. The runner reports overflow as an error. See the [MuJoCo Warp documentation](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html) and [MJLab distributed-training documentation](https://mujocolab.github.io/mjlab/v1.1.1/source/distributed_training.html).

Windows validation covered CPU worker training, batched Warp on its CPU device, task reset handling and ONNX Runtime. CUDA execution, dual-GPU throughput and convergence require a compatible NVIDIA workstation. See [build status](../BUILD_STATUS.md).
