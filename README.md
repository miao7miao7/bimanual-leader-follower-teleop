# Bimanual Teleop (MiniArm v11 -> OpenArm1 YZ-HM V1.0)

独立蒸馏整合的主从双臂遥操工程：
- **主端（Leader）**：MiniArm v11（DrEmpower CAN 协议，单 CAN 口双臂 + 夹爪，直接力矩零力拖动）
- **从端（Follower）**：OpenArm1 YZ-HM V1.0（MIT CAN 协议，双 CAN 口 14 轴 + 双夹爪，Phase 1 One-Euro + Mink CBF IK + MIT PD + MuJoCo 纯重力前馈 + 双臂胶囊防碰 + 可选 Phase 2 纯 NumPy 残差 PPO）

## 目录结构

- `configs/can_topology.json`: CAN 接口拓扑（主端 / 从端左臂 / 从端右臂，可由扫描器自动更新）
- `configs/teleop.json`: 双模式映射（`ee_ik` / `joint`）、夹爪映射、Phase 1/2 增益及录包配置
- `assets/leader/` & `assets/follower/`: 已验收的 URDF、MJCF、标定参数及 Phase 2 PPO NumPy 权重
- `src/bimanual_teleop/`:
  - `can/`: SocketCAN 只读电机扫描与拓扑识别
  - `leader/`: DrEmpower 直接力矩零力拖动 + 夹爪读取 + FK
  - `follower/`: YZ-HM MIT 驱动、Mink CBF IK、SafetyGuardrail、CollisionGuard、残差 PPO
  - `teleop/`: `ee_ik` 与 `joint` 双映射器、`GripperMapper`、统一 `TeleopSession`
  - `recording/`: `log.csv` + `rosbag2` 录包、MuJoCo 3D 回放与 50 Hz LeRobot v2.1 导出
  - `gui/` & `cli.py`: 多标签页 Tkinter 上位机与统一命令行

## 快速开始

```bash
# 1. 拉起 SocketCAN 接口（示例：can0 / can2 / can3 @ 1 Mbps）
sudo ./scripts/can_start.sh native can0 8
sudo ./scripts/can_start.sh native can2 8
sudo ./scripts/can_start.sh native can3 8

# 2. 只读扫描在线电机并自动保存拓扑
./start_cli.sh scan-can --save

# 3. 启动上位机 GUI（包含 CAN 扫描、主从遥操、对齐参数、回放与 LeRobot 导出）
./start_gui.sh

# 4. 命令行遥操（默认只读预览，加 --execute 才发控制帧）
./start_cli.sh teleop --mode ee_ik --arms both --execute --go-home

# 5. 开启 Phase 2 残差 PPO 与 rosbag2 录包（录包前需 source /opt/ros/humble/setup.bash）
./start_cli.sh teleop --mode ee_ik --arms both --execute --go-home --residual-scale 0.5 --record-bag

# 6. MuJoCo 3D 回放 & 导出 50 Hz LeRobot v2.1 数据集
./start_cli.sh replay runs/teleop_XXXX
./start_cli.sh export-lerobot runs/teleop_XXXX --output datasets/my_demo_v21 --task "pick_and_place"
```
