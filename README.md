# Bimanual Teleop — Portable 7-DoF Leader-Follower Teleoperation

面向双臂遥操作与高质量具身智能数据采集的模块化工程：

- **主端（Leader）**：MiniArm v11（DrEmpower CAN 协议，单 CAN 口 14 轴 + 双夹爪，直接力矩零力拖动 + 零偏补偿）
- **从端（Follower）**：默认适配 **OpenArm1 YZ-HM V1.0**（MIT CAN 双总线），并通过 **Robot Profile + `FollowerBackend` 插件层**支持即插即用迁移至 **松灵 AgileX Nero 7** 等其他 7-DoF 双臂机型
- **核心遥操与安全链路**：
  - **Fixed-Anchor SE(3) + 工作空间软包络**：固定对称舒适区锚点与盒式/肩关节可达球壳交替投影，消除纯相对映射的工作空间漂移与死区；
  - **Mink CBF QP-IK + 干净零空间**：常驻从臂自身 `comfort_q` 零空间姿态约束（不被主臂零力下肘部扭曲污染）+ 关节极限/速度限幅 + 双臂胶囊碰撞检测；
  - **直连平滑离合**：`Engage` 后直接从当前位姿平滑插值对齐目标（`ALIGN_TARGET` / `ALIGN_LEADER` -> `ACTIVE`），支持单双臂切换与软急停防阶跃保护；
  - **全链路录制与导出**：`log.csv` + 可选 ROS 2 `rosbag2` + 50 Hz **LeRobot v2.1** 数据集导出 + **MiniArm v11 与从臂同步时间戳 MuJoCo 3D 回放 / MP4 导出** + Material 3 桌面端 GUI。

---

## 环境配置与依赖安装（新电脑部署）

### 1. Ubuntu 系统依赖

```bash
sudo apt update
sudo apt install -y can-utils iproute2 python3-tk fonts-noto-cjk policykit-1
```

> 说明：`can-utils` / `iproute2` 用于 SocketCAN 扫描与 `can_start.sh` 启停；`python3-tk` 与 `fonts-noto-cjk` 用于桌面端 GUI；`policykit-1`（`pkexec`）用于 GUI 内一键提权拉起 CAN 总线。

### 2. Python 环境安装（二选一）

**方式 A：Conda 一键创建（推荐）**

```bash
git clone https://github.com/miao7miao7/bimanual-leader-follower-teleop.git
cd bimanual-leader-follower-teleop

conda env create -f environment.yml
conda activate bimanual-teleop
```

**方式 B：使用现有 Python >= 3.10 / venv**

```bash
# 安装最新兼容版本（开发与运行）
pip install -e ".[dev]"

# 或严格锁定与已验收实机完全一致的版本
pip install -r requirements-tested.txt
pip install --no-deps -e .
```

> 精确验证环境记录在 [`requirements-tested.txt`](requirements-tested.txt)（Python 3.10.22、`mujoco==3.17.0`、`mink==1.3.0`、`daqp==0.11.2`、`pyarrow==25.0.1` 等）。

### 3. 可选：ROS 2 Humble `rosbag2` 录包支持

仅在启用 `--record-bag`（或 GUI 勾选“同步录 rosbag2”）时需要：

```bash
source /opt/ros/humble/setup.bash
```

---

## 快速开始

### 1. 拉起 CAN 总线并扫描拓扑

可在 GUI 第 1 页直接点击 **`开启 CAN 总线 (1M)`**（自动识别所有 `DOWN` 接口并弹窗授权拉起），或在终端手动运行：

```bash
sudo ./scripts/can_start.sh native can0 8
sudo ./scripts/can_start.sh native can2 8
sudo ./scripts/can_start.sh native can3 8

# 只读扫描在线电机并写入 configs/can_topology.json
./start_cli.sh scan-can --save
```

### 2. 启动上位机 GUI / CLI

```bash
# 启动 Google Material 3 风格上位机（建议新手从 GUI 开始）
./start_gui.sh

# 命令行遥操（默认只读预览，加 --execute 才下发控制帧）
./start_cli.sh teleop --mode ee_ik --arms both --execute --go-home

# 开启 Phase 2 残差 PPO 与 rosbag2 录包
./start_cli.sh teleop --mode ee_ik --arms both --execute --go-home --residual-scale 0.5 --record-bag
```

### 3. 双机同步 3D 回放、MP4 与 LeRobot v2.1 导出

```bash
# MuJoCo 3D 同步对比回放（琥珀金色 MiniArm v11 主臂 vs 银蓝色从臂，支持 空格/←/→/R 控制）
./start_cli.sh replay runs/teleop_XXXX --speed 1.5

# 离线渲染 MP4 视频
./start_cli.sh replay runs/teleop_XXXX --video replay.mp4

# 导出 50 Hz LeRobot v2.1 数据集
./start_cli.sh export-lerobot runs/teleop_XXXX --output datasets/my_demo_v21 --task "pick_and_place"
```

### 4. 运行单元测试

```bash
PYTHONPATH=src pytest -v tests/
```

---

## 迁移到松灵 AgileX Nero 7 或其他 7-DoF 双臂

工程已将机型配置与硬件驱动解耦，只需增加配置文件与后端适配器，无需改动主遥操链路与 GUI：

- 配置文件模板：[`configs/robots/agilex_nero7.json`](configs/robots/agilex_nero7.json)（参考 [`configs/robots/openarm_hm.json`](configs/robots/openarm_hm.json)）
- 驱动抽象接口：[`FollowerBackend`](src/bimanual_teleop/follower/base.py)
- 详细接入步骤：请阅读 **[`docs/ADD_NEW_ROBOT.md`](docs/ADD_NEW_ROBOT.md)**

---

## 目录结构

- `configs/`: `teleop.json` 全局遥操参数、`can_topology.json` 总线拓扑、`robots/` 各机型配置包
- `assets/leader/` & `assets/follower/`: MiniArm v11 与 OpenArm1 URDF / MJCF / STL 网格、标定与残差策略权重
- `src/bimanual_teleop/`:
  - `can/`: SocketCAN 只读电机扫描与拓扑识别
  - `leader/`: DrEmpower 直接力矩零力拖动 + 夹爪标定与 FK
  - `follower/`: `FollowerBackend` 抽象层、`profiles.py` 校验器、YZ-HM MIT 驱动、Mink CBF IK、防碰与安全保护
  - `teleop/`: `ee_ik`（固定基准 + 工作空间软包络）与 `joint` 双映射器、`GripperMapper`、状态机 `TeleopSession`
  - `recording/`: `log.csv` + `rosbag2` 录包、双机同步 MuJoCo 3D 回放与 50 Hz LeRobot v2.1 导出
  - `gui/` & `cli.py`: 4 标签页 Tkinter 上位机与统一命令行
- `docs/`: 新机型接入指南等文档
- `tests/`: CAN 扫描、配置/驱动插件、映射器、状态机、GUI 冒烟与 LeRobot 导出测试
