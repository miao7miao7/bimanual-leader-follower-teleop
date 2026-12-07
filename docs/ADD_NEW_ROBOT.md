# 新增从臂机型指南（以 AgileX Nero 7 为例）

`bimanual_teleop` 通过 **机型配置 (`configs/robots/<name>.json`) + 后端抽象 (`FollowerBackend`)** 实现多机型即插即用。下文以 **AgileX Nero 7（松灵 7-DoF 机械臂）** 为例说明完整接入步骤。

---

## 第 1 步：创建或修改机型配置文件

项目已内置模板 [configs/robots/agilex_nero7.json](../configs/robots/agilex_nero7.json)（可对比参考 [configs/robots/openarm_hm.json](../configs/robots/openarm_hm.json)）。新增机型时只需新建 `configs/robots/<robot_name>.json`，并填写以下必填字段：

- `name` / `display_name` / `dof`（固定为 `7`）/ `backend`（对应 `BACKEND_REGISTRY` 键名）
- `comfort_q`：`left` 与 `right` 各 7 个弧度角，用于 `ee_ik` 固定参考锚点与零空间姿态引导
- `rest_q`：`left` 与 `right` 各 7 个安全归位角
- `workspace_bounds`：每侧包含 `box_min`、`box_max`（AABB 范围，米）、`shoulder_pos`（肩关节世界坐标，米）和 `r_min` / `r_max`（肩球壳可达半径，米）
- `ee_ik`：`position_scale`、`leader_to_follower_rot`（3x3 主从坐标系对齐矩阵）、`posture_cost`、`posture_gain`、`damping_cost`、`lm_damping`、`solver_damping`、`ee_gain`
- `gripper`：`max_width_m`（最大开合宽度，米）与 `speed_m_s`

---

## 第 2 步：继承 `FollowerBackend` 实现硬件驱动

在 `src/bimanual_teleop/follower/base.py`（或独立模块）中继承 `FollowerBackend`（参考 `AgilexNero7Backend`），实现全部 6 个抽象方法：

```python
import numpy as np
from bimanual_teleop.follower.base import FollowerBackend, BACKEND_REGISTRY

class AgilexNero7LiveBackend(FollowerBackend):
    def open(self) -> None:
        # 接入方式三选一：
        # 1) SocketCAN: 绑定 can_left / can_right (1 Mbps) 并启动接收线程
        # 2) AgileX Python SDK: 初始化 Nero/Piper SDK 客户端并切换为 MIT/关节模式
        # 3) ROS 2 Bridge: 创建状态订阅者与控制发布者
        ...

    def close(self) -> None:
        # 关闭 CAN socket / SDK 连接 / ROS 2 节点
        ...

    def read_state(self) -> dict[str, dict]:
        # 返回 {"left": {"q": np.ndarray(7), "dq": np.ndarray(7), "torque": np.ndarray(7), "gripper_width_m": float}, ...}
        ...

    def send_command(self, side: str, q_des: np.ndarray, dq_des: np.ndarray, tau_ff: np.ndarray, gripper_width_m: float | None = None) -> None:
        # 下发 7-DoF 关节目标 (q_des, dq_des, tau_ff) 与可选夹爪宽度 (m)
        ...

    def clear_faults(self) -> None:
        # 发送驱动器清错指令
        ...

    def stop_safe(self) -> None:
        # 下发失能或零力矩阻尼安全停机指令
        ...
```

> 若新机型运动学几何与 OpenArm1 不同，请同时为其提供对应的 URDF/MJCF 供 `ArmKinematics` 与 `MinkDifferentialIK` 使用。

---

## 第 3 步：注册到 `BACKEND_REGISTRY`

在 `src/bimanual_teleop/follower/base.py` 中更新映射（或在启动脚本中调用 `register_follower_backend`）：

```python
BACKEND_REGISTRY["agilex_nero7"] = AgilexNero7LiveBackend
```

---

## 第 4 步：切换机型与离线验证

1. **配置 / GUI 选择**：
   - 在 `configs/teleop.json` 中设置 `"robot_profile": "agilex_nero7"`，或在 GUI 第二页「从臂机型」下拉框中选择 `agilex_nero7`。
2. **离线校验（不发 CAN 硬件指令）**：

```bash
cd bimanual_teleop
PYTHONPATH=src python -c '
from bimanual_teleop.follower.profiles import list_robot_profiles, load_robot_profile
from bimanual_teleop.follower.base import create_follower_backend

print("可用机型:", list_robot_profiles())
prof = load_robot_profile("agilex_nero7")
backend = create_follower_backend(prof["backend"], profile=prof)
print("已实例化后端:", type(backend).__name__)
'
```
