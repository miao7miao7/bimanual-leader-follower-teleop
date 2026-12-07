"""Pluggable follower hardware backend abstraction and registry."""
from __future__ import annotations

from abc import ABC, abstractmethod
import time
from typing import Any, Iterable

import numpy as np

from .canbus import Bus as FollowerBus
from .canbus import MultiBus
from .controller import FollowerArmController, gripper_width_to_deg, read_follower_state
from .protocol import impedance, load_motor_specs


class FollowerBackend(ABC):
    """Abstract hardware backend interface for bimanual 7-DoF follower arms."""

    @abstractmethod
    def open(self) -> None:
        """Open transport connections and initialize hardware communication."""

    @abstractmethod
    def close(self) -> None:
        """Close transport connections and release hardware resources."""

    @abstractmethod
    def read_state(self) -> dict[str, dict[str, Any]]:
        """Read latest per-arm state dicts containing at least q, dq, torque, and optional gripper_width_m."""

    @abstractmethod
    def send_command(
        self,
        side: str,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        tau_ff: np.ndarray,
        gripper_width_m: float | None = None,
    ) -> None:
        """Send joint-space MIT/impedance command and optional gripper width target for ``side``."""

    @abstractmethod
    def clear_faults(self) -> None:
        """Clear recoverable actuator faults on connected arms/grippers."""

    @abstractmethod
    def stop_safe(self) -> None:
        """Safely disable actuators / enter zero-torque stop state."""


class OpenArmHMBackend(FollowerBackend):
    """Thin FollowerBackend wrapper around OpenArm1 YZ-HM MultiBus and FollowerArmControllers."""

    def __init__(
        self,
        *,
        bus: MultiBus | None = None,
        controllers: dict[str, FollowerArmController] | None = None,
        profiles: dict[str, dict[str, Any]] | None = None,
        config: dict[str, Any] | None = None,
        gripper_specs: dict[str, dict[str, Any]] | None = None,
        arms: tuple[str, ...] = ("left", "right"),
        interfaces: Any = None,
        specs: Any = None,
        bus_factory=FollowerBus,
        clock=time,
    ):
        self.bus = bus
        self.controllers = dict(controllers or {})
        self.profiles = dict(profiles or {})
        self.config = dict(config or {})
        self.gripper_specs = dict(gripper_specs or {})
        self.arms = tuple(arms)
        self.interfaces = interfaces
        self.specs = specs
        self.bus_factory = bus_factory
        self.clock = clock

    def _all_ids(self) -> list[int]:
        ids: list[int] = []
        for side in self.arms:
            if side in self.controllers:
                ids.extend(self.controllers[side].ids)
            elif side in self.profiles:
                ids.extend(self.profiles[side]["model"].ids)
            if side in self.gripper_specs:
                ids.append(int(self.gripper_specs[side]["id"]))
        return ids

    def open(self) -> None:
        if self.bus is None:
            specs = self.specs if self.specs is not None else load_motor_specs(
                include_grippers=bool(self.gripper_specs)
            )
            self.bus = MultiBus(interfaces=self.interfaces, specs=specs, bus_factory=self.bus_factory)
        self.bus.start()

    def close(self) -> None:
        if self.bus is not None:
            self.bus.close()

    def read_state(self, *, for_execution: bool = True) -> dict[str, dict[str, Any]]:
        if self.bus is None or not self.profiles:
            raise RuntimeError("OpenArmHMBackend 尚未初始化 bus 或 profiles")
        return read_follower_state(
            self.bus,
            self.profiles,
            self.arms,
            config=self.config,
            for_execution=for_execution,
            gripper_specs=self.gripper_specs,
            clock=self.clock,
        )

    def send_command(
        self,
        side: str,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        tau_ff: np.ndarray,
        gripper_width_m: float | None = None,
        *,
        kp: np.ndarray | None = None,
        kd: np.ndarray | None = None,
    ) -> None:
        if self.bus is None:
            raise RuntimeError("OpenArmHMBackend bus 尚未打开")
        if side not in self.controllers:
            raise KeyError(f"未注册臂 {side!r} 的 FollowerArmController")
        ctl = self.controllers[side]
        tau_arr = np.asarray(tau_ff, dtype=float)
        motor_torque = ctl.arm.torque_to_motor(tau_arr)
        kp_use = ctl.mit_kp if kp is None else np.asarray(kp, dtype=float)
        kd_use = ctl.mit_kd if kd is None else np.asarray(kd, dtype=float)
        ctl.send(self.bus, np.asarray(q_des, dtype=float), np.asarray(dq_des, dtype=float), motor_torque, kp_use, kd_use)

        if gripper_width_m is not None and side in self.gripper_specs:
            g_spec = self.gripper_specs[side]
            g_cfg = self.config.get("follower_grippers", {}).get(side)
            if g_cfg is None:
                raise KeyError(f"config.follower_grippers 缺少 {side!r} 配置")
            max_w = float(self.config.get("gripper_max_width_m", 0.088))
            g_deg = gripper_width_to_deg(float(gripper_width_m), g_spec, g_cfg, max_w)
            (frame,) = impedance(
                g_spec["id"],
                float(g_deg),
                0.0,
                float(g_cfg.get("feedforward_nm", 0.0)),
                float(g_cfg["kp"]),
                float(g_cfg["kd"]),
                spec=self.bus.id_map[g_spec["id"]],
            )
            self.bus.send(frame)

    def clear_faults(self, ids: Iterable[int] | None = None) -> None:
        if self.bus is None:
            raise RuntimeError("OpenArmHMBackend bus 尚未打开")
        target_ids = list(ids) if ids is not None else self._all_ids()
        if target_ids:
            self.bus.clear_error(target_ids)

    def stop_safe(self, ids: Iterable[int] | None = None) -> None:
        if self.bus is None:
            return
        target_ids = list(ids) if ids is not None else self._all_ids()
        if target_ids:
            self.bus.disable(target_ids)


class AgilexNero7Backend(FollowerBackend):
    """Pluggable adapter stub for AgileX Nero 7 (松灵 7-DoF) follower arms.

    To connect real AgileX Nero 7 hardware, subclass or complete this adapter using one of:
    1. SocketCAN: wrap AgileX CAN protocol frames (``can_left`` / ``can_right`` @ 1 Mbps).
    2. AgileX Python SDK: instantiate the official Nero/Piper CAN interface client in ``open()``.
    3. ROS 2 Bridge: publish JointState / trajectory / MIT commands and subscribe to arm feedback
       under the configured ``ros2_namespace`` (see ``configs/robots/agilex_nero7.json``).

    See ``docs/ADD_NEW_ROBOT.md`` for the step-by-step integration checklist.
    """

    def __init__(
        self,
        *,
        profile: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        arms: tuple[str, ...] = ("left", "right"),
        interfaces: dict[str, str] | None = None,
        **kwargs: Any,
    ):
        self.profile = dict(profile or {})
        self.config = dict(config or {})
        self.arms = tuple(arms)
        self.interfaces = dict(interfaces or {})
        self.extra = dict(kwargs)
        self._opened = False

    def open(self) -> None:
        raise NotImplementedError(
            "AgilexNero7Backend 仅提供插槽模板，尚未绑定实机驱动。请根据实机接入方式实现 open():\n"
            "  1) SocketCAN: 绑定 configs/robots/agilex_nero7.json 中的 can_left / can_right (1 Mbps)；\n"
            "  2) AgileX SDK: 初始化松灵 Nero 7 Python SDK 并使能 MIT/关节控制模式；\n"
            "  3) ROS 2: 创建话题订阅与控制发布器。\n"
            "详见 docs/ADD_NEW_ROBOT.md。"
        )

    def close(self) -> None:
        self._opened = False

    def read_state(self) -> dict[str, dict[str, Any]]:
        raise NotImplementedError(
            "AgilexNero7Backend.read_state() 未实现：请返回 {side: {'q': np.ndarray(7), 'dq': np.ndarray(7), "
            "'torque': np.ndarray(7), 'gripper_width_m': float}}。"
        )

    def send_command(
        self,
        side: str,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        tau_ff: np.ndarray,
        gripper_width_m: float | None = None,
    ) -> None:
        raise NotImplementedError(
            "AgilexNero7Backend.send_command() 未实现：请将 (q_des, dq_des, tau_ff, gripper_width_m) "
            "转换为 AgileX Nero 7 CAN / SDK / ROS 2 控制帧。"
        )

    def clear_faults(self) -> None:
        raise NotImplementedError("AgilexNero7Backend.clear_faults() 未实现：请调用松灵驱动器清错指令。")

    def stop_safe(self) -> None:
        raise NotImplementedError("AgilexNero7Backend.stop_safe() 未实现：请发送失能/阻尼安全停机指令。")


BACKEND_REGISTRY: dict[str, type[FollowerBackend]] = {
    "openarm_hm_can": OpenArmHMBackend,
    "agilex_nero7": AgilexNero7Backend,
}


def register_follower_backend(name: str, backend_cls: type[FollowerBackend]) -> None:
    """Register a FollowerBackend subclass under ``name`` in ``BACKEND_REGISTRY``."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"非法 backend 名称: {name!r}")
    if not issubclass(backend_cls, FollowerBackend):
        raise TypeError(f"{backend_cls!r} 必须继承自 FollowerBackend")
    BACKEND_REGISTRY[name.strip()] = backend_cls


def create_follower_backend(name: str, **kwargs: Any) -> FollowerBackend:
    """Instantiate a registered FollowerBackend by backend name."""
    key = str(name).strip()
    if key not in BACKEND_REGISTRY:
        available = sorted(BACKEND_REGISTRY.keys())
        raise ValueError(f"未知 follower backend {name!r}，已注册后端: {available}")
    return BACKEND_REGISTRY[key](**kwargs)


__all__ = [
    "AgilexNero7Backend",
    "BACKEND_REGISTRY",
    "FollowerBackend",
    "OpenArmHMBackend",
    "create_follower_backend",
    "register_follower_backend",
]
