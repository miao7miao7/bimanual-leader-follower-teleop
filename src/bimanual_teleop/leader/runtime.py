"""Leader runtime orchestrating dual-arm direct-torque zero-force drag and grippers."""
from __future__ import annotations

from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Callable

import numpy as np

from .artifacts import LEADER_ROOT, arm_artifacts, resolve_leader_urdf
from .calibration import CalibrationWorkflow
from .canbus import Bus
from .config import load_json, validate_params
from .drag_controller import Config, DragController, Params
from .gripper import LeaderGripperReader
from .live_tuning import apply_settings, load_candidate
from .model import load_arm
from .protocol import MODE_CLOSED_LOOP, commit_preset_torques, preset_torque
from .session import DeviceSession


class ControlLease:
    """Prevent two maintained controller processes from driving the same CAN bus."""

    def __init__(self, interface: str):
        key = hashlib.sha256(f"leader:{interface}".encode()).hexdigest()[:16]
        self.file = (Path(tempfile.gettempdir()) / f"bimanual-teleop-{os.getuid()}-{key}.lock").open("a")
        try:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise RuntimeError(f"Leader CAN 接口 {interface} 已有控制器运行；请先停止")

    def close(self):
        self.file.close()


def send_zero_best_effort(bus, ids) -> list[str]:
    errors: list[str] = []
    for motor_id in ids:
        try:
            bus.send(preset_torque(motor_id, 0.0, mode=0), timeout=0.05)
        except Exception as exc:
            errors.append(f"{motor_id}: {exc}")
    try:
        bus.send(commit_preset_torques(), timeout=0.05)
    except Exception as exc:
        errors.append(f"广播: {exc}")
    return errors


def build_leader_controllers(arms: tuple[str, ...] = ("left", "right")) -> dict[str, tuple]:
    result = {}
    wf = CalibrationWorkflow(LEADER_ROOT)
    for arm in arms:
        spec = arm_artifacts(arm)
        data = load_json(spec["identified_params"])
        urdf = resolve_leader_urdf(data["urdf"])
        validate_params(data, urdf=urdf, ids=spec["ids"])
        allowed, reason = wf.check_execution(arm, urdf)
        if not allowed:
            raise ValueError(f"Leader {arm} 标定检查失败: {reason}")
        if arm == "right":
            motors_meta = json.loads(spec["motors_file"].read_text(encoding="utf-8"))
            if not motors_meta.get("validated"):
                raise ValueError("Leader 右臂电机映射未验证")
        model = load_arm(arm, urdf=urdf, motors_file=spec.get("motors_file"))
        ctl = DragController(model, Params.from_json(data), Config())
        request, values = load_candidate(spec["candidate"], spec["physical_urdf"], spec["ids"], arm=arm)
        if arm == "right" and request["mode"] != "physical":
            raise ValueError("Leader 右臂仅支持物理 URDF + trim 模式")
        ctl.execution_mode = "direct"
        apply_settings(ctl, values)
        ctl.execution_mode = "direct"
        result[arm] = (model, ctl, spec, request)
    return result


@dataclass
class LeaderArmState:
    q: np.ndarray
    dq: np.ndarray
    tau_fb: np.ndarray
    tau_cmd: np.ndarray
    deg: np.ndarray
    ee_pose: np.ndarray
    state: str
    gripper_norm: float | None = None
    gripper_deg: float | None = None
    gripper_online: bool = False


class LeaderRuntime:
    """Manages leader zero-force drag (direct torque) and gripper state reading."""

    def __init__(
        self,
        interface: str = "can0",
        *,
        arms: tuple[str, ...] = ("left", "right"),
        execute: bool = False,
        gripper_enabled: bool = True,
        gripper_configs: dict | None = None,
        enable_feedback: bool = True,
        stale_s: float = 0.15,
        bus_factory: Callable[[str], object] = Bus,
        frame_observer: Callable[[str, bytes], None] | None = None,
        zero_offset_deg: dict[str, list[float]] | None = None,
        clock=time,
    ):
        self.interface = interface
        self.arms = tuple(arms)
        self.execute = bool(execute)
        self.gripper_enabled = bool(gripper_enabled)
        self.enable_feedback = bool(enable_feedback)
        self.stale_s = float(stale_s)
        self.bus_factory = bus_factory
        self.frame_observer = frame_observer
        self.clock = clock
        self.zero_offset_rad = {
            arm: np.deg2rad(np.asarray((zero_offset_deg or {}).get(arm, [0.0] * 7), dtype=float).reshape(7))
            for arm in self.arms
        }

        self.controllers = build_leader_controllers(self.arms)
        self.arm_ids = tuple(i for arm in self.arms for i in self.controllers[arm][0].ids)
        filtered_g = {
            side: (gripper_configs or {}).get(side, {})
            for side in self.arms
            if self.gripper_enabled and (gripper_configs or {}).get(side)
        }
        self.gripper_reader = LeaderGripperReader(filtered_g)
        self.gripper_ids = self.gripper_reader.ids
        self.all_ids = self.arm_ids + self.gripper_ids

        self.bus = None
        self.session = None
        self.lease = None
        self._last_snapshot: dict[str, LeaderArmState] = {}

    def open(self) -> None:
        if self.execute:
            self.lease = ControlLease(self.interface)
        try:
            self.bus = self.bus_factory(self.interface)
            if self.frame_observer is not None:
                self.bus.frame_observer = self.frame_observer
            if self.execute and hasattr(self.bus, "ensure_closed_loop"):
                send_zero_best_effort(self.bus, self.all_ids)
                self.bus.ensure_closed_loop(self.arm_ids)
            self.session = DeviceSession(
                self.bus,
                self.arm_ids,
                enable_feedback=self.enable_feedback,
                stale_s=self.stale_s,
                clock=self.clock,
            )
            self.session.__enter__()
            if self.enable_feedback and self.gripper_ids and hasattr(self.bus, "enable_feedback"):
                g_snap = self.bus.snapshot(self.gripper_ids)
                now = self.clock.monotonic()
                missing_g = [i for i in self.gripper_ids if g_snap.get(i) is None or now - g_snap[i][0] >= self.stale_s]
                if missing_g:
                    self.bus.enable_feedback(missing_g, 10)
        except Exception:
            self.close()
            raise

    def step(self, now: float | None = None) -> dict[str, LeaderArmState]:
        if self.bus is None:
            raise RuntimeError("LeaderRuntime 尚未打开")
        now = self.clock.monotonic() if now is None else float(now)
        snap = self.bus.snapshot(self.all_ids)
        missing = [i for i in self.arm_ids if snap.get(i) is None or (now - snap[i][0]) > self.stale_s]
        if missing:
            raise RuntimeError(f"Leader 反馈过期或缺失: {missing}")

        outputs = {}
        raw_inputs = {}
        for arm in self.arms:
            model, ctl, _, _ = self.controllers[arm]
            deg = np.array([snap[i][1] for i in model.ids], dtype=float)
            rpm = np.array([snap[i][2] for i in model.ids], dtype=float)
            tau_fb_motor = np.array([snap[i][3] for i in model.ids], dtype=float)
            out = ctl.step(now, deg, rpm)
            outputs[arm] = out
            raw_inputs[arm] = (deg, rpm, tau_fb_motor)

        # If either arm enters stopping (e.g. overspeed), fade both together.
        if any(self.controllers[arm][1].stopping for arm in self.arms):
            reason = next(self.controllers[arm][1].reason for arm in self.arms if self.controllers[arm][1].stopping)
            for arm in self.arms:
                ctl = self.controllers[arm][1]
                if not ctl.stopping:
                    ctl.stop(now, reason)
                    deg, rpm, _ = raw_inputs[arm]
                    outputs[arm] = ctl.step(now, deg, rpm)

        if self.execute:
            for arm in self.arms:
                model = self.controllers[arm][0]
                out = outputs[arm]
                for k, node in enumerate(model.ids):
                    self.bus.send(preset_torque(node, float(out.tau_motor[k]), mode=0))
            for side, gcal in self.gripper_reader.grippers.items():
                g_snap = snap.get(gcal.motor_id)
                if g_snap is not None and (now - g_snap[0]) <= max(self.stale_s, 0.25):
                    self.bus.send(preset_torque(gcal.motor_id, 0.0, mode=0))
            self.bus.send(commit_preset_torques())

        result: dict[str, LeaderArmState] = {}
        for arm in self.arms:
            model = self.controllers[arm][0]
            deg, rpm, tau_fb_motor = raw_inputs[arm]
            out = outputs[arm]
            q_model = model.motor_to_q(deg)
            q = q_model - self.zero_offset_rad[arm]
            dq = model.torque_from_motor(rpm * 2.0 * np.pi / 60.0)
            tau_fb = model.torque_from_motor(tau_fb_motor)
            tau_cmd = model.torque_from_motor(out.tau_motor)
            ee_pose = model.fk(q_model)
            g_info = {"online": False, "deg": None, "norm": None}
            if arm in self.gripper_reader.grippers:
                gid = self.gripper_reader.grippers[arm].motor_id
                g_info = self.gripper_reader.decode(arm, snap.get(gid), now, stale_s=max(self.stale_s, 0.25))
            result[arm] = LeaderArmState(
                q=q,
                dq=dq,
                tau_fb=tau_fb,
                tau_cmd=tau_cmd,
                deg=deg,
                ee_pose=ee_pose,
                state=out.state,
                gripper_norm=g_info["norm"],
                gripper_deg=g_info["deg"],
                gripper_online=bool(g_info["online"]),
            )
        self._last_snapshot = result
        return result

    def stop(self, now: float | None = None, reason: str = "停止") -> None:
        t = self.clock.monotonic() if now is None else float(now)
        for arm in self.arms:
            self.controllers[arm][1].stop(t, reason)

    def finished(self, now: float | None = None) -> bool:
        t = self.clock.monotonic() if now is None else float(now)
        return all(self.controllers[arm][1].finished(t) for arm in self.arms)

    def zero_best_effort(self) -> list[str]:
        if self.bus is None or not self.execute:
            return []
        return send_zero_best_effort(self.bus, self.all_ids)

    def close(self) -> None:
        try:
            if self.execute and self.bus is not None:
                send_zero_best_effort(self.bus, self.all_ids)
        finally:
            if self.session is not None:
                try:
                    self.session.__exit__(None, None, None)
                finally:
                    self.session = None
            elif self.bus is not None:
                self.bus.close()
            self.bus = None
            if self.lease is not None:
                self.lease.close()
                self.lease = None
