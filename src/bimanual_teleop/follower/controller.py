"""Follower Layer 0 (MIT PD + MuJoCo gravity FF + SafetyGuardrail) & Layer 1.5 (Residual PPO)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np

from .artifacts import (
    HM_MODEL_SHA256,
    HM_MOTORS,
    HM_MUJOCO_XML,
    HM_PD_CANDIDATES,
    HM_STARTUP_SLEW_NM_S,
    HM_TUNING_CANDIDATES,
    HM_URDF,
    load_motors_config,
    load_phase1_config,
)
from .editor import aggregate_physical_phi, collapse_end_effector, editable_link_inertials
from .hm_protocol import ERROR_ENABLED
from .ik import MinkDifferentialIK
from .kinematics import ArmKinematics, so3_log
from .model import load_arm
from .protocol import impedance, load_motor_specs
from .safety import SafetyGuardrail
from .smoother import OneEuroSE3Smoother


class QuinticAlignment:
    """Minimum-jerk quintic trajectory in joint space."""

    def __init__(self, start, target, duration_s: float = 2.0):
        self.start = np.asarray(start, dtype=float).copy()
        self.delta = np.asarray(target, dtype=float) - self.start
        distance = float(np.max(np.abs(self.delta)))
        self.duration = max(float(duration_s), distance / 0.8) if distance > 1e-4 else 0.01

    def sample(self, elapsed: float) -> tuple[np.ndarray, np.ndarray]:
        u = float(np.clip(elapsed / self.duration, 0.0, 1.0))
        q = self.start + self.delta * (10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5)
        v = self.delta * (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / self.duration
        return q, v

    def finished(self, elapsed: float) -> bool:
        return elapsed >= self.duration


def _load_tuning_candidate(path: Path, base_urdf: Path, ids: tuple[int, ...], arm: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 2 or data.get("ids") != list(ids):
        raise ValueError(f"{arm} 候选参数版本或电机顺序不匹配")
    runtime, overlay = data["runtime"], data["urdf_overlay"]
    mass = np.asarray(overlay["mass"], dtype=float)
    com = np.asarray(overlay["com"], dtype=float)
    layout = overlay.get("layout", "")
    if len(mass) == 10 and len(com) == 10:
        mass, com = collapse_end_effector(base_urdf, mass, com, arm=arm)
    elif len(mass) == 7 and len(com) == 7 and layout != "collapsed_end_effector":
        tail = editable_link_inertials(base_urdf, arm=arm)[7:]
        old_m = list(mass) + [x["mass"] for x in tail]
        old_c = list(com) + [x["com"] for x in tail]
        mass, com = collapse_end_effector(base_urdf, old_m, old_c, arm=arm)
    return {
        "mode": overlay["mode"],
        "physical_phi": aggregate_physical_phi(base_urdf, mass, com, arm=arm),
        "gravity_scale": np.asarray(runtime["gravity_scale"], dtype=float),
        "friction_fc": np.asarray(runtime["friction_fc"], dtype=float),
        "friction_fv": np.asarray(runtime["friction_fv"], dtype=float),
        "kd": np.asarray(runtime["kd"], dtype=float),
        "limits_nm": np.asarray(runtime["limits_nm"], dtype=float),
        "max_speed_deg_s": np.asarray(runtime["max_speed_deg_s"], dtype=float),
        "trim": np.asarray(overlay["trim"], dtype=float),
        "coriolis_scale": np.asarray(runtime.get("coriolis_scale", [0.0] * 7), dtype=float),
    }


def load_follower_profiles(
    arms: tuple[str, ...] = ("left", "right"),
    *,
    urdf: Path = HM_URDF,
    motors_file: Path = HM_MOTORS,
    pd_candidates: dict[str, Path] | None = None,
    tuning_candidates: dict[str, Path] | None = None,
) -> dict[str, dict[str, Any]]:
    pd_candidates = pd_candidates or HM_PD_CANDIDATES
    tuning_candidates = tuning_candidates or HM_TUNING_CANDIDATES
    profiles: dict[str, dict[str, Any]] = {}
    for arm in arms:
        model = load_arm(arm, urdf, motors_file)
        if model.mapping_model_sha256 != HM_MODEL_SHA256:
            raise ValueError("Follower 映射模型哈希不匹配")
        values = _load_tuning_candidate(tuning_candidates[arm], urdf, model.ids, arm=arm)
        pd = json.loads(pd_candidates[arm].read_text(encoding="utf-8"))
        if pd.get("arm") != arm or pd.get("schema_version") != 1 or pd.get("model_sha256") != HM_MODEL_SHA256:
            raise ValueError(f"Follower {arm} PD 候选与当前模型不匹配")
        arrays = {key: [] for key in ("kp", "kd", "torque_limit", "max_speed")}
        for motor in model.ids:
            row = pd["rows"][str(motor)]
            for key in arrays:
                v = float(row[key])
                if not math.isfinite(v) or not 0.0 <= v <= 999.0:
                    raise ValueError(f"{motor} 号 {key} 需为 0–999 的有限数")
                arrays[key].append(v)
        profiles[arm] = {
            "model": model,
            "values": values,
            "pd": {k: np.array(v, dtype=float) for k, v in arrays.items()},
        }
    return profiles


def load_gripper_specs(
    arms: tuple[str, ...],
    motors_file: Path = HM_MOTORS,
    *,
    interface_overrides: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    cfg = load_motors_config(motors_file)
    grippers_cfg = cfg.get("grippers") or {}
    id_map, _ = load_motor_specs(
        motors_file,
        include_grippers=True,
        interface_overrides=interface_overrides,
    )
    specs: dict[str, dict[str, Any]] = {}
    for side in arms:
        entry = grippers_cfg.get(side)
        if not isinstance(entry, dict) or "id" not in entry:
            continue
        gid = int(entry["id"])
        if gid not in id_map:
            continue
        specs[side] = {
            "id": gid,
            "sign": int(entry.get("sign", 1)),
            "offset_deg": float(entry.get("offset_deg", 0.0)),
            "t_limit": float(entry.get("t_limit", id_map[gid].t_limit)),
            "spec": id_map[gid],
        }
    return specs


def gripper_deg_to_width(raw_deg: float, g_spec: dict[str, Any], g_cfg: dict[str, Any], max_width_m: float) -> float:
    g_deg = float(g_spec["sign"]) * float(raw_deg) + float(g_spec["offset_deg"])
    full_open = float(g_cfg["full_open_deg"])
    return float(np.clip((g_deg / full_open) * float(max_width_m), 0.0, float(max_width_m)))


def gripper_width_to_deg(width_m: float, g_spec: dict[str, Any], g_cfg: dict[str, Any], max_width_m: float) -> float:
    full_open = float(g_cfg["full_open_deg"])
    g_deg = (float(np.clip(width_m, 0.0, float(max_width_m))) / float(max_width_m)) * full_open
    return (g_deg - float(g_spec["offset_deg"])) * float(g_spec["sign"])


def read_follower_state(
    bus,
    profiles: dict[str, dict[str, Any]],
    arms: tuple[str, ...],
    *,
    config: dict[str, Any],
    for_execution: bool = True,
    gripper_specs: dict[str, dict[str, Any]] | None = None,
    clock=time,
) -> dict[str, dict[str, Any]]:
    g_specs = gripper_specs or {}
    arm_ids = [i for side in arms for i in profiles[side]["model"].ids]
    g_ids = [g_specs[side]["id"] for side in arms if side in g_specs]
    all_ids = arm_ids + g_ids
    if hasattr(bus, "check_faults"):
        faults = bus.check_faults(all_ids)
        if faults:
            raise RuntimeError(f"Follower 驱动器故障: {faults}")
    snap = bus.snapshot(all_ids)
    now = clock.monotonic()
    timeout_s = float(config.get("feedback_timeout_s", 0.15))
    bad = [i for i in arm_ids if snap.get(i) is None or (now - snap[i][0]) > timeout_s]
    if bad:
        raise RuntimeError(f"Follower 反馈缺失/过期 ID {bad} ({timeout_s*1000:.0f} ms)")

    tol = float(config.get("joint_limit_tolerance_rad", 0.09))
    out: dict[str, dict[str, Any]] = {}
    for side in arms:
        model = profiles[side]["model"]
        values = np.array([snap[i][1:] for i in model.ids], dtype=float)
        if not np.isfinite(values).all():
            raise RuntimeError(f"Follower {side} 反馈包含非有限值")
        deg, rpm, torque = values.T
        q = model.motor_to_q(deg)
        dq = model.torque_from_motor(rpm * 2.0 * np.pi / 60.0)
        if for_execution:
            bad_lim = np.logical_or(q < model.lower - tol, q > model.upper + tol)
            if np.any(bad_lim):
                idx = int(np.flatnonzero(bad_lim)[0])
                raise RuntimeError(
                    f"Follower {side} J{idx+1} 角度 {np.rad2deg(q[idx]):.1f}° 超出限位"
                )
        arm_state: dict[str, Any] = {
            "q": q,
            "dq": dq,
            "torque": torque,
            "deg": deg,
        }
        if side in g_specs:
            gid = g_specs[side]["id"]
            gs = snap.get(gid)
            if gs is not None and (now - gs[0]) <= timeout_s:
                g_cfg = config["follower_grippers"][side]
                max_w = float(config["gripper_max_width_m"])
                arm_state["gripper_deg"] = float(gs[1])
                arm_state["gripper_width_m"] = gripper_deg_to_width(gs[1], g_specs[side], g_cfg, max_w)
                arm_state["gripper_online"] = True
            else:
                arm_state["gripper_online"] = False
        out[side] = arm_state
    return out


class FollowerArmController:
    """Layer 0 (MIT PD + MuJoCo gravity FF + SafetyGuardrail) + Layer 1 (Mink CBF) + Layer 1.5 (Residual PPO)."""

    def __init__(
        self,
        side: str,
        config: dict[str, Any],
        kinematics: ArmKinematics,
        profile: dict[str, Any],
        motor_specs: dict[int, Any],
        *,
        residual_policy=None,
        residual_scale: float = 0.0,
    ):
        if side not in ("left", "right"):
            raise ValueError(f"Unsupported arm side {side!r}")
        self.side = side
        self.config = config
        self.kinematics = kinematics
        self.profile = profile
        self.arm = profile["model"]
        self.ids = tuple(self.arm.ids)
        self.residual_policy = residual_policy
        self.residual_scale = float(np.clip(residual_scale, 0.0, 1.0))

        phase1 = load_phase1_config()
        self.period = 1.0 / float(config["rate_hz"])
        self.model = mujoco.MjModel.from_xml_path(str(HM_MUJOCO_XML[side]))
        default_comfort = (
            phase1["comfort_q"]
            if side == "right"
            else phase1.get("left_comfort_q", [-0.10, -0.50, -0.05, 0.90, 0.0, 0.04, 0.0])
        )
        self.comfort_q = np.asarray(default_comfort, dtype=float)
        hw_speed_limit = np.deg2rad(profile["values"]["max_speed_deg_s"])
        self.measured_speed_limit = 1.8 * hw_speed_limit
        self.velocity_limit = np.minimum(
            np.asarray(phase1["jerk_limiter"]["max_velocity"], dtype=float),
            hw_speed_limit,
        )

        ee_cfg = config.get("ee_ik", {})
        self.posture_cost = float(ee_cfg.get("posture_cost", 0.45))
        self.posture_gain = float(ee_cfg.get("posture_gain", 0.30))
        self.ik = MinkDifferentialIK(
            self.model,
            self.comfort_q,
            self.velocity_limit,
            orientation_cost=float(ee_cfg.get("orientation_cost", 0.8)),
            posture_cost=self.posture_cost,
            posture_gain=self.posture_gain,
            damping_cost=float(ee_cfg.get("damping_cost", 1.0)),
            lm_damping=float(ee_cfg.get("lm_damping", 0.08)),
            solver_damping=float(ee_cfg.get("solver_damping", 2e-2)),
            ee_gain=float(ee_cfg.get("ee_gain", 0.5)),
            enable_cbf_margin=True,
        )
        self.smoother = OneEuroSE3Smoother(
            self.period,
            min_cutoff_pos=float(ee_cfg.get("one_euro_min_cutoff_pos", 3.5)),
            beta_pos=float(ee_cfg.get("one_euro_beta_pos", 15.0)),
            min_cutoff_rot=float(ee_cfg.get("one_euro_min_cutoff_rot", 3.5)),
            beta_rot=float(ee_cfg.get("one_euro_beta_rot", 15.0)),
        )

        torque_limits = np.minimum.reduce([
            phase1["safety"]["torque_limits_nm"],
            profile["values"]["limits_nm"],
            profile["pd"]["torque_limit"],
            np.array([motor_specs[i].t_limit for i in self.ids]),
        ])
        slew_nm_s = float(np.clip(config.get("slew_nm_s", HM_STARTUP_SLEW_NM_S), 1.0, 200.0))
        self.guard = SafetyGuardrail(torque_limits, slew_nm_s, self.period)

        kp_scale = float(np.clip(config.get("kp_scale", 0.8), 0.0, 1.5))
        kd_scale = float(np.clip(config.get("kd_scale", 1.0), 0.0, 1.5))
        self.mit_kp = np.asarray(profile["pd"]["kp"], dtype=float) * kp_scale
        self.mit_kd = np.asarray(profile["pd"]["kd"], dtype=float) * kd_scale
        self.send_zero_dq = True

        self.data = mujoco.MjData(self.model)
        self.grav_torque = np.zeros(7, dtype=float)
        self.last_residual_delta_q = np.zeros(7, dtype=float)

    def set_residual_scale(self, scale: float) -> None:
        self.residual_scale = float(np.clip(scale, 0.0, 1.0))
        if self.residual_policy is not None and hasattr(self.residual_policy, "set_residual_scale"):
            self.residual_policy.set_residual_scale(self.residual_scale)

    def reset_reference(self, measured_q: np.ndarray) -> None:
        q_safe = np.clip(measured_q, self.ik.lower, self.ik.upper)
        position, rotation = self.ik.fk(q_safe)
        self.smoother.reset(position, rotation)
        self.last_residual_delta_q.fill(0.0)
        if self.residual_policy is not None and hasattr(self.residual_policy, "reset"):
            self.residual_policy.reset(self.side)

    def require_enabled(self, bus) -> None:
        statuses = bus.meta_snapshot(self.ids)
        inactive = [i for i in self.ids if statuses.get(i) is None or statuses[i][0] != ERROR_ENABLED]
        if inactive:
            details = ", ".join(f"{i}:{None if statuses.get(i) is None else statuses[i][0]}" for i in inactive)
            raise RuntimeError(f"Follower {self.side} 需要全部电机使能 ({details})")

    def ensure_enabled(self, bus, *, ids: tuple[int, ...] | None = None, clock=time, timeout_s: float = 1.5) -> None:
        target_ids = tuple(ids) if ids is not None else self.ids
        statuses = bus.meta_snapshot(target_ids)
        inactive = [i for i in target_ids if statuses.get(i) is None or statuses[i][0] != ERROR_ENABLED]
        if not inactive:
            return
        if hasattr(bus, "enable"):
            bus.enable(inactive)
            deadline = clock.monotonic() + float(timeout_s)
            while clock.monotonic() < deadline:
                if hasattr(bus, "poll_status"):
                    bus.poll_status(target_ids)
                clock.sleep(0.05)
                statuses = bus.meta_snapshot(target_ids)
                inactive = [i for i in target_ids if statuses.get(i) is None or statuses[i][0] != ERROR_ENABLED]
                if not inactive:
                    return
        statuses = bus.meta_snapshot(target_ids)
        still_inactive = [i for i in target_ids if statuses.get(i) is None or statuses[i][0] != ERROR_ENABLED]
        if still_inactive:
            raise RuntimeError(f"Follower {self.side} 电机使能超时: {still_inactive}")

    def check_feedback(self, state: dict[str, Any]) -> None:
        q, dq = state["q"], state["dq"]
        tol = float(self.config.get("joint_limit_tolerance_rad", 0.09))
        bad_low = q < (self.ik.lower - tol)
        bad_high = q > (self.ik.upper + tol)
        if np.any(bad_low | bad_high):
            idx = int(np.flatnonzero(bad_low | bad_high)[0])
            raise RuntimeError(
                f"Follower {self.side} J{idx+1}={np.rad2deg(q[idx]):+.1f}° 超出限位"
            )
        bad_vel = np.abs(dq) > self.measured_speed_limit
        if np.any(bad_vel):
            idx = int(np.flatnonzero(bad_vel)[0])
            raise RuntimeError(
                f"Follower {self.side} J{idx+1} 速度 {dq[idx]:+.2f} rad/s 超限"
            )

    def gravity_feedforward(self, q: np.ndarray, elapsed: float) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[:] = np.clip(q, self.ik.lower, self.ik.upper)
        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        mujoco.mj_fwdPosition(self.model, self.data)
        mujoco.mj_rne(self.model, self.data, 0, self.grav_torque)
        self.guard.max_delta = self.guard.slew_nm_s * min(self.period, max(1e-4, elapsed))
        return self.grav_torque.copy(), self.guard.apply(self.grav_torque)

    def _apply_residual_and_guard(
        self,
        state: dict[str, Any],
        q_ref: np.ndarray,
        dq_ref: np.ndarray,
        collision,
        elapsed: float,
        other_q: dict[str, np.ndarray] | None = None,
        check_tracking: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q = state["q"]
        self.last_residual_delta_q.fill(0.0)
        if self.residual_policy is not None and self.residual_scale > 0.0:
            res = self.residual_policy(self.side, state, q_ref, dq_ref) or {}
            if "delta_q" in res:
                delta_q = self.residual_scale * np.clip(np.asarray(res["delta_q"], dtype=float), -0.08, 0.08)
                q_next = np.clip(q_ref + delta_q, self.ik.lower, self.ik.upper)
                self.last_residual_delta_q = q_next - q_ref
                q_ref = q_next

        if not np.isfinite(q_ref).all():
            raise RuntimeError(f"Follower {self.side}: 目标关节角包含非有限值")
        if check_tracking:
            track_limit = max(1.2, float(self.config["max_tracking_error_rad"]))
            track_err = np.abs(q_ref - q)
            if np.max(track_err) > track_limit:
                idx = int(np.argmax(track_err))
                raise RuntimeError(
                    f"Follower {self.side} J{idx+1} 跟踪误差 {track_err[idx]:.3f} rad > {track_limit:.2f} rad"
                )
            q_cur_map = {self.side: q}
            q_ref_map = {self.side: q_ref}
            if other_q:
                q_cur_map.update(other_q)
                q_ref_map.update(other_q)
            collision.check_step(q_cur_map, q_ref_map)
        raw_ff, limited_ff = self.gravity_feedforward(q, elapsed)
        return q_ref, dq_ref, raw_ff, limited_ff

    def step_ik(
        self,
        state: dict[str, Any],
        target_world: np.ndarray,
        collision,
        elapsed: float,
        *,
        other_q: dict[str, np.ndarray] | None = None,
        check_tracking: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        position = target_world[:3, 3]
        rotation = target_world[:3, :3]
        p_smooth, _, r_smooth, _ = self.smoother.step(position, rotation)
        self.ik.posture_task.gain = float(self.config.get("ee_ik", {}).get("posture_gain", 0.30))
        q_ref, dq_ref = self.ik.step(p_smooth, r_smooth, self.period)

        q_ref, dq_ref, raw_ff, limited_ff = self._apply_residual_and_guard(
            state, q_ref, dq_ref, collision, elapsed, other_q=other_q, check_tracking=check_tracking
        )

        ref_pos, ref_rot = self.ik.fk()
        ik_pos_err = float(np.linalg.norm(p_smooth - ref_pos))
        ik_rot_err = float(np.linalg.norm(so3_log(r_smooth @ ref_rot.T)))
        max_pos_tol = max(0.25, float(self.config["max_ik_position_error_m"]))
        max_rot_tol = max(1.5, float(self.config["max_ik_rotation_error_rad"]))
        if check_tracking and (ik_pos_err > max_pos_tol or ik_rot_err > max_rot_tol):
            raise RuntimeError(
                f"Follower {self.side} IK 超差: pos={ik_pos_err*1000:.1f}mm, rot={np.rad2deg(ik_rot_err):.1f}deg"
            )
        return q_ref, dq_ref, raw_ff, limited_ff, ik_pos_err, ik_rot_err

    def step_joint(
        self,
        state: dict[str, Any],
        q_target: np.ndarray,
        dq_target: np.ndarray,
        collision,
        elapsed: float,
        *,
        other_q: dict[str, np.ndarray] | None = None,
        check_tracking: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_safe = np.clip(np.asarray(q_target, dtype=float).reshape(7), self.ik.lower, self.ik.upper)
        dq_safe = np.asarray(dq_target, dtype=float).reshape(7)
        return self._apply_residual_and_guard(
            state, q_safe, dq_safe, collision, elapsed, other_q=other_q, check_tracking=check_tracking
        )

    def hold(self, state: dict[str, Any], q_hold: np.ndarray, elapsed: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.last_residual_delta_q.fill(0.0)
        q_safe = np.clip(np.asarray(q_hold, dtype=float).reshape(7), self.ik.lower, self.ik.upper)
        raw_ff, limited_ff = self.gravity_feedforward(state["q"], elapsed)
        return q_safe, np.zeros(7, dtype=float), raw_ff, limited_ff

    def send(self, bus, q: np.ndarray, dq: np.ndarray, motor_torque: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
        positions = self.arm.q_to_motor(q)
        dq_cmd = np.zeros_like(dq) if self.send_zero_dq else dq
        speeds = self.arm.torque_to_motor(dq_cmd) * 60.0 / (2.0 * np.pi)
        for index, motor in enumerate(self.ids):
            (frame,) = impedance(
                motor,
                float(positions[index]),
                float(speeds[index]),
                float(motor_torque[index]),
                float(kp[index]),
                float(kd[index]),
                spec=bus.id_map[motor],
            )
            bus.send(frame)
