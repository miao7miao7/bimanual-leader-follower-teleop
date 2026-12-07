"""Dual mapping modes (End-Effector SE(3) + Joint-Space) and Gripper mapper."""
from __future__ import annotations

from typing import Any

import numpy as np

from bimanual_teleop.follower.controller import QuinticAlignment, gripper_width_to_deg


def clamp_workspace(p: np.ndarray, bounds: dict[str, Any] | None) -> np.ndarray:
    """Clamp 3D target point inside axis-aligned box and spherical shell around shoulder_pos."""
    out = np.asarray(p, dtype=float).reshape(3).copy()
    if not bounds:
        return out
    has_box = "box_min" in bounds and "box_max" in bounds
    has_sphere = "shoulder_pos" in bounds and ("r_min" in bounds or "r_max" in bounds)
    if has_box:
        box_min = np.asarray(bounds["box_min"], dtype=float).reshape(3)
        box_max = np.asarray(bounds["box_max"], dtype=float).reshape(3)
    if has_sphere:
        shoulder = np.asarray(bounds["shoulder_pos"], dtype=float).reshape(3)
        r_min = float(bounds.get("r_min", 0.0))
        r_max = float(bounds.get("r_max", float("inf")))

    # Alternating projection handles boxes that exclude or graze shoulder_pos.
    iters = 128 if (has_box and has_sphere) else 1
    for _ in range(iters):
        if has_box:
            out = np.clip(out, box_min, box_max)
        if has_sphere:
            diff = out - shoulder
            dist = float(np.linalg.norm(diff))
            if dist < 1e-9:
                if r_min > 0.0:
                    fallback = np.array([1.0, 0.0, 0.0], dtype=float)
                    if has_box and shoulder[0] + r_min > box_max[0]:
                        center_dir = 0.5 * (box_min + box_max) - shoulder
                        c_norm = float(np.linalg.norm(center_dir))
                        if c_norm > 1e-9:
                            fallback = center_dir / c_norm
                    out = shoulder + fallback * r_min
            elif dist < r_min:
                out = shoulder + diff * (r_min / dist)
            elif dist > r_max:
                out = shoulder + diff * (r_max / dist)
        if has_box and has_sphere:
            in_box = bool(np.all(out >= box_min - 1e-12) and np.all(out <= box_max + 1e-12))
            d = float(np.linalg.norm(out - shoulder))
            in_sphere = (r_min - 1e-12) <= d <= (r_max + 1e-12)
            if in_box and in_sphere:
                break
    if has_box:
        out = np.clip(out, box_min, box_max)
    return out


class EndEffectorIKMapper:
    """Relative SE(3) teleoperation mapper from leader FK pose to follower world TCP pose."""

    def __init__(
        self,
        position_scale: float = 1.4,
        leader_to_follower_rot=None,
        fixed_anchor: bool = False,
        workspace_bounds: dict[str, Any] | None = None,
    ):
        self.position_scale = float(position_scale)
        self.r_align = (
            np.eye(3, dtype=float)
            if leader_to_follower_rot is None
            else np.asarray(leader_to_follower_rot, dtype=float).reshape(3, 3)
        )
        self.fixed_anchor = bool(fixed_anchor)
        self.workspace_bounds = workspace_bounds
        self._fixed_anchors: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._p_l0: np.ndarray | None = None
        self._r_l0: np.ndarray | None = None
        self._p_f0: np.ndarray | None = None
        self._r_f0: np.ndarray | None = None

    @property
    def engaged(self) -> bool:
        return self._p_l0 is not None and self._p_f0 is not None

    def set_fixed_anchors(self, T_L_ref: np.ndarray, T_F_ref: np.ndarray) -> None:
        T_L0 = np.asarray(T_L_ref, dtype=float).reshape(4, 4)
        T_F0 = np.asarray(T_F_ref, dtype=float).reshape(4, 4)
        anchors = (
            T_L0[:3, 3].copy(),
            T_L0[:3, :3].copy(),
            T_F0[:3, 3].copy(),
            T_F0[:3, :3].copy(),
        )
        self._fixed_anchors = anchors
        self._p_l0, self._r_l0, self._p_f0, self._r_f0 = (a.copy() for a in anchors)

    def reset(self) -> None:
        self._p_l0 = None
        self._r_l0 = None
        self._p_f0 = None
        self._r_f0 = None

    def engage(
        self,
        leader_pose: np.ndarray | None = None,
        follower_pose: np.ndarray | None = None,
    ) -> None:
        if self.fixed_anchor and self._fixed_anchors is not None:
            self._p_l0, self._r_l0, self._p_f0, self._r_f0 = (a.copy() for a in self._fixed_anchors)
            return
        if leader_pose is None or follower_pose is None:
            raise ValueError("固定锚点未设置时，engage 必须传入 leader_pose 和 follower_pose")
        T_L0 = np.asarray(leader_pose, dtype=float).reshape(4, 4)
        T_F0 = np.asarray(follower_pose, dtype=float).reshape(4, 4)
        self._p_l0 = T_L0[:3, 3].copy()
        self._r_l0 = T_L0[:3, :3].copy()
        self._p_f0 = T_F0[:3, 3].copy()
        self._r_f0 = T_F0[:3, :3].copy()

    def map(self, leader_pose: np.ndarray) -> np.ndarray:
        if not self.engaged:
            raise RuntimeError("EndEffectorIKMapper 尚未离合对齐 (engage)")
        T_L = np.asarray(leader_pose, dtype=float).reshape(4, 4)
        dp_L = T_L[:3, 3] - self._p_l0
        dR_L = T_L[:3, :3] @ self._r_l0.T
        p_target = self._p_f0 + self.position_scale * (self.r_align @ dp_L)
        if self.workspace_bounds is not None:
            p_target = clamp_workspace(p_target, self.workspace_bounds)
        R_delta_F = self.r_align @ dR_L @ self.r_align.T
        R_target = R_delta_F @ self._r_f0

        # Re-orthogonalize rotation via SVD to prevent numerical drift
        u, _, vt = np.linalg.svd(R_target)
        R_target = u @ vt
        if np.linalg.det(R_target) < 0:
            u[:, -1] *= -1.0
            R_target = u @ vt

        T_out = np.eye(4, dtype=float)
        T_out[:3, :3] = R_target
        T_out[:3, 3] = p_target
        return T_out


class JointSpaceMapper:
    """Direct joint-to-joint mapper with sign/offset/scale, HM limit clamping, and quintic clutch align."""

    def __init__(
        self,
        signs,
        offset_deg,
        scale,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        limit_margin_rad: float = 0.03,
        align_duration_s: float = 2.0,
        max_joint_speed_rad_s: float = 1.0,
    ):
        self.signs = np.asarray(signs, dtype=float).reshape(7)
        self.offset_rad = np.deg2rad(np.asarray(offset_deg, dtype=float).reshape(7))
        self.scale = np.asarray(scale, dtype=float).reshape(7)
        self.lower = np.asarray(lower, dtype=float).reshape(7)
        self.upper = np.asarray(upper, dtype=float).reshape(7)
        margin = float(max(0.0, limit_margin_rad))
        self.safe_lower = np.minimum(self.lower + margin, self.upper)
        self.safe_upper = np.maximum(self.upper - margin, self.lower)
        self.align_duration_s = float(align_duration_s)
        self.max_joint_speed_rad_s = float(max_joint_speed_rad_s)

        self._alignment: QuinticAlignment | None = None
        self._align_elapsed: float = 0.0
        self._last_q: np.ndarray | None = None

    def reset(self) -> None:
        self._alignment = None
        self._align_elapsed = 0.0
        self._last_q = None

    def map_raw(self, leader_q: np.ndarray) -> np.ndarray:
        q_l = np.asarray(leader_q, dtype=float).reshape(7)
        q_raw = self.signs * (self.scale * q_l) + self.offset_rad
        return np.clip(q_raw, self.safe_lower, self.safe_upper)

    def engage(self, leader_q: np.ndarray, follower_q: np.ndarray) -> None:
        q_goal = self.map_raw(leader_q)
        q_cur = np.clip(np.asarray(follower_q, dtype=float).reshape(7), self.lower, self.upper)
        self._alignment = QuinticAlignment(q_cur, q_goal, duration_s=self.align_duration_s)
        self._align_elapsed = 0.0
        self._last_q = q_cur.copy()

    def step(self, leader_q: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, bool]:
        dt = max(1e-4, float(dt))
        q_raw = self.map_raw(leader_q)
        if self._alignment is not None:
            self._align_elapsed += dt
            q_align, dq_align = self._alignment.sample(self._align_elapsed)
            if self._alignment.finished(self._align_elapsed):
                self._alignment = None
            self._last_q = q_align.copy()
            return q_align, dq_align, self._alignment is not None

        if self._last_q is None:
            self._last_q = q_raw.copy()
            return q_raw, np.zeros(7, dtype=float), False

        max_step = self.max_joint_speed_rad_s * dt
        delta = np.clip(q_raw - self._last_q, -max_step, max_step)
        q_cmd = np.clip(self._last_q + delta, self.safe_lower, self.safe_upper)
        dq_cmd = (q_cmd - self._last_q) / dt
        self._last_q = q_cmd.copy()
        return q_cmd, dq_cmd, False


class GripperMapper:
    """Rate-limited mapper from normalized leader gripper [0, 1] to follower jaw width & motor deg."""

    def __init__(self, max_width_m: float = 0.088, speed_m_s: float = 0.3):
        self.max_width_m = float(max_width_m)
        self.speed_m_s = float(speed_m_s)
        self.width_m: float | None = None

    def reset(self, current_width_m: float | None = None) -> None:
        self.width_m = (
            float(np.clip(current_width_m, 0.0, self.max_width_m))
            if current_width_m is not None
            else None
        )

    def step(
        self,
        leader_norm: float | None,
        dt: float,
        g_spec: dict,
        g_cfg: dict,
    ) -> tuple[float, float]:
        if self.width_m is None:
            self.width_m = self.max_width_m * (0.5 if leader_norm is None else float(np.clip(leader_norm, 0.0, 1.0)))
        if leader_norm is not None:
            target_w = float(np.clip(leader_norm, 0.0, 1.0)) * self.max_width_m
            max_dw = self.speed_m_s * max(1e-4, float(dt))
            self.width_m = float(np.clip(target_w, self.width_m - max_dw, self.width_m + max_dw))
        target_deg = gripper_width_to_deg(self.width_m, g_spec, g_cfg, self.max_width_m)
        return self.width_m, target_deg
