"""SE(3) speed-adaptive One-Euro smoother."""
from __future__ import annotations

import math
import numpy as np

from .kinematics import so3_log


def so3_exp(rotvec: np.ndarray) -> np.ndarray:
    vec = np.asarray(rotvec, dtype=float).reshape(3)
    theta = float(np.linalg.norm(vec))
    if theta < 1e-10:
        skew = np.array([
            [0.0, -vec[2], vec[1]],
            [vec[2], 0.0, -vec[0]],
            [-vec[1], vec[0], 0.0],
        ])
        return np.eye(3, dtype=float) + skew + 0.5 * (skew @ skew)
    axis = vec / theta
    k = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    return np.eye(3, dtype=float) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


def _clamp_norm(vec: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm > limit and limit > 0.0:
        return vec * (limit / norm)
    return vec


def _one_euro_alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / dt)


class OneEuroSE3Smoother:
    """Speed-adaptive SE(3) One-Euro Filter for steady micro-jitter rejection & low lag."""

    def __init__(
        self,
        dt: float,
        min_cutoff_pos: float = 3.5,
        beta_pos: float = 15.0,
        min_cutoff_rot: float = 3.5,
        beta_rot: float = 15.0,
        d_cutoff: float = 1.5,
        max_cutoff: float = 15.0,
        max_pos_vel: float = 1.5,
        max_omega: float = 3.5,
    ) -> None:
        self.dt = float(dt)
        self.min_cutoff_pos = float(min_cutoff_pos)
        self.beta_pos = float(beta_pos)
        self.min_cutoff_rot = float(min_cutoff_rot)
        self.beta_rot = float(beta_rot)
        self.d_cutoff = float(d_cutoff)
        self.max_cutoff = float(max_cutoff)
        self.max_pos_vel = float(max_pos_vel)
        self.max_omega = float(max_omega)

        self.p_ref = np.zeros(3, dtype=float)
        self.p_prev = np.zeros(3, dtype=float)
        self.v_hat = np.zeros(3, dtype=float)
        self.r_ref = np.eye(3, dtype=float)
        self.r_prev = np.eye(3, dtype=float)
        self.w_hat = np.zeros(3, dtype=float)

    def reset(self, p0: np.ndarray, r0: np.ndarray) -> None:
        p0_arr = np.asarray(p0, dtype=float).reshape(3)
        r0_arr = np.asarray(r0, dtype=float).reshape(3, 3)
        self.p_ref = p0_arr.copy()
        self.p_prev = p0_arr.copy()
        self.v_hat.fill(0.0)
        self.r_ref = r0_arr.copy()
        self.r_prev = r0_arr.copy()
        self.w_hat.fill(0.0)

    def step(
        self,
        p_tgt: np.ndarray,
        r_tgt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p_des = np.asarray(p_tgt, dtype=float).reshape(3)
        r_des = np.asarray(r_tgt, dtype=float).reshape(3, 3)
        a_d = _one_euro_alpha(self.d_cutoff, self.dt)

        v_raw = _clamp_norm((p_des - self.p_prev) / self.dt, self.max_pos_vel)
        self.v_hat = a_d * v_raw + (1.0 - a_d) * self.v_hat
        fc_pos = min(self.max_cutoff, self.min_cutoff_pos + self.beta_pos * float(np.linalg.norm(self.v_hat)))
        a_p = _one_euro_alpha(fc_pos, self.dt)
        p_next = a_p * p_des + (1.0 - a_p) * self.p_ref
        v_ref = _clamp_norm((p_next - self.p_ref) / self.dt, self.max_pos_vel)
        p_next = self.p_ref + v_ref * self.dt

        w_raw = _clamp_norm(so3_log(r_des @ self.r_prev.T) / self.dt, self.max_omega)
        self.w_hat = a_d * w_raw + (1.0 - a_d) * self.w_hat
        fc_rot = min(self.max_cutoff, self.min_cutoff_rot + self.beta_rot * float(np.linalg.norm(self.w_hat)))
        a_r = _one_euro_alpha(fc_rot, self.dt)
        e_ori = so3_log(r_des @ self.r_ref.T)
        step_rot = _clamp_norm(a_r * e_ori, self.max_omega * self.dt)
        r_next = so3_exp(step_rot) @ self.r_ref
        omega_ref = step_rot / self.dt

        self.p_prev = p_des.copy()
        self.r_prev = r_des.copy()
        self.p_ref = p_next.copy()
        self.r_ref = r_next.copy()
        return p_next, v_ref, r_next, omega_ref
