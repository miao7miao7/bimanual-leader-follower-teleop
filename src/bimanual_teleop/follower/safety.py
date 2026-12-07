"""Downstream torque saturation and slew-rate safety guardrail."""
from __future__ import annotations

import numpy as np


class SafetyGuardrail:
    """Strictly downstream torque limiter and slew-rate guard."""

    def __init__(self, torque_limits_nm: np.ndarray, slew_nm_s: float, dt: float) -> None:
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if slew_nm_s <= 0.0:
            raise ValueError("slew_nm_s must be positive")
        self.limits = np.asarray(torque_limits_nm, dtype=float).copy()
        self.slew_nm_s = float(slew_nm_s)
        self.dt = float(dt)
        self.max_delta = self.slew_nm_s * self.dt
        self.prev_tau = np.zeros_like(self.limits, dtype=float)
        self.saturation_count = 0
        self.slew_clip_count = 0

    def reset(self, tau_init: np.ndarray | None = None) -> None:
        if tau_init is None:
            self.prev_tau = np.zeros_like(self.limits, dtype=float)
        else:
            self.prev_tau = np.clip(np.asarray(tau_init, dtype=float).copy(), -self.limits, self.limits)
        self.saturation_count = 0
        self.slew_clip_count = 0

    def apply(self, tau_cmd: np.ndarray) -> np.ndarray:
        raw = np.asarray(tau_cmd, dtype=float)
        if not np.isfinite(raw).all():
            raise RuntimeError("Non-finite torque command rejected by SafetyGuardrail")
        clipped_mag = np.clip(raw, -self.limits, self.limits)
        if np.any(clipped_mag != raw):
            self.saturation_count += 1
        slewed = np.clip(clipped_mag, self.prev_tau - self.max_delta, self.prev_tau + self.max_delta)
        if np.any(slewed != clipped_mag):
            self.slew_clip_count += 1
        out = np.clip(slewed, -self.limits, self.limits)
        self.prev_tau = out.copy()
        return out
