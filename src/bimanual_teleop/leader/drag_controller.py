"""Leader zero-force drag control law (direct torque mode) with safety supervision."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from .residual import Residual


@dataclass
class Config:
    gravity_scale: float = 1.0
    use_bias: bool = True
    limits_nm: tuple = (2.5, 2.5, 1.2, 2.0, 1.0, 1.0, 1.0)
    slew_nm_s: float = 8.0
    start_s: float = 2.0
    fade_s: float = 1.5
    max_speed_deg_s: float = 180.0
    wrist_max_speed_deg_s: float = 240.0
    coverage_ramp_deg: float = 15.0
    min_coverage_scale: float = 0.95
    wall_margin_deg: float = 0.0
    wall_k_nm_deg: float = 0.01
    speed_filter_hz: float = 20.0


@dataclass
class Params:
    ids: tuple
    phi: np.ndarray
    Fc: np.ndarray
    Fv: np.ndarray
    bias: np.ndarray
    coverage_motor_deg: dict
    residual: object = None

    @classmethod
    def from_json(cls, d):
        f = d["friction"]
        return cls(
            tuple(d["ids"]),
            np.array(d["phi"]),
            np.array(f["Fc"]),
            np.array(f["Fv"]),
            np.array(f["bias"]),
            {int(k): tuple(v) for k, v in d["coverage_motor_deg"].items()},
            Residual(d["residual"]) if d.get("residual") else None,
        )


@dataclass
class Output:
    tau_motor: np.ndarray
    state: str
    terms: dict = field(default_factory=dict)


class DragController:
    def __init__(self, model, params: Params, config: Config | None = None):
        config = Config() if config is None else config
        if tuple(params.ids) != tuple(model.ids):
            raise ValueError("参数与模型电机顺序不一致")
        self.m, self.p, self.c = model, params, config
        self.limits = np.asarray(config.limits_nm, float)
        wrist = np.arange(len(model.ids)) >= 4
        self.vmax = np.where(wrist, config.wrist_max_speed_deg_s, config.max_speed_deg_s)
        n = len(model.ids)
        self.friction_fc = params.Fc.copy()
        self.friction_fv = params.Fv.copy()
        self.gravity_gain = np.full(n, config.gravity_scale)
        self.mode = "identified"
        self.execution_mode = "direct"
        self.kp = np.zeros(n)
        self.kd = np.zeros(n)
        self.manual_trim = np.zeros(n)
        self.physical_phi = model.prior.copy()
        self.prev = np.zeros(n)
        self.v = np.zeros(n)
        self.t0 = self.t_last = None
        self.fade_t0 = None
        self.fade_from = 1.0
        self.reason = None
        lo = np.array([model.q_to_motor(model.lower)])[0]
        hi = np.array([model.q_to_motor(model.upper)])[0]
        self.lim_lo, self.lim_hi = np.minimum(lo, hi), np.maximum(lo, hi)

    def stop(self, t: float, reason: str) -> None:
        if self.fade_t0 is None:
            self.fade_t0, self.reason = t, reason
            self.fade_from = self._ramp(t)

    @property
    def stopping(self) -> bool:
        return self.fade_t0 is not None

    def finished(self, t: float) -> bool:
        return (
            self.stopping
            and t - self.fade_t0 >= self.c.fade_s
            and not np.any(np.abs(self.prev) > 1e-3)
        )

    def _ramp(self, t: float) -> float:
        up = min(1.0, (t - self.t0) / self.c.start_s) if self.c.start_s > 0 else 1.0
        if self.fade_t0 is None:
            return up
        return min(up, self.fade_from * max(0.0, 1.0 - (t - self.fade_t0) / self.c.fade_s))

    def coverage_scale(self, motor_deg) -> float:
        out = 0.0
        for i, mid in enumerate(self.m.ids):
            lo, hi = self.p.coverage_motor_deg[mid]
            out = max(out, lo - motor_deg[i], motor_deg[i] - hi)
        if out <= 0.0:
            return 1.0
        return max(
            self.c.min_coverage_scale,
            1.0 - (1.0 - self.c.min_coverage_scale) * out / self.c.coverage_ramp_deg,
        )

    def wall(self, motor_deg, v_motor_deg_s):
        c = self.c
        pen_lo = (self.lim_lo + c.wall_margin_deg) - motor_deg
        pen_hi = motor_deg - (self.lim_hi - c.wall_margin_deg)
        tau = np.where(pen_lo > 0, c.wall_k_nm_deg * pen_lo, 0.0) - np.where(
            pen_hi > 0, c.wall_k_nm_deg * pen_hi, 0.0
        )
        damp = 0.005 * v_motor_deg_s
        tau -= np.where((pen_lo > 0) & (v_motor_deg_s < 0), damp, 0.0) + np.where(
            (pen_hi > 0) & (v_motor_deg_s > 0), damp, 0.0
        )
        return tau

    def friction(self, v):
        return self.friction_fc * np.sign(v) + self.friction_fv * v

    def step(self, t: float, motor_deg, speed_rpm) -> Output:
        c = self.c
        motor_deg = np.asarray(motor_deg, float)
        if self.t0 is None:
            self.t0 = self.t_last = t
        dt = max(1e-4, t - self.t_last)
        self.t_last = t
        v_raw = self.m.torque_from_motor(np.asarray(speed_rpm, float) * 2.0 * math.pi / 60.0)
        a = 1.0 - math.exp(-2.0 * math.pi * c.speed_filter_hz * dt)
        self.v += a * (v_raw - self.v)
        v_deg = np.rad2deg(np.abs(self.v))
        if not self.stopping and np.any(v_deg > self.vmax):
            j = int(np.argmax(v_deg / self.vmax))
            self.stop(t, f"{self.m.ids[j]} 号速度 {v_deg[j]:.0f}°/s 超过 {self.vmax[j]:g}°/s")
        q = self.m.motor_to_q(motor_deg)
        cs = self.coverage_scale(motor_deg)
        if self.mode == "identified":
            g = self.m.regressor(q) @ self.p.phi + (self.p.bias if c.use_bias else 0.0)
            if self.p.residual is not None:
                g = g + self.p.residual(q)
        else:
            g = self.m.gravity(q, self.physical_phi)
        fr = self.friction(self.v)
        wall = self.m.torque_from_motor(
            self.wall(motor_deg, self.m.torque_to_motor(np.rad2deg(self.v)))
        )
        s = self._ramp(t)
        trim = self.manual_trim if self.mode == "physical" else np.zeros_like(g)
        target = s * (cs * self.gravity_gain * g + fr + wall + trim)
        target_motor_raw = self.m.torque_to_motor(target)
        limit_active = np.abs(target_motor_raw) > self.limits
        target_motor = np.clip(target_motor_raw, -self.limits, self.limits)
        slew = (
            c.slew_nm_s
            if not self.stopping
            else max(c.slew_nm_s, float(np.max(np.abs(self.prev))) / c.fade_s * 2.0)
        )
        step = slew * min(dt, 0.05)
        cmd = np.clip(target_motor, self.prev - step, self.prev + step)
        cmd = np.clip(cmd, -self.limits, self.limits)
        self.prev = cmd
        state = "stopping" if self.stopping else ("starting" if s < 1.0 else "running")
        return Output(
            cmd,
            state,
            {
                "gravity": g,
                "friction": fr,
                "wall": wall,
                "coverage_scale": cs,
                "ramp": s,
                "speed_deg_s": np.rad2deg(self.v),
                "limit_active": limit_active,
                "limit_nm": self.limits.copy(),
            },
        )
