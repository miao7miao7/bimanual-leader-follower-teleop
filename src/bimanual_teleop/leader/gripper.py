"""DrEmpower leader gripper angle reader and normalization."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class GripperCalibration:
    motor_id: int
    sign: int = 1
    open_deg: float = 60.0
    close_deg: float = 0.0


class LeaderGripperReader:
    """Reads DrEmpower gripper motor feedback and normalizes opening to [0.0, 1.0]."""

    def __init__(self, configs: dict[str, dict]):
        self.grippers: dict[str, GripperCalibration] = {}
        for side, cfg in configs.items():
            if side in ("left", "right") and isinstance(cfg, dict) and "id" in cfg:
                self.grippers[side] = GripperCalibration(
                    motor_id=int(cfg["id"]),
                    sign=int(cfg.get("sign", 1)),
                    open_deg=float(cfg.get("open_deg", 60.0)),
                    close_deg=float(cfg.get("close_deg", 0.0)),
                )

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(g.motor_id for g in self.grippers.values())

    def decode(self, side: str, raw_snap: tuple | None, now: float, stale_s: float = 0.25) -> dict:
        g = self.grippers.get(side)
        if g is None or raw_snap is None or (now - raw_snap[0]) > stale_s:
            return {"online": False, "deg": None, "norm": None}
        signed_deg = float(g.sign) * float(raw_snap[1])
        span = g.open_deg - g.close_deg
        if abs(span) < 1e-3:
            norm = 0.0
        else:
            norm = float(np.clip((signed_deg - g.close_deg) / span, 0.0, 1.0))
        return {"online": True, "deg": signed_deg, "raw_deg": float(raw_snap[1]), "norm": norm}
