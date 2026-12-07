"""Conservative capsule self/inter-arm collision guard."""
from __future__ import annotations

import numpy as np


def segment_distance(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    def point_distance(p: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
        v = y - x
        t = float(np.clip(np.dot(p - x, v) / max(float(np.dot(v, v)), 1e-15), 0.0, 1.0))
        return float(np.linalg.norm(p - x - t * v))

    candidates = [
        point_distance(a, c, d),
        point_distance(b, c, d),
        point_distance(c, a, b),
        point_distance(d, a, b),
    ]
    u, v, w = b - a, d - c, a - c
    aa = float(np.dot(u, u))
    bb = float(np.dot(u, v))
    cc = float(np.dot(v, v))
    dd = float(np.dot(u, w))
    ee = float(np.dot(v, w))
    determinant = aa * cc - bb * bb
    if determinant > 1e-15:
        s = (bb * ee - cc * dd) / determinant
        t = (aa * ee - bb * dd) / determinant
        if 0.0 <= s <= 1.0 and 0.0 <= t <= 1.0:
            candidates.append(float(np.linalg.norm(w + s * u - t * v)))
    return min(candidates)


class CollisionGuard:
    """Checks self-collision and inter-arm capsule clearance across active arms."""

    def __init__(self, config: dict, kinematics_by_side: dict):
        self.config = config
        self.kinematics = kinematics_by_side

    def check(self, joints: dict[str, np.ndarray]) -> None:
        cfg = self.config["collision"]
        segments = {
            side: self.kinematics[side].segments(joints[side])
            for side in joints
            if side in self.kinematics
        }
        radius = float(cfg["capsule_radius_m"])
        clearance = float(cfg["clearance_m"])
        threshold = 2.0 * radius + clearance

        for side, links in segments.items():
            for i, (a, b) in enumerate(links):
                for j in range(i + 2, len(links)):
                    if (i, j) == (len(links) - 3, len(links) - 1):
                        continue
                    if segment_distance(a, b, *links[j]) < threshold:
                        raise RuntimeError(f"{side}: 自碰撞风险（capsule clearance < {threshold:.3f} m）")

        if "right" in segments and "left" in segments:
            for a, b in segments["right"]:
                for c, d in segments["left"]:
                    if segment_distance(a, b, c, d) < threshold:
                        raise RuntimeError(f"双臂碰撞风险（capsule clearance < {threshold:.3f} m）")

    def check_step(self, previous: dict[str, np.ndarray], proposed: dict[str, np.ndarray]) -> None:
        for amount in (0.0, 0.5, 1.0):
            interp = {
                side: previous[side] + amount * (proposed[side] - previous[side])
                for side in previous
                if side in proposed
            }
            self.check(interp)
