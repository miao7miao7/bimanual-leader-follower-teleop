"""Pure-NumPy 7-DoF OpenArm1 follower kinematics, segments, and SO(3) log."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET
import numpy as np

from .artifacts import HM_URDF
from .model import N, _axis_rot, _origin, _rpy


def so3_log(r: np.ndarray) -> np.ndarray:
    trace = float(np.trace(r))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_theta)
    if theta < 1e-8:
        return 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if math.pi - theta < 1e-5:
        diag = np.maximum(0.0, 0.5 * (np.diag(r) + 1.0))
        k = int(np.argmax(diag))
        axis = np.zeros(3)
        axis[k] = math.sqrt(diag[k])
        for i in range(3):
            if i != k:
                axis[i] = 0.25 * (r[i, k] + r[k, i]) / max(axis[k], 1e-12)
        norm = float(np.linalg.norm(axis))
        if norm > 1e-12:
            axis /= norm
        skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
        if np.dot(axis, skew) < 0.0:
            axis = -axis
        return theta * axis
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])


@dataclass
class ArmMount:
    mount: np.ndarray

    @classmethod
    def from_xyz_rpy(cls, xyz, rpy) -> "ArmMount":
        T = np.eye(4, dtype=float)
        T[:3, :3] = _rpy(*[float(x) for x in rpy])
        T[:3, 3] = np.asarray(xyz, dtype=float)
        return cls(mount=T)


class ArmKinematics:
    """Single-arm 7-DoF FK and link capsule segments for collision checking."""

    def __init__(self, side: str, urdf_path: str | Path | None = None, *, tool_translation_xyz=(0.0, 0.0, 0.0), joint_limit_tolerance_rad: float = 0.09):
        if side not in ("left", "right"):
            raise ValueError(f"Unknown arm side: {side}")
        self.side = side
        self.urdf_path = Path(urdf_path) if urdf_path is not None else HM_URDF
        self.joint_limit_tolerance_rad = float(joint_limit_tolerance_rad)

        root = ET.parse(self.urdf_path).getroot()
        joints = root.findall("joint")
        by_name = {j.get("name"): j for j in joints}
        by_child = {j.find("child").get("link"): j for j in joints}

        prefix = f"openarm_{side}_"
        # Compute base transform world -> openarm_<side>_link0
        t_mount = np.eye(4, dtype=float)
        cursor = f"{prefix}link0"
        mount_chain = []
        while cursor in by_child:
            j = by_child[cursor]
            mount_chain.append(j)
            cursor = j.find("parent").get("link")
        for j in reversed(mount_chain):
            t_mount = t_mount @ _origin(j.find("origin"))
        self.mount = t_mount

        self.joint_origin: list[np.ndarray] = []
        self.axis: list[np.ndarray] = []
        lower: list[float] = []
        upper: list[float] = []
        for k in range(1, N + 1):
            jname = f"{prefix}joint{k}"
            j = by_name[jname]
            self.joint_origin.append(_origin(j.find("origin")))
            ax = np.array([float(x) for x in j.find("axis").get("xyz").split()], dtype=float)
            self.axis.append(ax / np.linalg.norm(ax))
            lim = j.find("limit")
            lower.append(float(lim.get("lower")))
            upper.append(float(lim.get("upper")))

        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)

        link7_name = f"{prefix}link7"
        tcp_name = f"{prefix}hand_tcp"
        fixed_chain = []
        cursor = tcp_name
        while cursor != link7_name:
            j = by_child[cursor]
            fixed_chain.append(j)
            cursor = j.find("parent").get("link")
        t_ee = np.eye(4)
        for j in reversed(fixed_chain):
            t_ee = t_ee @ _origin(j.find("origin"))
        t_tool = np.eye(4)
        t_tool[:3, 3] = np.asarray(tool_translation_xyz, dtype=float)
        self.ee_offset = t_ee @ t_tool

    def validate(self, q) -> np.ndarray:
        arr = np.asarray(q, dtype=float)
        tol = self.joint_limit_tolerance_rad
        if (
            arr.shape != (N,)
            or not np.isfinite(arr).all()
            or np.any(arr < self.lower - tol)
            or np.any(arr > self.upper + tol)
        ):
            raise RuntimeError(f"{self.side}: joint state/target is outside YZ-HM URDF limits")
        return np.clip(arr, self.lower, self.upper)

    def _chain(self, q: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        t = np.eye(4)
        origins: list[np.ndarray] = []
        axes: list[np.ndarray] = []
        for k in range(N):
            t = t @ self.joint_origin[k]
            origins.append(t[:3, 3].copy())
            axes.append(t[:3, :3] @ self.axis[k])
            t_rot = np.eye(4)
            t_rot[:3, :3] = _axis_rot(self.axis[k], float(q[k]))
            t = t @ t_rot
        t_ee = t @ self.ee_offset
        return t_ee, origins, axes

    def fk(self, q) -> np.ndarray:
        """Local arm-base (link0) to hand_tcp 4x4 homogeneous transform."""
        q_arr = np.asarray(q, dtype=float).reshape(N)
        t_ee, _, _ = self._chain(q_arr)
        return t_ee

    def world_fk(self, q, mount: np.ndarray | None = None) -> np.ndarray:
        """World-frame hand_tcp 4x4 transform."""
        m = self.mount if mount is None else mount
        return m @ self.fk(q)

    def segments(self, q, mount: np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
        m = self.mount if mount is None else mount
        q_arr = np.asarray(q, dtype=float).reshape(N)
        t_ee, origins, _ = self._chain(q_arr)
        points = [np.zeros(3)] + origins + [t_ee[:3, 3]]
        world = [m[:3, :3] @ p + m[:3, 3] for p in points]
        return [(a, b) for a, b in zip(world, world[1:]) if float(np.linalg.norm(b - a)) > 0.005]
