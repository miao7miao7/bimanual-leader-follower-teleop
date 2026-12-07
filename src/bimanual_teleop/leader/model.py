"""MiniArm kinematics, FK, and gravity model linear in mass / first-moment parameters."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from .artifacts import FULL_URDF, IDENTIFIED_URDF, RIGHT_MOTORS

GRAVITY = np.array([0.0, 0.0, -9.81])
N = 7


def _vec(text, default="0 0 0"):
    return np.array([float(x) for x in (text if text is not None else default).split()])


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _origin(node):
    T = np.eye(4)
    if node is not None:
        T[:3, :3] = _rpy(*_vec(node.get("rpy")))
        T[:3, 3] = _vec(node.get("xyz"))
    return T


def _axis_rot(axis, angle):
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


@dataclass(frozen=True)
class Motor:
    id: int
    sign: int
    offset_deg: float


class ArmModel:
    """Serial chain world -> openarm_<arm>_link7 -> openarm_<arm>_hand_tcp, parsed from URDF."""

    def __init__(self, urdf_path, include_end_effector=True, arm="left", motors=None):
        ARM = f"openarm_{arm}"
        self.arm = arm
        self.urdf_path = Path(urdf_path)
        root = ET.parse(urdf_path).getroot()
        links = {l.get("name"): l for l in root.findall("link")}
        joints = root.findall("joint")
        by_child = {j.find("child").get("link"): j for j in joints}

        # Fixed transform world -> link0
        T = np.eye(4)
        chain = []
        name = f"{ARM}_link0"
        while name in by_child:
            j = by_child[name]
            chain.append(j)
            name = j.find("parent").get("link")
        for j in reversed(chain):
            T = T @ _origin(j.find("origin"))
        self.base = T

        self.joint_origin, self.axis, self.motors, self.lower, self.upper = [], [], [], [], []
        for k in range(1, N + 1):
            j = next(x for x in joints if x.get("name") == f"{ARM}_joint{k}")
            if j.get("type") != "revolute":
                raise ValueError(f"{j.get('name')} 不是转动关节")
            self.joint_origin.append(_origin(j.find("origin")))
            a = _vec(j.find("axis").get("xyz"))
            self.axis.append(a / np.linalg.norm(a))
            lim = j.find("limit")
            self.lower.append(float(lim.get("lower")))
            self.upper.append(float(lim.get("upper")))
            if motors is not None:
                d = motors[k - 1]
                self.motors.append(Motor(int(d["id"]), int(d["sign"]), float(d["offset_deg"])))
                continue
            m = j.find("openarm_motor")
            if m is None:
                raise ValueError(f"{j.get('name')} 缺少 <openarm_motor> 映射")
            self.motors.append(
                Motor(int(m.get("id")), int(m.get("feedback_sign")), float(m.get("feedback_offset_deg")))
            )
        self.lower, self.upper = np.array(self.lower), np.array(self.upper)

        # Fixed transform link7 -> hand_tcp (for FK)
        self.ee_offset = np.eye(4)
        tcp_name = f"{ARM}_hand_tcp"
        link7_name = f"{ARM}_link7"
        if tcp_name in by_child:
            ee_chain = []
            cur = tcp_name
            while cur != link7_name and cur in by_child:
                j = by_child[cur]
                ee_chain.append(j)
                cur = j.find("parent").get("link")
            if cur == link7_name:
                T_ee = np.eye(4)
                for j in reversed(ee_chain):
                    T_ee = T_ee @ _origin(j.find("origin"))
                self.ee_offset = T_ee

        phi = []
        for k in range(1, N + 1):
            m, h = self._link_moment(links[f"{ARM}_link{k}"], np.eye(4))
            if k == N and include_end_effector:
                for child_link, Tc in self._fixed_subtree(f"{ARM}_link7", joints, links):
                    mc, hc = self._link_moment(child_link, Tc)
                    m += mc
                    h += hc
            phi += [m, *h]
        self.prior = np.array(phi)
        self.ids = tuple(x.id for x in self.motors)

    @staticmethod
    def _link_moment(link, T):
        inertial = link.find("inertial")
        if inertial is None:
            return 0.0, np.zeros(3)
        m = float(inertial.find("mass").get("value"))
        c = (T @ _origin(inertial.find("origin")))[:3, 3]
        return m, m * c

    @staticmethod
    def _fixed_subtree(parent, joints, links):
        out, stack = [], [(parent, np.eye(4))]
        while stack:
            name, T = stack.pop()
            for j in joints:
                if j.find("parent").get("link") != name or j.get("type") not in ("fixed", "prismatic"):
                    continue
                child = j.find("child").get("link")
                Tc = T @ _origin(j.find("origin"))
                out.append((links[child], Tc))
                stack.append((child, Tc))
        return out

    # ---- angle mapping -------------------------------------------------
    def motor_to_q(self, motor_deg):
        d = np.asarray(motor_deg, float)
        return np.deg2rad(
            np.array([m.sign for m in self.motors]) * d + np.array([m.offset_deg for m in self.motors])
        )

    def q_to_motor(self, q):
        return (np.rad2deg(q) - np.array([m.offset_deg for m in self.motors])) * np.array(
            [m.sign for m in self.motors]
        )

    def torque_to_motor(self, tau):
        return np.asarray(tau) * np.array([m.sign for m in self.motors])

    def torque_from_motor(self, tau_motor):
        return np.asarray(tau_motor) * np.array([m.sign for m in self.motors])

    # ---- kinematics / gravity -----------------------------------------
    def frames(self, q):
        """World pose of each link frame and world joint axes/points."""
        T = self.base.copy()
        R, o, z, p = [], [], [], []
        for k in range(N):
            T = T @ self.joint_origin[k]
            z.append(T[:3, :3] @ self.axis[k])
            p.append(T[:3, 3].copy())
            Tr = np.eye(4)
            Tr[:3, :3] = _axis_rot(self.axis[k], q[k])
            T = T @ Tr
            R.append(T[:3, :3].copy())
            o.append(T[:3, 3].copy())
        return R, o, z, p

    def fk(self, q) -> np.ndarray:
        """World 4x4 homogeneous transform of the leader hand_tcp."""
        q_arr = np.asarray(q, dtype=float).reshape(N)
        T = self.base.copy()
        for k in range(N):
            T = T @ self.joint_origin[k]
            Tr = np.eye(4)
            Tr[:3, :3] = _axis_rot(self.axis[k], float(q_arr[k]))
            T = T @ Tr
        return T @ self.ee_offset

    def regressor(self, q, gravity=GRAVITY):
        R, o, z, p = self.frames(q)
        Y = np.zeros((N, 4 * N))
        for j in range(N):
            gz = np.cross(gravity, z[j])
            for i in range(j, N):
                Y[j, 4 * i] = -z[j] @ np.cross(o[i] - p[j], gravity)
                Y[j, 4 * i + 1 : 4 * i + 4] = -R[i].T @ gz
        return Y

    def gravity(self, q, phi=None):
        return self.regressor(q) @ (self.prior if phi is None else phi)


def load_arm(arm: str = "left", urdf=None, motors_file=None) -> ArmModel:
    urdf = Path(urdf) if urdf is not None else (IDENTIFIED_URDF if arm == "left" else FULL_URDF)
    if arm == "left":
        return ArmModel(urdf, arm="left")
    d = json.loads(Path(motors_file or RIGHT_MOTORS).read_text(encoding="utf-8"))
    m = ArmModel(urdf, arm="right", motors=d["motors"])
    m.mapping_validated = bool(d.get("validated"))
    return m
