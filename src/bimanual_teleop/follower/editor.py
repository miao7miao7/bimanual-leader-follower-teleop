"""Editable URDF inertial overlay and gravity phi conversion for follower."""
from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np

from .model import ArmModel


def editable_link_inertials(urdf, arm: str = "left"):
    root = ET.parse(urdf).getroot()
    names = [f"openarm_{arm}_link{k}" for k in range(1, 8)] + [
        f"openarm_{arm}_hand",
        f"openarm_{arm}_left_finger",
        f"openarm_{arm}_right_finger",
    ]
    out = []
    for name in names:
        inert = root.find(f"link[@name='{name}']/inertial")
        if inert is None:
            raise ValueError(f"{name} 缺少惯性参数")
        origin = inert.find("origin")
        out.append({
            "link": name,
            "mass": float(inert.find("mass").get("value")),
            "com": [float(x) for x in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0],
        })
    return out


def collapse_end_effector(urdf, mass, com, arm: str = "left"):
    mass = np.asarray(mass, float)
    com = np.asarray(com, float)
    if mass.shape == (7,) and com.shape == (7, 3):
        return mass.copy(), com.copy()
    if mass.shape != (10,) or com.shape != (10, 3):
        raise ValueError("末端参数必须是 7 项（link1..link6+末端整体）或旧版 10 项")
    root = ET.parse(urdf).getroot()
    links = {x.get("name"): x for x in root.findall("link")}
    subtree = ArmModel._fixed_subtree(f"openarm_{arm}_link7", root.findall("joint"), links)
    transforms = {link.get("name"): T for link, T in subtree}
    total = mass[6]
    moment = mass[6] * com[6]
    for i, name in enumerate((f"openarm_{arm}_hand", f"openarm_{arm}_left_finger", f"openarm_{arm}_right_finger"), 7):
        T = transforms[name]
        pos = T[:3, :3] @ com[i] + T[:3, 3]
        total += mass[i]
        moment += mass[i] * pos
    out_m = np.r_[mass[:6], total]
    out_c = np.vstack([com[:6], moment / max(total, 1e-12)])
    return out_m, out_c


def aggregate_physical_phi(urdf, mass, com, arm: str = "left"):
    mass, com = collapse_end_effector(urdf, mass, com, arm=arm)
    return np.column_stack((mass, mass[:, None] * com)).reshape(-1)
