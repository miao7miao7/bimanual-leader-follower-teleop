"""Validation and conversion of leader zero-drag candidate parameters."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .editor import aggregate_physical_phi, collapse_end_effector, editable_link_inertials


def validate_request(request, base_urdf, arm: str = "left"):
    required = {
        "mode",
        "gravity_scale",
        "friction_fc",
        "friction_fv",
        "limits_nm",
        "max_speed_deg_s",
        "mass",
        "com",
        "trim",
    }
    if not required.issubset(request):
        raise ValueError("调参字段不完整或包含未知字段")
    if request["mode"] not in ("identified", "physical"):
        raise ValueError("未知模型模式")
    bounds = {
        "gravity_scale": (0.0, 4.0),
        "friction_fc": (0.0, 1.0),
        "friction_fv": (0.0, 2.0),
        "limits_nm": (0.01, 3.0),
        "max_speed_deg_s": (1.0, 360.0),
        "trim": (-1.5, 1.5),
    }
    result = {}
    for name, (lo, hi) in bounds.items():
        values = np.asarray(request[name], dtype=float)
        if values.shape != (7,) or not np.all(np.isfinite(values)) or np.any(values < lo) or np.any(values > hi):
            raise ValueError(f"{name} 必须是范围 {lo}–{hi} 内的 7 个有限值")
        result[name] = values.copy()
    mass = np.asarray(request["mass"], dtype=float)
    com = np.asarray(request["com"], dtype=float)
    if mass.shape == (10,) and com.shape == (10, 3):
        mass, com = collapse_end_effector(base_urdf, mass, com, arm=arm)
        request["mass"], request["com"] = mass.tolist(), com.tolist()
    if mass.shape not in ((7,), (10,)) or not np.isfinite(mass).all() or np.any(mass < 0.001) or np.any(mass > 10.0):
        raise ValueError("质量必须是范围 0.001–10 kg 内的 7 组或旧版 10 组有限值")
    result["mass"] = mass.copy()
    if com.shape not in ((7, 3), (10, 3)) or not np.all(np.isfinite(com)) or np.any(np.abs(com) > 1.0):
        raise ValueError("质心必须是 7 组或旧版 10 组有限的 XYZ 坐标（单位 m）")
    result["physical_phi"] = aggregate_physical_phi(base_urdf, mass, com, arm=arm)
    result["mode"] = request["mode"]
    result["execution_mode"] = request.get("execution_mode", "direct")
    if result["execution_mode"] not in ("direct", "impedance"):
        raise ValueError("未知执行模式")
    for key in ("kp", "kd"):
        a = np.asarray(request.get(key, [0.0] * 7), float)
        if a.shape != (7,) or not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 20):
            raise ValueError(f"{key} 必须是 0–20 的 7 个值")
        result[key] = a.copy()
    return result


def load_candidate(path, base_urdf, ids, arm: str = "left"):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 2 or data.get("ids") != list(ids):
        raise ValueError("候选配置版本或电机顺序不匹配")
    runtime, overlay = data["runtime"], data["urdf_overlay"]
    request = {
        key: runtime[key]
        for key in ("gravity_scale", "friction_fc", "friction_fv", "limits_nm", "max_speed_deg_s")
    }
    request.update({
        "execution_mode": runtime.get("execution_mode", "direct"),
        "kp": runtime.get("kp", [0.0] * 7),
        "kd": runtime.get("kd", [0.0] * 7),
    })
    request.update({key: overlay[key] for key in ("mode", "mass", "com", "trim")})
    layout = overlay.get("layout", "")
    if len(request["mass"]) == 10 and len(request["com"]) == 10:
        request["mass"], request["com"] = [
            x.tolist() for x in collapse_end_effector(base_urdf, request["mass"], request["com"], arm=arm)
        ]
    elif len(request["mass"]) == 7 and len(request["com"]) == 7 and layout != "collapsed_end_effector":
        tail = editable_link_inertials(base_urdf, arm=arm)[7:]
        old_m = list(request["mass"]) + [x["mass"] for x in tail]
        old_c = list(request["com"]) + [x["com"] for x in tail]
        request["mass"], request["com"] = [
            x.tolist() for x in collapse_end_effector(base_urdf, old_m, old_c, arm=arm)
        ]
    if len(request["mass"]) != 7 or len(request["com"]) != 7:
        raise ValueError("候选配置需要 7 组连杆质量和质心")
    return request, validate_request(request, base_urdf, arm=arm)


def apply_settings(controller, values):
    controller.mode = values["mode"]
    controller.physical_phi = values["physical_phi"].copy()
    controller.gravity_gain = values["gravity_scale"].copy()
    controller.friction_fc = values["friction_fc"].copy()
    controller.friction_fv = values["friction_fv"].copy()
    controller.limits = values["limits_nm"].copy()
    controller.vmax = values["max_speed_deg_s"].copy()
    controller.manual_trim = values["trim"].copy()
    controller.execution_mode = values["execution_mode"]
    controller.kp = values["kp"].copy()
    controller.kd = values["kd"].copy()
