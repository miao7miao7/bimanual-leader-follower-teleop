"""Robot profile discovery and schema validation for plug-and-play followers."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from bimanual_teleop import CONFIGS_DIR

ROBOTS_CONFIG_DIR = CONFIGS_DIR / "robots"
ARMS: tuple[str, str] = ("left", "right")
SUPPORTED_DOF = 7


def _require_dict(parent: dict[str, Any], key: str, ctx: str) -> dict[str, Any]:
    val = parent.get(key)
    if not isinstance(val, dict):
        raise ValueError(f"{ctx}.{key} 必须是 JSON 对象")
    return val


def _require_str(parent: dict[str, Any], key: str, ctx: str) -> str:
    val = parent.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{ctx}.{key} 必须是非空字符串")
    return val.strip()


def _require_float(
    parent: dict[str, Any],
    key: str,
    ctx: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
) -> float:
    val = parent.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{ctx}.{key} 必须是有限数值")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"{ctx}.{key} 必须是有限数值")
    if min_value is not None:
        if strict_min and not (num > min_value):
            raise ValueError(f"{ctx}.{key} 必须大于 {min_value}")
        if not strict_min and not (num >= min_value):
            raise ValueError(f"{ctx}.{key} 必须大于等于 {min_value}")
    return num


def _require_vec(parent: dict[str, Any], key: str, length: int, ctx: str) -> list[float]:
    val = parent.get(key)
    if not isinstance(val, (list, tuple)) or len(val) != length:
        raise ValueError(f"{ctx}.{key} 必须是长度为 {length} 的数组")
    out: list[float] = []
    for idx, item in enumerate(val):
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            raise ValueError(f"{ctx}.{key}[{idx}] 必须是有限数值")
        out.append(float(item))
    return out


def list_robot_profiles(robots_dir: Path = ROBOTS_CONFIG_DIR) -> list[str]:
    """Return sorted robot profile names (*.json stems) in ``ROBOTS_CONFIG_DIR``."""
    directory = Path(robots_dir)
    if not directory.is_dir():
        return []
    return sorted(p.stem for p in directory.glob("*.json") if p.is_file())


def validate_robot_profile(data: dict[str, Any], *, expected_name: str | None = None) -> dict[str, Any]:
    """Validate and normalize a follower robot profile dictionary."""
    if not isinstance(data, dict):
        raise ValueError("机器人配置根节点必须是 JSON 对象")

    cfg = copy.deepcopy(data)
    ctx = "robot_profile"
    name = _require_str(cfg, "name", ctx)
    if expected_name is not None and name != expected_name:
        raise ValueError(f"{ctx}.name ({name!r}) 与文件名 ({expected_name!r}) 不一致")
    cfg["name"] = name
    cfg["display_name"] = _require_str(cfg, "display_name", ctx)

    dof = cfg.get("dof")
    if isinstance(dof, bool) or not isinstance(dof, int) or dof != SUPPORTED_DOF:
        raise ValueError(f"{ctx}.dof 必须是整数 {SUPPORTED_DOF}，当前: {dof!r}")
    cfg["backend"] = _require_str(cfg, "backend", ctx)

    for q_key in ("comfort_q", "rest_q"):
        q_map = _require_dict(cfg, q_key, ctx)
        for side in ARMS:
            q_map[side] = _require_vec(q_map, side, SUPPORTED_DOF, f"{ctx}.{q_key}")

    ws_map = _require_dict(cfg, "workspace_bounds", ctx)
    for side in ARMS:
        side_ws = _require_dict(ws_map, side, f"{ctx}.workspace_bounds")
        side_ctx = f"{ctx}.workspace_bounds.{side}"
        box_min = _require_vec(side_ws, "box_min", 3, side_ctx)
        box_max = _require_vec(side_ws, "box_max", 3, side_ctx)
        if any(lo > hi for lo, hi in zip(box_min, box_max)):
            raise ValueError(f"{side_ctx}.box_min 每个分量必须 <= box_max")
        side_ws["box_min"] = box_min
        side_ws["box_max"] = box_max
        side_ws["shoulder_pos"] = _require_vec(side_ws, "shoulder_pos", 3, side_ctx)
        r_min = _require_float(side_ws, "r_min", side_ctx, min_value=0.0)
        r_max = _require_float(side_ws, "r_max", side_ctx, min_value=r_min, strict_min=True)
        side_ws["r_min"] = r_min
        side_ws["r_max"] = r_max

    ee_ik = _require_dict(cfg, "ee_ik", ctx)
    ee_ctx = f"{ctx}.ee_ik"
    ee_ik["position_scale"] = _require_float(ee_ik, "position_scale", ee_ctx, min_value=0.0, strict_min=True)
    rot_raw = ee_ik.get("leader_to_follower_rot")
    rot = np.asarray(rot_raw, dtype=float) if rot_raw is not None else None
    if rot is None or rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError(f"{ee_ctx}.leader_to_follower_rot 必须是 3x3 有限矩阵")
    ee_ik["leader_to_follower_rot"] = rot.tolist()
    for param in ("posture_cost", "posture_gain", "damping_cost", "lm_damping", "solver_damping", "ee_gain"):
        ee_ik[param] = _require_float(ee_ik, param, ee_ctx, min_value=0.0)

    gripper = _require_dict(cfg, "gripper", ctx)
    grip_ctx = f"{ctx}.gripper"
    gripper["max_width_m"] = _require_float(gripper, "max_width_m", grip_ctx, min_value=0.0, strict_min=True)
    gripper["speed_m_s"] = _require_float(gripper, "speed_m_s", grip_ctx, min_value=0.0, strict_min=True)

    return cfg


def load_robot_profile(name: str = "openarm_hm", *, robots_dir: Path = ROBOTS_CONFIG_DIR) -> dict[str, Any]:
    """Load and validate ``configs/robots/<name>.json``."""
    profile_name = str(name).strip()
    if not profile_name or "/" in profile_name or "\\" in profile_name:
        raise ValueError(f"非法机器人配置名称: {name!r}")
    if profile_name.endswith(".json"):
        profile_name = profile_name[:-5]
    path = Path(robots_dir) / f"{profile_name}.json"
    if not path.is_file():
        available = list_robot_profiles(Path(robots_dir))
        raise FileNotFoundError(f"未找到机器人配置 {profile_name!r} ({path})，可用机型: {available}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return validate_robot_profile(data, expected_name=profile_name)


__all__ = [
    "ROBOTS_CONFIG_DIR",
    "list_robot_profiles",
    "load_robot_profile",
    "validate_robot_profile",
]
