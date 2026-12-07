"""Configuration loading, validation, and saving for bimanual teleoperation."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from bimanual_teleop import CONFIGS_DIR, PROJECT_ROOT

DEFAULT_TELEOP_CONFIG_PATH = CONFIGS_DIR / "teleop.json"


def resolve_project_path(raw: str | Path | None) -> Path | None:
    if raw is None or str(raw).strip() == "":
        return None
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def validate_teleop_config(data: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(data)
    robot_profile = cfg.get("robot_profile", "openarm_hm")
    if not isinstance(robot_profile, str) or not robot_profile.strip():
        raise ValueError(f"robot_profile 必须是非空字符串，当前: {robot_profile!r}")
    cfg["robot_profile"] = robot_profile.strip()
    if cfg.get("mode") not in ("ee_ik", "joint"):
        raise ValueError(f"mode 必须是 'ee_ik' 或 'joint'，当前: {cfg.get('mode')!r}")
    if cfg.get("arms") not in ("both", "left", "right"):
        raise ValueError(f"arms 必须是 'both' | 'left' | 'right'，当前: {cfg.get('arms')!r}")
    rate = float(cfg.get("rate_hz", 100.0))
    if not 20.0 <= rate <= 200.0:
        raise ValueError("rate_hz 必须在 20–200 Hz")
    cfg["rate_hz"] = rate

    ee = cfg.setdefault("ee_ik", {})
    fixed_anchor = ee.get("fixed_anchor", False)
    if not isinstance(fixed_anchor, bool):
        raise ValueError(f"ee_ik.fixed_anchor 必须是布尔值，当前: {fixed_anchor!r}")
    ee["fixed_anchor"] = fixed_anchor
    pos_scale = float(ee.get("position_scale", 1.15))
    if not 0.1 <= pos_scale <= 3.0:
        raise ValueError("ee_ik.position_scale 必须在 0.1–3.0")
    ee["position_scale"] = pos_scale
    posture_cost = float(ee.get("posture_cost", 0.45))
    if not np.isfinite(posture_cost) or not 0.0 <= posture_cost <= 10.0:
        raise ValueError("ee_ik.posture_cost 必须在 0.0–10.0")
    ee["posture_cost"] = posture_cost
    posture_gain = float(ee.get("posture_gain", 0.30))
    if not np.isfinite(posture_gain) or not 0.0 <= posture_gain <= 5.0:
        raise ValueError("ee_ik.posture_gain 必须在 0.0–5.0")
    ee["posture_gain"] = posture_gain
    rot = np.asarray(ee.get("leader_to_follower_rot", np.eye(3).tolist()), dtype=float)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError("ee_ik.leader_to_follower_rot 必须是 3x3 有限矩阵")
    if "workspace_bounds" in ee and ee["workspace_bounds"] is not None:
        ws_bounds = ee["workspace_bounds"]
        if not isinstance(ws_bounds, dict):
            raise ValueError("ee_ik.workspace_bounds 必须是字典")
        for side, b in ws_bounds.items():
            if side not in ("left", "right") or not isinstance(b, dict):
                raise ValueError(f"ee_ik.workspace_bounds.{side} 配置无效")
            b_min = np.asarray(b.get("box_min"), dtype=float)
            b_max = np.asarray(b.get("box_max"), dtype=float)
            sh = np.asarray(b.get("shoulder_pos"), dtype=float)
            if b_min.shape != (3,) or not np.isfinite(b_min).all():
                raise ValueError(f"ee_ik.workspace_bounds.{side}.box_min 必须是 3 个有限数")
            if b_max.shape != (3,) or not np.isfinite(b_max).all():
                raise ValueError(f"ee_ik.workspace_bounds.{side}.box_max 必须是 3 个有限数")
            if np.any(b_min > b_max):
                raise ValueError(f"ee_ik.workspace_bounds.{side} 必须满足 box_min <= box_max")
            if sh.shape != (3,) or not np.isfinite(sh).all():
                raise ValueError(f"ee_ik.workspace_bounds.{side}.shoulder_pos 必须是 3 个有限数")
            r_min = float(b.get("r_min", 0.0))
            r_max = float(b.get("r_max", 1.0))
            if not np.isfinite(r_min) or not np.isfinite(r_max) or r_min < 0.0 or r_max <= 0.0 or r_min > r_max:
                raise ValueError(f"ee_ik.workspace_bounds.{side} 半径范围 [r_min, r_max] 无效")

    joint_cfg = cfg.setdefault("joint", {})
    for side in ("left", "right"):
        sc = joint_cfg.setdefault(side, {})
        signs = sc.get("signs", [1] * 7)
        offs = sc.get("offset_deg", [0.0] * 7)
        scale = sc.get("scale", [1.0] * 7)
        if len(signs) != 7 or any(v not in (-1, 1) for v in signs):
            raise ValueError(f"joint.{side}.signs 必须是 7 个 ±1")
        if len(offs) != 7 or not np.isfinite(offs).all():
            raise ValueError(f"joint.{side}.offset_deg 必须是 7 个有限数")
        if len(scale) != 7 or not np.isfinite(scale).all() or any(float(v) <= 0 for v in scale):
            raise ValueError(f"joint.{side}.scale 必须是 7 个正有限数")
    return cfg


def load_teleop_config(path: Path = DEFAULT_TELEOP_CONFIG_PATH) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_teleop_config(data)


def save_teleop_config(config: dict[str, Any], path: Path = DEFAULT_TELEOP_CONFIG_PATH) -> Path:
    validated = validate_teleop_config(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(validated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
