"""Canonical asset paths for MiniArm leader."""
from __future__ import annotations

from pathlib import Path

from bimanual_teleop import ASSETS_DIR

LEADER_ROOT = ASSETS_DIR / "leader"
IDENTIFIED_URDF = LEADER_ROOT / "models/left_identified.urdf"
PHYSICAL_URDF = LEADER_ROOT / "models/left_physical_base.urdf"
FULL_URDF = LEADER_ROOT / "models/miniopenarm_robot.urdf"
RIGHT_MOTORS = LEADER_ROOT / "models/right_motors.json"
IDENTIFIED_PARAMS = LEADER_ROOT / "params/left_gravity_v1.json"
WORKING_TUNING = LEADER_ROOT / "params/left_tuning_working.json"


def resolve_leader_urdf(raw_urdf: str | Path) -> Path:
    """Resolve URDF path stored in legacy leader param JSONs against LEADER_ROOT."""
    p = Path(raw_urdf)
    if p.is_absolute() and p.is_file():
        return p
    name = p.name
    for candidate in (
        LEADER_ROOT / p,
        LEADER_ROOT / "models" / name,
    ):
        if candidate.is_file():
            return candidate
    return LEADER_ROOT / "models" / name


def arm_artifacts(arm: str = "left") -> dict:
    if arm == "left":
        return {
            "identified_urdf": IDENTIFIED_URDF,
            "physical_urdf": PHYSICAL_URDF,
            "identified_params": IDENTIFIED_PARAMS,
            "candidate": LEADER_ROOT / "params/left_tuning_working.json",
            "calibration": LEADER_ROOT / "calibration/left.json",
            "ids": tuple(range(9, 16)),
        }
    if arm == "right":
        return {
            "identified_urdf": FULL_URDF,
            "physical_urdf": FULL_URDF,
            "identified_params": LEADER_ROOT / "params/right_gravity_prior.json",
            "candidate": LEADER_ROOT / "params/right_tuning_working.json",
            "calibration": LEADER_ROOT / "calibration/right.json",
            "motors_file": RIGHT_MOTORS,
            "ids": tuple(range(1, 8)),
        }
    raise ValueError(f"未知机械臂: {arm}")
