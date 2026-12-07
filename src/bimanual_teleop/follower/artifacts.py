"""Canonical asset paths for OpenArm1 YZ-HM follower."""
from __future__ import annotations

import json
from pathlib import Path

from bimanual_teleop import ASSETS_DIR

FOLLOWER_ROOT = ASSETS_DIR / "follower"
HM_URDF = FOLLOWER_ROOT / "models/openarm_bimanual.urdf"
HM_MODEL_SHA256 = "3d37632f21bf1d9cfd275eecc4770d31200c8342d2b7707ea7780cef85d94a78"
HM_STARTUP_SLEW_NM_S = 15.0
HM_MOTORS = FOLLOWER_ROOT / "models/hm_motors.json"
HM_PHASE1_CONFIG = FOLLOWER_ROOT / "config/right_arm_phase1.json"
HM_MUJOCO_XML = {
    "left": FOLLOWER_ROOT / "mujoco/openarm_hm_left.xml",
    "right": FOLLOWER_ROOT / "mujoco/openarm_hm_right.xml",
}
HM_TUNING_CANDIDATES = {
    "left": FOLLOWER_ROOT / "params/hm_left_tuning.json",
    "right": FOLLOWER_ROOT / "params/hm_right_tuning.json",
}
HM_PD_CANDIDATES = {
    "left": FOLLOWER_ROOT / "params/hm_left_pd_tuning.json",
    "right": FOLLOWER_ROOT / "params/hm_right_pd_tuning.json",
}
HM_VR_TELEOP_BASE = FOLLOWER_ROOT / "params/vr_teleop.json"


def load_motors_config(motors_path: Path | None = None) -> dict:
    path = Path(motors_path) if motors_path is not None else HM_MOTORS
    return json.loads(path.read_text(encoding="utf-8"))


def load_phase1_config(path: Path | None = None) -> dict:
    p = Path(path) if path is not None else HM_PHASE1_CONFIG
    return json.loads(p.read_text(encoding="utf-8"))
