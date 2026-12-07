"""Tests for pluggable robot profiles and follower backend registry."""
from __future__ import annotations

import copy
import numpy as np
import pytest

from bimanual_teleop import CONFIGS_DIR
from bimanual_teleop.follower.base import (
    BACKEND_REGISTRY,
    AgilexNero7Backend,
    FollowerBackend,
    OpenArmHMBackend,
    create_follower_backend,
    register_follower_backend,
)
from bimanual_teleop.follower.profiles import (
    ROBOTS_CONFIG_DIR,
    list_robot_profiles,
    load_robot_profile,
    validate_robot_profile,
)
from bimanual_teleop.teleop.config import load_teleop_config


def test_list_robot_profiles_and_missing_dir(tmp_path):
    profiles = list_robot_profiles()
    assert profiles == sorted(profiles)
    assert "openarm_hm" in profiles
    assert "agilex_nero7" in profiles

    missing = tmp_path / "no_such_dir"
    assert list_robot_profiles(missing) == []
    assert ROBOTS_CONFIG_DIR.is_dir()


def test_load_openarm_hm_profile_matches_teleop_config():
    prof = load_robot_profile("openarm_hm")
    teleop_cfg = load_teleop_config(CONFIGS_DIR / "teleop.json")

    assert prof["name"] == "openarm_hm"
    assert prof["dof"] == 7
    assert prof["backend"] == "openarm_hm_can"
    assert np.allclose(prof["comfort_q"]["left"], [-0.10, -0.50, -0.05, 0.90, 0.0, 0.04, 0.0])
    assert np.allclose(prof["comfort_q"]["right"], [0.10, 0.50, 0.05, 0.90, 0.0, 0.04, 0.0])
    assert np.allclose(prof["rest_q"]["left"], np.zeros(7))
    assert np.allclose(prof["rest_q"]["right"], np.zeros(7))

    for side in ("left", "right"):
        assert prof["workspace_bounds"][side] == teleop_cfg["ee_ik"]["workspace_bounds"][side]

    assert np.isclose(prof["ee_ik"]["position_scale"], teleop_cfg["ee_ik"]["position_scale"])
    assert np.isclose(prof["ee_ik"]["posture_cost"], teleop_cfg["ee_ik"]["posture_cost"])
    assert np.isclose(prof["ee_ik"]["posture_gain"], teleop_cfg["ee_ik"]["posture_gain"])
    assert np.allclose(prof["ee_ik"]["leader_to_follower_rot"], np.eye(3))
    assert prof["gripper"]["max_width_m"] > 0.0
    assert prof["gripper"]["speed_m_s"] > 0.0


def test_load_agilex_nero7_profile_and_validation():
    prof = load_robot_profile("agilex_nero7")
    assert prof["name"] == "agilex_nero7"
    assert prof["dof"] == 7
    assert prof["backend"] == "agilex_nero7"
    assert len(prof["comfort_q"]["left"]) == 7
    assert len(prof["comfort_q"]["right"]) == 7

    bad_dof = copy.deepcopy(prof)
    bad_dof["dof"] = 6
    with pytest.raises(ValueError):
        validate_robot_profile(bad_dof)

    bad_radius = copy.deepcopy(prof)
    bad_radius["workspace_bounds"]["left"]["r_min"] = 0.8
    bad_radius["workspace_bounds"]["left"]["r_max"] = 0.5
    with pytest.raises(ValueError):
        validate_robot_profile(bad_radius)

    with pytest.raises(FileNotFoundError):
        load_robot_profile("nonexistent_robot_xyz")


def test_follower_backend_registry_and_creation():
    assert "openarm_hm_can" in BACKEND_REGISTRY
    assert "agilex_nero7" in BACKEND_REGISTRY

    hm_backend = create_follower_backend("openarm_hm_can")
    assert isinstance(hm_backend, OpenArmHMBackend)
    assert isinstance(hm_backend, FollowerBackend)

    nero_prof = load_robot_profile("agilex_nero7")
    nero_backend = create_follower_backend("agilex_nero7", profile=nero_prof)
    assert isinstance(nero_backend, AgilexNero7Backend)
    assert isinstance(nero_backend, FollowerBackend)

    with pytest.raises(NotImplementedError):
        nero_backend.open()
    with pytest.raises(NotImplementedError):
        nero_backend.read_state()
    with pytest.raises(NotImplementedError):
        nero_backend.send_command("left", np.zeros(7), np.zeros(7), np.zeros(7), 0.04)
    with pytest.raises(NotImplementedError):
        nero_backend.clear_faults()
    with pytest.raises(NotImplementedError):
        nero_backend.stop_safe()
    nero_backend.close()

    with pytest.raises(ValueError):
        create_follower_backend("unknown_backend_xyz")

    with pytest.raises(TypeError):
        register_follower_backend("bad_cls", dict)  # type: ignore[arg-type]

    class DummyBackend(FollowerBackend):
        def open(self) -> None:
            pass

        def close(self) -> None:
            pass

        def read_state(self):
            return {}

        def send_command(self, side, q_des, dq_des, tau_ff, gripper_width_m=None) -> None:
            pass

        def clear_faults(self) -> None:
            pass

        def stop_safe(self) -> None:
            pass

    register_follower_backend("_test_dummy_backend", DummyBackend)
    try:
        inst = create_follower_backend("_test_dummy_backend")
        assert isinstance(inst, DummyBackend)
    finally:
        BACKEND_REGISTRY.pop("_test_dummy_backend", None)
