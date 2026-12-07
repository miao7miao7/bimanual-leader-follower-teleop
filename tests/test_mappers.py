"""Tests for EndEffectorIKMapper, JointSpaceMapper, GripperMapper, and Mink CBF limits."""
from __future__ import annotations

import numpy as np

from bimanual_teleop import CONFIGS_DIR
from bimanual_teleop.follower.controller import FollowerArmController, load_follower_profiles, load_gripper_specs
from bimanual_teleop.follower.kinematics import ArmKinematics
from bimanual_teleop.follower.protocol import load_motor_specs
from bimanual_teleop.teleop.config import load_teleop_config
from bimanual_teleop.teleop.mapper import EndEffectorIKMapper, GripperMapper, JointSpaceMapper, clamp_workspace


def test_ee_ik_mapper_scaling_and_mink_cbf_limits():
    cfg = load_teleop_config(CONFIGS_DIR / "teleop.json")
    profiles = load_follower_profiles(("right",))
    id_map, _ = load_motor_specs(include_grippers=False, interface_overrides={"right": "can3"})
    kin = ArmKinematics("right")
    ctl = FollowerArmController("right", cfg, kin, profiles["right"], id_map)

    q_f0 = ctl.comfort_q.copy()
    ctl.reset_reference(q_f0)
    T_F0 = kin.world_fk(q_f0)

    T_L0 = np.eye(4)
    T_L0[:3, 3] = [0.1, -0.2, 0.3]

    mapper = EndEffectorIKMapper(position_scale=1.4)
    mapper.engage(T_L0, T_F0)

    # Zero delta -> exact anchor
    T_tgt0 = mapper.map(T_L0)
    assert np.allclose(T_tgt0, T_F0, atol=1e-6)

    # Move leader +0.05 m in X -> follower target moves +0.07 m in X
    T_L1 = T_L0.copy()
    T_L1[0, 3] += 0.05
    T_tgt1 = mapper.map(T_L1)
    assert np.allclose(T_tgt1[:3, 3] - T_F0[:3, 3], [0.07, 0.0, 0.0], atol=1e-6)

    # Solve Mink CBF IK steps and verify output stays strictly within HM URDF limits
    from bimanual_teleop.follower.collision import CollisionGuard

    collision = CollisionGuard(cfg, {"right": kin})
    q_cur = q_f0.copy()
    for _ in range(30):
        state = {"q": q_cur, "dq": np.zeros(7), "torque": np.zeros(7)}
        q_ref, _, _, _, pos_err, _ = ctl.step_ik(state, T_tgt1, collision, 0.01)
        assert np.all(q_ref >= kin.lower - 1e-9)
        assert np.all(q_ref <= kin.upper + 1e-9)
        q_cur = q_ref
    assert pos_err < 0.02


def test_joint_mapper_clamping_and_quintic_alignment():
    kin = ArmKinematics("left")
    mapper = JointSpaceMapper(
        signs=[1, -1, 1, 1, 1, 1, 1],
        offset_deg=[0.0] * 7,
        scale=[1.0] * 7,
        lower=kin.lower,
        upper=kin.upper,
        limit_margin_rad=0.03,
        align_duration_s=1.0,
        max_joint_speed_rad_s=2.0,
    )
    # Huge out-of-range leader joint gets clamped safely inside HM limits
    q_mapped = mapper.map_raw(np.array([10.0, -10.0, 10.0, -5.0, 10.0, 10.0, 10.0]))
    assert np.all(q_mapped >= kin.lower + 0.03 - 1e-9)
    assert np.all(q_mapped <= kin.upper - 0.03 + 1e-9)

    q_leader = np.array([0.0, 0.2, 0.0, 0.8, 0.0, 0.0, 0.0])
    q_follower = np.array([0.0, -0.5, 0.0, 1.2, 0.0, 0.0, 0.0])
    mapper.engage(q_leader, q_follower)

    q_prev = q_follower.copy()
    for _ in range(120):
        q_cmd, _, aligning = mapper.step(q_leader, 0.01)
        assert np.all(q_cmd >= kin.lower - 1e-9)
        assert np.all(q_cmd <= kin.upper + 1e-9)
        q_prev = q_cmd
    assert not aligning
    assert np.allclose(q_prev, mapper.map_raw(q_leader), atol=1e-3)


def test_gripper_mapper_rate_limit():
    g_specs = load_gripper_specs(("right",), interface_overrides={"right": "can3"})
    g_cfg = {"full_open_deg": 60.0}
    gm = GripperMapper(max_width_m=0.088, speed_m_s=0.3)
    gm.reset(0.0)
    w1, deg1 = gm.step(1.0, 0.01, g_specs["right"], g_cfg)
    assert np.isclose(w1, 0.003, atol=1e-6)
    assert np.isfinite(deg1)


def test_mink_ik_stationary_unreachable_no_oscillation():
    import mujoco
    from bimanual_teleop.follower.controller import HM_MUJOCO_XML, load_phase1_config
    from bimanual_teleop.follower.ik import MinkDifferentialIK

    phase1 = load_phase1_config()
    model = mujoco.MjModel.from_xml_path(str(HM_MUJOCO_XML["right"]))
    v_max = np.asarray(phase1["jerk_limiter"]["max_velocity"], dtype=float)
    comfort_q = np.asarray(phase1["comfort_q"], dtype=float)

    ik = MinkDifferentialIK(model, comfort_q, v_max)
    ik.posture_task.gain = 0.0
    ik.reset(comfort_q)
    p0, r0 = ik.fk()
    p_unreach = p0 + np.array([-0.08, 0.15, -0.35])

    qs = []
    for _ in range(80):
        q_out, _ = ik.step(p_unreach, r0, 0.01)
        qs.append(q_out)
    qs = np.asarray(qs)
    dq_deg = np.rad2deg(np.diff(qs, axis=0))
    flips = np.mean((dq_deg[:-1] * dq_deg[1:]) < -1e-4, axis=0)
    steady_max_dq = np.max(np.abs(dq_deg[-20:]), axis=0)
    assert np.all(flips < 0.05), f"Mink IK oscillated on unreachable target: flips={flips}"
    assert np.all(steady_max_dq < 0.2), f"Mink IK not settled: steady_max_dq={steady_max_dq}"


def test_clamp_workspace_box_and_shoulder_sphere():
    bounds = {
        "box_min": [0.05, 0.02, 0.08],
        "box_max": [0.65, 0.65, 0.85],
        "shoulder_pos": [0.0, 0.031, 0.698],
        "r_min": 0.18,
        "r_max": 0.62,
    }
    p_orig = np.array([0.30, 0.20, 0.50])
    assert np.allclose(clamp_workspace(p_orig, None), p_orig)
    assert np.allclose(clamp_workspace(p_orig, bounds), p_orig)

    # Box clamp + outer shoulder sphere clamp
    p_far = np.array([1.20, 0.90, 1.50])
    c_far = clamp_workspace(p_far, bounds)
    assert np.all(c_far >= np.asarray(bounds["box_min"]) - 1e-9)
    assert np.all(c_far <= np.asarray(bounds["box_max"]) + 1e-9)
    dist_far = float(np.linalg.norm(c_far - np.asarray(bounds["shoulder_pos"])))
    assert dist_far <= bounds["r_max"] + 1e-6

    # Inner shoulder sphere clamp (including near midline where box_min/box_max graze shoulder_pos)
    p_near = np.array([0.05, 0.04, 0.70])
    c_near = clamp_workspace(p_near, bounds)
    assert np.all(c_near >= np.asarray(bounds["box_min"]) - 1e-9)
    assert np.all(c_near <= np.asarray(bounds["box_max"]) + 1e-9)
    dist_near = float(np.linalg.norm(c_near - np.asarray(bounds["shoulder_pos"])))
    assert np.isclose(dist_near, bounds["r_min"], atol=1e-6)

    # Right-arm simultaneous box edge + r_min / r_max corner regressions
    right_bounds = {
        "box_min": [0.05, -0.65, 0.08],
        "box_max": [0.65, -0.02, 0.85],
        "shoulder_pos": [0.0, -0.031, 0.698],
        "r_min": 0.18,
        "r_max": 0.62,
    }
    for p_edge in ([0.05, -0.02, 0.698], [0.04, -0.35, 0.12]):
        c_edge = clamp_workspace(np.array(p_edge), right_bounds)
        assert np.all(c_edge >= np.asarray(right_bounds["box_min"]) - 1e-9)
        assert np.all(c_edge <= np.asarray(right_bounds["box_max"]) + 1e-9)
        d_edge = float(np.linalg.norm(c_edge - np.asarray(right_bounds["shoulder_pos"])))
        assert right_bounds["r_min"] - 1e-6 <= d_edge <= right_bounds["r_max"] + 1e-6

    # Zero-distance singularity guard at exact shoulder_pos
    p_zero = np.array([0.0, 0.031, 0.698])
    box_zero_bounds = {
        "box_min": [-0.5, -0.5, 0.0],
        "box_max": [0.5, 0.5, 1.0],
        "shoulder_pos": [0.0, 0.031, 0.698],
        "r_min": 0.18,
        "r_max": 0.62,
    }
    c_zero = clamp_workspace(p_zero, box_zero_bounds)
    assert np.allclose(c_zero, [0.18, 0.031, 0.698], atol=1e-6)


def test_ee_ik_mapper_fixed_anchor_and_backward_compatibility():
    bounds = {
        "box_min": [0.05, -0.65, 0.08],
        "box_max": [0.65, -0.02, 0.85],
        "shoulder_pos": [0.0, -0.031, 0.698],
        "r_min": 0.18,
        "r_max": 0.62,
    }
    T_L_ref = np.eye(4)
    T_L_ref[:3, 3] = [0.20, -0.10, 0.50]
    T_F_ref = np.eye(4)
    T_F_ref[:3, 3] = [0.30, -0.20, 0.55]

    # fixed_anchor=True ignores dynamic poses passed to engage()
    mapper_fixed = EndEffectorIKMapper(position_scale=1.2, fixed_anchor=True, workspace_bounds=bounds)
    mapper_fixed.set_fixed_anchors(T_L_ref, T_F_ref)

    T_L_other = np.eye(4)
    T_L_other[:3, 3] = [0.0, 0.0, 0.0]
    T_F_other = np.eye(4)
    T_F_other[:3, 3] = [0.15, -0.40, 0.30]
    mapper_fixed.engage(T_L_other, T_F_other)

    assert np.allclose(mapper_fixed.map(T_L_ref), T_F_ref, atol=1e-6)

    # Large leader excursion gets clamped inside workspace_bounds
    T_L_extreme = T_L_ref.copy()
    T_L_extreme[0, 3] += 2.0
    T_tgt_clamped = mapper_fixed.map(T_L_extreme)
    p_clamped = T_tgt_clamped[:3, 3]
    assert np.all(p_clamped <= np.asarray(bounds["box_max"]) + 1e-6)
    assert np.linalg.norm(p_clamped - np.asarray(bounds["shoulder_pos"])) <= bounds["r_max"] + 1e-6

    # Backward-compatible fixed_anchor=False re-anchors on each engage()
    mapper_dyn = EndEffectorIKMapper(position_scale=1.0, fixed_anchor=False)
    mapper_dyn.engage(T_L_other, T_F_other)
    assert np.allclose(mapper_dyn.map(T_L_other), T_F_other, atol=1e-6)
    mapper_dyn.engage(T_L_ref, T_F_ref)
    assert np.allclose(mapper_dyn.map(T_L_ref), T_F_ref, atol=1e-6)


def test_follower_controller_constant_posture_gain():
    from bimanual_teleop.follower.collision import CollisionGuard

    cfg = load_teleop_config(CONFIGS_DIR / "teleop.json")
    profiles = load_follower_profiles(("right",))
    id_map, _ = load_motor_specs(include_grippers=False, interface_overrides={"right": "can3"})
    kin = ArmKinematics("right")
    ctl = FollowerArmController("right", cfg, kin, profiles["right"], id_map)
    collision = CollisionGuard(cfg, {"right": kin})

    expected_gain = float(cfg["ee_ik"]["posture_gain"])
    assert np.allclose(ctl.ik.posture_task.cost, float(cfg["ee_ik"]["posture_cost"]), atol=1e-9)
    assert np.isclose(ctl.ik.posture_task.gain, expected_gain, atol=1e-9)

    q_near = ctl.comfort_q.copy()
    q_far = ctl.comfort_q + np.array([0.3, -0.25, 0.2, -0.3, 0.25, 0.15, -0.2])
    for q_cur in (q_near, q_far):
        ctl.reset_reference(q_cur)
        T_tgt = kin.world_fk(q_cur)
        T_tgt[0, 3] += 0.04
        state = {"q": q_cur, "dq": np.zeros(7), "torque": np.zeros(7)}
        ctl.step_ik(state, T_tgt, collision, 0.01)
        assert np.isclose(ctl.ik.posture_task.gain, expected_gain, atol=1e-9)
