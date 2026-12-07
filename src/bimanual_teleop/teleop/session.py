"""Unified Leader-Follower teleoperation session (100 Hz control + safety + recording)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

from bimanual_teleop import RUNS_DIR
from bimanual_teleop.follower.canbus import Bus as FollowerBus
from bimanual_teleop.follower.canbus import MultiBus
from bimanual_teleop.follower.collision import CollisionGuard
from bimanual_teleop.follower.controller import (
    FollowerArmController,
    QuinticAlignment,
    load_follower_profiles,
    load_gripper_specs,
    read_follower_state,
)
from bimanual_teleop.follower.kinematics import ArmKinematics, so3_log
from bimanual_teleop.follower.protocol import impedance, load_motor_specs
from bimanual_teleop.follower.residual_policy import load_bimanual_residual_policy
from bimanual_teleop.follower.smoother import so3_exp
from bimanual_teleop.leader.canbus import Bus as LeaderBus
from bimanual_teleop.leader.runtime import LeaderRuntime
from bimanual_teleop.recording.bag_recorder import BagRecorder
from bimanual_teleop.recording.csv_recorder import CsvRecorder

from .config import resolve_project_path
from .mapper import EndEffectorIKMapper, GripperMapper, JointSpaceMapper


def _arms_tuple(arms_arg: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(arms_arg, str):
        if arms_arg == "both":
            return ("left", "right")
        if arms_arg in ("left", "right"):
            return (arms_arg,)
        raise ValueError(f"Unsupported arms selection {arms_arg!r}")
    return tuple(arms_arg)


class TeleopSession:
    """Orchestrates LeaderRuntime (zero-drag) -> Mapper -> Follower (MinkCBF/Joint + RL + MIT PD)."""

    def __init__(
        self,
        config: dict[str, Any],
        topology: dict[str, Any],
        *,
        arms: str | tuple[str, ...] | None = None,
        execute: bool = False,
        go_home: bool = False,
        record_csv: bool | None = None,
        record_bag: bool | None = None,
        run_dir: Path | None = None,
        leader_enable_feedback: bool = True,
        leader_bus_factory: Callable[[str], Any] = LeaderBus,
        follower_bus_factory: Callable[[str, Any], Any] = FollowerBus,
        clock=time,
    ):
        self.config = config
        self.topology = topology
        self.arms = _arms_tuple(arms if arms is not None else config.get("arms", "both"))
        self.execute = bool(execute)
        self.go_home_on_start = bool(go_home)
        rec_cfg = config.get("recording", {})
        self.record_csv = bool(rec_cfg.get("record_csv", True) if record_csv is None else record_csv)
        self.record_bag = bool(rec_cfg.get("record_bag", False) if record_bag is None else record_bag)
        self.run_dir = Path(run_dir) if run_dir is not None else (
            RUNS_DIR / datetime.now().strftime("teleop_%Y%m%d_%H%M%S_%f")
        )
        self.leader_enable_feedback = bool(leader_enable_feedback)
        self.leader_bus_factory = leader_bus_factory
        self.follower_bus_factory = follower_bus_factory
        self.clock = clock

        self.mode: str = str(config.get("mode", "ee_ik"))
        self.rate_hz: float = float(config.get("rate_hz", 100.0))
        self.dt: float = 1.0 / self.rate_hz
        self.gripper_enabled: bool = bool(config.get("gripper_enabled", True))

        self.state: str = "INIT"
        self.status_hint: str = ""
        self.error_message: str | None = None
        self.stop_reason: str | None = None
        self._lock = threading.Lock()
        self._pending_cmd: str | None = None
        self._stop_flag = threading.Event()
        self._loop_thread: threading.Thread | None = None

        self.leader: LeaderRuntime | None = None
        self.follower_bus: MultiBus | None = None
        self.controllers: dict[str, FollowerArmController] = {}
        self.kinematics: dict[str, ArmKinematics] = {}
        self.collision: CollisionGuard | None = None
        self.residual_policy = None
        self.gripper_specs: dict[str, dict[str, Any]] = {}

        self.ee_mappers: dict[str, EndEffectorIKMapper] = {}
        self.joint_mappers: dict[str, JointSpaceMapper] = {}
        self.gripper_mappers: dict[str, GripperMapper] = {}

        self.q_hold: dict[str, np.ndarray] = {}
        self.gripper_hold_deg: dict[str, float] = {}
        self.go_home_align: dict[str, QuinticAlignment] = {}
        self.go_home_start_t: float = 0.0
        self.leader_align: dict[str, QuinticAlignment] = {}
        self.leader_align_start_t: float = 0.0
        self.target_align_start: dict[str, np.ndarray] = {}
        self.target_align_start_t: float = 0.0
        self.target_align_duration_s: float = 1.8

        self.csv_recorder: CsvRecorder | None = None
        self.bag_recorder: BagRecorder | None = None
        self._t0: float = 0.0
        self._last_tick_t: float = 0.0
        self._tick_count: int = 0
        self._actual_hz: float = 0.0
        self._latest_telemetry: dict[str, Any] = {}

    def open(self) -> None:
        leader_iface = str(self.topology.get("leader", "can0"))
        if_overrides = {
            "left": str(self.topology.get("follower_left", "can2")),
            "right": str(self.topology.get("follower_right", "can3")),
        }
        selected_ifaces = [if_overrides[side] for side in self.arms]
        # Deduplicate while preserving order
        unique_ifaces = list(dict.fromkeys(selected_ifaces))

        self.leader = LeaderRuntime(
            interface=leader_iface,
            arms=self.arms,
            execute=self.execute,
            gripper_enabled=self.gripper_enabled,
            gripper_configs=self.config.get("leader_grippers", {}),
            enable_feedback=self.leader_enable_feedback,
            stale_s=float(self.config.get("feedback_timeout_s", 0.15)),
            bus_factory=self.leader_bus_factory,
            zero_offset_deg=self.config.get("leader_zero_offset_deg"),
            clock=self.clock,
        )

        id_map, master_map = load_motor_specs(
            include_grippers=self.gripper_enabled,
            interface_overrides=if_overrides,
        )
        # Filter motor specs to selected arms
        selected_ids = set()
        profiles = load_follower_profiles(self.arms)
        for side in self.arms:
            selected_ids.update(profiles[side]["model"].ids)
        if self.gripper_enabled:
            self.gripper_specs = load_gripper_specs(self.arms, interface_overrides=if_overrides)
            for side in self.arms:
                if side in self.gripper_specs:
                    selected_ids.add(self.gripper_specs[side]["id"])
        filtered_id_map = {mid: spec for mid, spec in id_map.items() if mid in selected_ids}
        filtered_master_map = {spec.master_id: spec for spec in filtered_id_map.values()}

        self.follower_bus = MultiBus(
            interfaces=unique_ifaces,
            specs=(filtered_id_map, filtered_master_map),
            bus_factory=self.follower_bus_factory,
        )

        rl_cfg = self.config.get("residual_rl", {})
        rl_enabled = bool(rl_cfg.get("enabled", False))
        rl_scale = float(rl_cfg.get("scale", 0.0)) if rl_enabled else 0.0
        if rl_enabled:
            self.residual_policy = load_bimanual_residual_policy(
                self.arms,
                left_policy_path=resolve_project_path(rl_cfg.get("left_policy")),
                right_policy_path=resolve_project_path(rl_cfg.get("right_policy")),
                residual_scale=rl_scale,
            )

        ee_cfg = self.config.get("ee_ik", {})
        fixed_anchor = bool(ee_cfg.get("fixed_anchor", False))
        ws_bounds_all = ee_cfg.get("workspace_bounds") or {}
        joint_cfg = self.config.get("joint", {})
        for side in self.arms:
            kin = ArmKinematics(
                side,
                joint_limit_tolerance_rad=float(self.config.get("joint_limit_tolerance_rad", 0.09)),
            )
            self.kinematics[side] = kin
            ctl = FollowerArmController(
                side,
                self.config,
                kin,
                profiles[side],
                filtered_id_map,
                residual_policy=self.residual_policy,
                residual_scale=rl_scale,
            )
            self.controllers[side] = ctl
            self.ee_mappers[side] = EndEffectorIKMapper(
                position_scale=float(ee_cfg.get("position_scale", 1.15)),
                leader_to_follower_rot=ee_cfg.get("leader_to_follower_rot"),
                fixed_anchor=fixed_anchor,
                workspace_bounds=ws_bounds_all.get(side) if isinstance(ws_bounds_all, dict) else None,
            )
            if fixed_anchor:
                leader_model = self.leader.controllers[side][0]
                zero_off = self.leader.zero_offset_rad[side]
                T_L_ref = leader_model.fk(ctl.comfort_q + zero_off)
                T_F_ref = kin.world_fk(ctl.comfort_q)
                self.ee_mappers[side].set_fixed_anchors(T_L_ref, T_F_ref)
            j_side = joint_cfg.get(side, {})
            self.joint_mappers[side] = JointSpaceMapper(
                signs=j_side.get("signs", [1] * 7),
                offset_deg=j_side.get("offset_deg", [0.0] * 7),
                scale=j_side.get("scale", [1.0] * 7),
                lower=kin.lower,
                upper=kin.upper,
                limit_margin_rad=float(joint_cfg.get("limit_margin_rad", 0.03)),
                align_duration_s=float(joint_cfg.get("align_duration_s", 2.0)),
                max_joint_speed_rad_s=float(self.config.get("max_joint_speed_rad_s", 1.0)),
            )
            self.gripper_mappers[side] = GripperMapper(
                max_width_m=float(self.config.get("gripper_max_width_m", 0.088)),
                speed_m_s=float(self.config.get("gripper_speed_m_s", 0.3)),
            )
        self.collision = CollisionGuard(self.config, self.kinematics)

        try:
            self.leader.open()
            self.follower_bus.start()
            f_state = self._wait_initial_follower_state(profiles)
            for side in self.arms:
                q0 = f_state[side]["q"].copy()
                self.q_hold[side] = q0
                self.controllers[side].guard.reset(
                    self.controllers[side].arm.torque_from_motor(f_state[side]["torque"])
                )
                self.controllers[side].reset_reference(q0)
                if "gripper_deg" in f_state[side]:
                    self.gripper_hold_deg[side] = float(f_state[side]["gripper_deg"])
                    self.gripper_mappers[side].reset(f_state[side].get("gripper_width_m"))

            if self.execute:
                for side in self.arms:
                    ctl = self.controllers[side]
                    arm_and_grip = ctl.ids + (
                        (self.gripper_specs[side]["id"],) if side in self.gripper_specs else ()
                    )
                    # Only enforce gripper enable if gripper is online
                    req_ids = ctl.ids + (
                        (self.gripper_specs[side]["id"],)
                        if f_state[side].get("gripper_online")
                        else ()
                    )
                    ctl.ensure_enabled(self.follower_bus, ids=req_ids, clock=self.clock)

            if self.record_bag:
                self.bag_recorder = BagRecorder(
                    self.run_dir / "rosbag2",
                    follower_bus=self.follower_bus,
                    leader_bus=self.leader.bus,
                )
                self.bag_recorder.__enter__()

            if self.record_csv:
                meta = {
                    "schema_version": 1,
                    "start": datetime.now().isoformat(),
                    "arms": list(self.arms),
                    "mode": self.mode,
                    "execute": self.execute,
                    "rate_hz": self.rate_hz,
                    "topology": self.topology,
                    "gripper_enabled": self.gripper_enabled,
                    "residual_rl": self.config.get("residual_rl", {}),
                    "task": self.config.get("recording", {}).get("task", "bimanual_teleop"),
                }
                self.csv_recorder = CsvRecorder(self.run_dir, meta)

            self._t0 = self.clock.monotonic()
            self._last_tick_t = self._t0
            if not self.execute:
                self.state = "PREVIEW"
                self._engage_mappers(self.leader.step(self._t0), f_state)
            elif self.go_home_on_start:
                self._start_go_home(f_state, self._t0)
            else:
                self.state = "PAUSED"
        except Exception:
            self.close()
            raise

    def _wait_initial_follower_state(self, profiles: dict[str, Any]) -> dict[str, dict[str, Any]]:
        all_ids = [i for side in self.arms for i in profiles[side]["model"].ids]
        all_ids += [self.gripper_specs[side]["id"] for side in self.arms if side in self.gripper_specs]
        deadline = self.clock.monotonic() + 3.0
        last_err = "尚无 Follower 反馈"
        while self.clock.monotonic() < deadline:
            if hasattr(self.follower_bus, "poll_status"):
                self.follower_bus.poll_status(all_ids)
            self.clock.sleep(0.02)
            try:
                return read_follower_state(
                    self.follower_bus,
                    profiles,
                    self.arms,
                    config=self.config,
                    for_execution=self.execute,
                    gripper_specs=self.gripper_specs,
                    clock=self.clock,
                )
            except RuntimeError as exc:
                last_err = str(exc)
        raise RuntimeError(last_err)

    def _start_go_home(self, f_state: dict[str, dict[str, Any]], now: float, *, target_state: str = "GO_HOME") -> None:
        self.go_home_align.clear()
        for side in self.arms:
            q_start = np.clip(f_state[side]["q"], self.controllers[side].ik.lower, self.controllers[side].ik.upper)
            q_goal = np.clip(self.controllers[side].comfort_q, self.controllers[side].ik.lower, self.controllers[side].ik.upper)
            self.go_home_align[side] = QuinticAlignment(q_start, q_goal, duration_s=3.0)
            self.q_hold[side] = q_start.copy()
        self.go_home_start_t = now
        self.state = target_state
        self._emit_control_event(target_state.lower(), {"t_s": now - self._t0})

    def _check_leader_safe_start(self, l_state: dict[str, Any]) -> tuple[bool, str]:
        align_cfg = self.config.get("alignment", {})
        tol_deg = np.asarray(
            align_cfg.get("safe_start_tolerance_deg", [45.0, 45.0, 50.0, 50.0, 60.0, 45.0, 60.0]),
            dtype=float,
        ).reshape(7)
        tol_rad = np.deg2rad(tol_deg)
        for side in self.arms:
            comfort = self.controllers[side].comfort_q
            q_l = l_state[side].q
            diff = np.abs(q_l - comfort)
            over = diff > tol_rad
            if np.any(over):
                j = int(np.argmax(diff - tol_rad))
                return False, (
                    f"请移近主臂 {side} J{j+1} 到舒适区 "
                    f"(当前 {np.rad2deg(q_l[j]):+.0f}°, 目标 {np.rad2deg(comfort[j]):+.0f}°±{tol_deg[j]:.0f}°)"
                )
        return True, ""

    def _begin_leader_align_or_active(
        self,
        l_state: dict[str, Any],
        f_state: dict[str, dict[str, Any]],
        now: float,
        cur_mode: str,
        elapsed_total: float,
    ) -> None:
        align_cfg = self.config.get("alignment", {})
        if cur_mode == "ee_ik":
            ee_cfg = self.config.get("ee_ik", {})
            raw_dur = float(ee_cfg.get("align_duration_s", align_cfg.get("align_duration_s", 1.8)))
            dur = float(np.clip(raw_dur, 1.5, 2.0))
            self.target_align_start.clear()
            max_pos_dist = 0.0
            max_rot_dist = 0.0
            for side in self.arms:
                ctl = self.controllers[side]
                q_cur = np.clip(f_state[side]["q"], ctl.ik.lower, ctl.ik.upper)
                ctl.reset_reference(q_cur)
                T_start = self.kinematics[side].world_fk(q_cur)
                self.ee_mappers[side].engage(l_state[side].ee_pose, T_start)
                T_goal = self.ee_mappers[side].map(l_state[side].ee_pose)
                self.target_align_start[side] = T_start
                self.q_hold[side] = q_cur.copy()
                max_pos_dist = max(max_pos_dist, float(np.linalg.norm(T_goal[:3, 3] - T_start[:3, 3])))
                max_rot_dist = max(max_rot_dist, float(np.linalg.norm(so3_log(T_goal[:3, :3] @ T_start[:3, :3].T))))
            self.target_align_duration_s = 0.0 if (max_pos_dist < 0.01 and max_rot_dist < 0.05) else dur
            self.target_align_start_t = now
            self.state = "ALIGN_TARGET"
            self._emit_control_event("align_target", {"t_s": elapsed_total, "duration_s": self.target_align_duration_s})
            return

        dur = float(align_cfg.get("align_duration_s", self.config.get("joint", {}).get("align_duration_s", 2.0)))
        self.leader_align.clear()
        for side in self.arms:
            ctl = self.controllers[side]
            q_cur = np.clip(f_state[side]["q"], ctl.ik.lower, ctl.ik.upper)
            q_goal = self.joint_mappers[side].map_raw(l_state[side].q)
            self.leader_align[side] = QuinticAlignment(q_cur, q_goal, duration_s=dur)
            self.q_hold[side] = q_cur.copy()
        self.leader_align_start_t = now
        self.state = "ALIGN_LEADER"
        self._emit_control_event("align_leader", {"t_s": elapsed_total})

    def _start_go_rest(self, f_state: dict[str, dict[str, Any]], now: float) -> None:
        self.go_home_align.clear()
        for side in self.arms:
            ctl = self.controllers[side]
            q_start = np.clip(f_state[side]["q"], ctl.ik.lower, ctl.ik.upper)
            q_rest = np.clip(np.zeros(7, dtype=float), ctl.ik.lower + 0.02, ctl.ik.upper - 0.02)
            self.go_home_align[side] = QuinticAlignment(q_start, q_rest, duration_s=3.0)
            self.q_hold[side] = q_start.copy()
        self.go_home_start_t = now
        self.state = "GO_REST"
        self._emit_control_event("go_rest", {"t_s": now - self._t0})

    def _engage_mappers(self, l_state: dict[str, Any], f_state: dict[str, dict[str, Any]]) -> None:
        for side in self.arms:
            ctl = self.controllers[side]
            q_f = f_state[side]["q"]
            ctl.reset_reference(q_f)
            self.ee_mappers[side].engage(l_state[side].ee_pose, self.kinematics[side].world_fk(q_f))
            self.joint_mappers[side].engage(l_state[side].q, q_f)
            self.gripper_mappers[side].reset(f_state[side].get("gripper_width_m"))
        if self.residual_policy is not None:
            self.residual_policy.reset()

    def _emit_control_event(self, event: str, payload: dict[str, Any]) -> None:
        if self.bag_recorder is not None:
            self.bag_recorder.record("control", {"event": event, **payload})

    # ---- thread-safe external commands ---------------------------------
    def request_engage(self) -> None:
        with self._lock:
            self._pending_cmd = "engage"

    def request_pause(self) -> None:
        with self._lock:
            self._pending_cmd = "pause"

    def request_go_home(self) -> None:
        with self._lock:
            self._pending_cmd = "go_home"

    def request_go_rest(self) -> None:
        with self._lock:
            self._pending_cmd = "go_rest"

    def request_stop(self, reason: str = "用户停止") -> None:
        with self._lock:
            self.stop_reason = reason
            self._pending_cmd = "stop"
        self._stop_flag.set()

    def set_residual_scale(self, scale: float) -> None:
        s = float(np.clip(scale, 0.0, 1.0))
        with self._lock:
            for ctl in self.controllers.values():
                ctl.set_residual_scale(s)
            self._emit_control_event("residual_scale", {"scale": s})

    def set_mode(self, mode: str) -> None:
        if mode not in ("ee_ik", "joint"):
            raise ValueError(f"Unsupported mode {mode!r}")
        with self._lock:
            if self.mode != mode:
                self.mode = mode
                if self.state == "ACTIVE":
                    self._pending_cmd = "pause"
                self._emit_control_event("mode_change", {"mode": mode})

    def get_telemetry(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_telemetry)

    # ---- single deterministic control tick -----------------------------
    def step_once(self) -> bool:
        """Execute one control step. Returns False when session has finished stopping."""
        now = self.clock.monotonic()
        dt = max(1e-4, now - self._last_tick_t)
        self._last_tick_t = now
        elapsed_total = now - self._t0

        if hasattr(self.follower_bus, "poll_status"):
            if not self.execute or self.state == "PREVIEW":
                poll_ids = [i for side in self.arms for i in self.controllers[side].ids]
                poll_ids += [self.gripper_specs[side]["id"] for side in self.arms if side in self.gripper_specs]
                self.follower_bus.poll_status(poll_ids, spacing_s=0.0)
            elif self.state != "ACTIVE":
                g_ids = [self.gripper_specs[side]["id"] for side in self.arms if side in self.gripper_specs]
                if g_ids:
                    self.follower_bus.poll_status(g_ids, spacing_s=0.0)

        l_state = self.leader.step(now)
        profiles = {side: self.controllers[side].profile for side in self.arms}
        f_state = read_follower_state(
            self.follower_bus,
            profiles,
            self.arms,
            config=self.config,
            for_execution=self.execute,
            gripper_specs=self.gripper_specs,
            clock=self.clock,
        )
        if self.execute:
            for side in self.arms:
                self.controllers[side].require_enabled(self.follower_bus)
                self.controllers[side].check_feedback(f_state[side])

        with self._lock:
            cmd = self._pending_cmd
            self._pending_cmd = None
            cur_mode = self.mode

        if cmd == "stop":
            self.status_hint = ""
            for side in self.arms:
                self.q_hold[side] = f_state[side]["q"].copy()
                if "gripper_deg" in f_state[side]:
                    self.gripper_hold_deg[side] = float(f_state[side]["gripper_deg"])
            if self.residual_policy is not None:
                self.residual_policy.reset()
            self.leader.stop(now, self.stop_reason or "停止")
            self.state = "STOPPING"
            self._emit_control_event("stop", {"reason": self.stop_reason})
        elif cmd == "go_home" and self.execute:
            self.status_hint = ""
            self._start_go_home(f_state, now)
        elif cmd == "go_rest" and self.execute:
            self.status_hint = ""
            self._start_go_rest(f_state, now)
        elif cmd == "pause" and self.execute:
            self.status_hint = ""
            for side in self.arms:
                self.q_hold[side] = f_state[side]["q"].copy()
                if "gripper_deg" in f_state[side]:
                    self.gripper_hold_deg[side] = float(f_state[side]["gripper_deg"])
            if self.residual_policy is not None:
                self.residual_policy.reset()
            self.state = "PAUSED"
            self._emit_control_event("pause", {"t_s": elapsed_total})
        elif cmd == "engage" and self.execute:
            align_cfg = self.config.get("alignment", {})
            ok, reason = (
                self._check_leader_safe_start(l_state)
                if align_cfg.get("safe_start_check", True)
                else (True, "")
            )
            if not ok:
                self.status_hint = reason
                for side in self.arms:
                    self.q_hold[side] = f_state[side]["q"].copy()
                self.state = "PAUSED"
                self._emit_control_event("engage_rejected", {"reason": reason})
            else:
                self.status_hint = ""
                self._begin_leader_align_or_active(l_state, f_state, now, cur_mode, elapsed_total)

        # Compute outputs for all selected arms
        arm_outputs: dict[str, dict[str, Any]] = {}
        if self.state in ("GO_HOME", "GO_REST"):
            home_elapsed = now - self.go_home_start_t
            all_done = True
            for side in self.arms:
                ctl = self.controllers[side]
                align = self.go_home_align[side]
                q_ref, dq_ref = align.sample(home_elapsed)
                if not align.finished(home_elapsed):
                    all_done = False
                other_q = {s: f_state[s]["q"] for s in self.arms if s != side}
                q_ref, dq_ref, raw_ff, limited_ff = ctl.step_joint(
                    f_state[side], q_ref, dq_ref, self.collision, dt, other_q=other_q
                )
                arm_outputs[side] = {
                    "q_ref": q_ref,
                    "dq_ref": dq_ref,
                    "limited_ff": limited_ff,
                    "ik_pos_err": None,
                    "ik_rot_err": None,
                    "grip_target_m": f_state[side].get("gripper_width_m"),
                    "grip_target_deg": self.gripper_hold_deg.get(side),
                }
            if all_done:
                for side in self.arms:
                    self.q_hold[side] = f_state[side]["q"].copy()
                done_evt = "go_home_done" if self.state == "GO_HOME" else "go_rest_done"
                self.state = "PAUSED"
                self._emit_control_event(done_evt, {"t_s": elapsed_total})

        elif self.state == "ALIGN_TARGET":
            align_elapsed = now - self.target_align_start_t
            dur = self.target_align_duration_s
            u = float(np.clip(align_elapsed / dur, 0.0, 1.0)) if dur > 1e-6 else 1.0
            s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
            max_pos_err = 0.0
            for side in self.arms:
                ctl = self.controllers[side]
                T_start = self.target_align_start[side]
                T_goal = self.ee_mappers[side].map(l_state[side].ee_pose)
                T_interp = np.eye(4, dtype=float)
                T_interp[:3, 3] = T_start[:3, 3] + s * (T_goal[:3, 3] - T_start[:3, 3])
                T_interp[:3, :3] = so3_exp(s * so3_log(T_goal[:3, :3] @ T_start[:3, :3].T)) @ T_start[:3, :3]
                other_q = {o: f_state[o]["q"] for o in self.arms if o != side}
                q_ref, dq_ref, _, limited_ff, ik_pos_err, ik_rot_err = ctl.step_ik(
                    f_state[side], T_interp, self.collision, dt, other_q=other_q, check_tracking=bool(self.execute)
                )
                self.q_hold[side] = f_state[side]["q"].copy()
                f_tcp = self.kinematics[side].world_fk(f_state[side]["q"])
                max_pos_err = max(max_pos_err, float(np.linalg.norm(T_goal[:3, 3] - f_tcp[:3, 3])))
                arm_outputs[side] = {
                    "q_ref": q_ref,
                    "dq_ref": dq_ref,
                    "limited_ff": limited_ff,
                    "ik_pos_err": ik_pos_err,
                    "ik_rot_err": ik_rot_err,
                    "grip_target_m": f_state[side].get("gripper_width_m"),
                    "grip_target_deg": self.gripper_hold_deg.get(side),
                }
            if (align_elapsed >= dur and max_pos_err < 0.02) or (align_elapsed > dur + 0.5):
                for side in self.arms:
                    self.q_hold[side] = f_state[side]["q"].copy()
                    self.gripper_mappers[side].reset(f_state[side].get("gripper_width_m"))
                    self.joint_mappers[side].engage(l_state[side].q, f_state[side]["q"])
                if self.residual_policy is not None:
                    self.residual_policy.reset()
                self.state = "ACTIVE"
                self._emit_control_event("engage", {"t_s": elapsed_total, "mode": cur_mode})

        elif self.state == "ALIGN_LEADER":
            align_cfg = self.config.get("alignment", {})
            align_tol_deg = float(align_cfg.get("align_tolerance_deg", 5.0))
            align_tol_rad = np.deg2rad(align_tol_deg)
            align_elapsed = now - self.leader_align_start_t
            all_finished = True
            max_err = 0.0
            for side in self.arms:
                ctl = self.controllers[side]
                align = self.leader_align[side]
                q_ref, dq_ref = align.sample(align_elapsed)
                if not align.finished(align_elapsed):
                    all_finished = False
                q_goal_live = self.joint_mappers[side].map_raw(l_state[side].q)
                max_err = max(max_err, float(np.max(np.abs(f_state[side]["q"] - q_goal_live))))
                other_q = {s: f_state[s]["q"] for s in self.arms if s != side}
                q_ref, dq_ref, _, limited_ff = ctl.step_joint(
                    f_state[side], q_ref, dq_ref, self.collision, dt, other_q=other_q
                )
                arm_outputs[side] = {
                    "q_ref": q_ref,
                    "dq_ref": dq_ref,
                    "limited_ff": limited_ff,
                    "ik_pos_err": None,
                    "ik_rot_err": None,
                    "grip_target_m": f_state[side].get("gripper_width_m"),
                    "grip_target_deg": self.gripper_hold_deg.get(side),
                }
            if all_finished:
                if max_err <= align_tol_rad:
                    self._engage_mappers(l_state, f_state)
                    self.state = "ACTIVE"
                    self._emit_control_event("engage", {"t_s": elapsed_total, "mode": cur_mode})
                elif align_elapsed > max(align.duration for align in self.leader_align.values()) + 1.5:
                    for side in self.arms:
                        self.q_hold[side] = f_state[side]["q"].copy()
                    self.status_hint = f"对齐误差 {np.rad2deg(max_err):.1f}° > {align_tol_deg:g}°"
                    self.state = "PAUSED"
                    self._emit_control_event("align_timeout", {"err_deg": float(np.rad2deg(max_err))})
                else:
                    # Smooth catch-up if leader moved slightly during quintic
                    dur = max(0.3, float(align_cfg.get("align_duration_s", 2.0)) * 0.25)
                    for side in self.arms:
                        ctl = self.controllers[side]
                        q_cur = np.clip(f_state[side]["q"], ctl.ik.lower, ctl.ik.upper)
                        q_goal_live = self.joint_mappers[side].map_raw(l_state[side].q)
                        self.leader_align[side] = QuinticAlignment(q_cur, q_goal_live, duration_s=dur)
                    self.leader_align_start_t = now

        elif self.state in ("PAUSED", "STOPPING"):
            for side in self.arms:
                ctl = self.controllers[side]
                q_ref, dq_ref, _, limited_ff = ctl.hold(f_state[side], self.q_hold[side], dt)
                arm_outputs[side] = {
                    "q_ref": q_ref,
                    "dq_ref": dq_ref,
                    "limited_ff": limited_ff,
                    "ik_pos_err": None,
                    "ik_rot_err": None,
                    "grip_target_m": f_state[side].get("gripper_width_m"),
                    "grip_target_deg": self.gripper_hold_deg.get(side),
                }

        else:  # ACTIVE or PREVIEW
            check_tracking = bool(self.execute and self.state != "PREVIEW")
            for side in self.arms:
                ctl = self.controllers[side]
                other_q = {s: f_state[s]["q"] for s in self.arms if s != side}
                if cur_mode == "ee_ik":
                    target_world = self.ee_mappers[side].map(l_state[side].ee_pose)
                    q_ref, dq_ref, _, limited_ff, ik_pos_err, ik_rot_err = ctl.step_ik(
                        f_state[side], target_world, self.collision, dt, other_q=other_q, check_tracking=check_tracking
                    )
                else:
                    q_j, dq_j, _ = self.joint_mappers[side].step(l_state[side].q, dt)
                    q_ref, dq_ref, _, limited_ff = ctl.step_joint(
                        f_state[side], q_j, dq_j, self.collision, dt, other_q=other_q, check_tracking=check_tracking
                    )
                    ik_pos_err, ik_rot_err = None, None

                grip_target_m = None
                grip_target_deg = None
                if self.gripper_enabled and side in self.gripper_specs and f_state[side].get("gripper_online"):
                    g_cfg = self.config["follower_grippers"][side]
                    grip_target_m, grip_target_deg = self.gripper_mappers[side].step(
                        l_state[side].gripper_norm, dt, self.gripper_specs[side], g_cfg
                    )
                arm_outputs[side] = {
                    "q_ref": q_ref,
                    "dq_ref": dq_ref,
                    "limited_ff": limited_ff,
                    "ik_pos_err": ik_pos_err,
                    "ik_rot_err": ik_rot_err,
                    "grip_target_m": grip_target_m,
                    "grip_target_deg": grip_target_deg,
                }

        # Send commands on follower if executing
        if self.execute and self.state != "PREVIEW":
            for side in self.arms:
                ctl = self.controllers[side]
                out = arm_outputs[side]
                motor_ff = ctl.arm.torque_to_motor(out["limited_ff"])
                ctl.send(self.follower_bus, out["q_ref"], out["dq_ref"], motor_ff, ctl.mit_kp, ctl.mit_kd)
                if (
                    self.gripper_enabled
                    and side in self.gripper_specs
                    and f_state[side].get("gripper_online")
                    and out["grip_target_deg"] is not None
                ):
                    g_spec = self.gripper_specs[side]
                    g_cfg = self.config["follower_grippers"][side]
                    (g_frame,) = impedance(
                        g_spec["id"],
                        float(out["grip_target_deg"]),
                        0.0,
                        float(g_cfg.get("feedforward_nm", 0.0)),
                        float(g_cfg.get("kp", 4.0)),
                        float(g_cfg.get("kd", 0.2)),
                        spec=g_spec["spec"],
                    )
                    self.follower_bus.send(g_frame)

        # Record CSV and ROS2 state
        if self.csv_recorder is not None:
            for side in self.arms:
                out = arm_outputs[side]
                self.csv_recorder.record_tick(
                    t_s=elapsed_total,
                    dt_s=dt,
                    mode=cur_mode,
                    state=self.state,
                    side=side,
                    leader_q=l_state[side].q,
                    leader_dq=l_state[side].dq,
                    leader_tau_fb=l_state[side].tau_fb,
                    leader_tau_cmd=l_state[side].tau_cmd,
                    leader_grip_norm=l_state[side].gripper_norm,
                    follower_q=f_state[side]["q"],
                    follower_dq=f_state[side]["dq"],
                    follower_tau_fb=self.controllers[side].arm.torque_from_motor(f_state[side]["torque"]),
                    follower_tau_ff=out["limited_ff"],
                    follower_q_des=out["q_ref"],
                    follower_dq_des=out["dq_ref"],
                    residual_delta_q=self.controllers[side].last_residual_delta_q,
                    follower_grip_width_m=f_state[side].get("gripper_width_m"),
                    follower_grip_target_m=out["grip_target_m"],
                    ik_pos_err_m=out["ik_pos_err"],
                    ik_rot_err_rad=out["ik_rot_err"],
                )

        if self.bag_recorder is not None:
            self.bag_recorder.record(
                "state",
                {
                    "t_s": elapsed_total,
                    "mode": cur_mode,
                    "state": self.state,
                    "arms": {
                        side: {
                            "l_q": l_state[side].q,
                            "l_dq": l_state[side].dq,
                            "l_tau_fb": l_state[side].tau_fb,
                            "l_tau_cmd": l_state[side].tau_cmd,
                            "l_grip_norm": l_state[side].gripper_norm,
                            "f_q": f_state[side]["q"],
                            "f_dq": f_state[side]["dq"],
                            "f_tau_fb": self.controllers[side].arm.torque_from_motor(f_state[side]["torque"]),
                            "f_tau_ff": arm_outputs[side]["limited_ff"],
                            "f_q_des": arm_outputs[side]["q_ref"],
                            "f_dq_des": arm_outputs[side]["dq_ref"],
                            "f_res_dq": self.controllers[side].last_residual_delta_q,
                            "f_grip_width_m": f_state[side].get("gripper_width_m"),
                            "f_grip_target_m": arm_outputs[side]["grip_target_m"],
                        }
                        for side in self.arms
                    },
                },
            )

        self._tick_count += 1
        self._actual_hz = 1.0 / dt if dt > 0 else self.rate_hz
        telemetry = {
            "t_s": elapsed_total,
            "hz": self._actual_hz,
            "state": self.state,
            "status_hint": self.status_hint,
            "mode": cur_mode,
            "execute": self.execute,
            "error": self.error_message,
            "leader_retries": getattr(self.leader.bus, "retries", 0),
            "follower_retries": getattr(self.follower_bus, "retries", 0),
            "arms": {
                side: {
                    "leader_q_deg": np.rad2deg(l_state[side].q),
                    "follower_q_deg": np.rad2deg(f_state[side]["q"]),
                    "target_q_deg": np.rad2deg(arm_outputs[side]["q_ref"]),
                    "leader_grip_norm": l_state[side].gripper_norm,
                    "leader_grip_deg": l_state[side].gripper_deg,
                    "follower_grip_width_m": f_state[side].get("gripper_width_m"),
                    "ik_pos_err_mm": (arm_outputs[side]["ik_pos_err"] * 1000.0) if arm_outputs[side]["ik_pos_err"] is not None else None,
                    "limit_margin_deg": float(np.rad2deg(np.min(np.minimum(
                        f_state[side]["q"] - self.kinematics[side].lower,
                        self.kinematics[side].upper - f_state[side]["q"],
                    )))),
                }
                for side in self.arms
            },
        }
        with self._lock:
            self._latest_telemetry = telemetry

        if self.state == "STOPPING":
            if not self.execute or self.leader.finished(now):
                return False
        return True

    def run_loop(self) -> None:
        """Blocking 100 Hz teleoperation loop until stopped or faulted."""
        next_t = self.clock.monotonic()
        try:
            while True:
                next_t += self.dt
                sleep_s = next_t - self.clock.monotonic()
                if sleep_s > 0.0:
                    self.clock.sleep(sleep_s)
                if self.clock.monotonic() - next_t > 0.05:
                    next_t = self.clock.monotonic()
                if not self.step_once():
                    break
        except BaseException as exc:
            self.error_message = str(exc)
            self.state = "FAULT"
            with self._lock:
                self._latest_telemetry["state"] = "FAULT"
                self._latest_telemetry["error"] = self.error_message
            if self.execute and self.follower_bus is not None:
                # Safe passive damping fallback on fault: zero kp/tff, gentle kd
                try:
                    for side in self.arms:
                        ctl = self.controllers[side]
                        ctl.send(
                            self.follower_bus,
                            self.q_hold.get(side, ctl.comfort_q),
                            np.zeros(7),
                            np.zeros(7),
                            np.zeros(7),
                            np.minimum(ctl.mit_kd, 1.0),
                        )
                except Exception:
                    pass
            raise

    def start_background(self) -> None:
        if self._loop_thread is not None and self._loop_thread.is_alive():
            return
        self._stop_flag.clear()
        self.open()
        self._loop_thread = threading.Thread(target=self._background_target, name="teleop-session", daemon=True)
        self._loop_thread.start()

    def _background_target(self) -> None:
        try:
            self.run_loop()
        except Exception:
            pass
        finally:
            self.close()

    def stop_background(self, reason: str = "停止") -> None:
        self.request_stop(reason)
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=3.0)
            self._loop_thread = None

    def close(self) -> None:
        extra_meta = {
            "end": datetime.now().isoformat(),
            "error": self.error_message,
            "stop_reason": self.stop_reason,
            "leader_retries": getattr(self.leader.bus, "retries", 0) if self.leader and self.leader.bus else 0,
            "follower_retries": getattr(self.follower_bus, "retries", 0) if self.follower_bus else 0,
        }
        try:
            if self.bag_recorder is not None:
                try:
                    self.bag_recorder.__exit__(None, None, None)
                finally:
                    self.bag_recorder = None
        finally:
            try:
                if self.csv_recorder is not None:
                    self.csv_recorder.close(extra_meta)
                    self.csv_recorder = None
            finally:
                try:
                    if self.leader is not None:
                        self.leader.close()
                        self.leader = None
                finally:
                    if self.follower_bus is not None:
                        self.follower_bus.close()
                        self.follower_bus = None
