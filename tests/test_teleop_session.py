"""Virtual CAN bus integration tests for TeleopSession (ee_ik, joint, RL, grippers, CSV)."""
from __future__ import annotations

import copy
import csv
import json
import numpy as np

from bimanual_teleop import CONFIGS_DIR
from bimanual_teleop.follower.hm_protocol import ERROR_ENABLED
from bimanual_teleop.follower.model import load_arm as load_follower_arm
from bimanual_teleop.leader.model import load_arm as load_leader_arm
from bimanual_teleop.teleop.config import load_teleop_config
from bimanual_teleop.teleop.session import TeleopSession


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def monotonic(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += max(0.0, float(dt))


class VirtualLeaderBus:
    def __init__(self, interface: str, clock: FakeClock, *, require_enable_first: bool = False):
        self.interface = interface
        self.clock = clock
        self.retries = 0
        self.counts = {}
        self.frame_observer = None
        self.sent_frames: list[bytes] = []
        self.require_enable_first = require_enable_first
        self.enabled_feedback_ids: set[int] = set()
        self.mode_calls: list[tuple[tuple[int, ...], int]] = []
        self.call_order: list[str] = []
        self.q_by_arm = {
            "left": np.array([-0.10, -0.50, -0.05 + np.deg2rad(89.4273), 0.90, np.deg2rad(-86.7483), 0.04, 0.0]),
            "right": np.array([0.10, 0.50, 0.05, 0.90, 0.0, 0.04, 0.0]),
        }
        self.gripper_deg = {8: 30.0, 16: 45.0}
        self.models = {
            "left": load_leader_arm("left"),
            "right": load_leader_arm("right"),
        }

    def start(self):
        return self

    def close(self):
        pass

    def snapshot(self, ids):
        out = {}
        for arm, m in self.models.items():
            degs = m.q_to_motor(self.q_by_arm[arm])
            for mid, d in zip(m.ids, degs):
                if mid in ids and (not self.require_enable_first or mid in self.enabled_feedback_ids):
                    out[mid] = (self.clock.monotonic(), float(d), 0.0, 0.0)
        for gid, gdeg in self.gripper_deg.items():
            if gid in ids and (not self.require_enable_first or gid in self.enabled_feedback_ids):
                out[gid] = (self.clock.monotonic(), float(gdeg), 0.0, 0.0)
        return {i: out.get(i) for i in ids}

    def send(self, frame: bytes, timeout: float = 0.02):
        self.sent_frames.append(frame)

    def enable_feedback(self, ids, period_ms: int = 10):
        self.call_order.append("enable_feedback")
        self.enabled_feedback_ids.update(ids)

    def set_mode(self, ids, mode: int):
        self.mode_calls.append((tuple(ids), mode))

    def ensure_closed_loop(self, ids, timeout: float = 0.5):
        self.call_order.append("ensure_closed_loop")
        # Pretend left arm (9..15) is idle (1) and right arm (1..7) is already closed-loop (2)
        to_enable = [i for i in ids if i >= 9]
        if to_enable:
            self.set_mode(to_enable, 2)
        return to_enable


class VirtualFollowerBus:
    def __init__(self, interface: str, specs, clock: FakeClock):
        self.interface = interface
        self.id_map, self.master_map = specs
        self.clock = clock
        self.retries = 0
        self.counts = {}
        self.frame_observer = None
        self.sent_frames: list[bytes] = []
        self.q_by_arm = {
            "left": np.array([-0.10, -0.50, -0.05, 0.90, 0.0, 0.04, 0.0]),
            "right": np.array([0.10, 0.50, 0.05, 0.90, 0.0, 0.04, 0.0]),
        }
        self.gripper_deg = {8: -30.0, 16: -30.0}
        self.models = {
            "left": load_follower_arm("left"),
            "right": load_follower_arm("right"),
        }

    def start(self):
        return self

    def close(self):
        pass

    def poll_status(self, ids, spacing_s: float = 0.0):
        pass

    def enable(self, ids):
        pass

    def check_faults(self, ids):
        return {}

    def meta_snapshot(self, ids):
        return {i: (ERROR_ENABLED, 30, 32) for i in ids if i in self.id_map}

    def snapshot(self, ids):
        out = {}
        for arm, m in self.models.items():
            degs = m.q_to_motor(self.q_by_arm[arm])
            for mid, d in zip(m.ids, degs):
                if mid in ids and mid in self.id_map:
                    out[mid] = (self.clock.monotonic(), float(d), 0.0, 0.1)
        for gid, gdeg in self.gripper_deg.items():
            if gid in ids and gid in self.id_map:
                out[gid] = (self.clock.monotonic(), float(gdeg), 0.0, 0.0)
        return {i: out.get(i) for i in ids}

    def send(self, frame: bytes, timeout: float = 0.02):
        self.sent_frames.append(frame)


def test_teleop_session_ee_ik_with_residual_and_csv(tmp_path):
    clock = FakeClock()
    cfg = copy.deepcopy(load_teleop_config(CONFIGS_DIR / "teleop.json"))
    cfg["mode"] = "ee_ik"
    cfg["residual_rl"]["enabled"] = True
    cfg["residual_rl"]["scale"] = 0.5
    topo = {"leader": "vcan_l_ee", "follower_left": "vcan_fl_ee", "follower_right": "vcan_fr_ee"}

    l_buses = []
    f_buses = []

    def make_l(iface):
        b = VirtualLeaderBus(iface, clock, require_enable_first=True)
        l_buses.append(b)
        return b

    def make_f(iface, specs):
        b = VirtualFollowerBus(iface, specs, clock)
        f_buses.append(b)
        return b

    run_dir = tmp_path / "run_ee"
    sess = TeleopSession(
        cfg,
        topo,
        arms=("left", "right"),
        execute=True,
        go_home=False,
        record_csv=True,
        record_bag=False,
        run_dir=run_dir,
        leader_bus_factory=make_l,
        follower_bus_factory=make_f,
        clock=clock,
    )
    sess.open()
    try:
        assert sess.state == "PAUSED"
        assert set(range(1, 17)).issubset(l_buses[0].enabled_feedback_ids)
        assert l_buses[0].call_order[0] == "ensure_closed_loop"
        assert "enable_feedback" in l_buses[0].call_order[1:]
        # Only idle motors (9..15) should receive set_mode(..., 2); already-enabled (1..7) must be skipped
        assert l_buses[0].mode_calls == [((9, 10, 11, 12, 13, 14, 15), 2)]
        clock.sleep(0.01)
        assert sess.step_once()

        sess.request_engage()
        clock.sleep(0.01)
        assert sess.step_once()
        assert sess.state == "ACTIVE"

        # Simulate leader movement and check residual delta_q is active & bounded
        for _ in range(10):
            l_buses[0].q_by_arm["right"][3] += 0.01
            clock.sleep(0.01)
            assert sess.step_once()
            assert np.all(np.abs(sess.controllers["right"].last_residual_delta_q) <= 0.08 * 0.5 + 1e-6)

        # Pause resets residual policy history and sets delta_q back to 0
        sess.request_pause()
        clock.sleep(0.01)
        assert sess.step_once()
        assert sess.state == "PAUSED"
        assert np.allclose(sess.controllers["right"].last_residual_delta_q, 0.0)

        # Go Rest smoothly moves follower to natural hang and transitions back to PAUSED
        sess.request_go_rest()
        clock.sleep(0.01)
        assert sess.step_once()
        assert sess.state == "GO_REST"
        for _ in range(320):
            clock.sleep(0.01)
            assert sess.step_once()
            for side in ("left", "right"):
                f_buses[0].q_by_arm[side] = sess.go_home_align[side].sample(clock.monotonic() - sess.go_home_start_t)[0]
            if sess.state == "PAUSED":
                break
        assert sess.state == "PAUSED"
    finally:
        sess.close()

    assert (run_dir / "log.csv").is_file()
    assert (run_dir / "meta.json").is_file()
    with (run_dir / "log.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 0
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["mode"] == "ee_ik"
    assert len(l_buses[0].sent_frames) > 0
    assert sum(len(b.sent_frames) for b in f_buses) > 0


def test_teleop_session_joint_mode_preview(tmp_path):
    clock = FakeClock()
    cfg = copy.deepcopy(load_teleop_config(CONFIGS_DIR / "teleop.json"))
    cfg["mode"] = "joint"
    topo = {"leader": "vcan_l_joint_prev", "follower_left": "vcan_fl_jp", "follower_right": "vcan_fr_jp"}

    l_buses = []
    f_buses = []
    run_dir = tmp_path / "run_joint_preview"
    sess = TeleopSession(
        cfg,
        topo,
        arms=("right",),
        execute=False,
        record_csv=True,
        run_dir=run_dir,
        leader_bus_factory=lambda iface: l_buses.append(VirtualLeaderBus(iface, clock)) or l_buses[-1],
        follower_bus_factory=lambda iface, specs: f_buses.append(VirtualFollowerBus(iface, specs, clock)) or f_buses[-1],
        clock=clock,
    )
    sess.open()
    assert sess.state == "PREVIEW"
    # Even with a huge leader-follower joint discrepancy (-1.5 rad vs +0.9 rad), PREVIEW must not fault
    l_buses[0].q_by_arm["right"][4] = -1.5
    f_buses[0].q_by_arm["right"][4] = 0.0
    for _ in range(220):
        clock.sleep(0.01)
        assert sess.step_once()
    sess.close()

    # Read-only preview sends zero torque/impedance frames
    assert len(l_buses[0].sent_frames) == 0
    assert len(f_buses[0].sent_frames) == 0
    assert (run_dir / "log.csv").is_file()


def test_leader_never_reenables_already_enabled_motors():
    import struct
    from bimanual_teleop.leader.canbus import Bus as LeaderBus
    from bimanual_teleop.leader.protocol import (
        ADDR_RUN_MODE,
        CMD_FEEDBACK,
        FRAME,
        MODE_CLOSED_LOOP,
        PARAM_STATE_HEADER,
        STATE_CLOSED_LOOP,
        STATE_IDLE,
        can_id,
        decode_feedback,
        decode_state_reply,
        read_state_query,
    )

    # 1) State query reply (30002) is decoded as state (1=idle, 8=closed_loop), NOT angle feedback
    reply_idle = FRAME.pack(can_id(9, CMD_FEEDBACK), 8, PARAM_STATE_HEADER + struct.pack("<I", STATE_IDLE))
    reply_enabled = FRAME.pack(can_id(1, CMD_FEEDBACK), 8, PARAM_STATE_HEADER + struct.pack("<I", STATE_CLOSED_LOOP))
    reply_zero_hdr = FRAME.pack(can_id(3, CMD_FEEDBACK), 8, bytes(4) + struct.pack("<I", STATE_CLOSED_LOOP))
    assert decode_state_reply(reply_idle) == (9, STATE_IDLE)
    assert decode_state_reply(reply_enabled) == (1, STATE_CLOSED_LOOP)
    assert decode_state_reply(reply_zero_hdr, accept_zero_header=False) is None
    assert decode_state_reply(reply_zero_hdr, accept_zero_header=True) == (3, STATE_CLOSED_LOOP)
    assert decode_feedback(reply_idle) is None
    assert decode_feedback(reply_enabled) is None

    # Active 0x1E angle frame (0.0 deg) is decoded as feedback, NOT state reply
    fb_zero = FRAME.pack(can_id(1, CMD_FEEDBACK), 8, struct.pack("<fhh", 0.0, 0, 0))
    assert decode_state_reply(fb_zero) is None
    assert decode_feedback(fb_zero)[0] == 1

    # 2) Bus.ensure_closed_loop only sends set_mode to STATE_IDLE (1) motors, skips STATE_CLOSED_LOOP (8)
    bus = object.__new__(LeaderBus)
    bus.lock = __import__("threading").Lock()
    bus.states = {}
    sent = []

    def fake_send(frame, timeout=0.02):
        sent.append(frame)
        ident, _, data = FRAME.unpack(frame)
        if data[:4] == PARAM_STATE_HEADER and (ident & 0x1F) == CMD_FEEDBACK:
            node = ident >> 5
            st = STATE_IDLE if node == 9 else STATE_CLOSED_LOOP
            bus.states[node] = (__import__("time").monotonic(), st)

    bus.send = fake_send
    bus.set_mode = lambda ids, mode: sent.append(("set_mode", tuple(ids), mode))

    enabled = bus.ensure_closed_loop([1, 2, 9], timeout=0.1)
    assert enabled == [9]
    assert ("set_mode", (9,), MODE_CLOSED_LOOP) in sent
    # Verify motor 1 & 2 were NEVER sent set_mode
    assert not any(isinstance(x, tuple) and x[0] == "set_mode" and (1 in x[1] or 2 in x[1]) for x in sent)

    # 3) When all motors are already enabled (8), set_mode is not called at all
    sent.clear()
    bus.send = lambda frame, timeout=0.02: bus.states.__setitem__(
        FRAME.unpack(frame)[0] >> 5, (__import__("time").monotonic(), STATE_CLOSED_LOOP)
    )
    assert bus.ensure_closed_loop([1, 2], timeout=0.1) == []
    assert sent == []
    assert read_state_query(1) != b""


def test_leader_zero_offset_and_safe_start_alignment_pipeline(tmp_path):
    clock = FakeClock()
    cfg = copy.deepcopy(load_teleop_config(CONFIGS_DIR / "teleop.json"))
    cfg["mode"] = "joint"
    cfg["residual_rl"]["enabled"] = False
    topo = {"leader": "vcan_l_align", "follower_left": "vcan_fl_align", "follower_right": "vcan_fr_align"}

    l_buses = []
    f_buses = []
    sess = TeleopSession(
        cfg,
        topo,
        arms=("left", "right"),
        execute=True,
        go_home=False,
        record_csv=False,
        run_dir=tmp_path / "run_align",
        leader_bus_factory=lambda iface: l_buses.append(VirtualLeaderBus(iface, clock)) or l_buses[-1],
        follower_bus_factory=lambda iface, specs: f_buses.append(VirtualFollowerBus(iface, specs, clock)) or f_buses[-1],
        clock=clock,
    )
    sess.open()
    try:
        # 1) Verify left J3 (+89.4273°) and J5 (-86.7483°) model pose maps to ~0° in teleop coordinates
        l_buses[0].q_by_arm["left"] = np.array([0.0, 0.0, np.deg2rad(89.4273), 0.0, np.deg2rad(-86.7483), 0.0, 0.0])
        l_state = sess.leader.step(clock.monotonic())
        assert np.allclose(l_state["left"].q, 0.0, atol=1e-4)

        # 2) Follower starts far from comfort_q (at natural hang ~0), leader left is in comfort zone, right J4 is OUTSIDE safe zone
        for fb in f_buses:
            fb.q_by_arm["left"] = np.zeros(7)
            fb.q_by_arm["right"] = np.zeros(7)
        l_buses[0].q_by_arm["left"] = np.array([-0.10, -0.50, -0.05 + np.deg2rad(89.4273), 0.90, np.deg2rad(-86.7483), 0.04, 0.0])
        l_buses[0].q_by_arm["right"] = np.array([0.10, 0.50, 0.05, -0.80, 0.0, 0.04, 0.0])
        sess.request_engage()
        clock.sleep(0.01)
        assert sess.step_once()
        assert sess.state == "PAUSED"
        assert "请移近主臂 right J4" in sess.status_hint

        # 3) Move leader inside safe start comfort zone (slightly offset from comfort_q) -> ALIGN_LEADER -> ACTIVE
        l_buses[0].q_by_arm["left"] = np.array([-0.10, -0.50, -0.05 + np.deg2rad(89.4273), 0.85, np.deg2rad(-86.7483), 0.04, 0.0])
        l_buses[0].q_by_arm["right"] = np.array([0.10, 0.50, 0.05, 0.85, 0.0, 0.04, 0.0])
        sess.request_engage()
        clock.sleep(0.01)
        assert sess.step_once()
        assert sess.state == "ALIGN_LEADER"
        assert sess.status_hint == ""

        seen_states = [sess.state]
        for _ in range(600):
            clock.sleep(0.01)
            assert sess.step_once()
            if sess.state == "ALIGN_LEADER":
                for fb in f_buses:
                    for side in ("left", "right"):
                        fb.q_by_arm[side] = sess.leader_align[side].sample(clock.monotonic() - sess.leader_align_start_t)[0]
            if sess.state not in seen_states:
                seen_states.append(sess.state)
            if sess.state == "ACTIVE":
                break

        assert seen_states == ["ALIGN_LEADER", "ACTIVE"]
    finally:
        sess.close()


def test_ee_ik_fixed_anchor_direct_align_target_pipeline(tmp_path):
    clock = FakeClock()
    cfg = copy.deepcopy(load_teleop_config(CONFIGS_DIR / "teleop.json"))
    cfg["mode"] = "ee_ik"
    cfg["ee_ik"]["fixed_anchor"] = True
    cfg["residual_rl"]["enabled"] = False
    topo = {"leader": "vcan_l_ee_align", "follower_left": "vcan_fl_ee_align", "follower_right": "vcan_fr_ee_align"}

    l_buses = []
    f_buses = []
    run_dir = tmp_path / "run_ee_align"
    sess = TeleopSession(
        cfg,
        topo,
        arms=("left", "right"),
        execute=True,
        go_home=False,
        record_csv=True,
        record_bag=False,
        run_dir=run_dir,
        leader_bus_factory=lambda iface: l_buses.append(VirtualLeaderBus(iface, clock)) or l_buses[-1],
        follower_bus_factory=lambda iface, specs: f_buses.append(VirtualFollowerBus(iface, specs, clock)) or f_buses[-1],
        clock=clock,
    )
    sess.open()
    try:
        # Start follower away from comfort_q (e.g. J2/J4 displaced by >20 deg)
        for fb in f_buses:
            fb.q_by_arm["left"] = np.array([-0.10, -0.30, -0.05, 0.50, 0.0, 0.04, 0.0])
            fb.q_by_arm["right"] = np.array([0.10, 0.30, 0.05, 0.50, 0.0, 0.04, 0.0])
        # Keep leader at comfort_q (+ zero_offset) so fixed-anchor target is world_fk(comfort_q)
        l_buses[0].q_by_arm["left"] = np.array([-0.10, -0.50, -0.05 + np.deg2rad(89.4273), 0.90, np.deg2rad(-86.7483), 0.04, 0.0])
        l_buses[0].q_by_arm["right"] = np.array([0.10, 0.50, 0.05, 0.90, 0.0, 0.04, 0.0])
        clock.sleep(0.01)
        assert sess.step_once()
        assert sess.state == "PAUSED"

        sess.request_engage()
        clock.sleep(0.01)
        assert sess.step_once()
        assert sess.state == "ALIGN_TARGET"
        assert sess.target_align_duration_s >= 1.5

        seen_states = [sess.state]
        for _ in range(300):
            clock.sleep(0.01)
            assert sess.step_once()
            telem = sess.get_telemetry()
            for fb in f_buses:
                for side in ("left", "right"):
                    fb.q_by_arm[side] = np.deg2rad(telem["arms"][side]["target_q_deg"])
            if sess.state not in seen_states:
                seen_states.append(sess.state)
            if sess.state == "ACTIVE":
                break

        assert seen_states == ["ALIGN_TARGET", "ACTIVE"]

        # Verify follower converged toward fixed-anchor comfort_q TCP, not initial displaced pose
        for side in ("left", "right"):
            expected_tcp = sess.kinematics[side].world_fk(sess.controllers[side].comfort_q)
            actual_tcp = sess.kinematics[side].world_fk(f_buses[0].q_by_arm[side])
            assert np.linalg.norm(actual_tcp[:3, 3] - expected_tcp[:3, 3]) < 0.02
    finally:
        sess.close()

    with (run_dir / "log.csv").open("r", encoding="utf-8") as fh:
        align_rows = [r for r in csv.DictReader(fh) if r["state"] == "ALIGN_TARGET"]
    assert len(align_rows) > 0
    for r in align_rows:
        f_q = np.array([float(r[f"f_q_{j}"]) for j in range(7)])
        f_q_des = np.array([float(r[f"f_q_des_{j}"]) for j in range(7)])
        assert np.max(np.abs(f_q_des - f_q)) < np.deg2rad(3.0)


def test_stop_from_active_holds_current_position_without_step_jump(tmp_path):
    clock = FakeClock()
    cfg = copy.deepcopy(load_teleop_config(CONFIGS_DIR / "teleop.json"))
    cfg["mode"] = "joint"
    cfg["residual_rl"]["enabled"] = False
    topo = {"leader": "vcan_l0", "follower_left": "can2", "follower_right": "can3"}

    l_buses = []
    f_buses = []
    run_dir = tmp_path / "run_stop_hold"
    sess = TeleopSession(
        cfg,
        topo,
        arms=("left", "right"),
        execute=True,
        go_home=False,
        record_csv=True,
        record_bag=False,
        run_dir=run_dir,
        leader_bus_factory=lambda iface: l_buses.append(VirtualLeaderBus(iface, clock)) or l_buses[-1],
        follower_bus_factory=lambda iface, specs: f_buses.append(VirtualFollowerBus(iface, specs, clock)) or f_buses[-1],
        clock=clock,
    )
    sess.open()
    try:
        # Align leader & follower in comfort_q and engage into ACTIVE
        l_buses[0].q_by_arm["left"] = np.array([-0.10, -0.50, -0.05 + np.deg2rad(89.4273), 0.90, np.deg2rad(-86.7483), 0.04, 0.0])
        l_buses[0].q_by_arm["right"] = np.array([0.10, 0.50, 0.05, 0.90, 0.0, 0.04, 0.0])
        sess.request_engage()
        for _ in range(10):
            clock.sleep(0.01)
            assert sess.step_once()
            if sess.state == "ACTIVE":
                break
        assert sess.state == "ACTIVE"

        # Move both leader & follower J4 ~37 deg away from comfort_q (0.90 -> 0.25 rad)
        l_buses[0].q_by_arm["left"][3] = 0.25
        l_buses[0].q_by_arm["right"][3] = 0.25
        for _ in range(100):
            clock.sleep(0.01)
            assert sess.step_once()
            for fb in f_buses:
                for side in ("left", "right"):
                    fb.q_by_arm[side][3] = max(0.25, fb.q_by_arm[side][3] - 0.01)

        # Request stop from ACTIVE and run all STOPPING fadeout ticks
        sess.request_stop("GUI 停止")
        stopping_steps = 0
        for _ in range(300):
            clock.sleep(0.01)
            keep_going = sess.step_once()
            if sess.state == "STOPPING":
                stopping_steps += 1
            if not keep_going:
                break
        assert stopping_steps > 0
        assert sess.state == "STOPPING"
    finally:
        sess.close()

    with (run_dir / "log.csv").open("r", encoding="utf-8") as fh:
        stopping_rows = [r for r in csv.DictReader(fh) if r["state"] == "STOPPING"]
    assert len(stopping_rows) > 0
    for r in stopping_rows:
        f_q = np.array([float(r[f"f_q_{j}"]) for j in range(7)])
        f_q_des = np.array([float(r[f"f_q_des_{j}"]) for j in range(7)])
        assert np.max(np.abs(f_q_des - f_q)) < np.deg2rad(2.0)
