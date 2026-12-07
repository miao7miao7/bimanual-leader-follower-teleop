"""Asynchronous ROS 2 bag recorder capturing raw CAN frames (leader & follower) and teleop state."""
from __future__ import annotations

import json
from pathlib import Path
from queue import Empty, Full, Queue
import struct
import threading
import time
from typing import Any

import numpy as np

from bimanual_teleop.follower.hm_protocol import ERROR_NAMES, SPECIAL_PREFIX, unpack_command
from bimanual_teleop.follower.protocol import decode_feedback as hm_decode_feedback
from bimanual_teleop.follower.protocol import unpack as can_unpack
from bimanual_teleop.leader.protocol import decode_feedback as dr_decode_feedback


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return str(obj)


class BagRecorder:
    """Writes raw SocketCAN rx/tx frames and high-level teleop events to a ROS 2 sqlite3 bag."""

    def __init__(self, path: Path, *, follower_bus=None, leader_bus=None):
        try:
            import rosbag2_py
            from rclpy.serialization import serialize_message
            from std_msgs.msg import String
        except ImportError as exc:
            raise RuntimeError(
                "ROS 2 rosbag2 录制需要加载 ROS 2 Humble（请先执行: source /opt/ros/humble/setup.bash）"
            ) from exc

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.follower_bus = follower_bus
        self.leader_bus = leader_bus
        self.serialize = serialize_message
        self.message_type = String

        self.writer = rosbag2_py.SequentialWriter()
        self.writer.open(
            rosbag2_py.StorageOptions(uri=str(self.path), storage_id="sqlite3"),
            rosbag2_py.ConverterOptions(),
        )
        self.topics = {
            "leader_rx": "/teleop/leader/feedback",
            "leader_tx": "/teleop/leader/command",
            "follower_rx": "/teleop/follower/feedback",
            "follower_tx": "/teleop/follower/command",
            "state": "/teleop/state",
            "control": "/teleop/control",
        }
        for topic in self.topics.values():
            self.writer.create_topic(
                rosbag2_py.TopicMetadata(
                    name=topic,
                    type="std_msgs/msg/String",
                    serialization_format="cdr",
                )
            )

        self.queue: Queue = Queue(maxsize=8192)
        self.stop_event = threading.Event()
        self.error: Exception | None = None
        self.dropped = 0
        self._clock_offset_ns = time.time_ns() - time.monotonic_ns()
        self._follower_master_map = getattr(follower_bus, "master_map", {}) if follower_bus else {}
        self._follower_can_specs = (
            {spec.can_id: spec for spec in follower_bus.id_map.values()}
            if follower_bus and hasattr(follower_bus, "id_map")
            else {}
        )
        self._prev_leader_obs = None
        self._prev_follower_obs = None
        self._thread = threading.Thread(target=self._write_loop, name="teleop-rosbag", daemon=True)

    def __enter__(self):
        self._thread.start()
        if self.leader_bus is not None:
            self._prev_leader_obs = getattr(self.leader_bus, "frame_observer", None)
            self.leader_bus.frame_observer = self.record
        if self.follower_bus is not None:
            self._prev_follower_obs = getattr(self.follower_bus, "frame_observer", None)
            self.follower_bus.frame_observer = self.record
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.leader_bus is not None:
            self.leader_bus.frame_observer = self._prev_leader_obs
        if self.follower_bus is not None:
            self.follower_bus.frame_observer = self._prev_follower_obs
        self.stop_event.set()
        self._thread.join(timeout=2.0)
        del self.writer
        if self.error is not None or self.dropped:
            print(f"[BagRecorder] 录包结束但存在警告: path={self.path}, error={self.error}, dropped={self.dropped}", flush=True)

    def record(self, kind: str, payload: Any) -> None:
        if self.error is not None or kind not in self.topics:
            return
        try:
            monotonic = time.monotonic_ns()
            self.queue.put_nowait((self._clock_offset_ns + monotonic, monotonic, kind, payload))
        except Full:
            self.dropped += 1

    def _write_loop(self) -> None:
        try:
            while not self.stop_event.is_set() or not self.queue.empty():
                try:
                    timestamp, monotonic, kind, payload = self.queue.get(timeout=0.05)
                except Empty:
                    continue
                if kind in ("leader_rx", "leader_tx", "follower_rx", "follower_tx"):
                    data = self._decode_can(kind, payload)
                else:
                    data = dict(payload)
                data["monotonic_ns"] = monotonic
                msg = self.message_type(data=json.dumps(data, separators=(",", ":"), default=_json_default))
                self.writer.write(self.topics[kind], self.serialize(msg), timestamp)
        except Exception as exc:
            self.error = exc

    def _decode_can(self, kind: str, frame: bytes) -> dict[str, Any]:
        can_id, raw_data = can_unpack(frame)
        data: dict[str, Any] = {"can_id": can_id, "data_hex": raw_data.hex()}
        if kind == "leader_rx":
            fb = dr_decode_feedback(frame)
            if fb is not None:
                node, angle, rpm, torque = fb
                data.update(motor_id=node, angle_deg=angle, speed_rpm=rpm, torque_nm=torque)
        elif kind == "leader_tx":
            data["node"] = can_id >> 5
            data["cmd"] = can_id & 0x1F
            if (can_id & 0x1F) == 0x0C and len(raw_data) == 8:
                torque_nm, ramp_raw, mode_raw = struct.unpack("<fhh", raw_data)
                data.update(preset_torque_nm=torque_nm, ramp=ramp_raw * 0.01, mode=mode_raw * 0.01)
        elif kind == "follower_rx" and self._follower_master_map:
            fb = hm_decode_feedback(frame, self._follower_master_map)
            if fb is not None:
                motor, angle, rpm, torque, status, mos, rotor = fb
                data.update(
                    motor_id=motor,
                    angle_deg=angle,
                    speed_rpm=rpm,
                    torque_nm=torque,
                    status_code=status,
                    status=ERROR_NAMES.get(status, "UNKNOWN"),
                    mos_temp_c=mos,
                    rotor_temp_c=rotor,
                )
        elif kind == "follower_tx":
            spec = self._follower_can_specs.get(can_id)
            if spec is not None and len(raw_data) == 8:
                if raw_data[:7] == SPECIAL_PREFIX:
                    data.update(motor_id=spec.id, special_cmd=hex(raw_data[7]))
                else:
                    cmd = unpack_command(raw_data, spec.limits)
                    data.update(
                        motor_id=spec.id,
                        target_rad=cmd.pos,
                        target_vel_rad_s=cmd.vel,
                        kp=cmd.kp,
                        kd=cmd.kd,
                        ff_nm=cmd.tff,
                    )
        return data
