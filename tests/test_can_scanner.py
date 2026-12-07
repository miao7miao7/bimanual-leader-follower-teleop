"""Tests for read-only CAN interface & motor scanner."""
from __future__ import annotations

import struct

from bimanual_teleop.can.scanner import (
    FRAME,
    CanInterfaceInfo,
    classify_scan,
    infer_topology,
    scan_interface,
)
from bimanual_teleop.follower.hm_protocol import ERROR_ENABLED, Status, pack_status


class _MockTransport:
    def __init__(self, frames_to_return: list[bytes]):
        self._frames = list(frames_to_return)
        self.sent: list[bytes] = []
        self.closed = False

    def send(self, frame: bytes) -> None:
        self.sent.append(frame)

    def recv_ready(self, _timeout_s: float) -> list[bytes]:
        out, self._frames = self._frames, []
        return out

    def close(self) -> None:
        self.closed = True


def _dr_feedback(node: int, deg: float = 10.0) -> bytes:
    arb_id = (node << 5) | 0x1E
    return FRAME.pack(arb_id, 8, struct.pack("<fhh", deg, 0, 0))


def _hm_status(master_id: int, motor_id: int) -> bytes:
    payload = pack_status(Status(motor_id=motor_id & 0x0F, error=ERROR_ENABLED, pos=0.1))
    return FRAME.pack(master_id, 8, payload)


def test_classify_and_infer_topology():
    assert classify_scan([1, 2, 9, 10], []) == "leader"
    assert classify_scan([], [1, 2, 8]) == "follower_right"
    assert classify_scan([], [9, 10, 16]) == "follower_left"
    assert classify_scan([], [1, 9]) == "mixed"
    assert classify_scan([], []) == "empty"


def test_scan_interface_detects_leader_and_followers():
    r_leader = scan_interface(
        "can0",
        duration_s=0.05,
        transport_factory=lambda _: _MockTransport([_dr_feedback(1), _dr_feedback(9), _dr_feedback(8)]),
        info=CanInterfaceInfo("can0", "UP", "peak_usb"),
    )
    assert r_leader.role == "leader"
    assert r_leader.drempower_ids == [1, 8, 9]

    r_left = scan_interface(
        "can2",
        duration_s=0.05,
        transport_factory=lambda _: _MockTransport([_hm_status(25, 9), _hm_status(32, 16)]),
        info=CanInterfaceInfo("can2", "UP", "peak_usb"),
    )
    assert r_left.role == "follower_left"
    assert r_left.hm_ids == [9, 16]

    r_right = scan_interface(
        "can3",
        duration_s=0.05,
        transport_factory=lambda _: _MockTransport([_hm_status(17, 1), _hm_status(24, 8)]),
        info=CanInterfaceInfo("can3", "UP", "peak_usb"),
    )
    assert r_right.role == "follower_right"
    assert r_right.hm_ids == [1, 8]

    r_down = scan_interface(
        "can1",
        duration_s=0.05,
        transport_factory=lambda _: _MockTransport([]),
        info=CanInterfaceInfo("can1", "DOWN", "peak_usb"),
    )
    assert r_down.role == "down"

    topo = infer_topology([r_leader, r_down, r_left, r_right])
    assert topo["leader"] == "can0"
    assert topo["follower_left"] == "can2"
    assert topo["follower_right"] == "can3"
