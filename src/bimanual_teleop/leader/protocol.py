"""DrEmpower joint CAN frames (11-bit standard frames, little endian).

CAN_ID = (node << 5) | cmd
- 0x1E  active feedback:   f32 angle_deg, s16 speed (0.01 r/min), s16 torque (0.01 N·m)
- 0x1F  parameter write:   u16 address, u16 type code, value
- 0x0C  preset torque:     f32 torque_nm, s16 ramp_rate (0.01 N·m/s), s16 input mode (0.01)
- 0x08  system control:    u32 order_num, ...;  0x14 = execute preset torques
"""
from __future__ import annotations

import math
import struct

FRAME = struct.Struct("=IB3x8s")  # Linux struct can_frame
CMD_FEEDBACK, CMD_WRITE, CMD_PRESET, CMD_SYSTEM = 0x1E, 0x1F, 0x0C, 0x08
ORDER_EXECUTE_PRESET_TORQUES = 0x14
ORDER_IMPEDANCE = 0x15
ADDR_FEEDBACK_ENABLE, ADDR_FEEDBACK_PERIOD_MS = 22001, 31002
ADDR_RUN_STATE, ADDR_RUN_MODE = 30002, 30003
MODE_IDLE, MODE_CLOSED_LOOP = 1, 2
STATE_IDLE, STATE_CLOSED_LOOP = 1, 8
TYPE_U32 = 3
KD_RPM_TO_RAD = 60 / (2 * math.pi)
PARAM_ID_HEADER = struct.pack("<HH", 31001, 3)
PARAM_STATE_HEADER = struct.pack("<HH", ADDR_RUN_STATE, TYPE_U32)


def can_id(node: int, cmd: int) -> int:
    if isinstance(node, bool) or not isinstance(node, int) or not 1 <= node <= 63:
        raise ValueError("节点 ID 必须为 1–63")
    return (node << 5) | cmd


def pack(ident: int, data: bytes) -> bytes:
    return FRAME.pack(ident, len(data), data.ljust(8, b"\0"))


def unpack(frame: bytes) -> tuple[int, bytes]:
    ident, dlc, data = FRAME.unpack(frame)
    return ident, data[:dlc]


def decode_feedback(frame: bytes):
    """Return (node, angle_deg, speed_rpm, torque_nm) or None for anything else."""
    if len(frame) != FRAME.size:
        return None
    ident, dlc, data = FRAME.unpack(frame)
    if ident & 0xE0000000 or ident & 0x1F != CMD_FEEDBACK or dlc != 8:
        return None
    if data[:4] in (PARAM_ID_HEADER, PARAM_STATE_HEADER):
        return None
    angle, speed, torque = struct.unpack("<fhh", data)
    if not math.isfinite(angle):
        return None
    return ident >> 5, angle, speed * 0.01, torque * 0.01


def read_state_query(node: int) -> bytes:
    """Build read-only DrEmpower 30002 run-state query frame."""
    return pack(can_id(node, CMD_FEEDBACK), PARAM_STATE_HEADER + bytes(4))


def decode_state_reply(frame: bytes, *, accept_zero_header: bool = False) -> tuple[int, int] | None:
    """Return (node, run_state) for a 30002 reply, or None."""
    if len(frame) != FRAME.size:
        return None
    ident, dlc, data = FRAME.unpack(frame)
    if ident & 0xE0000000 or ident & 0x1F != CMD_FEEDBACK or dlc != 8:
        return None
    valid_headers = (PARAM_STATE_HEADER, bytes(4)) if accept_zero_header else (PARAM_STATE_HEADER,)
    if data[:4] not in valid_headers:
        return None
    node = ident >> 5
    if not 1 <= node <= 63:
        return None
    (state_u32,) = struct.unpack("<I", data[4:])
    return node, int(state_u32)


def write_u32(node: int, address: int, value: int) -> bytes:
    return pack(can_id(node, CMD_WRITE), struct.pack("<HHI", address, TYPE_U32, value))


def _s16(value: float, scale: float, name: str) -> int:
    raw = int(round(value / scale))
    if not -32768 <= raw <= 32767:
        raise ValueError(f"{name} 超出编码范围")
    return raw


def preset_torque(node: int, torque_nm: float, ramp_rate: float = 0.0, mode: int = 0) -> bytes:
    """Preset one joint's output torque; execution is triggered by commit_preset_torques()."""
    values = (torque_nm, ramp_rate, mode)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("参数必须为有限数")
    if mode not in (0, 1):
        raise ValueError("力矩输入模式必须为 0（直接）或 1（爬升）")
    if mode == 0:
        ramp_rate = 0.0
    return pack(
        can_id(node, CMD_PRESET),
        struct.pack(
            "<fhh",
            torque_nm,
            _s16(ramp_rate, 0.01, "力矩变化率"),
            _s16(1 if mode == 0 else 6, 0.01, "输入模式"),
        ),
    )


def commit_preset_torques() -> bytes:
    """Broadcast execution of all previously preset torque values (order 0x14)."""
    return pack(CMD_SYSTEM, struct.pack("<I", ORDER_EXECUTE_PRESET_TORQUES))


def impedance(node: int, angle_deg: float, speed_rpm: float, torque_nm: float, kp: float = 0.0, kd: float = 0.0):
    """Vendor impedance feed-forward pair: 0x0C target then 0x08/0x15 gains."""
    vals = (angle_deg, speed_rpm, torque_nm, kp, kd)
    if not all(math.isfinite(float(v)) for v in vals):
        raise ValueError("阻抗参数必须为有限数")
    if not 0 <= kp <= 20 or not 0 <= kd <= 20:
        raise ValueError("kp/kd 必须在 0–20")
    preset = pack(
        can_id(node, CMD_PRESET),
        struct.pack(
            "<fhh",
            float(angle_deg),
            _s16(speed_rpm, 0.01, "目标速度"),
            _s16(torque_nm, 0.01, "前馈力矩"),
        ),
    )
    start = pack(
        can_id(node, CMD_SYSTEM),
        struct.pack("<Ihh", ORDER_IMPEDANCE, _s16(kp, 0.001, "kp"), _s16(kd, 0.001, "kd")),
    )
    return preset, start
