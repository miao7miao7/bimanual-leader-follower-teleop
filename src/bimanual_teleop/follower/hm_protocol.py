"""YZ-HM series servo motor CAN protocol primitives (Manual V1.06)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Optional, Tuple

CFG_ID = 0x7FF
CMD_READ = 0x33
CMD_WRITE = 0x55
CMD_STORE = 0xAA
CMD_READ_STATUS = 0xCC

STORE_SUB_SAVE = 0x01
STORE_SUB_BAUD = 0x23

SPECIAL_PREFIX = b"\xff\xff\xff\xff\xff\xff\xff"
CMD_CLEAR_ERROR = 0xFB
CMD_RUN = 0xFC
CMD_MENU = 0xFD
CMD_ZERO = 0xFE

ERROR_DISABLED = 0x0
ERROR_ENABLED = 0x1
ERROR_THRESHOLD = 0x8
ERROR_NAMES = {
    0x0: "DISABLED",
    0x1: "ENABLED",
    0x8: "OVERVOLTAGE",
    0x9: "UNDERVOLTAGE",
    0xA: "OVERCURRENT",
    0xB: "MOS_OVERHEAT",
    0xC: "COIL_OVERHEAT",
    0xD: "COMMUNICATION_LOST",
    0xE: "OVERLOAD",
}

_LE32 = struct.Struct("<i")
_LE32U = struct.Struct("<I")
_LE32F = struct.Struct("<f")


@dataclass(frozen=True)
class Limits:
    """Physical mapping limits for MIT control and status frames."""
    name: str
    p_min: float = -12.5
    p_max: float = 12.5
    v_min: float = -45.0
    v_max: float = 45.0
    t_min: float = -54.0
    t_max: float = 54.0
    kp_min: float = 0.0
    kp_max: float = 500.0
    kd_min: float = 0.0
    kd_max: float = 5.0


LIMITS = {
    "HM9816G9": Limits("HM9816G9  (9:1, 20N·m)", v_min=-45.0, v_max=45.0, t_min=-54.0, t_max=54.0),
    "HM5710G36": Limits("HM5710G36 (36:1, 9.9N·m)", v_min=-8.0, v_max=8.0, t_min=-28.0, t_max=28.0),
    "HM5710G10": Limits("HM5710G10 (10:1, 2.9N·m)", v_min=-30.0, v_max=30.0, t_min=-10.0, t_max=10.0),
    "DM9608G9": Limits("DM9608G9  (placeholder)", v_min=-45.0, v_max=45.0, t_min=-54.0, t_max=54.0),
    "DM9615G9": Limits("DM9615G9  (placeholder)", v_min=-45.0, v_max=45.0, t_min=-54.0, t_max=54.0),
}
DEFAULT_LIMITS = LIMITS["HM9816G9"]


def float_to_uint(
    x: float, x_min: float, x_max: float, bits: int, clamp: bool = True
) -> Tuple[int, bool]:
    span = x_max - x_min
    if span <= 0:
        raise ValueError(f"非法量程 [{x_min}, {x_max}]")
    sat = False
    if clamp:
        if x < x_min:
            x, sat = x_min, True
        elif x > x_max:
            x, sat = x_max, True
    raw = int((x - x_min) * ((1 << bits) - 1) / span)
    raw = max(0, min((1 << bits) - 1, raw))
    return raw, sat


def uint_to_float(raw: int, x_min: float, x_max: float, bits: int) -> float:
    span = x_max - x_min
    return raw * span / ((1 << bits) - 1) + x_min


@dataclass
class Command:
    pos: float = 0.0
    vel: float = 0.0
    kp: float = 0.0
    kd: float = 0.0
    tff: float = 0.0

    def is_idle(self) -> bool:
        return self.kp == 0.0 and self.kd == 0.0 and self.tff == 0.0


def pack_command(cmd: Command, lim: Limits = DEFAULT_LIMITS) -> Tuple[bytes, bool]:
    p, s1 = float_to_uint(cmd.pos, lim.p_min, lim.p_max, 16)
    v, s2 = float_to_uint(cmd.vel, lim.v_min, lim.v_max, 12)
    kp, s3 = float_to_uint(cmd.kp, lim.kp_min, lim.kp_max, 12)
    kd, s4 = float_to_uint(cmd.kd, lim.kd_min, lim.kd_max, 12)
    t, s5 = float_to_uint(cmd.tff, lim.t_min, lim.t_max, 12)
    data = bytes((
        (p >> 8) & 0xFF,
        p & 0xFF,
        (v >> 4) & 0xFF,
        ((v & 0x0F) << 4) | ((kp >> 8) & 0x0F),
        kp & 0xFF,
        (kd >> 4) & 0xFF,
        ((kd & 0x0F) << 4) | ((t >> 8) & 0x0F),
        t & 0xFF,
    ))
    return data, (s1 or s2 or s3 or s4 or s5)


def unpack_command(data: bytes, lim: Limits = DEFAULT_LIMITS) -> Command:
    if len(data) != 8:
        raise ValueError("MIT 帧固定 8 字节")
    p = (data[0] << 8) | data[1]
    v = (data[2] << 4) | (data[3] >> 4)
    kp = ((data[3] & 0x0F) << 8) | data[4]
    kd = (data[5] << 4) | (data[6] >> 4)
    t = ((data[6] & 0x0F) << 8) | data[7]
    return Command(
        pos=uint_to_float(p, lim.p_min, lim.p_max, 16),
        vel=uint_to_float(v, lim.v_min, lim.v_max, 12),
        kp=uint_to_float(kp, lim.kp_min, lim.kp_max, 12),
        kd=uint_to_float(kd, lim.kd_min, lim.kd_max, 12),
        tff=uint_to_float(t, lim.t_min, lim.t_max, 12),
    )


@dataclass
class Status:
    motor_id: int = 0
    error: int = 0
    pos: float = 0.0
    vel: float = 0.0
    torque: float = 0.0
    t_mos: int = 0
    t_rotor: int = 0

    @property
    def is_fault(self) -> bool:
        return self.error >= ERROR_THRESHOLD

    @property
    def error_name(self) -> str:
        return ERROR_NAMES.get(self.error, f"UNKNOWN(0x{self.error:X})")


def pack_status(st: Status, lim: Limits = DEFAULT_LIMITS) -> bytes:
    p, _ = float_to_uint(st.pos, lim.p_min, lim.p_max, 16)
    v, _ = float_to_uint(st.vel, lim.v_min, lim.v_max, 12)
    t, _ = float_to_uint(st.torque, lim.t_min, lim.t_max, 12)
    return bytes((
        ((st.error & 0x0F) << 4) | (st.motor_id & 0x0F),
        (p >> 8) & 0xFF,
        p & 0xFF,
        (v >> 4) & 0xFF,
        ((v & 0x0F) << 4) | ((t >> 8) & 0x0F),
        t & 0xFF,
        st.t_mos & 0xFF,
        st.t_rotor & 0xFF,
    ))


def unpack_status(data: bytes, lim: Limits = DEFAULT_LIMITS) -> Status:
    if len(data) != 8:
        raise ValueError("MIT 帧固定 8 字节")
    p = (data[1] << 8) | data[2]
    v = (data[3] << 4) | (data[4] >> 4)
    t = ((data[4] & 0x0F) << 8) | data[5]
    return Status(
        motor_id=data[0] & 0x0F,
        error=(data[0] >> 4) & 0x0F,
        pos=uint_to_float(p, lim.p_min, lim.p_max, 16),
        vel=uint_to_float(v, lim.v_min, lim.v_max, 12),
        torque=uint_to_float(t, lim.t_min, lim.t_max, 12),
        t_mos=data[6],
        t_rotor=data[7],
    )


def special_frame(code: int) -> bytes:
    if code not in (CMD_CLEAR_ERROR, CMD_RUN, CMD_MENU, CMD_ZERO):
        raise ValueError(f"未知特殊帧命令码 0x{code:02X}")
    return SPECIAL_PREFIX + bytes((code,))


def _motor_id_bytes(motor_id: int) -> bytes:
    if not 0 <= motor_id <= 0x7FF:
        raise ValueError("motor_id 越界")
    return bytes((motor_id & 0xFF, (motor_id >> 8) & 0xFF))


def frame_read_status(motor_id: int) -> bytes:
    return _motor_id_bytes(motor_id) + bytes((CMD_READ_STATUS, 0, 0, 0, 0, 0))
