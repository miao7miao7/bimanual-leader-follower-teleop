"""SocketCAN frame packing and YZ-HM MIT routing for OpenArm1 follower."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Dict, Iterable, Mapping, Optional, Tuple

from .artifacts import HM_MOTORS
from .hm_protocol import (
    CFG_ID,
    CMD_CLEAR_ERROR,
    CMD_MENU,
    CMD_RUN,
    CMD_ZERO,
    Command,
    LIMITS,
    Limits,
    frame_read_status,
    pack_command,
    special_frame,
    unpack_status,
)

FRAME = struct.Struct("=IB3x8s")
EFF_RTR_ERR_MASK = 0xE0000000
STD_ID_MASK = 0x7FF
RPM_TO_RAD_S = 2.0 * math.pi / 60.0
RAD_S_TO_RPM = 60.0 / (2.0 * math.pi)


@dataclass(frozen=True)
class MotorSpec:
    id: int
    can_id: int
    master_id: int
    model: str
    limits: Limits
    t_limit: float
    interface: str = "can0"


def pack(ident: int, data: bytes) -> bytes:
    if len(data) > 8:
        raise ValueError("CAN 数据场最多 8 字节")
    return FRAME.pack(int(ident), len(data), data.ljust(8, b"\0"))


def unpack(frame: bytes) -> Tuple[int, bytes]:
    ident, dlc, data = FRAME.unpack(frame)
    return ident, data[:dlc]


def load_motor_specs(
    motors_json_path: Optional[Path] = None,
    *,
    include_grippers: bool = False,
    interface_overrides: Mapping[str, str] | None = None,
) -> Tuple[Dict[int, MotorSpec], Dict[int, MotorSpec]]:
    """Return (id_map, master_map) from hm_motors.json with optional runtime interface overrides."""
    path = Path(motors_json_path) if motors_json_path is not None else HM_MOTORS
    data = json.loads(path.read_text(encoding="utf-8"))
    default_iface = str(data.get("interface", "can0"))
    overrides = dict(interface_overrides or {})
    id_map: Dict[int, MotorSpec] = {}
    master_map: Dict[int, MotorSpec] = {}
    seen_master_per_iface = set()
    seen_can_per_iface = set()

    def _add_entry(entry: dict, arm_iface: str, section_name: str):
        mid = int(entry["id"])
        cid = int(entry.get("can_id", mid))
        master_id = int(entry["master_id"])
        iface = arm_iface
        model_name = str(entry.get("model", "HM9816G9"))
        if model_name not in LIMITS:
            raise ValueError(f"未知电机型号 {model_name} (ID {mid}, {section_name})")
        limits = LIMITS[model_name]
        t_limit = float(entry.get("t_limit", limits.t_max))
        spec = MotorSpec(
            id=mid,
            can_id=cid,
            master_id=master_id,
            model=model_name,
            limits=limits,
            t_limit=t_limit,
            interface=iface,
        )
        if mid in id_map:
            raise ValueError(f"电机逻辑 ID 重复: {mid}")
        if (iface, master_id) in seen_master_per_iface:
            raise ValueError(f"接口 {iface} 上电机 master_id 重复: 0x{master_id:X}")
        if (iface, cid) in seen_can_per_iface:
            raise ValueError(f"接口 {iface} 上电机 can_id 重复: 0x{cid:X}")
        seen_master_per_iface.add((iface, master_id))
        seen_can_per_iface.add((iface, cid))
        id_map[mid] = spec
        master_map[master_id] = spec

    for arm_name, arm_info in data.get("arms", {}).items():
        arm_iface = str(overrides.get(arm_name) or arm_info.get("interface", default_iface))
        for entry in arm_info.get("motors", []):
            _add_entry(entry, arm_iface, arm_name)
    if include_grippers:
        for side, entry in data.get("grippers", {}).items():
            arm_info = data.get("arms", {}).get(side, {})
            arm_iface = str(overrides.get(side) or arm_info.get("interface", default_iface))
            _add_entry(entry, arm_iface, f"grippers.{side}")
    return id_map, master_map


def normalize_specs(
    specs: Optional[Tuple[Dict[int, MotorSpec], Dict[int, MotorSpec]] | Dict[int, MotorSpec] | Iterable[MotorSpec]] = None,
) -> Tuple[Dict[int, MotorSpec], Dict[int, MotorSpec]]:
    if specs is None:
        return load_motor_specs(HM_MOTORS)
    if isinstance(specs, tuple) and len(specs) == 2:
        return specs
    if isinstance(specs, dict):
        id_map = dict(specs)
        master_map = {s.master_id: s for s in id_map.values()}
        return id_map, master_map
    spec_list = list(specs)
    return {s.id: s for s in spec_list}, {s.master_id: s for s in spec_list}


def impedance(
    node: int,
    angle_deg: float,
    speed_rpm: float,
    torque_nm: float,
    kp: float,
    kd: float,
    *,
    spec: Optional[MotorSpec] = None,
) -> Tuple[bytes]:
    values = (angle_deg, speed_rpm, torque_nm, kp, kd)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("参数必须为有限数")
    if not 0.0 <= kp <= 500.0 or not 0.0 <= kd <= 5.0:
        raise ValueError("kp 必须在 0–500 N·m/rad、kd 必须在 0–5 N·m·s/rad")
    if spec is None:
        id_map, _ = load_motor_specs(HM_MOTORS)
        if node not in id_map:
            raise ValueError(f"未知电机 ID: {node}")
        spec = id_map[node]
    cmd = Command(
        pos=math.radians(angle_deg),
        vel=speed_rpm * RPM_TO_RAD_S,
        kp=float(kp),
        kd=float(kd),
        tff=float(torque_nm),
    )
    data, _ = pack_command(cmd, spec.limits)
    return (pack(spec.can_id, data),)


def decode_feedback(
    frame: bytes,
    master_map: Dict[int, MotorSpec],
) -> Optional[Tuple[int, float, float, float, int, int, int]]:
    if len(frame) != FRAME.size:
        return None
    ident, dlc, data = FRAME.unpack(frame)
    if (ident & EFF_RTR_ERR_MASK) or dlc != 8:
        return None
    arb_id = ident & STD_ID_MASK
    spec = master_map.get(arb_id)
    if spec is None:
        return None
    st = unpack_status(data, spec.limits)
    if not (math.isfinite(st.pos) and math.isfinite(st.vel) and math.isfinite(st.torque)):
        return None
    return (
        spec.id,
        math.degrees(st.pos),
        st.vel * RAD_S_TO_RPM,
        st.torque,
        st.error,
        st.t_mos,
        st.t_rotor,
    )


def enable_frame(can_id: int) -> bytes:
    return pack(can_id, special_frame(CMD_RUN))


def disable_frame(can_id: int) -> bytes:
    return pack(can_id, special_frame(CMD_MENU))


def clear_error_frame(can_id: int) -> bytes:
    return pack(can_id, special_frame(CMD_CLEAR_ERROR))


def read_status_frame(can_id: int) -> bytes:
    return pack(CFG_ID, frame_read_status(can_id))
