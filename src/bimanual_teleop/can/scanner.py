"""Read-only SocketCAN interface discovery and DrEmpower / YZ-HM motor scanner."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import select
import socket
import struct
import time
from typing import Callable, Iterable, Sequence

from bimanual_teleop import ASSETS_DIR, CONFIGS_DIR

FRAME = struct.Struct("=IB3x8s")
EFF_RTR_ERR_MASK = 0xE0000000
STD_ID_MASK = 0x7FF

# DrEmpower read-only probe constants
DREMPOWER_CMD_FEEDBACK = 0x1E
DREMPOWER_ID_HEADER = struct.pack("<HH", 31001, 3)

# YZ-HM read-only probe constants
HM_CFG_ID = 0x7FF
HM_CMD_READ_STATUS = 0xCC

DEFAULT_HM_MOTORS_PATH = ASSETS_DIR / "follower/models/hm_motors.json"
DEFAULT_TOPOLOGY_PATH = CONFIGS_DIR / "can_topology.json"


@dataclass(frozen=True)
class CanInterfaceInfo:
    name: str
    state: str
    driver: str = ""
    bitrate: int | None = None


@dataclass
class ScanResult:
    interface: str
    state: str
    driver: str = ""
    drempower_ids: list[int] = field(default_factory=list)
    hm_ids: list[int] = field(default_factory=list)
    role: str = "empty"  # leader | follower_left | follower_right | mixed | empty | down | error
    error: str | None = None


def _read_text_or_none(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def list_can_interfaces(sys_net_dir: Path = Path("/sys/class/net")) -> list[CanInterfaceInfo]:
    """List SocketCAN interfaces found under /sys/class/net/can*."""
    if not sys_net_dir.exists():
        return []
    out: list[CanInterfaceInfo] = []
    for entry in sorted(sys_net_dir.iterdir()):
        if not entry.name.startswith("can"):
            continue
        oper = (_read_text_or_none(entry / "operstate") or "unknown").upper()
        # Linux SocketCAN interfaces sometimes report UNKNOWN while carrier/UP is active via flags.
        flags_raw = _read_text_or_none(entry / "flags")
        if flags_raw is not None:
            try:
                is_up = bool(int(flags_raw, 16) & 0x1)
                state = "UP" if is_up else "DOWN"
            except ValueError:
                state = oper
        else:
            state = oper
        driver = ""
        drv_link = entry / "device" / "driver"
        if drv_link.exists():
            try:
                driver = drv_link.resolve().name
            except OSError:
                driver = ""
        bitrate = None
        br_raw = _read_text_or_none(entry / "can_bittiming" / "bitrate")
        if br_raw and br_raw.isdigit():
            bitrate = int(br_raw)
        out.append(CanInterfaceInfo(name=entry.name, state=state, driver=driver, bitrate=bitrate))
    return out


def _load_hm_master_lookup(hm_motors_path: Path = DEFAULT_HM_MOTORS_PATH) -> dict[int, int]:
    """Return {master_id: motor_id} for all YZ-HM arm + gripper motors."""
    if not hm_motors_path.is_file():
        lookup = {16 + i: i for i in range(1, 17)}
        return lookup
    data = json.loads(hm_motors_path.read_text(encoding="utf-8"))
    lookup: dict[int, int] = {}
    for arm_info in data.get("arms", {}).values():
        for m in arm_info.get("motors", []):
            lookup[int(m["master_id"])] = int(m["id"])
    for g_info in data.get("grippers", {}).values():
        if isinstance(g_info, dict) and "master_id" in g_info and "id" in g_info:
            lookup[int(g_info["master_id"])] = int(g_info["id"])
    return lookup


def classify_scan(drempower_ids: Sequence[int], hm_ids: Sequence[int]) -> str:
    """Classify interface role from discovered DrEmpower & YZ-HM motor IDs."""
    dr_set = set(drempower_ids)
    hm_set = set(hm_ids)
    if dr_set and hm_set:
        return "mixed"
    if dr_set:
        return "leader"
    if hm_set:
        right_set = set(range(1, 9))
        left_set = set(range(9, 17))
        has_right = bool(hm_set & right_set)
        has_left = bool(hm_set & left_set)
        if has_right and not has_left:
            return "follower_right"
        if has_left and not has_right:
            return "follower_left"
        return "mixed"
    return "empty"


class _SocketTransport:
    """Thin SocketCAN raw socket wrapper (replaceable in unit tests)."""

    def __init__(self, interface: str):
        self.sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.sock.bind((interface,))
        self.sock.setblocking(False)

    def send(self, frame: bytes) -> None:
        self.sock.send(frame)

    def recv_ready(self, timeout_s: float) -> list[bytes]:
        frames: list[bytes] = []
        rlist, _, _ = select.select([self.sock], [], [], max(0.0, timeout_s))
        if not rlist:
            return frames
        while True:
            try:
                data = self.sock.recv(FRAME.size)
            except BlockingIOError:
                break
            if not data:
                break
            frames.append(data)
        return frames

    def close(self) -> None:
        self.sock.close()


def _build_drempower_id_query(motor_id: int) -> bytes:
    arb_id = (motor_id << 5) | DREMPOWER_CMD_FEEDBACK
    return FRAME.pack(arb_id, 8, DREMPOWER_ID_HEADER + bytes(4))


def _build_hm_status_query(motor_id: int) -> bytes:
    payload = bytes((motor_id & 0xFF, (motor_id >> 8) & 0xFF, HM_CMD_READ_STATUS, 0, 0, 0, 0, 0))
    return FRAME.pack(HM_CFG_ID, 8, payload)


def _decode_probe_frame(
    frame: bytes,
    hm_master_lookup: dict[int, int],
) -> tuple[str | None, int | None]:
    """Identify whether a CAN frame is DrEmpower (feedback/id reply) or YZ-HM status."""
    if len(frame) != FRAME.size:
        return None, None
    ident, dlc, data = FRAME.unpack(frame)
    if (ident & EFF_RTR_ERR_MASK) or dlc != 8:
        return None, None
    arb_id = ident & STD_ID_MASK

    # YZ-HM status feedback routed strictly by master_id (e.g. 17..32)
    if arb_id in hm_master_lookup:
        return "hm", hm_master_lookup[arb_id]

    # DrEmpower 0x1E active feedback or 0x1E param-read reply
    if (arb_id & 0x1F) == DREMPOWER_CMD_FEEDBACK:
        node = arb_id >> 5
        if 1 <= node <= 63:
            if data[:4] == DREMPOWER_ID_HEADER:
                val = struct.unpack("<I", data[4:])[0]
                if val == node:
                    return "drempower", node
                return None, None
            # Active feedback: float32 angle_deg, int16 speed, int16 torque
            angle_deg = struct.unpack("<f", data[:4])[0]
            if -1e6 < angle_deg < 1e6:
                return "drempower", node
    return None, None


def scan_interface(
    interface: str,
    *,
    duration_s: float = 0.45,
    probe_ids: Iterable[int] = range(1, 17),
    hm_motors_path: Path = DEFAULT_HM_MOTORS_PATH,
    transport_factory: Callable[[str], object] = _SocketTransport,
    info: CanInterfaceInfo | None = None,
) -> ScanResult:
    """Run a read-only motor scan on a single UP SocketCAN interface."""
    state = info.state if info is not None else "UP"
    driver = info.driver if info is not None else ""
    if info is not None and info.state != "UP":
        return ScanResult(interface=interface, state=state, driver=driver, role="down")

    hm_lookup = _load_hm_master_lookup(hm_motors_path)
    dr_found: set[int] = set()
    hm_found: set[int] = set()
    ids = tuple(int(i) for i in probe_ids)

    try:
        transport = transport_factory(interface)
    except OSError as exc:
        return ScanResult(
            interface=interface,
            state=state,
            driver=driver,
            role="error",
            error=str(exc),
        )

    try:
        # Phase 1: passive listen briefly for active DrEmpower 0x1E frames
        passive_end = time.monotonic() + min(0.15, duration_s * 0.35)
        while time.monotonic() < passive_end:
            for frame in transport.recv_ready(0.02):
                kind, mid = _decode_probe_frame(frame, hm_lookup)
                if kind == "drempower" and mid is not None:
                    dr_found.add(mid)
                elif kind == "hm" and mid is not None:
                    hm_found.add(mid)

        # Phase 2: send read-only queries (HM 0xCC status + DrEmpower 31001 id)
        for mid in ids:
            transport.send(_build_hm_status_query(mid))
            transport.send(_build_drempower_id_query(mid))
            # Drain between bursts to avoid RX queue overflow
            for frame in transport.recv_ready(0.005):
                kind, found_id = _decode_probe_frame(frame, hm_lookup)
                if kind == "drempower" and found_id is not None:
                    dr_found.add(found_id)
                elif kind == "hm" and found_id is not None:
                    hm_found.add(found_id)

        # Phase 3: collect remaining replies
        deadline = time.monotonic() + max(0.05, duration_s * 0.65)
        while time.monotonic() < deadline:
            remaining = max(0.005, deadline - time.monotonic())
            frames = transport.recv_ready(min(0.03, remaining))
            for frame in frames:
                kind, found_id = _decode_probe_frame(frame, hm_lookup)
                if kind == "drempower" and found_id is not None:
                    dr_found.add(found_id)
                elif kind == "hm" and found_id is not None:
                    hm_found.add(found_id)
    except OSError as exc:
        return ScanResult(
            interface=interface,
            state=state,
            driver=driver,
            drempower_ids=sorted(dr_found),
            hm_ids=sorted(hm_found),
            role="error",
            error=str(exc),
        )
    finally:
        transport.close()

    dr_list = sorted(dr_found)
    hm_list = sorted(hm_found)
    return ScanResult(
        interface=interface,
        state=state,
        driver=driver,
        drempower_ids=dr_list,
        hm_ids=hm_list,
        role=classify_scan(dr_list, hm_list),
    )


def infer_topology(results: Sequence[ScanResult], existing: dict | None = None) -> dict:
    """Infer leader / follower_left / follower_right interfaces from scan results."""
    topo = dict(existing or {})
    topo.setdefault("schema_version", 1)
    topo.setdefault("bitrate", 1000000)
    for res in results:
        if res.role == "leader":
            topo["leader"] = res.interface
        elif res.role == "follower_left":
            topo["follower_left"] = res.interface
        elif res.role == "follower_right":
            topo["follower_right"] = res.interface
    return topo


def scan_all_interfaces(
    *,
    duration_s: float = 0.45,
    sys_net_dir: Path = Path("/sys/class/net"),
    hm_motors_path: Path = DEFAULT_HM_MOTORS_PATH,
    transport_factory: Callable[[str], object] = _SocketTransport,
) -> list[ScanResult]:
    """Scan all discovered CAN interfaces (read-only)."""
    interfaces = list_can_interfaces(sys_net_dir)
    return [
        scan_interface(
            info.name,
            duration_s=duration_s,
            hm_motors_path=hm_motors_path,
            transport_factory=transport_factory,
            info=info,
        )
        for info in interfaces
    ]


def load_topology(path: Path = DEFAULT_TOPOLOGY_PATH) -> dict:
    if not path.is_file():
        return {
            "schema_version": 1,
            "leader": "can0",
            "follower_left": "can2",
            "follower_right": "can3",
            "bitrate": 1000000,
        }
    return json.loads(path.read_text(encoding="utf-8"))


def save_topology(topology: dict, path: Path = DEFAULT_TOPOLOGY_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(topology, ensure_ascii=False, indent=2) + "\n"
    path.write_text(payload, encoding="utf-8")
    return path
