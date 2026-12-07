"""SocketCAN background receiver and MultiBus router for YZ-HM follower."""
from __future__ import annotations

import errno
import socket
import threading
import time
from typing import Dict, Iterable

from .hm_protocol import CFG_ID, ERROR_NAMES, ERROR_THRESHOLD
from .protocol import (
    FRAME,
    STD_ID_MASK,
    clear_error_frame,
    decode_feedback,
    disable_frame,
    enable_frame,
    normalize_specs,
    read_status_frame,
)


class Bus:
    def __init__(self, interface: str = "can0", specs=None):
        self.interface = interface
        self.id_map, self.master_map = normalize_specs(specs)
        self.sock = self._open_socket(interface)
        self.latest: Dict[int, tuple] = {}
        self.meta: Dict[int, tuple] = {}
        self.counts: Dict[int, int] = {}
        self.faults: Dict[int, str] = {}
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.retries = 0
        self.record = None
        self.frame_observer = None

    @staticmethod
    def _open_socket(interface: str):
        sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        sock.bind((interface,))
        sock.settimeout(0.05)
        return sock

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._rx, name=f"follower-can-{self.interface}", daemon=True)
        self._thread.start()
        return self

    def _rx(self):
        while not self._stop.is_set():
            try:
                raw = self.sock.recv(FRAME.size)
            except socket.timeout:
                continue
            except OSError:
                if self._stop.is_set():
                    return
                raise
            decoded = decode_feedback(raw, self.master_map)
            if decoded:
                motor_id, angle_deg, speed_rpm, torque_nm, error, t_mos, t_rotor = decoded
                now = time.monotonic()
                if self.record is not None:
                    self.record.append((time.monotonic_ns(), decoded))
                with self.lock:
                    self.latest[motor_id] = (now, angle_deg, speed_rpm, torque_nm)
                    self.meta[motor_id] = (error, t_mos, t_rotor)
                    self.counts[motor_id] = self.counts.get(motor_id, 0) + 1
                    if error >= ERROR_THRESHOLD:
                        self.faults[motor_id] = ERROR_NAMES.get(error, f"UNKNOWN(0x{error:X})")
                    else:
                        self.faults.pop(motor_id, None)
            observer = self.frame_observer
            if observer is not None:
                observer("follower_rx", raw)

    def snapshot(self, ids: Iterable[int]):
        with self.lock:
            return {i: self.latest.get(i) for i in ids}

    def meta_snapshot(self, ids: Iterable[int]):
        with self.lock:
            return {i: self.meta.get(i) for i in ids}

    def check_faults(self, ids: Iterable[int]) -> Dict[int, str]:
        with self.lock:
            return {i: self.faults[i] for i in ids if i in self.faults}

    def send(self, frame: bytes, timeout: float = 0.02):
        deadline = time.monotonic() + timeout
        while True:
            try:
                if self.sock.send(frame) != len(frame):
                    raise OSError("CAN 帧发送不完整")
            except OSError as exc:
                if exc.errno != errno.ENOBUFS or time.monotonic() > deadline:
                    raise
                self.retries += 1
                time.sleep(0.0003)
            else:
                break
        observer = self.frame_observer
        if observer is not None:
            observer("follower_tx", frame)

    def _can_id(self, motor_id: int) -> int:
        spec = self.id_map.get(motor_id)
        return spec.can_id if spec is not None else int(motor_id)

    def poll_status(self, ids: Iterable[int], spacing_s: float = 0.00015):
        id_list = list(ids)
        for idx, motor_id in enumerate(id_list):
            self.send(read_status_frame(self._can_id(motor_id)))
            if spacing_s > 0 and idx + 1 < len(id_list):
                time.sleep(spacing_s)

    def enable(self, ids: Iterable[int]):
        for motor_id in ids:
            self.send(enable_frame(self._can_id(motor_id)))
            time.sleep(0.002)

    def disable(self, ids: Iterable[int]):
        for motor_id in ids:
            self.send(disable_frame(self._can_id(motor_id)))
            time.sleep(0.002)

    def clear_error(self, ids: Iterable[int]):
        for motor_id in ids:
            self.send(clear_error_frame(self._can_id(motor_id)))
            time.sleep(0.002)

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(0.5)
        try:
            self.sock.close()
        except OSError:
            pass


class MultiBus:
    """Routes SocketCAN operations across multiple Bus instances by motor interface."""

    def __init__(self, interfaces=None, specs=None, *, bus_factory=Bus):
        self.id_map, self.master_map = normalize_specs(specs)
        self.buses: Dict[str, Bus] = {}
        if isinstance(interfaces, dict):
            self.buses = dict(interfaces)
        else:
            if interfaces is None:
                iface_list = []
                for spec in self.id_map.values():
                    if spec.interface not in iface_list:
                        iface_list.append(spec.interface)
                if not iface_list:
                    iface_list = ["can0"]
            elif isinstance(interfaces, str):
                iface_list = [x.strip() for x in interfaces.split(",") if x.strip()]
            else:
                iface_list = list(interfaces)
            for iface in iface_list:
                sub_id_map = {s.id: s for s in self.id_map.values() if s.interface == iface}
                sub_master_map = {s.master_id: s for s in sub_id_map.values()}
                self.buses[iface] = bus_factory(iface, specs=(sub_id_map, sub_master_map))

        self._id_to_bus: Dict[int, Bus] = {}
        self._can_to_bus: Dict[int, Bus] = {}
        for spec in self.id_map.values():
            bus = self.buses.get(spec.interface)
            if bus is not None:
                self._id_to_bus[spec.id] = bus
                self._can_to_bus[spec.can_id] = bus

    @property
    def retries(self) -> int:
        return sum(getattr(b, "retries", 0) for b in self.buses.values())

    @property
    def counts(self) -> Dict[int, int]:
        merged: Dict[int, int] = {}
        for b in self.buses.values():
            merged.update(getattr(b, "counts", {}))
        return merged

    @property
    def frame_observer(self):
        for bus in self.buses.values():
            obs = getattr(bus, "frame_observer", None)
            if obs is not None:
                return obs
        return None

    @frame_observer.setter
    def frame_observer(self, observer):
        for bus in self.buses.values():
            bus.frame_observer = observer

    def start(self):
        for bus in self.buses.values():
            bus.start()
        return self

    def close(self):
        for bus in self.buses.values():
            bus.close()

    def _group_ids(self, ids: Iterable[int]) -> Dict[Bus, list[int]]:
        groups: Dict[Bus, list[int]] = {}
        for mid in ids:
            bus = self._id_to_bus.get(mid)
            if bus is None:
                raise ValueError(f"电机 ID {mid} 未映射到任何已连接 CAN 总线")
            groups.setdefault(bus, []).append(mid)
        return groups

    def snapshot(self, ids: Iterable[int]):
        out = {i: None for i in ids}
        for bus, group in self._group_ids(ids).items():
            out.update(bus.snapshot(group))
        return out

    def meta_snapshot(self, ids: Iterable[int]):
        out = {i: None for i in ids}
        for bus, group in self._group_ids(ids).items():
            out.update(bus.meta_snapshot(group))
        return out

    def check_faults(self, ids: Iterable[int]) -> Dict[int, str]:
        out: Dict[int, str] = {}
        for bus, group in self._group_ids(ids).items():
            out.update(bus.check_faults(group))
        return out

    def send(self, frame: bytes, timeout: float = 0.02):
        ident, _, data = FRAME.unpack(frame)
        arb_id = ident & STD_ID_MASK
        target_cid = (data[0] | (data[1] << 8)) if arb_id == CFG_ID else arb_id
        bus = self._can_to_bus.get(target_cid)
        if bus is None:
            raise ValueError(f"CAN ID 0x{target_cid:X} 未映射到任何已连接 CAN 总线")
        bus.send(frame, timeout=timeout)

    def poll_status(self, ids: Iterable[int], spacing_s: float = 0.00015):
        for bus, group in self._group_ids(ids).items():
            bus.poll_status(group, spacing_s=spacing_s)

    def enable(self, ids: Iterable[int]):
        for bus, group in self._group_ids(ids).items():
            bus.enable(group)

    def disable(self, ids: Iterable[int]):
        for bus, group in self._group_ids(ids).items():
            bus.disable(group)

    def clear_error(self, ids: Iterable[int]):
        for bus, group in self._group_ids(ids).items():
            bus.clear_error(group)
