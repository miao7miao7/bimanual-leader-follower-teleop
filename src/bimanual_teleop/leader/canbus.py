"""SocketCAN access for MiniArm leader with background RX and frame observer."""
from __future__ import annotations

import errno
import socket
import threading
import time

from .protocol import (
    ADDR_FEEDBACK_ENABLE,
    ADDR_FEEDBACK_PERIOD_MS,
    ADDR_RUN_MODE,
    FRAME,
    MODE_CLOSED_LOOP,
    STATE_CLOSED_LOOP,
    STATE_IDLE,
    decode_feedback,
    decode_state_reply,
    read_state_query,
    write_u32,
)


class Bus:
    def __init__(self, interface: str = "can0"):
        self.interface = interface
        self.sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.sock.bind((interface,))
        self.sock.settimeout(0.05)
        self.latest = {}  # node -> (host_time, angle_deg, speed_rpm, torque_nm)
        self.states = {}  # node -> (host_time, run_state)
        self.counts = {}
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.retries = 0
        self.record = None
        self.frame_observer = None

    def start(self):
        self._thread = threading.Thread(target=self._rx, name=f"leader-can-{self.interface}", daemon=True)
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
            if self.frame_observer is not None:
                self.frame_observer("leader_rx", raw)
            st = decode_state_reply(raw)
            if st is not None:
                with self.lock:
                    self.states[st[0]] = (time.monotonic(), st[1])
                continue
            x = decode_feedback(raw)
            if x:
                if self.record is not None:
                    self.record.append((time.monotonic_ns(), x))
                with self.lock:
                    self.latest[x[0]] = (time.monotonic(), *x[1:])
                    self.counts[x[0]] = self.counts.get(x[0], 0) + 1

    def snapshot(self, ids):
        with self.lock:
            return {i: self.latest.get(i) for i in ids}

    def send(self, frame: bytes, timeout: float = 0.02):
        deadline = time.monotonic() + timeout
        while True:
            try:
                if self.sock.send(frame) != len(frame):
                    raise OSError("CAN 帧发送不完整")
                if self.frame_observer is not None:
                    self.frame_observer("leader_tx", frame)
                return
            except OSError as exc:
                if exc.errno != errno.ENOBUFS or time.monotonic() > deadline:
                    raise
                self.retries += 1
                time.sleep(0.0003)

    def enable_feedback(self, ids, period_ms: int = 10):
        for i in ids:
            self.send(write_u32(i, ADDR_FEEDBACK_PERIOD_MS, period_ms))
            time.sleep(0.02)
            self.send(write_u32(i, ADDR_FEEDBACK_ENABLE, 1))
            time.sleep(0.02)

    def disable_feedback(self, ids):
        for i in ids:
            self.send(write_u32(i, ADDR_FEEDBACK_ENABLE, 0))
            time.sleep(0.002)

    def _drain_rx(self):
        self.sock.setblocking(False)
        try:
            for _ in range(512):
                if not self.sock.recv(FRAME.size):
                    break
        except BlockingIOError:
            pass
        finally:
            self.sock.setblocking(True)
            self.sock.settimeout(0.05)

    def set_mode(self, ids, mode: int):
        if mode not in (1, 2):
            raise ValueError("DrEmpower 模式必须为 1（待机）或 2（闭环）")
        for i in ids:
            self.send(write_u32(i, ADDR_RUN_MODE, mode))
            time.sleep(0.01)

    def read_states_sync(self, ids, timeout: float = 0.25) -> dict[int, int | None]:
        """Synchronously query DrEmpower 30002 run_state with 0x1E active feedback paused."""
        id_list = tuple(int(i) for i in ids)
        self.disable_feedback(id_list)
        time.sleep(0.05)
        self._drain_rx()
        results: dict[int, int | None] = {}
        for mid in id_list:
            self.send(read_state_query(mid))
            until = time.monotonic() + float(timeout)
            found: int | None = None
            while time.monotonic() < until:
                self.sock.settimeout(max(0.002, until - time.monotonic()))
                try:
                    raw = self.sock.recv(FRAME.size)
                except socket.timeout:
                    break
                st = decode_state_reply(raw, accept_zero_header=True)
                if st is not None and st[0] == mid:
                    found = st[1]
                    break
            results[mid] = found
        self.sock.settimeout(0.05)
        return results

    def read_states(self, ids, timeout: float = 0.4) -> dict[int, int | None]:
        """Query DrEmpower 30002 run_state for each motor ID."""
        id_list = tuple(int(i) for i in ids)
        t_start = time.monotonic()
        for i in id_list:
            self.send(read_state_query(i))
            time.sleep(0.005)
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            with self.lock:
                ready = all(
                    i in self.states and self.states[i][0] >= t_start
                    for i in id_list
                )
            if ready:
                break
            time.sleep(0.01)
        with self.lock:
            return {
                i: (self.states[i][1] if i in self.states and self.states[i][0] >= t_start else None)
                for i in id_list
            }

    def ensure_closed_loop(self, ids, timeout: float = 0.25) -> list[int]:
        """Enable ONLY motors currently in STATE_IDLE (1); never re-enable STATE_CLOSED_LOOP (8)."""
        rx_running = getattr(self, "_thread", None) is not None and self._thread.is_alive()
        if not rx_running and hasattr(self, "sock"):
            states = self.read_states_sync(ids, timeout=timeout)
        else:
            states = self.read_states(ids, timeout=timeout)
        unknown = [i for i in ids if states.get(i) is None]
        if unknown:
            raise RuntimeError(f"无法读取主臂电机运行状态（拒绝盲目使能）: {unknown}")
        bad = {i: states[i] for i in ids if states[i] not in (STATE_IDLE, STATE_CLOSED_LOOP)}
        if bad:
            raise RuntimeError(f"主臂电机存在异常运行状态，请先排查/清错: {bad}")
        to_enable = [i for i in ids if states[i] == STATE_IDLE]
        if to_enable:
            self.set_mode(to_enable, MODE_CLOSED_LOOP)
        return to_enable

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(0.5)
        self.sock.close()
