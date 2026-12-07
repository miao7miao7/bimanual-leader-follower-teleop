"""Reusable device session lifecycle for leader CAN feedback."""
from __future__ import annotations

from contextlib import AbstractContextManager
import time


class DeviceSession(AbstractContextManager):
    def __init__(self, bus, ids, *, feedback_period_ms: int = 10, enable_feedback: bool = True, stale_s: float = 0.15, clock=time):
        self.bus = bus
        self.ids = tuple(ids)
        self.feedback_period_ms = feedback_period_ms
        self.enable_feedback = enable_feedback
        self.stale_s = stale_s
        self.clock = clock

    def __enter__(self):
        self.bus.start()
        if self.enable_feedback:
            # Listen briefly for motors already streaming 0x1E, then auto-enable only missing IDs.
            probe_until = self.clock.monotonic() + 0.15
            while self.clock.monotonic() < probe_until:
                snap = self.bus.snapshot(self.ids)
                now = self.clock.monotonic()
                if all(v and now - v[0] < self.stale_s for v in snap.values()):
                    return self
                self.clock.sleep(0.01)
            snap = self.bus.snapshot(self.ids)
            now = self.clock.monotonic()
            missing_ids = [i for i in self.ids if snap.get(i) is None or now - snap[i][0] >= self.stale_s]
            if missing_ids and hasattr(self.bus, "enable_feedback"):
                self.bus.enable_feedback(missing_ids, self.feedback_period_ms)

        deadline = self.clock.monotonic() + 2.5
        while True:
            snap = self.bus.snapshot(self.ids)
            now = self.clock.monotonic()
            if all(v and now - v[0] < self.stale_s for v in snap.values()):
                return self
            if now >= deadline:
                missing = [i for i, v in snap.items() if v is None or now - v[0] >= self.stale_s]
                raise RuntimeError(f"Leader 未收到全部新鲜反馈，缺失 ID: {missing}")
            self.clock.sleep(0.01)

    def snapshot(self):
        snap, now = self.bus.snapshot(self.ids), self.clock.monotonic()
        if any(v is None or now - v[0] >= self.stale_s for v in snap.values()):
            raise RuntimeError("Leader 反馈过期")
        return snap

    def __exit__(self, exc_type, exc, tb):
        self.bus.close()
        return False
