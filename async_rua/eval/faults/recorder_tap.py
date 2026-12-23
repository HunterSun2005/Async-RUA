"""One-shot triggers on a live timeline, including events from sensor threads."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Trigger:
    stream: str
    event_type: str
    predicate: Callable[[dict], bool]
    callback: Callable[[dict], object]
    delay_s: float = 0.0
    name: str = ""


class RecorderTap:
    def __init__(self, inner_recorder, triggers):
        self.inner = inner_recorder
        self.triggers = [
            t if isinstance(t, Trigger) else Trigger(**t) if isinstance(t, dict) else Trigger(*t) for t in triggers
        ]
        self.fired = []
        self.errors = []
        self._lock = threading.Lock()
        self._handles = []
        self._closed = False
        try:
            self.loop = asyncio.get_running_loop()
        except RuntimeError:
            self.loop = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def record(self, stream, event_type, epoch_id, payload, monotonic_ns=None):
        event = self.inner.record(stream, event_type, epoch_id, payload, monotonic_ns=monotonic_ns)
        with self._lock:
            matches = [
                t
                for t in self.triggers
                if t.stream == stream
                and t.event_type == event_type
                and (t.predicate is None or t.predicate(payload))
            ]
            for trigger in matches:
                self.triggers.remove(trigger)
        for trigger in matches:
            if trigger.delay_s:
                loop = self.loop or asyncio.get_running_loop()
                loop.call_soon_threadsafe(self._schedule, loop, trigger, epoch_id, payload)
            else:
                self._fire(trigger, epoch_id, payload)
        return event

    def _schedule(self, loop, trigger, epoch, payload):
        if not self._closed:
            self._handles.append(loop.call_later(trigger.delay_s, self._fire, trigger, epoch, payload))

    def _fire(self, trigger, epoch, payload):
        if self._closed:
            return
        name = trigger.name or trigger.event_type
        try:
            if trigger.callback(payload) is False:
                raise RuntimeError(f"{name} was not applied")
        except Exception as exc:
            self.errors.append(repr(exc))
            self.inner.record("fault", "injection_failed", epoch, dict(name=name, error=repr(exc)))
        else:
            self.fired.append(name)
            self.inner.record(
                "fault",
                "injected",
                epoch,
                dict(name=name, source=trigger.event_type, seg_id=payload.get("seg_id")),
            )

    def close(self):
        self._closed = True
        for handle in self._handles:
            handle.cancel()
        self.inner.close()
