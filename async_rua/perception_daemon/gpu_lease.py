"""Nonblocking admission control shared between inference and SAM3 workers."""
from enum import Enum
from threading import Condition


class GpuPhase(str, Enum):
    IDLE = "IDLE"
    PREFILL = "PREFILL"
    DECODE = "DECODE"
    URGENT = "URGENT"


class GpuLease:
    def __init__(self, decode_limit: int | None = 1, *, urgent_respects_prefill: bool = True):
        self._lock = Condition()
        self.urgent_respects_prefill = urgent_respects_prefill
        self._requests: dict[str, GpuPhase] = {}
        self._active = 0
        self.decode_limit = decode_limit

    def set_phase(self, phase: GpuPhase | str, request_id: str = "") -> None:
        phase = GpuPhase(phase)
        with self._lock:
            if phase == GpuPhase.IDLE:
                self._requests.pop(request_id, None)
            else:
                self._requests[request_id] = phase
            self._lock.notify_all()

    def _phase(self) -> GpuPhase:
        for phase in (GpuPhase.URGENT, GpuPhase.PREFILL, GpuPhase.DECODE):
            if phase in self._requests.values():
                return phase
        return GpuPhase.IDLE

    @property
    def phase(self) -> GpuPhase:
        with self._lock:
            return self._phase()

    def may_submit(self, *, urgent: bool = False, reserve: bool = False,
                   allow_during_prefill: bool = False, timeout_s: float = 0.) -> bool:
        """Check immediately by default. Only urgent workers may wait for prefill."""
        with self._lock:
            if not allow_during_prefill and (not urgent or self.urgent_respects_prefill):
                if not self._lock.wait_for(lambda: self._phase() != GpuPhase.PREFILL,
                                           timeout=min(.25, timeout_s) if urgent else 0.):
                    return False
            phase = self._phase()
            if (not urgent and phase == GpuPhase.DECODE and self.decode_limit is not None
                    and self._active >= self.decode_limit):
                return False
            if reserve:
                self._active += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._active <= 0:
                raise RuntimeError("no reserved keyframe")
            self._active -= 1
