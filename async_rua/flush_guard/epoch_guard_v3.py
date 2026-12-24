"""Epoch fencing, retry escalation and conditional segment release."""
from __future__ import annotations

import logging
import math
import threading
from collections import Counter, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from async_rua.contracts.interfaces import EventRecorder, RobotHAL
from async_rua.contracts.types import ActionCommand, FlushEvent, RobotState
from async_rua.contracts.types_v3 import FlushLevelV3, PlanSegment, VisionTier
from .epoch_guard import BarrierGate, EpochFlushGuard, LIBERO_PRIMITIVE_FORCE_LIMITS

logger = logging.getLogger(__name__)


def format_aggregated_flush(event: FlushEvent, purged_seg_ids: Iterable[str] = (),
                            changed_objs: Iterable[str] = (), retry_count: int = 1,
                            retry_budget: int = 2) -> str:
    ids = dict.fromkeys([*event.aborted_cmd_ids, *purged_seg_ids])
    tcp = ",".join(str(round(x * 1000)) if abs(x) < 1e6 else "?" for x in event.actual_eef_pose[:3])
    why = "_".join(event.reason.split())[:48]
    parts = [f"!FLUSH e{event.old_epoch}->{event.new_epoch}", event.level[:2], f"why={why}"]
    if event.contact_wrench_6d:
        parts.append("f=(" + ",".join(f"{v:.1f}" for v in event.contact_wrench_6d[:3]) + ")N")
    if event.level == "L2_COMPLIANT_ABORT":
        parts.append("back=2.5cm")
    parts.extend([f"tcp=({tcp})", f"purged=[{','.join(ids)}]"])
    changes = ",".join(changed_objs)
    if changes:
        parts.append(f"obj={changes}")
    parts.append(f"try={retry_count}/{retry_budget}")
    return " ".join(" ".join(parts).split())


@dataclass(frozen=True, slots=True)
class RetryDecision:
    count: int
    budget: int
    vision_tier: VisionTier
    reason: str = ""

    @property
    def allowed(self) -> bool:
        return self.count <= self.budget


class RetryBudget:
    def __init__(self, budget: int = 2):
        self.budget = budget
        self._counts: Counter[tuple[str, str]] = Counter()
        self._lock = threading.Lock()

    def exhausted(self, key: tuple[str, str]) -> bool:
        with self._lock:
            return self._counts[key] > self.budget

    def activate(self, key: tuple[str, str]) -> None:
        """Only a dispatched change of target supersedes the previous subgoal."""
        with self._lock:
            for previous in list(self._counts):
                if previous[1] == key[1] and previous != key:
                    del self._counts[previous]

    def record(self, subgoal: str, primitive: str) -> RetryDecision:
        key = subgoal, primitive
        with self._lock:
            self._counts[key] += 1
            count = self._counts[key]
        return RetryDecision(count, self.budget, "S2" if count >= 2 else "S1",
                             "REJECT_RETRY_BUDGET" if count > self.budget else "")

    def reset(self, key: tuple[str, str] | None = None) -> None:
        with self._lock:
            if key is None:
                self._counts.clear()
            else:
                self._counts.pop(key, None)


class EpochFlushGuardV3(EpochFlushGuard):
    """Serialize epoch transitions with HAL submission using the v1 dispatch lock."""

    def __init__(self, hal: RobotHAL | None = None, recorder: EventRecorder | None = None,
                 *, retry_budget: int = 2, post_grasp_l2_grace_s: float = 0.35,
                 post_grasp_l2_limit_n: float = 28.0, **kwargs: Any):
        defaults = dict(default_l2_force_limit_n=14, l2_sustain_ms=100, retract_distance_m=0.025,
                        l3_force_limit_n=55, l3_sustain_ms=150, l3_consecutive_breaches=3,
                        l1_displacement_threshold_m=0.05, primitive_force_limits=LIBERO_PRIMITIVE_FORCE_LIMITS)
        super().__init__(hal, recorder, **{**defaults, **kwargs})
        self.retries = RetryBudget(budget=retry_budget)
        self.post_grasp_l2_grace_s = post_grasp_l2_grace_s
        self.post_grasp_l2_limit_n = post_grasp_l2_limit_n
        self._grasp_grace_until_ns = 0

    def notify_grasp_settled(self) -> None:
        with self._lock:
            self._grasp_grace_until_ns = self._clock_ns() + round(self.post_grasp_l2_grace_s * 1e9)

    def l2_force_limit_for(self, active_cmd: ActionCommand | None,
                           state: RobotState | None = None) -> float:
        base = super().l2_force_limit_for(active_cmd, state)
        if active_cmd is None and (state is None or state.in_flight_cmd is None):
            with self._lock:
                if self._clock_ns() < self._grasp_grace_until_ns:
                    return max(base, self.post_grasp_l2_limit_n)
        return base

    @classmethod
    def for_libero(cls, *args: Any, **kwargs: Any) -> EpochFlushGuardV3:
        kwargs.setdefault("l2_sustain_ms", 200)
        kwargs.setdefault("retry_budget", 3)
        return super().for_libero(*args, **kwargs)

    @property
    def dispatch_lock(self):
        return self._hal_flush_lock

    @property
    def l2_count(self) -> int:
        return sum(event.level == "L2_COMPLIANT_ABORT" for event in self.get_flush_history())

    @property
    def l3_count(self) -> int:
        return sum(event.level == "L3_HARD_ESTOP" for event in self.get_flush_history())

    def telemetry(self) -> dict[str, Any]:
        """Summarize committed flushes, excluding debounced and latched requests."""
        history = self.get_flush_history()
        levels = Counter(event.level for event in history)
        reasons = Counter(event.reason for event in history)
        return dict(flushes_by_level=dict(levels), flushes_by_reason=dict(reasons),
                    l2_count=levels["L2_COMPLIANT_ABORT"], l3_count=levels["L3_HARD_ESTOP"],
                    retry_budget_exceeded=reasons["retry_budget_exceeded"])

    def validate_command(self, cmd: ActionCommand, state: RobotState) -> tuple[bool, str]:
        flight = state.in_flight_cmd
        if flight and flight.tier == "T2_BARRIER" and cmd.tier != "T0_READONLY":
            return False, "rejected_barrier: active T2"
        return super().validate_command(cmd, state)

    def trigger_flush(self, level: FlushLevelV3, reason: str, state: RobotState,
                      aborted_cmd_ids: list[str] | None = None, *, force: bool = False) -> FlushEvent:
        return self._trigger_flush_internal(level, reason, state, aborted_cmd_ids, force=force)[0]

    def _trigger_flush_internal(self, level: FlushLevelV3, reason: str, state: RobotState,
                                aborted_cmd_ids: list[str] | None = None, *,
                                force: bool = False) -> tuple[FlushEvent, bool]:
        with self.dispatch_lock:
            if self.estop_latched and self.last_flush_event is not None:
                return self.last_flush_event, True
            if level != "L0_REPLAN":
                return super()._trigger_flush_internal(level, reason, state, aborted_cmd_ids, force=force)

            with self._lock:
                old = self._epoch_id
                self._epoch_id += 1
                event = FlushEvent(old, self._epoch_id, level, reason, list(state.eef_pose),
                                   None, list(aborted_cmd_ids or ()), self._clock_ns())
                gates, callbacks = tuple(self._barrier_gates), tuple(self._callbacks)
                hal, recorder = self._hal, self._recorder
                self._last_flush_event = event
                self._history.append(event)
            # Advancing the acceptance fence leaves the current trajectory alone.
            bump = getattr(hal, "bump_min_epoch", None)
            if bump:
                try:
                    bump(event.new_epoch)
                except Exception:
                    logger.exception("HAL epoch propagation failed")
            for gate in gates:
                try:
                    event.aborted_cmd_ids.extend(gate.purge_stale(event.new_epoch, reason))
                except Exception:
                    logger.exception("L0 gate purge failed")
            self._record(recorder, "flush_triggered", event.new_epoch, event.to_dict(), event.monotonic_ns)
            for callback in callbacks:
                try:
                    callback(event)
                except Exception:
                    logger.exception("L0 subscriber failed")
            return event, False


def parent_ready(seg: PlanSegment, outcomes: Mapping[str, str | bool]) -> bool | None:
    """None denotes pending, as distinct from a known failed outcome."""
    c = seg.requirements
    parent = c.parent_seg_id or seg.conditioned_on
    if not parent:
        return c.required_parent_outcome is None
    if seg.conditioned_on and parent != seg.conditioned_on:
        return False
    if parent not in outcomes:
        return None
    actual = outcomes[parent]
    if actual in (False, "failed", "purged", "aborted"):
        return False
    if c.required_parent_outcome:
        return actual == c.required_parent_outcome
    return actual in (True, "done", "completed", "success", "holding", "released")


def commit_ready(seg: PlanSegment, state: RobotState, epoch: int, ts: int) -> bool:
    c, target = seg.requirements, seg.binding
    if seg.epoch_id != epoch or c.required_epoch != epoch:
        return False
    if c.require_holding is not None and state.is_holding_object != c.require_holding:
        return False
    if c.required_target_id and (not target or target.target_id != c.required_target_id):
        return False
    if target:
        age = target.geometry_age_ms + max(0, (ts - target.bound_ns) / 1e6)
        if not (0 <= c.min_id_conf <= target.id_conf <= 1
                and age <= c.max_geometry_age_ms and all(math.isfinite(x) for x in target.xyz_m)):
            return False
    return not seg.ref or target is not None or seg.name == "probe"


class PredicateBarrierGate(BarrierGate):
    """A separate FIFO for v3 segments preserves the v1 ActionCommand API."""

    def __init__(self, guard: EpochFlushGuardV3, *, auto_subscribe: bool = True):
        self._segments: deque[PlanSegment] = deque()
        super().__init__(guard, auto_subscribe=auto_subscribe)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._segments) + len(self._queue)

    def stage(self, seg: PlanSegment) -> bool:
        with self._lock:
            c = seg.requirements
            if seg.tier != "T2_BARRIER" and not (seg.conditioned_on or c.parent_seg_id):
                raise ValueError("expected a barrier or conditional segment")
            if seg.state not in ("proposed", "bound", "committed"):
                return False
            if (self._guard.estop_latched or seg.epoch_id != self._guard.epoch_id
                    or c.required_epoch != seg.epoch_id):
                seg.state = "purged"
                return False
            if any(item.seg_id == seg.seg_id for item in self._segments):
                return False
            self._segments.append(seg)
            return True

    def _drop_before(self, epoch: int | None) -> list[str]:
        with self._lock:
            dropped = []
            kept = deque()
            for seg in self._segments:
                if epoch is None or seg.epoch_id < epoch:
                    seg.state = "purged"
                    dropped.append(seg.seg_id)
                else:
                    kept.append(seg)
            self._segments = kept
            return dropped

    def purge_stale(self, min_epoch: int, reason: str = "flush") -> list[str]:
        return self._drop_before(min_epoch) + super().purge_stale(min_epoch, reason)

    def clear(self, reason: str = "flush") -> list[str]:
        return self._drop_before(None) + super().clear(reason)

    def try_pop_ready(self, state: RobotState, current_epoch: int, *,
                      parent_outcomes: Mapping[str, str | bool] | None = None) -> PlanSegment | None:
        with self._guard.dispatch_lock, self._lock:
            self._drop_before(self._guard.epoch_id)
            if current_epoch != self._guard.epoch_id or self._guard.estop_latched:
                return None
            outcomes = parent_outcomes or {}
            while self._segments:
                seg = self._segments[0]
                ready = parent_ready(seg, outcomes)
                if ready is None:
                    return None
                if ready and seg.state in ("proposed", "bound", "committed"):
                    if ((state.in_flight_cmd and state.in_flight_cmd.tier == "T2_BARRIER")
                            or not math.isfinite(state.eef_speed_mps) or not self.can_release_barrier(state)):
                        return None
                    if commit_ready(seg, state, current_epoch, self._guard._clock_ns()):
                        return self._segments.popleft()
                self._segments.popleft().state = "purged"
            return None
