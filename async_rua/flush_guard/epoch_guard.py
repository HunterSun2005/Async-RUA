"""Thread-safe atomic Epoch Flush Guard, L1/L2/L3 safety FSM, and Tier 2 Execution Barrier.

Implements the frozen `FlushController` protocol from `async_rua.contracts.interfaces`.
"""

from __future__ import annotations

import inspect
import logging
import math
import threading
from collections import deque
from typing import Any, Callable, Mapping, Optional, Sequence, Union

from async_rua.contracts.interfaces import EventRecorder, RobotHAL
from async_rua.contracts.types import (
    ActionCommand,
    CommandResult,
    FlushEvent,
    FlushLevel,
    RGBDFrame,
    RobotState,
    SceneObject,
    TIER2_BARRIER_MAX_SPEED_MPS,
    TaskSpec,
    now_ns,
)

logger = logging.getLogger(__name__)

T2_BARRIER_COMMANDS: frozenset[str] = frozenset(
    {"grasp", "release", "place_on", "compliant_insert"}
)

DEFAULT_WORKSPACE_BOUNDS: tuple[
    tuple[float, float], tuple[float, float], tuple[float, float]
] = (
    (0.10, 0.80),   # x in [0.10, 0.80] m
    (-0.45, 0.45),  # y in [-0.45, 0.45] m
    (-0.02, 0.65),  # z in [-0.02, 0.65] m
)


WorkspaceBoundsTuple = tuple[
    tuple[float, float], tuple[float, float], tuple[float, float]
]
WorkspaceBoundsInput = Union[WorkspaceBoundsTuple, Mapping[str, tuple[float, float]]]


def _normalize_workspace_bounds(bounds: WorkspaceBoundsInput) -> WorkspaceBoundsTuple:
    """Normalize either ``((x0, x1), (y0, y1), (z0, z1))`` or ``{'x': ..., 'y': ..., 'z': ...}``."""
    if isinstance(bounds, Mapping):
        raw = (bounds["x"], bounds["y"], bounds["z"])
    else:
        raw = tuple(bounds)  # type: ignore[arg-type]
        if len(raw) != 3:
            raise ValueError(f"workspace_bounds must have 3 axes (x, y, z), got {len(raw)}")
    out: list[tuple[float, float]] = []
    for axis_name, pair in zip(("x", "y", "z"), raw):
        lo, hi = float(pair[0]), float(pair[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(f"Invalid {axis_name} workspace bounds: ({lo}, {hi})")
        out.append((lo, hi))
    return (out[0], out[1], out[2])


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True if callable `fn` accepts keyword argument `kwarg`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def is_barrier_command(cmd: ActionCommand) -> bool:
    """Return True if a command requires Tier 2 Execution Barrier settlement."""
    return cmd.tier == "T2_BARRIER" or cmd.name in T2_BARRIER_COMMANDS


#: ``ActionCommand.stop_on_force_n`` default: a command carrying exactly this did not choose a limit.
DEFAULT_CMD_STOP_ON_FORCE_N: float = 8.0

#: LIBERO per-primitive L2 contact-force profiles (N). Grasping / pushing an arc / placing legitimately
#: load the hand more than free-space moves; compliant insertion must stay gentle.
LIBERO_PRIMITIVE_FORCE_LIMITS: dict[str, float] = {
    "grasp": 35.0,
    "release": 25.0,
    "arc": 22.0,
    "push_arc": 22.0,
    "place_on": 22.0,
    "compliant_insert": 6.0,
}


def _normalize_primitive_force_limits(limits: Optional[Mapping[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    if not limits:
        return out
    for name, val in limits.items():
        lim = float(val)
        if not math.isfinite(lim) or lim <= 0:
            raise ValueError(f"primitive_force_limits[{name!r}] must be a positive finite force, got {val!r}")
        out[str(name)] = lim
    return out


class EpochFlushGuard:
    """Global atomic `epoch_id` guard, L1/L2/L3 flush FSM, and Tier 2 Execution Barrier.

    Conforms to `async_rua.contracts.interfaces.FlushController`.
    """

    def __init__(
        self,
        hal: Optional[RobotHAL] = None,
        recorder: Optional[EventRecorder] = None,
        *,
        initial_epoch: int = 1,
        default_l2_force_limit_n: float = 8.0,
        l3_force_limit_n: float = 25.0,
        l3_consecutive_breaches: int = 1,
        l3_sustain_ms: float = 0.0,
        l2_sustain_ms: float = 0.0,
        use_sim_force_time: bool = False,
        workspace_bounds: WorkspaceBoundsInput = DEFAULT_WORKSPACE_BOUNDS,
        retract_distance_m: float = 0.05,
        l2_debounce_ms: float = 150.0,
        l1_displacement_threshold_m: float = 0.02,
        l2_tracking_residual_m: float = 0.06,
        barrier_max_speed_mps: float = TIER2_BARRIER_MAX_SPEED_MPS,
        barrier_max_remaining_ms: float = 40.0,
        clock_ns: Callable[[], int] = now_ns,
        primitive_force_limits: Optional[Mapping[str, float]] = None,
    ) -> None:
        if initial_epoch < 0:
            raise ValueError("initial_epoch must be non-negative")
        if l3_force_limit_n <= 0 or default_l2_force_limit_n <= 0:
            raise ValueError("Force limits must be positive")
        if l3_consecutive_breaches < 1:
            raise ValueError("l3_consecutive_breaches must be >= 1")
        if l3_sustain_ms < 0 or l2_sustain_ms < 0:
            raise ValueError("sustain windows must be non-negative")
        if l2_debounce_ms < 0:
            raise ValueError("l2_debounce_ms must be non-negative")

        # Strict lock ordering: `_hal_flush_lock` (outer) -> `_lock` (inner).
        # NEVER acquire `_hal_flush_lock` while holding `_lock`.
        self._hal_flush_lock = threading.RLock()
        self._lock = threading.RLock()
        self._epoch_id: int = int(initial_epoch)
        self._hal: Optional[RobotHAL] = hal
        self._recorder: Optional[EventRecorder] = recorder
        self._clock_ns: Callable[[], int] = clock_ns

        self._default_l2_force_limit_n: float = float(default_l2_force_limit_n)
        self._primitive_force_limits: dict[str, float] = _normalize_primitive_force_limits(
            primitive_force_limits
        )
        self._l3_force_limit_n: float = float(l3_force_limit_n)
        self._l3_consecutive_breaches: int = int(l3_consecutive_breaches)
        self._l3_sustain_ns: int = int(round(float(l3_sustain_ms) * 1_000_000.0))
        self._l2_sustain_ns: int = int(round(float(l2_sustain_ms) * 1_000_000.0))
        self._use_sim_force_time = use_sim_force_time
        self._l3_breach_streak: int = 0
        self._l3_last_breach_state_ns: Optional[int] = None
        self._l3_breach_start_ns: Optional[int] = None
        self._l2_breach_start_ns: Optional[int] = None
        self._workspace_bounds: WorkspaceBoundsTuple = _normalize_workspace_bounds(workspace_bounds)
        self._retract_distance_m: float = float(retract_distance_m)
        self._l2_debounce_ns: int = int(round(float(l2_debounce_ms) * 1_000_000.0))
        self._l1_displacement_threshold_m: float = float(l1_displacement_threshold_m)
        self._l2_tracking_residual_m: float = float(l2_tracking_residual_m)
        self._barrier_max_speed_mps: float = float(barrier_max_speed_mps)
        self._barrier_max_remaining_ms: float = float(barrier_max_remaining_ms)

        self._estop_latched: bool = False
        self._last_l2_flush_ns: Optional[int] = None
        self._last_l2_event: Optional[FlushEvent] = None
        self._last_retract_debounced_record_ns: Optional[int] = None
        self._last_flush_event: Optional[FlushEvent] = None
        self._history: list[FlushEvent] = []
        self._debounced_flush_count: int = 0
        self._callbacks: list[Callable[[FlushEvent], None]] = []
        self._barrier_gates: list["BarrierGate"] = []

        # Optional background safety watchdog thread state.
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None

    @classmethod
    def for_libero(
        cls,
        hal: Optional[RobotHAL] = None,
        recorder: Optional[EventRecorder] = None,
        *,
        default_l2_force_limit_n: float = 14.0,
        l3_force_limit_n: float = 55.0,
        l3_consecutive_breaches: int = 3,
        l3_sustain_ms: float = 150.0,
        l2_sustain_ms: float = 0.0,
        primitive_force_limits: Optional[Mapping[str, float]] = None,
        **kwargs: Any,
    ) -> "EpochFlushGuard":
        """Create an `EpochFlushGuard` preconfigured with canonical LIBERO workspace bounds & force limits.

        Uses `LIBERO_WORKSPACE_BOUNDS` (`x=(0.05, 0.90)`, `y=(-0.55, 0.55)`, `z=(-0.05, 0.80)`),
        matching `rua_harness/benches/libero/control.py` (`FLOOR_Z = -0.05`), a 14.0 N default
        L2 force limit so gentle OSC bowl/object grazing does not trip L2 prematurely, and a
        55.0 N / 3-tick debounced L3 limit so single-step 20 Hz rigid-rim contact impulses
        (typically 25-40 N) trigger recoverable L2 normal-directed compliant retract instead of
        latching an unrecoverable hard E-stop.

        Adds primitive-aware L2 profiles (`LIBERO_PRIMITIVE_FORCE_LIMITS`: grasp 16 N, arc 18 N,
        place_on 15 N, compliant_insert 6 N); entries in ``primitive_force_limits`` override them.
        Explicit command tightening (``cmd.stop_on_force_n < 8.0``) always wins.
        """
        from async_rua.sim_wallclock.libero_adapter import LIBERO_WORKSPACE_BOUNDS

        kwargs.setdefault("workspace_bounds", LIBERO_WORKSPACE_BOUNDS)
        limits = dict(LIBERO_PRIMITIVE_FORCE_LIMITS)
        if primitive_force_limits:
            limits.update({str(k): float(v) for k, v in primitive_force_limits.items()})
        return cls(
            hal=hal,
            recorder=recorder,
            l3_force_limit_n=l3_force_limit_n,
            l3_consecutive_breaches=l3_consecutive_breaches,
            l3_sustain_ms=l3_sustain_ms,
            l2_sustain_ms=l2_sustain_ms,
            default_l2_force_limit_n=default_l2_force_limit_n,
            primitive_force_limits=limits,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Properties & attachment helpers
    # ------------------------------------------------------------------

    @property
    def epoch_id(self) -> int:
        """Current monotonically increasing global epoch identifier."""
        with self._lock:
            return self._epoch_id

    @property
    def estop_latched(self) -> bool:
        """Whether L3 hard e-stop is currently latched (blocks all commands)."""
        with self._lock:
            return self._estop_latched

    @property
    def workspace_bounds(self) -> WorkspaceBoundsTuple:
        """Configured 3D workspace safety box ``((x_min, x_max), (y_min, y_max), (z_min, z_max))``."""
        with self._lock:
            return self._workspace_bounds

    @property
    def l2_force_limit_n(self) -> float:
        """Configured default L2 compliant-abort contact force limit (Newtons)."""
        with self._lock:
            return self._default_l2_force_limit_n

    @property
    def primitive_force_limits(self) -> dict[str, float]:
        """Per-primitive L2 contact force limits (Newtons) applied when a command keeps the default."""
        with self._lock:
            return dict(self._primitive_force_limits)

    def l2_force_limit_for(
        self,
        active_cmd: Optional[ActionCommand],
        state: Optional[RobotState] = None,
    ) -> float:
        """Effective L2 force limit (N) for ``active_cmd`` (or ``state.in_flight_cmd`` when watchdog-polled).

        Precedence: explicit tightening (``stop_on_force_n < 8.0``, never looser than the primitive
        profile) > primitive profile (command left the 8.0 N default) > explicit command value >
        LIBERO default promotion (8.0 N default -> guard default for non-insert primitives) > default.
        """
        with self._lock:
            default_l2_limit = self._default_l2_force_limit_n
            prim_limits = self._primitive_force_limits
            cmd_name: Optional[str] = None
            if active_cmd is not None:
                cmd_name = active_cmd.name
            elif state is not None and state.in_flight_cmd is not None and state.in_flight_cmd.name:
                cmd_name = state.in_flight_cmd.name
            prim = prim_limits.get(cmd_name) if cmd_name is not None else None
        if active_cmd is None or not (active_cmd.stop_on_force_n > 0):
            return prim if prim is not None else default_l2_limit
        cmd_limit = float(active_cmd.stop_on_force_n)
        is_default = math.isclose(cmd_limit, DEFAULT_CMD_STOP_ON_FORCE_N, abs_tol=1e-6)
        if cmd_limit < DEFAULT_CMD_STOP_ON_FORCE_N and not is_default:
            return min(cmd_limit, prim) if prim is not None else cmd_limit
        if is_default and prim is not None:
            return prim
        if default_l2_limit > DEFAULT_CMD_STOP_ON_FORCE_N and active_cmd.name != "compliant_insert" and is_default:
            return max(cmd_limit, default_l2_limit)
        return cmd_limit

    @property
    def flush_count(self) -> int:
        """Total number of non-coalesced FlushEvents emitted."""
        with self._lock:
            return len(self._history)

    @property
    def debounced_flush_count(self) -> int:
        """Number of duplicate L2 flushes suppressed by the debounce window."""
        with self._lock:
            return self._debounced_flush_count

    @property
    def last_flush_event(self) -> Optional[FlushEvent]:
        """Most recent emitted FlushEvent, or None."""
        with self._lock:
            return self._last_flush_event

    def get_flush_history(self) -> list[FlushEvent]:
        """Return a snapshot list of all emitted FlushEvents."""
        with self._lock:
            return list(self._history)

    def attach_hal(self, hal: Optional[RobotHAL]) -> None:
        """Attach or replace the RobotHAL used for L1/L2/L3 safety responses."""
        with self._lock:
            self._hal = hal

    def attach_recorder(self, recorder: Optional[EventRecorder]) -> None:
        """Attach or replace the EventRecorder used for `"flush"` stream logging."""
        with self._lock:
            self._recorder = recorder

    def attach_barrier_gate(self, gate: "BarrierGate") -> None:
        """Attach a BarrierGate so flushes purge it atomically and log purged cmd_ids."""
        with self._lock:
            if gate not in self._barrier_gates:
                self._barrier_gates.append(gate)

    def detach_barrier_gate(self, gate: "BarrierGate") -> bool:
        """Detach a previously attached BarrierGate."""
        with self._lock:
            try:
                self._barrier_gates.remove(gate)
                return True
            except ValueError:
                return False

    def reset_estop(self, reason: str = "manual_reset") -> bool:
        """Clear a latched L3 e-stop so commands on the current epoch may resume.

        Returns True if e-stop was latched and has now been reset, False otherwise.
        """
        with self._lock:
            if not self._estop_latched:
                return False
            self._estop_latched = False
            self._last_l2_flush_ns = None
            self._last_l2_event = None
            epoch = self._epoch_id
            recorder = self._recorder
            ts = self._clock_ns()

        self._record(
            recorder,
            "estop_reset",
            epoch,
            {"reason": reason, "epoch_id": epoch},
            ts,
        )
        return True

    # ------------------------------------------------------------------
    # Subscriber registration
    # ------------------------------------------------------------------

    def on_flush(self, callback: Callable[[FlushEvent], None]) -> None:
        """Subscribe to FlushEvent notifications (thread-safe)."""
        with self._lock:
            if callback not in self._callbacks:
                self._callbacks.append(callback)

    def unsubscribe_flush(self, callback: Callable[[FlushEvent], None]) -> bool:
        """Remove a previously registered flush subscriber."""
        with self._lock:
            try:
                self._callbacks.remove(callback)
                return True
            except ValueError:
                return False

    # ------------------------------------------------------------------
    # Tier 2 Execution Barrier & Command Validation
    # ------------------------------------------------------------------

    def check_barrier(self, state: RobotState) -> tuple[bool, str]:
        """Evaluate Tier 2 Execution Barrier readiness against the latest RobotState."""
        with self._lock:
            if self._estop_latched:
                return False, "barrier_blocked: estop_latched"
            max_speed = self._barrier_max_speed_mps
            max_rem = self._barrier_max_remaining_ms

        if state.motion_mode in ("estop", "compliant_retract"):
            return (
                False,
                f"barrier_blocked: forbidden motion_mode={state.motion_mode}",
            )

        if state.eef_speed_mps > max_speed:
            return (
                False,
                (
                    f"barrier_blocked: eef_speed_mps={state.eef_speed_mps:.4f} "
                    f"> limit={max_speed:.4f}"
                ),
            )

        in_flight = state.in_flight_cmd
        if (
            in_flight is not None
            and in_flight.tier != "T0_READONLY"
            and in_flight.remaining_time_ms > max_rem
        ):
            return (
                False,
                (
                    f"barrier_blocked: conflicting in-flight {in_flight.tier} "
                    f"cmd={in_flight.cmd_id} remaining_time_ms={in_flight.remaining_time_ms:.1f} "
                    f"> limit={max_rem:.1f}"
                ),
            )

        return True, "ok"

    def can_release_barrier(self, state: RobotState) -> bool:
        """Return True iff the robot is settled enough to release a Tier 2 barrier command."""
        ok, _ = self.check_barrier(state)
        return ok

    def _is_retract_active_locked(self, state: RobotState, ts: int) -> bool:
        """Return True if a compliant retract is currently in progress and should block T1 blending."""
        if state.motion_mode != "compliant_retract":
            return False
        if state.eef_speed_mps > self._barrier_max_speed_mps:
            return True
        if self._last_l2_flush_ns is None:
            return True
        if self._l2_debounce_ns > 0 and 0 <= (ts - self._last_l2_flush_ns) < self._l2_debounce_ns:
            return True
        return False

    def validate_command(self, cmd: ActionCommand, state: RobotState) -> tuple[bool, str]:
        """Verify epoch match, e-stop latch, active retract, and Tier 2 execution barrier constraints.

        - `T1_BLENDABLE` commands are allowed while another `T1_BLENDABLE` command is in-flight
          (Tier 1 trajectory blending) as long as `epoch_id` matches and neither e-stop nor an
          active `compliant_retract` is in progress.
        - `T2_BARRIER` commands are rejected unless `can_release_barrier(state)` is True.
        """
        with self._lock:
            current_epoch = self._epoch_id
            estop_latched = self._estop_latched
            recorder = self._recorder
            ts = self._clock_ns()
            retract_active = self._is_retract_active_locked(state, ts)

        # 1. Epoch validation (zero ghost execution across flushes).
        if cmd.epoch_id != current_epoch:
            suffix = " (estop_latched)" if estop_latched else ""
            reason = (
                f"rejected_stale_epoch: cmd.epoch_id={cmd.epoch_id} "
                f"!= current_epoch={current_epoch}{suffix}"
            )
            self._record(
                recorder,
                "epoch_rejected",
                current_epoch,
                {
                    "cmd_id": cmd.cmd_id,
                    "cmd_name": cmd.name,
                    "cmd_tier": cmd.tier,
                    "cmd_epoch": cmd.epoch_id,
                    "current_epoch": current_epoch,
                    "estop_latched": estop_latched,
                    "ok": False,
                    "reason": reason,
                },
                ts,
            )
            return False, reason

        # 2. Latched L3 e-stop or HAL e-stop state rejects all commands.
        if estop_latched or state.motion_mode == "estop":
            reason = (
                "rejected_estop_latched: L3 hard e-stop active until reset_estop()"
                if estop_latched
                else "rejected_estop_mode: robot motion_mode is estop"
            )
            self._record(
                recorder,
                "estop_rejected",
                current_epoch,
                {
                    "cmd_id": cmd.cmd_id,
                    "cmd_name": cmd.name,
                    "cmd_tier": cmd.tier,
                    "motion_mode": state.motion_mode,
                    "estop_latched": estop_latched,
                    "ok": False,
                    "reason": reason,
                },
                ts,
            )
            return False, reason

        # 2.5 Target-point workspace box validation BEFORE dispatch (prevents illegal targets
        #     from ever driving the arm into an L3 workspace boundary breach).
        args = cmd.args or {}
        target_xyz = args.get("target_xyz")
        if target_xyz is not None:
            ws_target_ok, ws_target_reason = self._validate_target_xyz(target_xyz, args)
            if not ws_target_ok:
                try:
                    logged_target: Any = (
                        [float(v) for v in target_xyz]
                        if not isinstance(target_xyz, (str, bytes, bytearray, Mapping))
                        else repr(target_xyz)
                    )
                except (TypeError, ValueError):
                    logged_target = repr(target_xyz)
                self._record(
                    recorder,
                    "workspace_target_rejected",
                    current_epoch,
                    {
                        "cmd_id": cmd.cmd_id,
                        "cmd_name": cmd.name,
                        "cmd_tier": cmd.tier,
                        "target_xyz": logged_target,
                        "ok": False,
                        "reason": ws_target_reason,
                    },
                    ts,
                )
                return False, ws_target_reason

        # 3. Tier 2 Execution Barrier checks (grasp / release / place_on / compliant_insert).
        if is_barrier_command(cmd):
            barrier_ok, barrier_reason = self.check_barrier(state)
            if not barrier_ok:
                reason = f"rejected_barrier: {barrier_reason}"
                self._record(
                    recorder,
                    "barrier_rejected",
                    current_epoch,
                    {
                        "cmd_id": cmd.cmd_id,
                        "cmd_name": cmd.name,
                        "cmd_tier": cmd.tier,
                        "motion_mode": state.motion_mode,
                        "eef_speed_mps": round(float(state.eef_speed_mps), 4),
                        "in_flight_cmd_id": (
                            state.in_flight_cmd.cmd_id if state.in_flight_cmd else None
                        ),
                        "remaining_time_ms": (
                            round(float(state.in_flight_cmd.remaining_time_ms), 2)
                            if state.in_flight_cmd
                            else 0.0
                        ),
                        "ok": False,
                        "reason": reason,
                    },
                    ts,
                )
                return False, reason
        elif cmd.tier == "T1_BLENDABLE" and retract_active:
            reason = (
                "rejected_compliant_retract: cannot start or blend T1_BLENDABLE motion "
                "while compliant_retract is active"
            )
            self._record(
                recorder,
                "retract_rejected",
                current_epoch,
                {
                    "cmd_id": cmd.cmd_id,
                    "cmd_name": cmd.name,
                    "cmd_tier": cmd.tier,
                    "motion_mode": state.motion_mode,
                    "eef_speed_mps": round(float(state.eef_speed_mps), 4),
                    "ok": False,
                    "reason": reason,
                },
                ts,
            )
            return False, reason

        self._record(
            recorder,
            "command_validated",
            current_epoch,
            {
                "cmd_id": cmd.cmd_id,
                "cmd_name": cmd.name,
                "cmd_tier": cmd.tier,
                "cmd_epoch": cmd.epoch_id,
                "ok": True,
                "reason": "ok",
            },
            ts,
        )
        return True, "ok"

    # ------------------------------------------------------------------
    # L1 / L2 / L3 Tiered Flush State Machine
    # ------------------------------------------------------------------

    def trigger_flush(
        self,
        level: FlushLevel,
        reason: str,
        state: RobotState,
        aborted_cmd_ids: Optional[list[str]] = None,
        *,
        force: bool = False,
    ) -> FlushEvent:
        """Atomically bump epoch_id, execute HAL response, emit FlushEvent, and notify subscribers.

        Duplicate L2 flushes arriving within `l2_debounce_ms` of an active L2 flush are
        coalesced (returning the active FlushEvent without re-bumping epoch or re-calling HAL)
        unless `force=True`. L1 and L3 flushes are never suppressed by the L2 debounce window.
        """
        evt, _ = self._trigger_flush_internal(
            level=level,
            reason=reason,
            state=state,
            aborted_cmd_ids=aborted_cmd_ids,
            force=force,
        )
        return evt

    def _trigger_flush_internal(
        self,
        level: FlushLevel,
        reason: str,
        state: RobotState,
        aborted_cmd_ids: Optional[list[str]] = None,
        *,
        force: bool = False,
    ) -> tuple[FlushEvent, bool]:
        if level not in ("L1_SOFT_HOLD", "L2_COMPLIANT_ABORT", "L3_HARD_ESTOP"):
            raise ValueError(f"Unsupported flush level: {level!r}")

        # Phase 1: atomic debounce check + epoch bump + latch update under RLock.
        with self._lock:
            ts = self._clock_ns()
            if (
                level == "L2_COMPLIANT_ABORT"
                and not force
                and self._l2_debounce_ns > 0
                and self._last_l2_flush_ns is not None
                and self._last_l2_event is not None
            ):
                elapsed_ns = ts - self._last_l2_flush_ns
                if 0 <= elapsed_ns < self._l2_debounce_ns:
                    self._debounced_flush_count += 1
                    coalesced_evt = self._last_l2_event
                    recorder = self._recorder
                    elapsed_ms = elapsed_ns / 1_000_000.0
                    # Release lock before recording.
                    should_coalesce = True
                else:
                    should_coalesce = False
            else:
                should_coalesce = False

            if not should_coalesce:
                old_epoch = self._epoch_id
                new_epoch = old_epoch + 1
                self._epoch_id = new_epoch

                if level == "L3_HARD_ESTOP":
                    self._estop_latched = True

                if aborted_cmd_ids is not None:
                    aborted = [str(c) for c in aborted_cmd_ids]
                elif state.in_flight_cmd is not None and state.in_flight_cmd.cmd_id:
                    aborted = [state.in_flight_cmd.cmd_id]
                else:
                    aborted = []

                contact_wrench: Optional[list[float]] = (
                    list(state.wrench_6d)
                    if level in ("L2_COMPLIANT_ABORT", "L3_HARD_ESTOP")
                    else None
                )
                prelim_evt = FlushEvent(
                    old_epoch=old_epoch,
                    new_epoch=new_epoch,
                    level=level,
                    reason=reason,
                    actual_eef_pose=list(state.eef_pose),
                    contact_wrench_6d=contact_wrench,
                    aborted_cmd_ids=aborted,
                    monotonic_ns=ts,
                )

                if level == "L2_COMPLIANT_ABORT":
                    self._last_l2_flush_ns = ts
                    self._last_l2_event = prelim_evt

                hal = self._hal
                recorder = self._recorder
                callbacks = list(self._callbacks)
                barrier_gates = list(self._barrier_gates)
                retract_distance_m = self._retract_distance_m

        if should_coalesce:
            self._record(
                recorder,
                "flush_debounced",
                coalesced_evt.new_epoch,
                {
                    "level": level,
                    "reason": reason,
                    "elapsed_ms": round(elapsed_ms, 2),
                    "coalesced_into_epoch": coalesced_evt.new_epoch,
                },
                ts,
            )
            return coalesced_evt, True

        # Phase 1.5: immediately propagate new_epoch to HAL if supported, closing TOCTOU windows.
        if hal is not None:
            bump_fn = getattr(hal, "bump_min_epoch", None)
            if callable(bump_fn):
                try:
                    bump_fn(new_epoch)
                except Exception as exc:
                    logger.exception("HAL bump_min_epoch(%d) failed: %s", new_epoch, exc)

        # Phase 2a: purge stale-epoch queued commands from attached BarrierGates before emitting FlushEvent.
        purge_reason = f"flush:{level}:{reason}"
        for gate in barrier_gates:
            try:
                purged_ids = gate.purge_stale(new_epoch, reason=purge_reason)
                for cid in purged_ids:
                    if cid not in aborted:
                        aborted.append(cid)
            except Exception:
                logger.exception("BarrierGate purge failed during %s flush", level)

        # Phase 2b: execute HAL hardware/sim safety response serialized under `_hal_flush_lock`.
        # Strict lock ordering: `_hal_flush_lock` (outer) -> `_lock` (inner).
        actual_pose = list(state.eef_pose)
        hal_error: Optional[str] = None
        hal_flush_skipped = False
        if hal is not None:
            with self._hal_flush_lock:
                # Re-propagate min_epoch inside the serialized HAL critical section.
                bump_fn = getattr(hal, "bump_min_epoch", None)
                if callable(bump_fn):
                    try:
                        bump_fn(new_epoch)
                    except Exception as exc:
                        logger.exception("HAL bump_min_epoch(%d) failed: %s", new_epoch, exc)

                # Non-downgradable L3 / newer-epoch guard:
                # A racing L1/L2 thread MUST NEVER overwrite an L3 hard e-stop or a newer flush.
                with self._lock:
                    superseded = level != "L3_HARD_ESTOP" and (
                        self._estop_latched or self._epoch_id > new_epoch
                    )

                if superseded:
                    hal_flush_skipped = True
                else:
                    try:
                        if level == "L1_SOFT_HOLD":
                            if _accepts_kwarg(hal.soft_hold, "new_epoch"):
                                hal_state = hal.soft_hold(
                                    reason=reason, new_epoch=new_epoch  # type: ignore[call-arg]
                                )
                            else:
                                hal_state = hal.soft_hold(reason=reason)
                        elif level == "L2_COMPLIANT_ABORT":
                            retract_kwargs: dict[str, Any] = {
                                "distance_m": retract_distance_m,
                                "reason": reason,
                            }
                            if _accepts_kwarg(hal.compliant_retract, "new_epoch"):
                                retract_kwargs["new_epoch"] = new_epoch
                            if _accepts_kwarg(hal.compliant_retract, "contact_wrench_6d"):
                                # Wrench-normal directed retract: forward the measured contact wrench.
                                retract_kwargs["contact_wrench_6d"] = [float(v) for v in state.wrench_6d]
                            hal_state = hal.compliant_retract(**retract_kwargs)  # type: ignore[call-arg]
                        else:
                            if _accepts_kwarg(hal.hard_estop, "new_epoch"):
                                hal_state = hal.hard_estop(
                                    reason=reason, new_epoch=new_epoch  # type: ignore[call-arg]
                                )
                            else:
                                hal_state = hal.hard_estop(reason=reason)
                        if hal_state is not None and getattr(hal_state, "eef_pose", None):
                            actual_pose = list(hal_state.eef_pose)
                    except Exception as exc:
                        hal_error = repr(exc)
                        logger.exception("HAL %s handler failed during flush: %s", level, exc)

        evt = FlushEvent(
            old_epoch=old_epoch,
            new_epoch=new_epoch,
            level=level,
            reason=reason,
            actual_eef_pose=actual_pose,
            contact_wrench_6d=contact_wrench,
            aborted_cmd_ids=aborted,
            monotonic_ns=ts,
        )

        # Phase 3: commit finalized FlushEvent to history & update `_last_flush_event` monotonically.
        with self._lock:
            self._history.append(evt)
            if (
                self._last_flush_event is None
                or evt.new_epoch >= self._last_flush_event.new_epoch
            ):
                self._last_flush_event = evt
            if level == "L2_COMPLIANT_ABORT" and self._last_l2_flush_ns == ts:
                self._last_l2_event = evt

        # Phase 4: record on `"flush"` stream and notify subscribers safely.
        payload = evt.to_dict()
        if self._use_sim_force_time and state.force_sample_sim_ns is not None:
            payload["force_sample_sim_ns"] = state.force_sample_sim_ns
            payload["motion_mode"] = state.motion_mode
        if hal_error is not None:
            payload["hal_error"] = hal_error
        if hal_flush_skipped:
            payload["hal_flush_skipped"] = True
        self._record(recorder, "flush_triggered", evt.new_epoch, payload, evt.monotonic_ns)

        for cb in callbacks:
            try:
                cb(evt)
            except Exception:
                logger.exception("Flush subscriber %r raised an exception", cb)

        return evt, False

    # ------------------------------------------------------------------
    # Safety Watchdog & Residual Checks
    # ------------------------------------------------------------------

    def _validate_target_xyz(
        self,
        target_xyz: Any,
        args: Mapping[str, Any],
    ) -> tuple[bool, str]:
        """Validate a command's ``target_xyz`` (and optional ``z_offset_m``) against workspace bounds."""
        if isinstance(target_xyz, (str, bytes, bytearray, Mapping)):
            return False, f"target_out_of_workspace: invalid target_xyz={target_xyz!r}"
        try:
            n_coords = len(target_xyz)
            if n_coords < 3:
                return False, f"target_out_of_workspace: invalid target_xyz={target_xyz!r}"
            tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
        except (TypeError, ValueError, IndexError):
            return False, f"target_out_of_workspace: invalid target_xyz={target_xyz!r}"

        ok, ws_reason = self.check_workspace_bounds((tx, ty, tz))
        if not ok:
            return False, f"target_out_of_workspace: {ws_reason}"

        z_off = args.get("z_offset_m", args.get("clearance_m"))
        if z_off is not None and not isinstance(z_off, bool):
            try:
                z_eff = tz + float(z_off)
            except (TypeError, ValueError):
                return False, f"target_out_of_workspace: invalid z_offset={z_off!r}"
            eff_ok, eff_reason = self.check_workspace_bounds((tx, ty, z_eff))
            if not eff_ok:
                return False, f"target_out_of_workspace: {eff_reason}"

        return True, "ok"

    def check_workspace_bounds(self, eef_pose: Sequence[float]) -> tuple[bool, str]:
        """Check whether an EEF pose [x, y, z, ...] lies inside the configured safety box."""
        if len(eef_pose) < 3:
            return False, f"invalid_eef_pose_len={len(eef_pose)}"
        x, y, z = float(eef_pose[0]), float(eef_pose[1]), float(eef_pose[2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return False, f"non_finite_eef_pose=({x}, {y}, {z})"
        (x_min, x_max), (y_min, y_max), (z_min, z_max) = self._workspace_bounds
        if not (x_min <= x <= x_max and y_min <= y <= y_max and z_min <= z <= z_max):
            return (
                False,
                (
                    f"workspace_boundary_breach: xyz=({x:.3f}, {y:.3f}, {z:.3f}) "
                    f"outside x[{x_min}, {x_max}] y[{y_min}, {y_max}] z[{z_min}, {z_max}]"
                ),
            )
        return True, "ok"

    def check_safety(
        self, state: RobotState, active_cmd: Optional[ActionCommand] = None
    ) -> Optional[FlushEvent]:
        """Inspect force/wrench/workspace limits and trigger L2/L3 flush if breached.

        Priority order:
        1. L3_HARD_ESTOP: critical force (> l3_force_limit_n) or workspace box breach.
        2. L2_COMPLIANT_ABORT: force spike (> active_cmd.stop_on_force_n or default 8.0 N),
           debounced during active retract window (returns None if coalesced).
        """
        with self._lock:
            if self._estop_latched:
                return None
            l3_limit = self._l3_force_limit_n

        if active_cmd is not None:
            aborted_ids: Optional[list[str]] = [active_cmd.cmd_id]
            if (
                state.in_flight_cmd is not None
                and state.in_flight_cmd.cmd_id
                and state.in_flight_cmd.cmd_id not in aborted_ids
            ):
                aborted_ids.append(state.in_flight_cmd.cmd_id)
        else:
            aborted_ids = None

        force_n = state.force_norm_n()
        if not math.isfinite(force_n):
            return self.trigger_flush(
                "L3_HARD_ESTOP",
                f"critical_force_limit_exceeded: {force_n:.2f}N > {l3_limit:.2f}N",
                state,
                aborted_cmd_ids=aborted_ids,
            )
        # In paused evaluation the watchdog may poll the same 20 Hz force
        # sample for seconds. Only elapsed physics time establishes contact
        # duration. Event timestamps and the retract debounce remain monotonic.
        sim_ns = state.force_sample_sim_ns if self._use_sim_force_time else None
        if force_n > l3_limit:
            with self._lock:
                state_ns = int(state.monotonic_ns) if sim_ns is None else sim_ns
                now_ts = int(self._clock_ns()) if sim_ns is None else sim_ns
                if self._l3_breach_streak == 0:
                    self._l3_breach_start_ns = now_ts
                if (
                    self._l3_breach_streak == 0
                    or (sim_ns is None and state_ns == 0)
                    or state_ns != self._l3_last_breach_state_ns
                ):
                    self._l3_breach_streak += 1
                    self._l3_last_breach_state_ns = state_ns
                elapsed_l3_ns = (
                    max(0, now_ts - self._l3_breach_start_ns)
                    if self._l3_breach_start_ns is not None
                    else 0
                )
                l3_triggered = (
                    self._l3_breach_streak >= self._l3_consecutive_breaches
                    and elapsed_l3_ns >= self._l3_sustain_ns
                )
            if l3_triggered:
                return self.trigger_flush(
                    "L3_HARD_ESTOP",
                    f"critical_force_limit_exceeded: {force_n:.2f}N > {l3_limit:.2f}N",
                    state,
                    aborted_cmd_ids=aborted_ids,
                )
        else:
            with self._lock:
                if self._l3_breach_streak > 0 or self._l3_breach_start_ns is not None:
                    self._l3_breach_streak = 0
                    self._l3_last_breach_state_ns = None
                    self._l3_breach_start_ns = None

        ws_ok, ws_reason = self.check_workspace_bounds(state.eef_pose)
        if not ws_ok:
            return self.trigger_flush(
                "L3_HARD_ESTOP",
                ws_reason,
                state,
                aborted_cmd_ids=aborted_ids,
            )

        l2_limit = self.l2_force_limit_for(active_cmd, state=state)
        if force_n > l2_limit:
            # Optional L2 sustain window: ignore single-step rigid-rim graze impulses
            # shorter than `l2_sustain_ms` unless force already crossed `l3_limit`.
            if self._l2_sustain_ns > 0 and force_n <= l3_limit and state.motion_mode != "compliant_retract":
                with self._lock:
                    now_ts_l2 = int(self._clock_ns()) if sim_ns is None else sim_ns
                    if self._l2_breach_start_ns is None:
                        self._l2_breach_start_ns = now_ts_l2
                    if (now_ts_l2 - self._l2_breach_start_ns) < self._l2_sustain_ns:
                        return None
            # Suppress L2 re-trigger while the robot is already executing compliant_retract
            # (L3 critical force / workspace checks above still escalate immediately).
            if state.motion_mode == "compliant_retract":
                with self._lock:
                    self._debounced_flush_count += 1
                    ts = self._clock_ns()
                    current_epoch = self._epoch_id
                    recorder = self._recorder
                    should_log = (
                        self._last_retract_debounced_record_ns is None
                        or (ts - self._last_retract_debounced_record_ns) >= max(self._l2_debounce_ns, 50_000_000)
                    )
                    if should_log:
                        self._last_retract_debounced_record_ns = ts
                if should_log:
                    self._record(
                        recorder,
                        "flush_debounced",
                        current_epoch,
                        {
                            "level": "L2_COMPLIANT_ABORT",
                            "reason": "compliant_retract_in_progress",
                            "force_norm_n": round(float(force_n), 2),
                            "coalesced_into_epoch": current_epoch,
                        },
                        ts,
                    )
                return None

            with self._lock:
                self._l2_breach_start_ns = None
            evt, coalesced = self._trigger_flush_internal(
                level="L2_COMPLIANT_ABORT",
                reason=f"force_limit_exceeded: {force_n:.2f}N > {l2_limit:.2f}N",
                state=state,
                aborted_cmd_ids=aborted_ids,
            )
            return None if coalesced else evt

        with self._lock:
            self._l2_breach_start_ns = None
        return None

    def check_displacement_residual(
        self,
        actual_xyz: Sequence[float],
        expected_xyz: Sequence[float],
        state: RobotState,
        *,
        level: FlushLevel = "L2_COMPLIANT_ABORT",
        threshold_m: Optional[float] = None,
        reason_prefix: str = "tracking_residual_exceeded",
    ) -> Optional[FlushEvent]:
        """Compare actual vs expected 3D position and trigger a tiered flush if residual exceeds threshold."""
        if self.estop_latched:
            return None
        if len(actual_xyz) < 3 or len(expected_xyz) < 3:
            raise ValueError("actual_xyz and expected_xyz must each have at least 3 coordinates")

        residual_m = math.dist(
            (float(actual_xyz[0]), float(actual_xyz[1]), float(actual_xyz[2])),
            (float(expected_xyz[0]), float(expected_xyz[1]), float(expected_xyz[2])),
        )
        if threshold_m is None:
            if level == "L1_SOFT_HOLD":
                limit_m = self._l1_displacement_threshold_m
            elif level == "L2_COMPLIANT_ABORT":
                limit_m = self._l2_tracking_residual_m
            else:
                limit_m = self._l2_tracking_residual_m * 2.0
        else:
            limit_m = float(threshold_m)

        if residual_m <= limit_m:
            return None

        reason = f"{reason_prefix}: residual={residual_m:.4f}m > limit={limit_m:.4f}m"
        evt, coalesced = self._trigger_flush_internal(
            level=level,
            reason=reason,
            state=state,
        )
        return None if coalesced else evt

    def check_target_displacement(
        self,
        displacement_m: float,
        state: RobotState,
        *,
        obj_id: str = "",
        label: str = "",
        threshold_m: Optional[float] = None,
    ) -> Optional[FlushEvent]:
        """Trigger L1_SOFT_HOLD when a tracked target object jumps beyond threshold (default > 2 cm)."""
        if self.estop_latched:
            return None
        limit_m = (
            self._l1_displacement_threshold_m
            if threshold_m is None
            else float(threshold_m)
        )
        if displacement_m <= limit_m:
            return None
        target_name = label or obj_id or "target"
        reason = (
            f"target_displacement_exceeded: {target_name} moved "
            f"{displacement_m:.4f}m > {limit_m:.4f}m"
        )
        return self.trigger_flush("L1_SOFT_HOLD", reason, state)

    def make_target_moved_callback(
        self,
        state_provider: Optional[Callable[[], RobotState]] = None,
    ) -> Callable[[SceneObject, float], None]:
        """Create a callback compatible with `PerceptionSource.register_target_moved_callback`."""

        def _on_target_moved(obj: SceneObject, displacement_m: float) -> None:
            if state_provider is not None:
                state = state_provider()
            else:
                with self._lock:
                    hal = self._hal
                if hal is None:
                    return
                state = hal.get_state()
            self.check_target_displacement(
                displacement_m,
                state,
                obj_id=obj.obj_id,
                label=obj.label,
            )

        return _on_target_moved

    # ------------------------------------------------------------------
    # Optional Background Watchdog Thread
    # ------------------------------------------------------------------

    def start_watchdog(
        self,
        poll_hz: float = 200.0,
        active_cmd_provider: Optional[Callable[[], Optional[ActionCommand]]] = None,
    ) -> None:
        """Start an optional background thread polling `hal.get_state()` and invoking `check_safety`."""
        if poll_hz <= 0:
            raise ValueError("poll_hz must be positive")
        with self._lock:
            if self._hal is None:
                raise RuntimeError("Cannot start watchdog without an attached RobotHAL")
            if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
                return
            self._watchdog_stop.clear()
            period_s = 1.0 / float(poll_hz)

            def _loop() -> None:
                while not self._watchdog_stop.is_set():
                    try:
                        with self._lock:
                            hal = self._hal
                        if hal is not None:
                            state = hal.get_state()
                            active_cmd = (
                                active_cmd_provider()
                                if active_cmd_provider is not None
                                else None
                            )
                            self.check_safety(state, active_cmd=active_cmd)
                    except Exception:
                        logger.exception("Safety watchdog iteration raised an exception")
                    self._watchdog_stop.wait(period_s)

            self._watchdog_thread = threading.Thread(
                target=_loop, name="async-rua-safety-watchdog", daemon=True
            )
            self._watchdog_thread.start()

    def stop_watchdog(self, timeout_s: float = 2.0) -> None:
        """Stop the optional background safety watchdog thread if running."""
        with self._lock:
            thread = self._watchdog_thread
            self._watchdog_stop.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
        with self._lock:
            self._watchdog_thread = None

    # ------------------------------------------------------------------
    # Internal logging helper
    # ------------------------------------------------------------------

    def _record_barrier_event(
        self,
        event_type: str,
        epoch_id: int,
        payload: dict[str, object],
    ) -> None:
        with self._lock:
            recorder = self._recorder
            ts = self._clock_ns()
        self._record(recorder, event_type, epoch_id, payload, ts)

    @staticmethod
    def _record(
        recorder: Optional[EventRecorder],
        event_type: str,
        epoch_id: int,
        payload: dict[str, object],
        monotonic_ns: int,
    ) -> None:
        if recorder is None:
            return
        try:
            recorder.record(
                "flush",
                event_type,
                epoch_id,
                dict(payload),
                monotonic_ns=monotonic_ns,
            )
        except Exception:
            logger.exception("EventRecorder failed while logging flush event %s", event_type)


class BarrierGate:
    """Thread-safe Tier 2 Execution Barrier queue coordinated with `EpochFlushGuard`.

    Allows Tier 2 commands (`grasp`, `release`, `place_on`, `compliant_insert`) to be
    queued while a Tier 1 motion settles, released only when `can_release_barrier(state)`
    is True, and purged immediately on any epoch flush to guarantee zero ghost execution.
    Automatically records `barrier_queued`, `barrier_released`, and `barrier_purged`
    events onto the `"flush"` stream when the guard has an attached `EventRecorder`.
    """

    def __init__(
        self,
        guard: EpochFlushGuard,
        *,
        auto_subscribe: bool = True,
    ) -> None:
        self._guard = guard
        self._lock = threading.RLock()
        self._queue: deque[ActionCommand] = deque()
        if auto_subscribe:
            self._guard.attach_barrier_gate(self)

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def pending_commands(self) -> list[ActionCommand]:
        with self._lock:
            return list(self._queue)

    def can_release_barrier(self, state: RobotState) -> bool:
        """Return True iff the robot state satisfies Tier 2 Execution Barrier settlement."""
        return self._guard.can_release_barrier(state)

    def enqueue(self, cmd: ActionCommand) -> tuple[bool, str]:
        """Queue a Tier 2 barrier command for execution once motion settles."""
        if not is_barrier_command(cmd):
            return False, f"not_barrier_command: {cmd.name} ({cmd.tier})"
        current_epoch = self._guard.epoch_id
        if cmd.epoch_id != current_epoch:
            return (
                False,
                f"rejected_stale_epoch: cmd.epoch_id={cmd.epoch_id} != current_epoch={current_epoch}",
            )
        if self._guard.estop_latched:
            return False, "rejected_estop_latched: cannot queue while e-stop is latched"

        with self._lock:
            # Re-verify epoch inside lock to avoid racing a concurrent flush.
            if cmd.epoch_id != self._guard.epoch_id:
                return (
                    False,
                    f"rejected_stale_epoch: cmd.epoch_id={cmd.epoch_id} != current_epoch={self._guard.epoch_id}",
                )
            self._queue.append(cmd)
            pending = len(self._queue)

        self._guard._record_barrier_event(
            "barrier_queued",
            cmd.epoch_id,
            {
                "cmd_id": cmd.cmd_id,
                "cmd_name": cmd.name,
                "cmd_tier": cmd.tier,
                "pending_count": pending,
            },
        )
        return True, "queued_at_barrier"

    def poll_ready(self, state: RobotState) -> Optional[ActionCommand]:
        """Pop and return the next ready barrier command once settled, dropping stale epochs."""
        dropped_ids: list[str] = []
        candidate: Optional[ActionCommand] = None
        remaining_pending = 0

        with self._lock:
            current_epoch = self._guard.epoch_id
            # Drop any stale-epoch commands immediately.
            while self._queue and self._queue[0].epoch_id != current_epoch:
                dropped_ids.append(self._queue.popleft().cmd_id)

            if self._queue and self._guard.can_release_barrier(state):
                candidate = self._queue.popleft()
                remaining_pending = len(self._queue)

        if dropped_ids:
            self._guard._record_barrier_event(
                "barrier_purged",
                current_epoch,
                {
                    "cmd_ids": dropped_ids,
                    "count": len(dropped_ids),
                    "reason": "stale_epoch_on_poll",
                },
            )

        if candidate is None:
            return None

        ok, _ = self._guard.validate_command(candidate, state)
        if ok:
            self._guard._record_barrier_event(
                "barrier_released",
                candidate.epoch_id,
                {
                    "cmd_id": candidate.cmd_id,
                    "cmd_name": candidate.name,
                    "cmd_tier": candidate.tier,
                    "motion_mode": state.motion_mode,
                    "eef_speed_mps": round(float(state.eef_speed_mps), 4),
                    "remaining_pending": remaining_pending,
                },
            )
            return candidate

        self._guard._record_barrier_event(
            "barrier_purged",
            self._guard.epoch_id,
            {
                "cmd_ids": [candidate.cmd_id],
                "count": 1,
                "reason": "validation_failed_on_release",
            },
        )
        return None

    def purge_stale(self, min_epoch: int, reason: str = "flush") -> list[str]:
        """Drop all queued barrier commands with `epoch_id < min_epoch` and return their IDs."""
        cleared: list[str] = []
        with self._lock:
            if not self._queue:
                return []
            kept: deque[ActionCommand] = deque()
            for cmd in self._queue:
                if cmd.epoch_id < min_epoch:
                    cleared.append(cmd.cmd_id)
                else:
                    kept.append(cmd)
            self._queue = kept

        if cleared:
            self._guard._record_barrier_event(
                "barrier_purged",
                self._guard.epoch_id,
                {
                    "cmd_ids": cleared,
                    "count": len(cleared),
                    "reason": reason,
                    "min_epoch": int(min_epoch),
                },
            )
        return cleared

    def clear(self, reason: str = "flush") -> list[str]:
        """Drop all queued barrier commands and return their command IDs."""
        with self._lock:
            cleared = [cmd.cmd_id for cmd in self._queue]
            self._queue.clear()

        if cleared:
            self._guard._record_barrier_event(
                "barrier_purged",
                self._guard.epoch_id,
                {
                    "cmd_ids": cleared,
                    "count": len(cleared),
                    "reason": reason,
                },
            )
        return cleared

    def _on_flush(self, event: FlushEvent) -> None:
        self.purge_stale(event.new_epoch, reason=f"flush:{event.level}:{event.reason}")


# Ergonomic alias matching `BarrierQueue` references in docs/schedulers.
BarrierQueue = BarrierGate


class GuardedRobotHAL:
    """TOCTOU-safe `RobotHAL` wrapper synchronized with an `EpochFlushGuard`.

    Atomically verifies `cmd.epoch_id == guard.epoch_id`, `cmd.epoch_id >= min_epoch_id`,
    and `not guard.estop_latched` under `guard._hal_flush_lock` before forwarding to
    `hal.send_motion(cmd)`. Protects mocks and adapters that lack internal `_min_epoch_id`.
    """

    def __init__(
        self,
        hal: RobotHAL,
        guard: EpochFlushGuard,
        *,
        enforce_barrier: bool = False,
    ) -> None:
        self._hal = hal
        self._guard = guard
        self._enforce_barrier = bool(enforce_barrier)
        self._epoch_lock = threading.Lock()
        self._min_epoch_id: int = guard.epoch_id
        self._rejected_stale_count: int = 0
        self._rejected_estop_count: int = 0

    @property
    def wrapped_hal(self) -> RobotHAL:
        return self._hal

    @property
    def min_epoch_id(self) -> int:
        with self._epoch_lock:
            return self._min_epoch_id

    @property
    def rejected_stale_count(self) -> int:
        with self._epoch_lock:
            return self._rejected_stale_count

    @property
    def rejected_estop_count(self) -> int:
        with self._epoch_lock:
            return self._rejected_estop_count

    def bump_min_epoch(self, new_epoch: int) -> None:
        """Monotonically advance minimum accepted command epoch (and forward if supported)."""
        with self._epoch_lock:
            if new_epoch > self._min_epoch_id:
                self._min_epoch_id = int(new_epoch)
        inner_bump = getattr(self._hal, "bump_min_epoch", None)
        if callable(inner_bump):
            inner_bump(int(new_epoch))

    # ------------------------------------------------------------------
    # RobotHAL Protocol methods
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._hal.start()

    def stop(self) -> None:
        self._hal.stop()

    def reset(self, task_spec: Optional[TaskSpec] = None) -> RobotState:
        with self._guard._hal_flush_lock:
            state = self._hal.reset(task_spec)
            with self._epoch_lock:
                self._min_epoch_id = self._guard.epoch_id
            return state

    def get_state(self) -> RobotState:
        return self._hal.get_state()

    def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
        return self._hal.get_rgbd_frames()

    def send_motion(self, cmd: ActionCommand) -> CommandResult:
        """Atomically verify epoch & e-stop under the shared HAL flush lock before dispatching."""
        with self._guard._hal_flush_lock:
            with self._guard._lock:
                current_epoch = self._guard._epoch_id
                estop_latched = self._guard._estop_latched
            with self._epoch_lock:
                min_epoch = max(self._min_epoch_id, current_epoch)

            if cmd.epoch_id != current_epoch or cmd.epoch_id < min_epoch:
                with self._epoch_lock:
                    self._rejected_stale_count += 1
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="rejected_stale_epoch",
                    message=(
                        f"rejected_stale_epoch: cmd.epoch_id={cmd.epoch_id} "
                        f"!= current_epoch={current_epoch} (min_epoch={min_epoch})"
                    ),
                )

            if estop_latched:
                with self._epoch_lock:
                    self._rejected_estop_count += 1
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="aborted",
                    message="rejected_estop_latched: L3 hard e-stop active until reset_estop()",
                )

            if self._enforce_barrier:
                ok, reason = self._guard.validate_command(cmd, self._hal.get_state())
                if not ok:
                    status = (
                        "rejected_stale_epoch"
                        if "stale_epoch" in reason
                        else (
                            "aborted"
                            if ("estop" in reason or "target_out_of_workspace" in reason)
                            else "rejected_barrier"
                        )
                    )
                    return CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status=status,
                        message=reason,
                    )

            res = self._hal.send_motion(cmd)

            # Re-verify epoch/estop post-dispatch: if a flush bumped epoch concurrently while
            # `self._hal.send_motion` ran, report the superseding rejection/abort honestly;
            # the flush's HAL call will run immediately upon releasing `_hal_flush_lock`.
            with self._guard._lock:
                post_epoch = self._guard._epoch_id
                post_estop = self._guard._estop_latched

            if post_estop:
                with self._epoch_lock:
                    self._rejected_estop_count += 1
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="aborted",
                    message="aborted_by_concurrent_estop: L3 e-stop latched during send_motion",
                    actual_eef_pose=res.actual_eef_pose,
                )

            if post_epoch != cmd.epoch_id:
                with self._epoch_lock:
                    self._rejected_stale_count += 1
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="rejected_stale_epoch",
                    message=(
                        f"superseded_by_concurrent_flush: cmd.epoch_id={cmd.epoch_id} "
                        f"!= post_epoch={post_epoch}"
                    ),
                    actual_eef_pose=res.actual_eef_pose,
                )

            return res

    def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult:
        return self._hal.wait_for_cmd(cmd_id, timeout_s=timeout_s)

    def soft_hold(self, reason: str = "", *, new_epoch: Optional[int] = None) -> RobotState:
        with self._guard._hal_flush_lock:
            if new_epoch is not None:
                self.bump_min_epoch(new_epoch)
            if new_epoch is not None and _accepts_kwarg(self._hal.soft_hold, "new_epoch"):
                return self._hal.soft_hold(reason=reason, new_epoch=new_epoch)  # type: ignore[call-arg]
            return self._hal.soft_hold(reason=reason)

    def compliant_retract(
        self,
        distance_m: float = 0.05,
        reason: str = "",
        *,
        new_epoch: Optional[int] = None,
        contact_wrench_6d: Optional[list[float]] = None,
    ) -> RobotState:
        with self._guard._hal_flush_lock:
            if new_epoch is not None:
                self.bump_min_epoch(new_epoch)
            kwargs: dict[str, Any] = {"distance_m": distance_m, "reason": reason}
            if new_epoch is not None and _accepts_kwarg(self._hal.compliant_retract, "new_epoch"):
                kwargs["new_epoch"] = new_epoch
            if contact_wrench_6d is not None and _accepts_kwarg(
                self._hal.compliant_retract, "contact_wrench_6d"
            ):
                kwargs["contact_wrench_6d"] = list(contact_wrench_6d)
            return self._hal.compliant_retract(**kwargs)  # type: ignore[call-arg]

    def hard_estop(self, reason: str = "", *, new_epoch: Optional[int] = None) -> RobotState:
        with self._guard._hal_flush_lock:
            if new_epoch is not None:
                self.bump_min_epoch(new_epoch)
            if new_epoch is not None and _accepts_kwarg(self._hal.hard_estop, "new_epoch"):
                return self._hal.hard_estop(reason=reason, new_epoch=new_epoch)  # type: ignore[call-arg]
            return self._hal.hard_estop(reason=reason)

    def check_goal(self) -> tuple[bool, dict[str, Any]]:
        return self._hal.check_goal()


