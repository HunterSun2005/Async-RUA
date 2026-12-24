"""Streaming policy adapter and synchronous HAL tick for Async-RUA v3."""
from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from async_rua.context_manager.kv_prompt_v3 import AppendOnlyContextManagerV3, RowState
from async_rua.contracts.interfaces import EventRecorder, RobotHAL
from async_rua.contracts.types import (
    ActionCommand, CommandResult, FlushEvent, RecordStream, RGBDFrame, RobotState, SceneObject, make_id, now_ns,
)
from async_rua.contracts.types_v3 import (
    BoundTarget, CommitConditions, PlanSegment, Predicate, RefSpec, SceneObjectV3, SegState, VisionTier, XYZ,
)
from async_rua.flush_guard.epoch_guard_v3 import (
    EpochFlushGuardV3, PredicateBarrierGate, commit_ready, parent_ready,
)
from async_rua.perception_daemon.geometry_3d import back_project_pixels
from async_rua.perception_daemon.object_registry import ObjectRegistry
from .action_line_parser import ActionLineParseError, ParsedActionLine, StreamingActionLineAccumulator

logger = logging.getLogger(__name__)
Category = Literal["S0", "S1", "S2", "recovery"]
Registry = ObjectRegistry | Mapping[str, SceneObject] | Sequence[SceneObjectV3]
GraspSnapshot = tuple[float, float, XYZ, tuple[float, float] | None]
_CONTAINER_LABELS = ("basket", "caddy", "drawer", "bin", "box", "crate", "tray")
_COLD_PRIORS_MS = {"S0": 950.0, "S1": 1250.0, "S2": 1450.0, "recovery": 1500.0}


class RetryBudgetExceeded(ActionLineParseError):
    """Raised when a segment exceeds its L2 retry budget (distinct from syntax/plan errors)."""


def _quantile(samples: Iterable[float], q: float) -> float:
    ordered = sorted(samples)
    return ordered[math.ceil(q * len(ordered)) - 1]


class DeadlineTrigger:
    """Nearest-rank rolling quantiles. Remaining samples are per primitive."""

    def __init__(self, *, tick_ms: float = 50, jitter_ms: float = 50, commit_ms: float = 30,
                 initial_ms: float = 770, window: int = 20,
                 initial_by_category_ms: Mapping[str, float] | None = None):
        self.margin_ms = tick_ms + jitter_ms + commit_ms
        self.initial_ms = initial_ms
        self.initial_by_category_ms = dict(initial_by_category_ms or {})
        self.latencies = {key: deque(maxlen=window) for key in ("S0", "S1", "S2", "recovery")}
        self.durations = defaultdict(lambda: deque(maxlen=window))

    def latency_p90(self, category: Category) -> float:
        if self.latencies[category]:
            return _quantile(self.latencies[category], .90)
        return self.initial_by_category_ms.get(category, self.initial_ms)

    def remaining_q10(self, seg: PlanSegment, state: RobotState, ts: int) -> float:
        elapsed = (ts - seg.started_ns) / 1e6
        flight = state.in_flight_cmd
        estimate = (flight.remaining_time_ms if flight and flight.cmd_id == seg.seg_id
                    else seg.est_ms_p50 - elapsed)
        remaining = [d - elapsed for d in self.durations[seg.name] if d > elapsed]
        if remaining:
            estimate = min(estimate, _quantile(remaining, .10))
        return max(0.0, estimate)

    def should_fire(self, h_ms: float, category: Category, *, no_inflight: bool, epoch_stable: bool,
                    blend_ms: float = 0, event: str = "", heartbeat_s: float = 0) -> bool:
        urgent = event in {"L0", "L1", "L2", "L0_REPLAN", "L1_SOFT_HOLD",
                           "L2_COMPLIANT_ABORT", "look_ready", "queue_empty"}
        return no_inflight and epoch_stable and (
            h_ms <= self.latency_p90(category) + blend_ms + self.margin_ms or urgent or heartbeat_s >= 2)


class PlanQueue:
    """Owned by the dispatch lock. Depth includes the single active segment."""

    _next = {"proposed": {"bound", "purged"}, "bound": {"committed", "purged"},
             "committed": {"active", "purged"}, "active": {"done", "failed", "purged"}}

    def __init__(self, max_depth: int = 3, *, clock_ns: Callable[[], int] = now_ns,
                 on_change: Callable[[PlanSegment], None] | None = None):
        if max_depth < 1:
            raise ValueError("invalid queue depth")
        self.max_depth = max_depth
        self._items: list[PlanSegment] = []
        self._clock = clock_ns
        self._on_change = on_change

    def __len__(self) -> int:
        return len(self._items)

    @property
    def items(self) -> tuple[PlanSegment, ...]:
        return tuple(self._items)

    @property
    def active(self) -> PlanSegment | None:
        return self._items[0] if self._items and self._items[0].state == "active" else None

    def propose(self, seg: PlanSegment) -> None:
        if len(self) >= self.max_depth:
            raise OverflowError("plan queue full")
        if seg.state != "proposed" or any(s.seg_id == seg.seg_id for s in self._items):
            raise ValueError("expected a new proposal")
        self._items.append(seg)
        if self._on_change:
            self._on_change(seg)

    def transition(self, seg: PlanSegment, state: SegState) -> None:
        if seg not in self._items or state not in self._next.get(seg.state, ()):
            raise ValueError(f"illegal transition {seg.state} -> {state}")
        if state in ("active", "committed") and self._items[0] is not seg:
            raise ValueError("only the head can commit")
        seg.state = state
        ts = self._clock()
        if state == "bound":
            seg.bound_ns = ts
        elif state == "committed":
            seg.committed_ns = ts
        elif state == "active":
            seg.started_ns = ts
        else:
            seg.settled_ns = ts
            if state == "done":
                seg.progress = 1.0
            self._items.remove(seg)
        if self._on_change:
            self._on_change(seg)

    def purge(self, before_epoch: int, *, keep_active: bool = False) -> list[str]:
        dropped = []
        for seg in self.items:
            if seg.epoch_id >= before_epoch or (keep_active and seg is self.active):
                continue
            # An attached gate may have already invalidated this same object.
            if seg.state == "purged":
                self._items.remove(seg)
                seg.settled_ns = self._clock()
                if self._on_change:
                    self._on_change(seg)
            else:
                self.transition(seg, "purged")
            dropped.append(seg.seg_id)
        return dropped


class BindingError(ValueError):
    pass


class LateBinder:
    """Resolve against live snapshots. Aliases map fixed episode IDs to persistent v1 tracks."""

    def __init__(self, registry: Registry = (), *, aliases: Mapping[str, str] | None = None,
                 geometry: Mapping[str, BoundTarget | XYZ] | None = None,
                 frames: Mapping[tuple[str, int], RGBDFrame] | None = None,
                 frame_sizes: Mapping[tuple[str, int], tuple[int, int]] | None = None,
                 clock_ns: Callable[[], int] = now_ns,
                 place_frame: Literal["obj", "tcp"] = "obj",
                 enable_container_clearance_guard: bool = True):
        self.registry = registry
        self.aliases = dict(aliases or {})
        self.geometry = geometry if geometry is not None else {}
        self.frames = frames if frames is not None else {}
        self.frame_sizes = frame_sizes if frame_sizes is not None else {}
        self.clock = clock_ns
        self.place_frame: Literal["obj", "tcp"] = place_frame
        self.enable_container_clearance_guard = enable_container_clearance_guard
        self._pre_grasp_obj_snapshot: dict[str, GraspSnapshot] = {}
        self.held_delta_xy: tuple[float, float] | None = None
        self.held_track_id: str | None = None
        self.held_height_m: float | None = None

    @staticmethod
    def _snapshot(obj: SceneObject) -> GraspSnapshot:
        return (*obj.pos_xyz[:2], tuple(obj.bbox_xyz), getattr(obj, "obb_size_xy", None))

    def clear_held(self) -> None:
        if self.held_track_id:
            self._pre_grasp_obj_snapshot.pop(self.held_track_id, None)
        self.held_track_id = self.held_delta_xy = self.held_height_m = None

    @staticmethod
    def _grasp_yaw(obj: SceneObjectV3) -> float | None:
        size, yaw = obj.obb_size_xy, obj.obb_yaw_rad
        if size is None or yaw is None or not all(math.isfinite(v) for v in (*size, yaw)):
            return None
        minor, major = sorted(size)
        # The measured footprint supplies the world Y span. Never infer an angle
        # from its axis-aligned dimensions.
        span_y = obj.bbox_xyz[1]
        if obj.contour_xy:
            ys = [p[1] for p in obj.contour_xy]
            span_y = max(ys) - min(ys)
        if (obj.bbox_xyz[2] <= .055 and major >= 1.35 * max(minor, 1e-4)
                and 0 < minor <= .068 and (abs(math.sin(yaw)) > .35 or span_y > .074)):
            return yaw
        return None

    def _object(self, key: str) -> SceneObjectV3:
        track = self.aliases.get(key, key)
        if isinstance(self.registry, ObjectRegistry):
            obj = self.registry.get_object(track, now_ts_ns=self.clock())
        elif isinstance(self.registry, Mapping):
            obj = self.registry.get(track)
        else:
            obj = next((o for o in self.registry if track in (o.short_id, o.obj_id)), None)
        if obj is None or obj.status == "stale":
            raise BindingError("ref_ambiguous")
        return obj if isinstance(obj, SceneObjectV3) else SceneObjectV3.from_v1(obj, short_id=key)

    def native_pixel(self, ref: RefSpec, frame: RGBDFrame) -> tuple[int, int]:
        """Map a pixel center in the sent image to the corresponding depth pixel."""
        size = self.frame_sizes.get((ref.cam, frame.frame_seq))
        if size is None and ref.cam == "agent":
            size = self.frame_sizes.get(("agentview", frame.frame_seq))
        depth_h, depth_w = frame.depth.shape[:2]
        sent_w, sent_h = size or (depth_w, depth_h)
        u, v = ref.u, ref.v
        if u is None or v is None or not 0 <= u < sent_w or not 0 <= v < sent_h:
            raise BindingError("ref_ambiguous")
        if (sent_w, sent_h) == (depth_w, depth_h):
            return u, v
        return (
            min(depth_w - 1, max(0, round((u + 0.5) * depth_w / sent_w - 0.5))),
            min(depth_h - 1, max(0, round((v + 0.5) * depth_h / sent_h - 0.5))),
        )

    def _pixel(self, ref: RefSpec, ts: int) -> BoundTarget:
        if ref.cam is None or ref.frame_seq is None:
            raise BindingError("ref_ambiguous")
        cam = "agentview" if ref.cam == "agent" else ref.cam
        frame = self.frames.get((ref.cam, ref.frame_seq))
        if frame is None and cam != ref.cam:
            frame = self.frames.get((cam, ref.frame_seq))
        if frame is None or frame.frame_seq != ref.frame_seq or frame.cam_name not in (ref.cam, cam):
            raise BindingError("ref_ambiguous")
        u, v = self.native_pixel(ref, frame)
        patch = frame.depth[max(0, v-1):v+2, max(0, u-1):u+2]
        if frame.robot_mask is not None and frame.robot_mask[v, u]:
            raise BindingError("ref_ambiguous")
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if len(valid) >= 3 and np.ptp(valid) <= .02:
            depth_m = float(np.median(valid))
        else:
            # Edge depth jump fallback: inspect a 5x5 patch and take the foreground cluster.
            patch5 = frame.depth[max(0, v-2):v+3, max(0, u-2):u+3]
            valid5 = patch5[np.isfinite(patch5) & (patch5 > 0)]
            if len(valid5) < 5:
                raise BindingError("ref_ambiguous")
            fg_cut = float(np.percentile(valid5, 35))
            fg = valid5[valid5 <= fg_cut + 0.015]
            if len(fg) < 3 or np.ptp(fg) > 0.03:
                raise BindingError("ref_ambiguous")
            depth_m = float(np.median(fg))
        xyz = back_project_pixels([u], [v], [depth_m], frame.calibration)[0]
        bound_xyz = (float(xyz[0]), float(xyz[1]), max(float(xyz[2]), 0.0))
        return BoundTarget(bound_xyz, registry_version=frame.frame_seq, bound_ns=ts,
                           geometry_age_ms=max(0, (ts - frame.monotonic_ns) / 1e6))

    def _resolve(self, ref: RefSpec, state: RobotState, ts: int,
                 obj: SceneObjectV3 | None = None) -> BoundTarget:
        if ref.kind == "here":
            return BoundTarget(tuple(state.eef_pose[:3]), bound_ns=ts)
        if ref.kind == "absolute" and ref.xyz_mm is not None:
            return BoundTarget(tuple(x / 1000 for x in ref.xyz_mm), bound_ns=ts)
        if ref.kind == "pixel":
            return self._pixel(ref, ts)
        if ref.kind == "geom":
            if ref.mid and all(r.kind == "anchor" for r in ref.mid):
                a, b = (self._resolve(r, state, ts) for r in ref.mid)
                return BoundTarget(tuple((x+y)/2 for x, y in zip(a.xyz_m, b.xyz_m)),
                                   registry_version=max(a.registry_version, b.registry_version),
                                   id_conf=min(a.id_conf, b.id_conf), bound_ns=ts,
                                   geometry_age_ms=max(a.geometry_age_ms, b.geometry_age_ms),
                                   target_id=f"mid({a.target_id},{b.target_id})")
            value = self.geometry.get(ref.geom_id)
            if isinstance(value, BoundTarget):
                return replace(value, bound_ns=ts, geometry_age_ms=value.geometry_age_ms +
                               max(0, (ts - value.bound_ns) / 1e6))
            if value is not None:
                return BoundTarget(tuple(value), target_id=ref.geom_id, bound_ns=ts)
        if ref.kind in ("anchor", "offset") and ref.obj_id:
            obj = obj or self._object(ref.obj_id)
            if ref.anchor in ("rim", "rim_nearest"):
                rim_pts = [obj.anchors[k] for k in ("rim_north", "rim_south", "rim_east", "rim_west") if k in obj.anchors]
                xyz = min(rim_pts, key=lambda p: math.dist(p, state.eef_pose[:3])) if rim_pts else obj.anchors.get(ref.anchor)
            else:
                xyz = obj.anchors.get(ref.anchor)
            if xyz is None:
                z = {"center": obj.pos_xyz[2], "top": obj.top_z, "rim": obj.rim_z,
                     "grip": max(obj.pos_xyz[2], (obj.top_z or obj.pos_xyz[2]) - 0.025)}.get(ref.anchor)
                if z is None:
                    raise BindingError("ref_ambiguous")
                xyz = (*obj.pos_xyz[:2], z)
            if ref.kind == "offset":
                off = np.asarray(ref.offset_mm) / 1000
                if ref.frame in ("tool", "obj"):
                    quat = obj.quat_xyzw if ref.frame == "obj" else state.eef_pose[3:7]
                    off = Rotation.from_quat(quat).apply(off)
                elif ref.frame == "feature":
                    if obj.grasp_yaw is None:
                        raise BindingError("ref_ambiguous")
                    off = Rotation.from_euler("z", obj.grasp_yaw).apply(off)
                xyz = tuple(xyz + off)
            age = max(obj.age_ms, (ts - obj.last_seen_ns) / 1e6 if obj.last_seen_ns else 0)
            return BoundTarget(xyz, registry_version=obj.version, id_conf=obj.id_conf,
                               bound_ns=ts, target_id=obj.obj_id, geometry_age_ms=age)
        raise BindingError("ref_ambiguous")

    def bind(self, seg: PlanSegment, state: RobotState) -> BoundTarget | None:
        if not seg.ref or seg.name == "probe":
            return None
        try:
            obj = (self._object(seg.ref.obj_id)
                   if seg.ref.kind in ("anchor", "offset") and seg.ref.obj_id else None)
            target = self._resolve(seg.ref, state, self.clock(), obj)
        except (ValueError, ZeroDivisionError) as exc:
            raise BindingError("ref_ambiguous") from exc
        c = seg.requirements
        if not (0 <= c.min_id_conf <= target.id_conf <= 1 and len(target.xyz_m) == 3
                and all(math.isfinite(x) for x in target.xyz_m)
                and (target.yaw_rad is None or math.isfinite(target.yaw_rad))
                and target.geometry_age_ms <= c.max_geometry_age_ms):
            raise BindingError("ref_ambiguous")
        if c.required_target_id and c.required_target_id != target.target_id:
            raise BindingError("ref_ambiguous")
        if "off" in seg.args:
            target = replace(target, xyz_m=tuple(x+d/1000 for x, d in zip(target.xyz_m, seg.args["off"])))
        raw_xyz = target.xyz_m
        target = replace(target, raw_xyz_m=raw_xyz)
        if (self.enable_container_clearance_guard and state.is_holding_object and seg.name == "move"
                and obj and any(label in obj.label.lower() for label in _CONTAINER_LABELS)
                and (seg.ref.anchor == "center" or raw_xyz[2] < (obj.top_z or obj.pos_xyz[2]))):
            top = obj.top_z if obj.top_z is not None else obj.pos_xyz[2] + obj.bbox_xyz[2] / 2
            z_safe = top + max(.015, .35 * (self.held_height_m or 0.0))
            if raw_xyz[2] < z_safe:
                target = replace(target, xyz_m=(*raw_xyz[:2], z_safe))
        if (self.place_frame == "obj" and seg.name in ("carry", "place", "insert")
                and state.is_holding_object and self.held_delta_xy is not None):
            dx, dy = self.held_delta_xy
            x, y, z = target.xyz_m
            target = replace(target, xyz_m=(x - dx, y - dy, z), obj_compensated=True)
        if "yaw" in seg.args:
            yaw = seg.args["yaw"]
            target = replace(target, yaw_rad=math.radians(yaw / 10 if isinstance(yaw, int) else yaw))
        elif seg.name not in ("approach", "grasp") or "q" in seg.args:
            target = replace(target, yaw_rad=None)
        elif obj and not seg.ref.anchor.startswith("rim"):
            target = replace(target, yaw_rad=self._grasp_yaw(obj))
        if "q" in seg.args:
            target = replace(target, quat_xyzw=seg.args["q"])
        # Always compare true uncompensated object drift so switching into object-centric
        # compensation never hides a real target_moving displacement.
        if seg.binding:
            prev_raw = seg.binding.raw_xyz_m if seg.binding.raw_xyz_m is not None else seg.binding.xyz_m
            if math.dist(prev_raw, raw_xyz) > c.max_target_shift_m:
                raise BindingError("target_moving")
        c.required_target_id = target.target_id
        if obj and seg.name in ("approach", "grasp"):
            x, y, z = state.eef_pose[:3]
            if (math.hypot(x - obj.pos_xyz[0], y - obj.pos_xyz[1]) > .12
                    or z > (obj.top_z or obj.pos_xyz[2]) + .08):
                self._pre_grasp_obj_snapshot[obj.obj_id] = self._snapshot(obj)
        return target


def _merge_intervals(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Union of nonempty half-open intervals, in timestamp order."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _interval_intersection_ns(a: Iterable[tuple[int, int]], b: Iterable[tuple[int, int]]) -> int:
    """Measure shared wall time once, even for overlapping predictions or blends."""
    left, right = _merge_intervals(a), _merge_intervals(b)
    i = j = total = 0
    while i < len(left) and j < len(right):
        x, y = left[i]
        u, v = right[j]
        total += max(0, min(y, v) - max(x, u))
        if y <= v:
            i += 1
        else:
            j += 1
    return total


@dataclass(slots=True)
class OverlapMetrics:
    consumed_infer_wall_s: float = 0
    idle_gap_s: float = 0
    spec_hits: int = 0
    spec_discarded: int = 0
    wasted_infer_ms: float = 0
    ttfa_s: float | None = None
    idle_gaps_ms: list[float] = field(default_factory=list)
    stale_commands: int = 0
    blended_commands: int = 0
    exec_spans: list[tuple[int, int]] = field(default_factory=list)
    infer_spans: list[tuple[int, int, bool]] = field(default_factory=list)
    l2_attempts: int = 0
    l2_recovered: int = 0
    late_chunks_ignored: int = 0
    ghosts: int = 0

    def _infer_intervals(self, *, all_turns: bool = False) -> Iterable[tuple[int, int]]:
        return ((a, b) for a, b, consumed in self.infer_spans if all_turns or consumed)

    @property
    def overlap_legacy(self) -> float:
        return 1 - self.idle_gap_s / self.consumed_infer_wall_s if self.consumed_infer_wall_s else 0.0

    @property
    def overlapped_infer_s(self) -> float:
        return _interval_intersection_ns(self._infer_intervals(), self.exec_spans) / 1e9

    @property
    def consumed_infer_span_s(self) -> float:
        return sum(b - a for a, b in _merge_intervals(self._infer_intervals())) / 1e9

    @property
    def total_infer_span_s(self) -> float:
        return sum(b - a for a, b in _merge_intervals(self._infer_intervals(all_turns=True))) / 1e9

    @property
    def overlap_v2(self) -> float:
        duration = self.consumed_infer_span_s
        return self.overlapped_infer_s / duration if duration > 0 else 0.0

    @property
    def total_infer_overlap(self) -> float:
        duration = self.total_infer_span_s
        shared = _interval_intersection_ns(self._infer_intervals(all_turns=True), self.exec_spans)
        return (shared / 1e9) / duration if duration > 0 else 0.0

    @property
    def overlap(self) -> float:
        return self.overlap_v2 if self.infer_spans else max(0.0, min(1.0, self.overlap_legacy))

    @property
    def spec_hit_rate(self) -> float:
        return self.spec_hits / max(1, self.spec_hits + self.spec_discarded)


@dataclass(slots=True)
class StreamingTurn:
    plan_id: str
    epoch_id: int
    started_ns: int
    category: Category
    speculative: bool
    delta_text: str
    vision_tier: VisionTier
    images: tuple[bytes | str, ...]
    frame_seqs: dict[str, int]
    messages: list[dict[str, Any]] = field(default_factory=list)
    positions: dict[str, RowState] = field(default_factory=dict)
    inflight_grasp_id: str | None = None
    parser: StreamingActionLineAccumulator = field(default_factory=StreamingActionLineAccumulator)
    lines: list[str] = field(default_factory=list)
    elapsed_s: float | None = None
    consumed: bool = False
    accounted: bool = False
    span_index: int | None = None


class StreamingEngineV3:
    """One in-flight SSE stream. Call feed for deltas, tick at each HAL update.

    An accepted command consumes its inference even when the stream is still
    decoding. A completed speculative response waits for actual dispatch before
    either its time or its messages can enter committed history.
    """

    def __init__(self, hal: RobotHAL, *, guard: EpochFlushGuardV3 | None = None,
                 binder: LateBinder | None = None, context: AppendOnlyContextManagerV3 | None = None,
                 recorder: EventRecorder | None = None, clock_ns: Callable[[], int] = now_ns,
                 handlers: Mapping[str, Callable[[PlanSegment, ActionCommand], CommandResult]] | None = None,
                 default_min_id_conf: float = 0.45,
                 default_max_geometry_age_ms: float = 500.0,
                 enable_blending: bool = False,
                 enable_container_clearance_guard: bool = True,
                 blend_window_ms: float = 260.0,
                 blend_radius_m: float = 0.03,
                 approach_goal_tolerance_m: float = 0.022,
                 queue_max_depth: int = 3):
        self.hal, self.context, self.recorder = hal, context, recorder
        self._default_min_id_conf = float(default_min_id_conf)
        self._default_max_geometry_age_ms = float(default_max_geometry_age_ms)
        self._enable_blending = bool(enable_blending)
        self._blend_window_ms = float(blend_window_ms)
        self._blend_radius_m = float(blend_radius_m)
        self._approach_goal_tolerance_m = float(approach_goal_tolerance_m)
        self._queued_blend: tuple[ActionCommand, CommandResult] | None = None
        self.guard = guard or EpochFlushGuardV3(hal, recorder, clock_ns=clock_ns)
        self.guard.attach_hal(hal)
        self._lock = self.guard.dispatch_lock
        self.clock = clock_ns
        self.binder = binder or LateBinder(clock_ns=clock_ns)
        if not enable_container_clearance_guard:
            self.binder.enable_container_clearance_guard = False
        self._pre_grasp_obj_snapshot = self.binder._pre_grasp_obj_snapshot
        # The initial S2 view may be the last unobstructed observation before grasp.
        for obj in self._registry_objects():
            if obj.status != "stale":
                self._pre_grasp_obj_snapshot.setdefault(obj.obj_id, self.binder._snapshot(obj))
        self.handlers = dict(handlers or {})
        self.queue = PlanQueue(max_depth=queue_max_depth, clock_ns=clock_ns, on_change=self._lifecycle)
        self.gate = PredicateBarrierGate(self.guard)
        self.deadline = DeadlineTrigger(initial_by_category_ms=_COLD_PRIORS_MS)
        self.metrics = OverlapMetrics()
        self._pending_l2_recovery = False
        self._l2_epoch = 0
        self.inflight: StreamingTurn | None = None
        self._pending: dict[str, StreamingTurn] = {}
        self._outcomes: dict[str, str] = {}
        self.guard.retries.reset()
        self.recovery_tier: VisionTier = "S1"
        self._start = self._idle_since = self._last_request = clock_ns()
        self._event = ""
        self.guard.on_flush(self._on_flush)

    def mark_loop_ready(self, ts_ns: int | None = None) -> None:
        """Start the policy TTFA clock after perception and prompt bootstrap."""
        self._start = self.clock() if ts_ns is None else ts_ns

    def _record(self, kind: str, epoch: int, **payload) -> None:
        self._record_stream("scheduler", kind, epoch, **payload)

    def _record_stream(self, stream: RecordStream, kind: str, epoch: int, **payload) -> None:
        if self.recorder:
            try:
                self.recorder.record(stream, kind, epoch, payload, monotonic_ns=self.clock())
            except Exception:
                logger.exception("%s recorder failed", stream)

    def _lifecycle(self, seg: PlanSegment) -> None:
        if seg.state == "active":
            key = self._key(seg)
            if key:
                self.guard.retries.activate(key)
        self._record("seg_lifecycle", seg.epoch_id, seg_id=seg.seg_id, plan_id=seg.plan_id,
                     name=seg.name, state=seg.state)

    def _key(self, seg: PlanSegment) -> tuple[str, str] | None:
        if seg.ref is None or seg.ref.kind == "here":
            return None
        if seg.binding and seg.binding.target_id:
            return seg.binding.target_id, seg.name
        if seg.ref.obj_id:
            return self.binder.aliases.get(seg.ref.obj_id, seg.ref.obj_id), seg.name
        return (seg.ref.geom_id or str(seg.ref), seg.name)

    @staticmethod
    def _dispatch_reject_reason(result) -> str:
        msg = str(getattr(result, "message", "") or "").strip()
        if not msg:
            return "dispatch_rejected"
        parts = [p.strip() for p in msg.split(":", 1)]
        head = "_".join(parts[0].split())[:22]
        detail = "_".join(parts[1].split())[:18] if len(parts) > 1 else ""
        if detail and head.startswith("invalid_primitive"):
            token = f"invalid_arg_{detail}"[:30]
        else:
            token = head
        return f"dispatch_rejected:{token}" if token else "dispatch_rejected"

    def _registry_objects(self) -> Iterable[SceneObject]:
        reg = self.binder.registry
        if isinstance(reg, ObjectRegistry):
            return reg.get_objects(now_ts_ns=self.clock())
        return reg.values() if isinstance(reg, Mapping) else reg

    def _valid_object_summary(self) -> list[str]:
        out: list[str] = []
        for obj in self._registry_objects():
            if getattr(obj, "status", "tracked") == "stale":
                continue
            sid = getattr(obj, "short_id", None) or getattr(obj, "obj_id", "")
            lbl = str(getattr(obj, "label", "")).replace(" ", "_")
            if sid:
                out.append(f"{sid}:{lbl}" if lbl else str(sid))
            if len(out) >= 8:
                break
        return out

    def _on_flush(self, event: FlushEvent) -> None:
        with self._lock:
            self._queued_blend = None
            active = self.queue.active
            retry = None
            if event.level == "L2_COMPLIANT_ABORT":
                self.metrics.l2_attempts += 1
                self._pending_l2_recovery = True
                self._l2_epoch = event.new_epoch
                key = self._key(active) if active else None
                if key is not None:
                    retry = self.guard.retries.record(*key)
            if event.reason in ("ref_ambiguous", "speculative_done_after_barrier"):
                self.recovery_tier = "S2"
            else:
                self.recovery_tier = retry.vision_tier if retry else "S1"
            keep_active = event.level == "L0_REPLAN"
            dropped = self.queue.purge(event.new_epoch, keep_active=keep_active)
            # L0 deliberately allows the already dispatched trajectory to finish.
            self.metrics.ghosts += sum(
                seg.epoch_id < event.new_epoch and not (keep_active and seg is active)
                for seg in self.queue.items
            )
            if active and not self.queue.active:
                self._idle_since = self.clock()
            for turn in list(self._pending.values()):
                if turn.epoch_id < event.new_epoch:
                    self._finish_turn(turn, discard=True)
            self._event = event.level
            if self.context:
                changed = self._valid_object_summary() if event.reason == "ref_ambiguous" else ()
                self.context.record_flush(
                    event, dropped, changed_objs=changed, retry_count=retry.count if retry else 0,
                    retry_budget=self.guard.retries.budget,
                )

    def horizon_ms(self, state: RobotState) -> float:
        with self._lock:
            ts = self.clock()
            return sum(self.deadline.remaining_q10(s, state, ts) if s is self.queue.active
                       else s.est_ms_p50 * (.8 if s.conditioned_on else 1.) for s in self.queue.items)

    def should_lookahead(self, category: Category = "S0", *, event: str = "",
                         epoch_stable: bool = True, blend_ms: float = 0) -> bool:
        with self._lock:
            state = self.hal.get_state()
            if (self.guard.estop_latched or state.motion_mode in ("estop", "compliant_retract")
                    or any(s.name == "py" for s in self.queue.items)):
                return False
            return self.deadline.should_fire(
                self.horizon_ms(state), category, no_inflight=self.inflight is None,
                epoch_stable=epoch_stable, blend_ms=blend_ms,
                event=event or self._event or ("queue_empty" if not self.queue else ""),
                heartbeat_s=(self.clock() - self._last_request) / 1e9)

    def begin_turn(self, category: Category = "S0", *, delta_text: str = "",
                   objects: Iterable[SceneObjectV3] = (), predict_next_on: str = "-",
                   refresh: Sequence[str] = (),
                   images: Sequence[bytes | str] = (), frame_seqs: Mapping[str, int] | None = None,
                   speculative: bool | None = None) -> StreamingTurn:
        with self._lock:
            if self.inflight or self.guard.estop_latched or any(s.name == "py" for s in self.queue.items):
                raise RuntimeError("policy blocked")
            self._last_request = self.clock()
            self._event = ""
            tier = self.recovery_tier if category == "recovery" else category
            turn = StreamingTurn(make_id("p"), self.guard.epoch_id, self._last_request, category,
                                 bool(self.queue) if speculative is None else speculative,
                                 delta_text, tier, tuple(images), dict(frame_seqs or {}))
            if turn.speculative and self.queue.active and self.queue.active.name == "grasp":
                turn.inflight_grasp_id = self.queue.active.seg_id
            if self.context:
                state = self.hal.get_state()
                flight = state.in_flight_cmd
                end = (flight.planned_end_pose if flight and self.queue.active
                       and flight.cmd_id == self.queue.active.seg_id else None)
                delta, turn.positions = self.context.prepare_delta(
                    objects, self.queue.items, self.horizon_ms(state), predict_next_on,
                    predicted_tcp=end, refresh=refresh)
                turn.delta_text = "\n".join(filter(None, (delta, delta_text)))
                turn.messages = self.context.build_speculative_messages(turn.delta_text, tier, turn.images)
            self.inflight = self._pending[turn.plan_id] = turn
            return turn

    def _finish_turn(self, turn: StreamingTurn, *, discard: bool = False) -> None:
        if turn.accounted:
            return
        if turn.elapsed_s is None:
            ended_ns = self.clock()
            turn.elapsed_s = (ended_ns - turn.started_ns) / 1e9
            turn.span_index = len(self.metrics.infer_spans)
            self.metrics.infer_spans.append((turn.started_ns, ended_ns, turn.consumed))
            if turn is self.inflight:
                self.inflight = None
            if not discard:
                self.deadline.latencies[turn.category].append(turn.elapsed_s * 1000)
        elif turn.consumed and turn.span_index is not None:
            # A speculative stream can finish decoding well before its command is accepted.
            start, end, _ = self.metrics.infer_spans[turn.span_index]
            self.metrics.infer_spans[turn.span_index] = (start, end, True)
        if not turn.consumed and not discard:
            return
        turn.accounted = True
        self._pending.pop(turn.plan_id, None)
        if turn.consumed:
            self.metrics.consumed_infer_wall_s += turn.elapsed_s
            if self.context:
                self.context.append_turn(turn.delta_text, "\n".join(turn.lines), turn.vision_tier,
                                         turn.images, positions=turn.positions)
        else:
            self.metrics.wasted_infer_ms += turn.elapsed_s * 1000
        if turn.speculative:
            self.metrics.spec_hits += int(turn.consumed)
            self.metrics.spec_discarded += int(not turn.consumed)
            self._record("spec_hit" if turn.consumed else "spec_miss", turn.epoch_id,
                         plan_id=turn.plan_id, wall_ms=turn.elapsed_s * 1000)

    def _propose(self, turn: StreamingTurn, line: ParsedActionLine) -> PlanSegment:
        parent = self.queue.items[-1] if self.queue else None
        c = CommitConditions(
            turn.epoch_id,
            min_id_conf=self._default_min_id_conf,
            max_geometry_age_ms=self._default_max_geometry_age_ms,
        )
        if parent and parent.tier == "T2_BARRIER":
            c.parent_seg_id = parent.seg_id
            c.required_parent_outcome = "done"
            if parent.name == "grasp":
                c.require_holding = True
            elif parent.name == "release" or (parent.name == "place" and parent.args.get("release", 1)):
                c.require_holding = False
        if line.name in ("carry", "place"):
            c.require_holding = True
        ref = line.ref
        if ref and ref.kind == "pixel" and ref.frame_seq is None:
            seq = turn.frame_seqs.get(ref.cam)
            if seq is None and ref.cam == "agent":
                seq = turn.frame_seqs.get("agentview")
            ref = replace(ref, frame_seq=seq)
        seg = PlanSegment(make_id("s"), turn.plan_id, turn.epoch_id, len(turn.lines)-1,
                          line.name, line.tier, ref, line.args, conditions=c,
                          conditioned_on=c.parent_seg_id, proposed_ns=self.clock(),
                          origin="lookahead" if turn.speculative else "policy")
        if line.name == "approach":
            seg.post = [Predicate("at_goal", {"tolerance_m": self._approach_goal_tolerance_m})]
        elif line.name == "grasp":
            seg.post = [Predicate("holding"), Predicate("width_in", {"min": .001, "max": .079})]
        elif line.name == "release" or (line.name == "place" and line.args.get("release", 1)):
            seg.post = [Predicate("not_holding")]
        key = self._key(seg)
        if key and self.guard.retries.exhausted(key):
            raise RetryBudgetExceeded("REJECT_RETRY_BUDGET")
        self.queue.propose(seg)
        return seg

    def feed(self, turn: StreamingTurn, chunk: str, *, complete: bool = False) -> list[PlanSegment]:
        """Ignore late SSE chunks by request identity as well as epoch."""
        with self._lock:
            if turn is not self.inflight or turn.epoch_id != self.guard.epoch_id:
                self.metrics.late_chunks_ignored += 1
                return []
            proposed = []
            try:
                for line in turn.parser.feed(chunk, complete=complete):
                    turn.lines.append(line.raw)
                    if line.name == "replan":
                        # Only this stream is authorized to cross its own directive.
                        self._pending.pop(turn.plan_id)
                        event = self.guard.trigger_flush("L0_REPLAN", "policy", self.hal.get_state())
                        turn.epoch_id = event.new_epoch
                        self._pending[turn.plan_id] = turn
                        continue
                    proposed.append(self._propose(turn, line))
                    self.tick()
                    if turn is not self.inflight:
                        break
            except RetryBudgetExceeded:
                self.guard.trigger_flush("L0_REPLAN", "retry_budget_exceeded", self.hal.get_state())
                raise
            except (ActionLineParseError, OverflowError):
                self.guard.trigger_flush("L0_REPLAN", "invalid_plan", self.hal.get_state())
                raise
            if complete and turn is self.inflight:
                self._finish_turn(turn)
            return proposed

    def finish_episode(self) -> None:
        """Account for unfinished and unused predictions without a terminal safety flush."""
        with self._lock:
            # The goal may become true between ticks. Collect HAL completions without
            # dispatching the next queued action or inferring success from the goal.
            active = self.queue.active
            if active is not None:
                state = self.hal.get_state()
                if state.in_flight_cmd is None:
                    self._settle_finished(active, state, terminal=True)
            for turn in list(self._pending.values()):
                self._finish_turn(turn, discard=True)

    def abort_turn(self, turn: StreamingTurn) -> None:
        with self._lock:
            if turn is self.inflight:
                self.guard.trigger_flush("L0_REPLAN", "stream_aborted", self.hal.get_state())

    def _capture_held_geometry(self, seg: PlanSegment, state: RobotState) -> None:
        self.guard.notify_grasp_settled()
        target_id = seg.binding.target_id if seg.binding else None
        snap = self._pre_grasp_obj_snapshot.get(target_id) if target_id else None
        pre_contact = snap[:2] if snap else None
        if snap is None and target_id:
            try:
                snap = self.binder._snapshot(self.binder._object(target_id))
            except BindingError:
                pass
        self.binder.held_track_id = target_id
        self.binder.held_delta_xy = None
        self.binder.held_height_m = None
        if snap:
            x, y, bbox, _ = snap
            dx, dy = x - state.eef_pose[0], y - state.eef_pose[1]
            limit = min(.08, .5 * max(bbox[:2]) + .015)
            distance = math.hypot(dx, dy)
            if math.isfinite(distance):
                scale = limit / distance if distance > limit else 1.
                self.binder.held_delta_xy = (dx * scale, dy * scale)
            self.binder.held_height_m = max(.02, float(bbox[2]))
        self._record("held_geometry", seg.epoch_id, seg_id=seg.seg_id, target_id=target_id,
                     pre_contact_center_xy=pre_contact, settled_tcp_xyz=state.eef_pose[:3],
                     held_delta_xy=self.binder.held_delta_xy, held_height_m=self.binder.held_height_m)

    def _settle(self, seg: PlanSegment, success: bool, state: RobotState, reason: str = "",
                *, terminal: bool = False) -> None:
        for pred in seg.post:
            if pred.kind == "at_goal":
                goal = list(seg.binding.xyz_m)
                goal[2] += seg.args.get("dz", 80) / 1000
                success &= math.dist(goal, state.eef_pose[:3]) <= pred.params["tolerance_m"]
            elif pred.kind == "holding":
                success &= state.is_holding_object
            elif pred.kind == "not_holding":
                success &= not state.is_holding_object
            elif pred.kind == "width_in":
                success &= pred.params["min"] <= state.gripper_width <= pred.params["max"]
        self.queue.transition(seg, "done" if success else "failed")
        if seg.tier != "T0_READONLY":
            self.metrics.exec_spans.append((seg.started_ns, seg.settled_ns))
            if success and self._pending_l2_recovery and seg.epoch_id >= self._l2_epoch:
                self.metrics.l2_recovered += 1
                self._pending_l2_recovery = False
        self._record_stream(
            "execution", "settled", seg.epoch_id, seg_id=seg.seg_id, plan_id=seg.plan_id,
            name=seg.name, tier=seg.tier, outcome=seg.state,
            reason=reason or ("" if success else f"{seg.name}_failed"),
            eef_mm=[round(float(x) * 1000, 1) for x in state.eef_pose[:3]],
            holding=bool(state.is_holding_object), gripper_width_mm=round(state.gripper_width * 1000, 1),
        )
        self._outcomes[seg.seg_id] = seg.state
        self._idle_since = seg.settled_ns
        if self.context:
            self.context.record_settled(seg)
        if not state.is_holding_object:
            self.binder.clear_held()
        if success:
            self.deadline.durations[seg.name].append((seg.settled_ns - seg.started_ns) / 1e6)
            key = self._key(seg)
            if key:
                self.guard.retries.reset(key)
            if seg.name == "grasp" and state.is_holding_object:
                self._capture_held_geometry(seg, state)
        elif not terminal:
            self.guard.trigger_flush("L0_REPLAN", f"{seg.name}_failed", state)

    def _bind(self, seg: PlanSegment, state: RobotState) -> bool:
        try:
            seg.binding = self.binder.bind(seg, state)
        except BindingError as exc:
            self._record("bind_failed", seg.epoch_id, seg_id=seg.seg_id, name=seg.name, reason=str(exc))
            level = "L1_SOFT_HOLD" if str(exc) == "target_moving" else "L0_REPLAN"
            self.guard.trigger_flush(level, str(exc), state)
            return False
        # Late binding may resolve a different short ID to the same physical track.
        key = self._key(seg)
        if key and self.guard.retries.exhausted(key):
            self.guard.trigger_flush("L0_REPLAN", "retry_budget_exceeded", state)
            return False
        if seg.state == "proposed":
            self.queue.transition(seg, "bound")
            if seg.tier == "T2_BARRIER" or seg.conditioned_on:
                self.gate.stage(seg)
        if seg.binding:
            self._record("bind_target", seg.epoch_id, seg_id=seg.seg_id, xyz_m=seg.binding.xyz_m,
                         registry_version=seg.binding.registry_version, id_conf=seg.binding.id_conf)
        return True

    @staticmethod
    def _command(seg: PlanSegment) -> ActionCommand:
        cmd = seg.to_action_command()
        target = seg.binding
        if (seg.name == "move" and target and target.raw_xyz_m is not None
                and target.xyz_m[2] > target.raw_xyz_m[2]):
            cmd.args.update(stop_on_contact=True, stop_on_force_n=10.0)
        return cmd

    def _record_dispatch(self, seg: PlanSegment, cmd: ActionCommand, result: CommandResult,
                         *, blended: bool) -> None:
        epoch = self.guard.epoch_id
        if (result.status in ("accepted", "blended", "completed")
                and (seg.epoch_id != epoch or cmd.epoch_id != epoch or result.epoch_id != epoch)):
            self.metrics.ghosts += 1
        target = cmd.args.get("target_xyz")
        clearance = {}
        if seg.name == "move" and cmd.args.get("stop_on_contact"):
            clearance = dict(container_z_clamped=True, orig_z_mm=seg.binding.raw_xyz_m[2] * 1000,
                             clamped_z_mm=target[2] * 1000)
        self._record_stream(
            "execution", "dispatched", seg.epoch_id, seg_id=seg.seg_id, plan_id=seg.plan_id,
            name=seg.name, tier=seg.tier, status=result.status, blended=blended,
            cmd_epoch=cmd.epoch_id, guard_epoch=epoch,
            target_xyz_mm=[round(float(x) * 1000, 1) for x in target] if target is not None else None,
            **clearance,
        )

    def _promote_blended(self, active: PlanSegment | None, nxt: PlanSegment, state: RobotState,
                         cmd: ActionCommand, result: CommandResult) -> PlanSegment:
        self._queued_blend = None
        if active is not None:
            self._settle(active, True, state)
        self.queue.transition(nxt, "committed")
        self.queue.transition(nxt, "active")
        self._record_dispatch(nxt, cmd, result, blended=True)
        self.metrics.idle_gaps_ms.append(0.0)
        self.metrics.blended_commands += 1
        if self.metrics.ttfa_s is None and nxt.tier != "T0_READONLY":
            self.metrics.ttfa_s = (nxt.started_ns - self._start) / 1e9
        turn = self._pending.get(nxt.plan_id)
        if turn:
            turn.consumed = True
            if turn.elapsed_s is not None:
                self._finish_turn(turn)
        return nxt

    def _try_blend_next(self, active: PlanSegment, flight, state: RobotState) -> PlanSegment | None:
        if (not self._enable_blending or self._queued_blend is not None
                or active.tier != "T1_BLENDABLE" or active.post
                or len(self.queue) < 2 or state.motion_mode in ("estop", "compliant_retract")):
            return None
        nxt = self.queue.items[1]
        epoch = self.guard.epoch_id
        if (nxt.tier != "T1_BLENDABLE" or nxt.conditioned_on or nxt.state != "bound"
                or nxt.epoch_id != epoch or nxt.name in ("py", "arc", "push_pull", "look", "probe")):
            return None
        dist = (math.dist(state.eef_pose[:3], flight.planned_end_pose[:3])
                if len(flight.planned_end_pose) >= 3 else float("inf"))
        if flight.remaining_time_ms > self._blend_window_ms and dist > self._blend_radius_m:
            return None
        if not commit_ready(nxt, state, epoch, self.clock()) or parent_ready(nxt, self._outcomes) is not True:
            return None
        if nxt.binding and not nxt.binding.frozen and not self._bind(nxt, state):
            return None
        cmd = self._command(nxt)
        ok, _reason = self.guard.validate_command(cmd, state)
        if not ok:
            return None
        handler = self.handlers.get(nxt.name)
        try:
            result = handler(nxt, cmd) if handler else self.hal.send_motion(cmd)
        except Exception:
            self.guard.trigger_flush("L1_SOFT_HOLD", "dispatch_error", state)
            raise
        if epoch != self.guard.epoch_id:
            self._record_dispatch(nxt, cmd, result, blended=True)
            return None
        if result.status == "rejected_stale_epoch" or result.epoch_id != epoch:
            self._record_dispatch(nxt, cmd, result, blended=True)
            self.metrics.stale_commands += 1
            self.guard.trigger_flush("L0_REPLAN", "dispatch_rejected", state)
            return None
        if result.status == "blended" and result.message == "queued_for_corner_blend":
            # The HAL accepts now but the physical handoff can be several ticks later.
            self._queued_blend = (cmd, result)
            return None
        if result.status in ("accepted", "blended"):
            return self._promote_blended(active, nxt, state, cmd, result)
        self._record_dispatch(nxt, cmd, result, blended=True)
        self.guard.trigger_flush("L0_REPLAN", self._dispatch_reject_reason(result), state)
        return None

    def _settle_finished(self, active: PlanSegment, state: RobotState, *, terminal: bool = False) -> bool:
        """Poll the active command and any blend that finished between ticks."""
        queued = self._queued_blend
        self._queued_blend = None
        result = self.hal.wait_for_cmd(active.seg_id, timeout_s=0)
        if result.cmd_id != active.seg_id or result.epoch_id not in (0, active.epoch_id):
            return False
        if result.status == "aborted" and result.message == "local_L2":
            if not terminal:
                self.guard.trigger_flush("L2_COMPLIANT_ABORT", result.message, state)
            return False
        self._settle(active, result.status == "completed", state, result.message, terminal=terminal)
        if active.state == "failed":
            return False
        if queued and self.queue and self.queue.items[0].seg_id == queued[0].cmd_id:
            nxt = self.queue.items[0]
            result = self.hal.wait_for_cmd(nxt.seg_id, timeout_s=0)
            if result.cmd_id == nxt.seg_id and result.epoch_id in (0, nxt.epoch_id):
                self._promote_blended(None, nxt, state, *queued)
                self._settle(nxt, result.status == "completed", state, result.message, terminal=terminal)
                return nxt.state == "done"
        return True

    def tick(self, state: RobotState | None = None) -> PlanSegment | None:
        """Poll completed commands without waiting. Release the next head on this same tick."""
        with self._lock:
            if self.guard.estop_latched:
                return None
            state = state or self.hal.get_state()
            active = self.queue.active
            if not state.is_holding_object and not state.in_flight_cmd:
                self.binder.clear_held()
            if self.guard.check_safety(state, self._command(active) if active else None):
                return None
            flight = state.in_flight_cmd
            queued = self._queued_blend
            if active and flight and queued and flight.cmd_id == queued[0].cmd_id:
                nxt = self.queue.items[1] if len(self.queue) >= 2 else None
                if nxt is not None and nxt.seg_id == flight.cmd_id:
                    active = self._promote_blended(active, nxt, state, *queued)
                else:
                    self._queued_blend = None
            if active and not flight:
                if not self._settle_finished(active, state):
                    return None
                active = None
            if active and flight:
                if active.seg_id != flight.cmd_id:
                    return None
                active.progress = flight.progress

            delay = self.deadline.remaining_q10(active, state, self.clock()) if active else 0
            newly_bound = None
            for seg in self.queue.items:
                if seg is active:
                    continue
                if delay > 300:
                    break
                if seg.state == "proposed":
                    if not self._bind(seg, state):
                        return None
                    newly_bound = seg
                delay += seg.est_ms_p50

            if active and flight:
                blended = self._try_blend_next(active, flight, state)
                if blended is not None:
                    return blended
                return None

            if active or flight or not self.queue or state.motion_mode in ("estop", "compliant_retract"):
                return None
            seg = self.queue.items[0]
            epoch = self.guard.epoch_id
            if seg.state != "bound" or seg.epoch_id != epoch:
                return None
            turn = self._pending.get(seg.plan_id)
            if (seg.name == "release" and turn and not turn.consumed and turn.inflight_grasp_id
                    and self._outcomes.get(turn.inflight_grasp_id) == "done" and state.is_holding_object):
                self.guard.trigger_flush("L0_REPLAN", "speculative_release_after_grasp", state)
                return None
            gated = seg.tier == "T2_BARRIER" or seg.conditioned_on
            if gated and not self.guard.can_release_barrier(state):
                return None
            if seg is not newly_bound and seg.binding and not seg.binding.frozen and not self._bind(seg, state):
                return None
            if not commit_ready(seg, state, epoch, self.clock()) or parent_ready(seg, self._outcomes) is not True:
                c_reason = "commit_conditions"
                if seg.requirements.require_holding is True and not state.is_holding_object:
                    c_reason = "commit_need_holding"
                elif seg.requirements.require_holding is False and state.is_holding_object:
                    c_reason = "commit_need_empty"
                self.guard.trigger_flush("L0_REPLAN", c_reason, state)
                return None
            if gated:
                if self.gate.try_pop_ready(state, epoch, parent_outcomes=self._outcomes) is not seg:
                    return None
            cmd = self._command(seg)
            ok, reason = self.guard.validate_command(cmd, state)
            if not ok:
                self.guard.trigger_flush("L0_REPLAN", reason, state)
                return None
            handler = self.handlers.get(seg.name)
            if handler is None and seg.name in ("py", "arc", "push_pull", "look", "probe"):
                self.guard.trigger_flush("L0_REPLAN", "missing_handler_" + seg.name, state)
                return None
            self.queue.transition(seg, "committed")
            try:
                result = handler(seg, cmd) if handler else self.hal.send_motion(cmd)
            except Exception:
                self.guard.trigger_flush("L1_SOFT_HOLD", "dispatch_error", state)
                raise
            self._record_dispatch(seg, cmd, result, blended=result.status == "blended")
            if epoch != self.guard.epoch_id:
                return None
            if result.status == "rejected_stale_epoch" or result.epoch_id != epoch:
                self.metrics.stale_commands += 1
            if (result.status not in ("accepted", "completed", "noop", "blended")
                    or result.cmd_id != seg.seg_id or result.epoch_id != epoch):
                self.guard.trigger_flush("L0_REPLAN", self._dispatch_reject_reason(result), state)
                return None
            self.queue.transition(seg, "active")
            gap = (seg.started_ns - self._idle_since) / 1e9
            self.metrics.idle_gap_s += gap
            self.metrics.idle_gaps_ms.append(gap * 1000)
            self.metrics.blended_commands += int(result.status == "blended")
            if self.metrics.ttfa_s is None and seg.tier != "T0_READONLY":
                self.metrics.ttfa_s = (seg.started_ns - self._start) / 1e9
            turn = self._pending.get(seg.plan_id)
            if turn:
                turn.consumed = True
                if turn.elapsed_s is not None:
                    self._finish_turn(turn)
            if result.status in ("completed", "noop"):
                self._settle(seg, True, self.hal.get_state())
            return seg
