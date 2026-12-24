"""Persistent 3D ObjectRegistry with Hungarian association, anti-occlusion Re-ID, and jump detection.

Maintains stable `obj_id` identities across frames:
- Associates new multi-view 3D detections (`FusedObservation3D`) to existing tracks using
  3D Mahalanobis/Euclidean distance + label + color affinity via optimal Hungarian matching.
- Anti-occlusion Re-ID: keeps exact `obj_id`, pose, and bbox while an object is occluded,
  transitions `status` to `"occluded"`, increments `age_ms`, gently decays `conf` (never
  below `0.2` while occluded), only marks `"stale"` past `stale_timeout_ms` (default 2000 ms),
  and re-acquires the EXACT same `obj_id` when the object reappears within the matching gate.
- Displacement detection: detects unexpected position jumps exceeding `target_moved_threshold_m`
  (default 0.02 m = 2 cm) when not being held by the gripper and returns
  `(SceneObject, displacement_m)` events for interrupt callbacks.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from async_rua.contracts.types import ObjectStatus, RobotState, SceneObject
from async_rua.contracts.types_v3 import SceneObjectV3, XYZ

from .geometry_3d import FLAT_DZ_M, FusedObservation3D, labels_compatible

_INFEASIBLE_COST: float = 1e6


def _labels_compatible(label_a: str, label_b: str) -> bool:
    return labels_compatible(label_a, label_b)


def _is_flat_obs(
    pos_xyz: Sequence[float],
    bbox_xyz: Sequence[float],
    table_z: float = 0.0,
) -> bool:
    """Generic flat-surface-patch test (thin bbox, or centre hugging the support plane)."""
    return float(bbox_xyz[2]) <= FLAT_DZ_M or (float(pos_xyz[2]) - table_z) <= 0.5 * FLAT_DZ_M


def _color_distance(
    c1: Optional[tuple[float, float, float]],
    c2: Optional[tuple[float, float, float]],
) -> float:
    if c1 is None or c2 is None:
        return 0.0
    return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2)


@dataclass
class _Track:
    obj_id: str
    label: str
    pos: np.ndarray  # (3,) float64
    quat_xyzw: tuple[float, float, float, float]
    bbox_xyz: tuple[float, float, float]
    conf: float
    peak_conf: float
    status: ObjectStatus
    last_seen_ns: int
    age_ms: int
    color_rgb: Optional[tuple[float, float, float]]
    hits: int = 1
    missed_frames: int = 0
    pending_jump_count: int = 0
    pending_jump_pos: Optional[np.ndarray] = None
    points_xyz: Optional[tuple[XYZ, ...]] = None
    obb_size_xy: Optional[tuple[float, float]] = None
    obb_yaw_rad: Optional[float] = None
    contour_xy: Optional[tuple[tuple[float, float], ...]] = None

    def set_geometry(self, obs: FusedObservation3D) -> None:
        self.points_xyz = obs.points_xyz
        self.obb_size_xy = obs.obb_size_xy
        self.obb_yaw_rad = obs.obb_yaw_rad
        self.contour_xy = obs.contour_xy

    def to_scene_object(self, now_ts_ns: Optional[int] = None) -> SceneObject:
        age = self.age_ms
        if now_ts_ns is not None and self.status != "tracked":
            age = max(age, max(0, int((now_ts_ns - self.last_seen_ns) // 1_000_000)))
        obj = SceneObject(
            obj_id=self.obj_id,
            label=self.label,
            pos_xyz=(float(self.pos[0]), float(self.pos[1]), float(self.pos[2])),
            quat_xyzw=self.quat_xyzw,
            bbox_xyz=self.bbox_xyz,
            conf=float(self.conf),
            age_ms=int(age),
            status=self.status,
            last_seen_ns=int(self.last_seen_ns),
            color_rgb=self.color_rgb,
        )
        if (self.points_xyz is None and self.obb_size_xy is None
                and self.obb_yaw_rad is None and self.contour_xy is None):
            return obj
        # Scene enrichment assigns the episode-local short ID later.
        out = SceneObjectV3.from_v1(obj, short_id=self.obj_id)
        out.points_xyz = self.points_xyz
        out.obb_size_xy = self.obb_size_xy
        out.obb_yaw_rad = self.obb_yaw_rad
        out.contour_xy = self.contour_xy
        return out


class ObjectRegistry:
    """Thread-safe persistent 3D object tracker with anti-occlusion Re-ID and jump detection."""

    def __init__(
        self,
        *,
        max_match_dist_m: float = 0.22,
        occluded_match_dist_m: float = 0.28,
        unique_reassoc_dist_m: float = 0.85,
        position_sigma_m: float = 0.05,
        color_weight: float = 0.12,
        ema_alpha: float = 0.50,
        bbox_ema_alpha: float = 0.30,
        stale_timeout_ms: int = 2000,
        purge_timeout_ms: Optional[int] = 30_000,
        min_occluded_conf: float = 0.20,
        established_occluded_floor: float = 0.35,
        target_moved_threshold_m: float = 0.02,
        jump_confirm_frames: int = 2,
        fast_confirm_dist_m: float = 0.045,
        held_distance_m: float = 0.10,
        expected_labels: Optional[Sequence[str]] = None,
        table_z: float = 0.0,
    ) -> None:
        self.table_z = float(table_z)
        self.max_match_dist_m = float(max_match_dist_m)
        self.occluded_match_dist_m = float(occluded_match_dist_m)
        self.unique_reassoc_dist_m = float(unique_reassoc_dist_m)
        self.position_sigma_m = max(1e-3, float(position_sigma_m))
        self.color_weight = float(color_weight)
        self.ema_alpha = float(ema_alpha)
        self.bbox_ema_alpha = float(bbox_ema_alpha)
        self.stale_timeout_ms = int(stale_timeout_ms)
        self.purge_timeout_ms = int(purge_timeout_ms) if purge_timeout_ms is not None else None
        self.min_occluded_conf = float(min_occluded_conf)
        self.established_occluded_floor = float(established_occluded_floor)
        self.target_moved_threshold_m = float(target_moved_threshold_m)
        self.jump_confirm_frames = max(1, int(jump_confirm_frames))
        self.fast_confirm_dist_m = float(fast_confirm_dist_m)
        self.held_distance_m = float(held_distance_m)

        self._lock = threading.RLock()
        self._tracks: dict[str, _Track] = {}
        self._label_counters: dict[str, int] = {}
        self._last_update_ns: int = 0
        self._expected_label_counts: Optional[Counter[str]] = (
            Counter(expected_labels) if expected_labels is not None else None
        )

    def set_expected_labels(self, expected_labels: Optional[Sequence[str]]) -> None:
        """Update expected object label multiplicity (single-instance prevents shadow duplicates)."""
        with self._lock:
            self._expected_label_counts = (
                Counter(expected_labels) if expected_labels is not None else None
            )

    def reset(self) -> None:
        """Clear all tracked objects and ID counters for a fresh episode."""
        with self._lock:
            self._tracks.clear()
            self._label_counters.clear()
            self._last_update_ns = 0

    def _is_flat(self, pos_xyz: Sequence[float], bbox_xyz: Sequence[float]) -> bool:
        return _is_flat_obs(pos_xyz, bbox_xyz, self.table_z)

    def _allocate_id(self, label: str) -> str:
        count = self._label_counters.get(label, 0) + 1
        self._label_counters[label] = count
        safe_label = "_".join(label.strip().split()) or "object"
        return f"track_{safe_label}_{count}"

    def _is_held_by_gripper(
        self,
        prev_pos: np.ndarray,
        new_pos: np.ndarray,
        bbox_xyz: tuple[float, float, float],
        robot_state: Optional[RobotState],
    ) -> bool:
        if robot_state is None or not robot_state.is_holding_object:
            return False
        if len(robot_state.eef_pose) < 3:
            return False
        eef = np.asarray(robot_state.eef_pose[:3], dtype=np.float64)
        radius = max(self.held_distance_m, 0.5 * max(bbox_xyz) + 0.06)
        d_prev = float(np.linalg.norm(prev_pos - eef))
        d_new = float(np.linalg.norm(new_pos - eef))
        return min(d_prev, d_new) <= radius

    def update(
        self,
        observations: Sequence[FusedObservation3D],
        timestamp_ns: int,
        *,
        robot_state: Optional[RobotState] = None,
    ) -> list[tuple[SceneObject, float]]:
        """Update persistent tracks with current-frame 3D observations.

        Returns a list of ``(SceneObject, displacement_m)`` events for tracked objects that
        unexpectedly moved more than ``target_moved_threshold_m`` while not held by the gripper.
        """
        moved, _ = self._apply_observations(observations, timestamp_ns, robot_state, full_frame=True)
        return moved

    def upsert_observations(
        self,
        observations: Sequence[FusedObservation3D],
        timestamp_ns: int,
        *,
        robot_state: Optional[RobotState] = None,
    ) -> list[SceneObject]:
        """Apply a targeted measurement without counting any other track as missing."""
        _, updated = self._apply_observations(observations, timestamp_ns, robot_state, full_frame=False)
        return updated

    def _apply_observations(
        self,
        observations: Sequence[FusedObservation3D],
        timestamp_ns: int,
        robot_state: Optional[RobotState],
        *,
        full_frame: bool,
    ) -> tuple[list[tuple[SceneObject, float]], list[SceneObject]]:
        moved_events: list[tuple[SceneObject, float]] = []

        with self._lock:
            # A pixel probe can reference an older frame than the latest tracking tick.
            self._last_update_ns = int(timestamp_ns) if full_frame else max(self._last_update_ns, timestamp_ns)
            track_list = list(self._tracks.values())
            obs_list = list(observations)

            matched_tracks: set[int] = set()
            matched_obs: dict[int, _Track] = {}

            if track_list and obs_list:
                n_tracks = len(track_list)
                n_obs = len(obs_list)
                cost = np.full((n_tracks, n_obs), _INFEASIBLE_COST, dtype=np.float64)
                dist_matrix = np.full((n_tracks, n_obs), float("inf"), dtype=np.float64)

                for i, tr in enumerate(track_list):
                    is_occluded = tr.status != "tracked"
                    gate = self.occluded_match_dist_m if is_occluded else self.max_match_dist_m
                    # Expand effective uncertainty slightly when occluded so Re-ID tolerates drift
                    age_s = max(0.0, (timestamp_ns - tr.last_seen_ns) / 1e9) if is_occluded else 0.0
                    sigma = self.position_sigma_m * (1.0 + 0.5 * min(2.0, age_s))

                    for j, obs in enumerate(obs_list):
                        if not _labels_compatible(tr.label, obs.label):
                            continue
                        obs_pos = np.asarray(obs.pos_xyz, dtype=np.float64)
                        d_pos = float(np.linalg.norm(obs_pos - tr.pos))
                        dist_matrix[i, j] = d_pos
                        if d_pos > gate:
                            continue
                        # Normalized Mahalanobis-like position term + label & color affinity
                        mahal = d_pos / sigma
                        label_pen = 0.0 if tr.label == obs.label else 0.6
                        color_pen = self.color_weight * _color_distance(tr.color_rgb, obs.color_rgb) / sigma
                        # Prefer active tracks slightly over stale tracks on exact ties
                        stale_pen = 0.25 if tr.status == "stale" else 0.0
                        cost[i, j] = mahal + label_pen + color_pen + stale_pen

                row_ind, col_ind = linear_sum_assignment(cost)
                for r, c in zip(row_ind.tolist(), col_ind.tolist()):
                    if cost[r, c] >= _INFEASIBLE_COST * 0.5:
                        continue
                    tr = track_list[r]
                    obs = obs_list[c]
                    matched_tracks.add(r)
                    matched_obs[c] = tr
                    event = self._update_matched_track(tr, obs, timestamp_ns, robot_state)
                    if event is not None:
                        moved_events.append(event)

                # Same-label unique-track re-association fallback (up to workspace-wide 0.85 m):
                # Handles infrequent Sync `measure_once()` calls after large pick-and-place
                # transports (e.g., 33 cm) or long occluded carries where the single-instance
                # object disappeared from its old spot and reappeared beyond `max_match_dist_m`.
                unmatched_obs_indices = [j for j in range(n_obs) if j not in matched_obs]
                if unmatched_obs_indices:
                    existing_count_by_label: Counter[str] = Counter(tr.label for tr in track_list)
                    unmatched_tracks_by_label: dict[str, list[int]] = {}
                    for i, tr in enumerate(track_list):
                        if i not in matched_tracks:
                            unmatched_tracks_by_label.setdefault(tr.label, []).append(i)

                    for lbl, tr_indices in unmatched_tracks_by_label.items():
                        if len(tr_indices) != 1 or existing_count_by_label[lbl] != 1:
                            continue
                        cap = (
                            self._expected_label_counts.get(lbl, 1)
                            if self._expected_label_counts is not None
                            else 1
                        )
                        if cap != 1:
                            continue
                        tr_idx = tr_indices[0]
                        tr = track_list[tr_idx]
                        best_obs_idx: Optional[int] = None
                        best_obs_dist = float("inf")
                        for j in unmatched_obs_indices:
                            if j in matched_obs:
                                continue
                            obs = obs_list[j]
                            if obs.label != lbl:
                                continue
                            # Do not let a low-conf flat shadow sliver hijack a real occluded flat patch
                            if self._is_flat(obs.pos_xyz, obs.bbox_xyz) and obs.conf < 0.85:
                                ox, oy = float(obs.pos_xyz[0]), float(obs.pos_xyz[1])
                                near_elev = any(
                                    (not self._is_flat(other.pos, other.bbox_xyz))
                                    and math.hypot(ox - float(other.pos[0]), oy - float(other.pos[1])) <= 0.035
                                    for other in track_list
                                )
                                if near_elev:
                                    continue
                            d_pos = float(np.linalg.norm(np.asarray(obs.pos_xyz, dtype=np.float64) - tr.pos))
                            if d_pos <= self.unique_reassoc_dist_m and d_pos < best_obs_dist:
                                best_obs_dist = d_pos
                                best_obs_idx = j
                        if best_obs_idx is not None:
                            matched_tracks.add(tr_idx)
                            matched_obs[best_obs_idx] = tr
                            event = self._update_matched_track(
                                tr, obs_list[best_obs_idx], timestamp_ns, robot_state
                            )
                            if event is not None:
                                moved_events.append(event)

            # Only a full scan can establish that an instance is missing. A targeted
            # probe may discover a new instance while others of that label are out of view.
            missing_labels: set[str] = set()
            if full_frame:
                for i, tr in enumerate(track_list):
                    if i in matched_tracks:
                        continue
                    self._mark_missing(tr, timestamp_ns)
                    if tr.obj_id in self._tracks:
                        missing_labels.add(tr.label)

            # Spawn new tracks for unmatched observations, guarding against shadow duplicates
            for j, obs in enumerate(obs_list):
                if j in matched_obs:
                    continue

                existing_same = [tr for tr in self._tracks.values() if tr.label == obs.label]
                if self._expected_label_counts is not None:
                    max_allowed = self._expected_label_counts.get(obs.label, 1)
                    if len(existing_same) >= max_allowed:
                        # Single-instance label cap reached: do not spawn phantom duplicate track
                        continue
                else:
                    # Default single-instance protection:
                    # 1. Never spawn a duplicate track while an existing track of the same label
                    #    is unmatched (occluded) in this frame.
                    if obs.label in missing_labels:
                        continue
                    # 2. Never spawn a phantom duplicate flat patch track overlapping an existing
                    #    same-label flat patch's footprint.
                    if self._is_flat(obs.pos_xyz, obs.bbox_xyz) and any(
                        self._is_flat(tr.pos, tr.bbox_xyz)
                        and math.hypot(
                            float(obs.pos_xyz[0]) - float(tr.pos[0]),
                            float(obs.pos_xyz[1]) - float(tr.pos[1]),
                        )
                        <= 0.5 * max(tr.bbox_xyz[0], tr.bbox_xyz[1], obs.bbox_xyz[0], obs.bbox_xyz[1]) + 0.05
                        for tr in existing_same
                    ):
                        continue

                # Extra guard: drop low-confidence flat shadow fragments sitting directly
                # beneath an elevated (non-flat) object of a different label.
                if self._is_flat(obs.pos_xyz, obs.bbox_xyz) and obs.conf < 0.85:
                    ox, oy = float(obs.pos_xyz[0]), float(obs.pos_xyz[1])
                    near_elev = any(
                        (not self._is_flat(tr.pos, tr.bbox_xyz))
                        and math.hypot(ox - float(tr.pos[0]), oy - float(tr.pos[1])) <= 0.035
                        for tr in self._tracks.values()
                    )
                    if near_elev:
                        continue

                obj_id = self._allocate_id(obs.label)
                self._tracks[obj_id] = _Track(
                    obj_id=obj_id,
                    label=obs.label,
                    pos=np.asarray(obs.pos_xyz, dtype=np.float64),
                    quat_xyzw=obs.quat_xyzw,
                    bbox_xyz=obs.bbox_xyz,
                    conf=float(obs.conf),
                    peak_conf=float(obs.conf),
                    status="tracked",
                    last_seen_ns=int(timestamp_ns),
                    age_ms=0,
                    color_rgb=obs.color_rgb,
                    hits=1,
                    missed_frames=0,
                )
                self._tracks[obj_id].set_geometry(obs)
                matched_obs[j] = self._tracks[obj_id]

            updated = [] if full_frame else [matched_obs[j].to_scene_object() for j in sorted(matched_obs)]
            return moved_events, updated

    def _mark_missing(self, tr: _Track, timestamp_ns: int) -> None:
        age_ms = max(0, int((timestamp_ns - tr.last_seen_ns) // 1_000_000))
        tr.age_ms = age_ms
        tr.missed_frames += 1
        tr.pending_jump_count = 0
        tr.pending_jump_pos = None

        if age_ms <= self.stale_timeout_ms:
            tr.status = "occluded"
            tau = max(600.0, float(self.stale_timeout_ms))
            decayed = tr.peak_conf * math.exp(-age_ms / tau) - 0.015 * min(3, tr.missed_frames)
            floor = self.min_occluded_conf
            if tr.hits >= 2 and tr.peak_conf >= 0.55:
                floor = max(floor, self.established_occluded_floor)
            tr.conf = float(max(floor, min(tr.conf, decayed)))
        else:
            tr.status = "stale"
            extra_ms = float(age_ms - self.stale_timeout_ms)
            tr.conf = float(max(0.05, self.min_occluded_conf * math.exp(-extra_ms / 3000.0)))
            if self.purge_timeout_ms is not None and age_ms > self.purge_timeout_ms:
                self._tracks.pop(tr.obj_id, None)

    def _update_matched_track(
        self,
        tr: _Track,
        obs: FusedObservation3D,
        timestamp_ns: int,
        robot_state: Optional[RobotState],
    ) -> Optional[tuple[SceneObject, float]]:
        prev_pos = tr.pos.copy()
        obs_pos = np.asarray(obs.pos_xyz, dtype=np.float64)
        disp = float(np.linalg.norm(obs_pos - prev_pos))

        moved_event: Optional[tuple[SceneObject, float]] = None
        held = self._is_held_by_gripper(prev_pos, obs_pos, tr.bbox_xyz, robot_state)

        if disp >= self.target_moved_threshold_m:
            if held:
                # Expected motion while carried by the robot gripper — track immediately without interrupt
                tr.pos = obs_pos
                tr.pending_jump_count = 0
                tr.pending_jump_pos = None
            else:
                # Confirm across `jump_confirm_frames` consecutive observations (filtering single-frame
                # self-occlusion glitches), OR fast-confirm in 1 frame for clean >= 4.5 cm horizontal
                # teleports (sane z >= 0.015 m and stable |dz| <= 0.012 m) or infrequent Sync gaps (>= 0.5 s).
                dz = abs(float(obs_pos[2] - prev_pos[2]))
                dt_ns = int(timestamp_ns) - int(tr.last_seen_ns)
                clean_fast_teleport = (
                    disp >= self.fast_confirm_dist_m
                    and float(obs_pos[2]) >= 0.015
                    and dz <= 0.012
                )
                sync_gap_update = dt_ns >= 500_000_000

                # Require consecutive pending frames to agree spatially before incrementing count
                if (
                    tr.pending_jump_pos is not None
                    and float(np.linalg.norm(obs_pos - tr.pending_jump_pos)) <= 0.03
                ):
                    tr.pending_jump_count += 1
                else:
                    tr.pending_jump_count = 1
                tr.pending_jump_pos = obs_pos

                if (
                    clean_fast_teleport
                    or sync_gap_update
                    or tr.pending_jump_count >= self.jump_confirm_frames
                ):
                    tr.pos = obs_pos
                    tr.pending_jump_count = 0
                    tr.pending_jump_pos = None
                    # Finalize metadata before emitting event snapshot
                    self._apply_track_metadata(tr, obs, timestamp_ns)
                    moved_event = (tr.to_scene_object(), disp)
                    return moved_event
                else:
                    # Wait for confirmation frame before snapping position or firing interrupt
                    self._apply_track_metadata(tr, obs, timestamp_ns)
                    return None
        else:
            tr.pending_jump_count = 0
            tr.pending_jump_pos = None
            alpha = 0.70 if tr.status != "tracked" else self.ema_alpha
            tr.pos = (1.0 - alpha) * prev_pos + alpha * obs_pos

        self._apply_track_metadata(tr, obs, timestamp_ns)
        return moved_event

    def _apply_track_metadata(
        self,
        tr: _Track,
        obs: FusedObservation3D,
        timestamp_ns: int,
    ) -> None:
        a = self.bbox_ema_alpha
        tr.bbox_xyz = (
            float((1.0 - a) * tr.bbox_xyz[0] + a * obs.bbox_xyz[0]),
            float((1.0 - a) * tr.bbox_xyz[1] + a * obs.bbox_xyz[1]),
            float((1.0 - a) * tr.bbox_xyz[2] + a * obs.bbox_xyz[2]),
        )
        tr.quat_xyzw = obs.quat_xyzw
        tr.conf = float(obs.conf)
        tr.peak_conf = max(tr.peak_conf, float(obs.conf))
        if not tr.pending_jump_count:
            tr.set_geometry(obs)
        tr.status = "tracked"
        tr.last_seen_ns = int(timestamp_ns)
        tr.age_ms = 0
        tr.color_rgb = obs.color_rgb
        tr.hits += 1
        tr.missed_frames = 0

    def get_objects(self, *, now_ts_ns: Optional[int] = None) -> list[SceneObject]:
        """Return snapshot copies of all tracked/occluded/stale SceneObjects."""
        with self._lock:
            ts = now_ts_ns if now_ts_ns is not None else self._last_update_ns
            return [tr.to_scene_object(ts) for tr in self._tracks.values()]

    def get_object(self, obj_id: str, *, now_ts_ns: Optional[int] = None) -> Optional[SceneObject]:
        """Look up a single persistent SceneObject by its `obj_id`."""
        with self._lock:
            tr = self._tracks.get(obj_id)
            if tr is None:
                return None
            ts = now_ts_ns if now_ts_ns is not None else self._last_update_ns
            return tr.to_scene_object(ts)

    def __len__(self) -> int:
        with self._lock:
            return len(self._tracks)


# ---------------------------------------------------------------------------
# Spatial-relation instance disambiguation (arm world frame)
# ---------------------------------------------------------------------------
#
# LIBERO / benchmark world directions (see harness/prompts/libero_concise/system.md):
#   "left" = -y (min y), "right" = +y (max y), "front" = +x (max x), "back" = -x (min x).

_REL_FAR_PENALTY: float = 10.0

_LEADING_VERB_RE = re.compile(
    r"^(?:please\s+)?(?:(?:pick\s+up|pick|grab|take|put|place|move|push|pull|lift|get|find|locate|"
    r"measure|carry|bring|fetch|grasp|select|choose|use)\s+)?(?:up\s+)?(?:(?:the|a|an|that|this)\s+)?"
)
_CLAUSE_CUT_RE = re.compile(
    r"\s*(?:[,;]|\bthen\b|\band\s+(?=(?:then\s+)?(?:pick|place|put|move|push|pull|lift|stack|set|drop|"
    r"open|close|turn|carry|bring|grab|take|insert|pour)\b))"
)
_RELATION_RE = re.compile(
    r"\b(between|next\s+to|close\s+to|closest\s+to|nearest\s+to|adjacent\s+to|beside|near|"
    r"on\s+top\s+of|onto|on|atop|in\s+front\s+of|behind|inside|in|from|at)\b"
)
_DETERMINERS: frozenset[str] = frozenset({"the", "a", "an", "that", "this", "of", "side", "part", "one"})
_POSITIONAL_WORDS: dict[str, str] = {
    "left": "left",
    "leftmost": "left",
    "right": "right",
    "rightmost": "right",
    "front": "front",
    "frontmost": "front",
    "back": "back",
    "rear": "back",
    "farthest": "back",
    "backmost": "back",
    "center": "center",
    "centre": "center",
    "central": "center",
    "middle": "center",
}
_SCENE_WORDS: frozenset[str] = frozenset({"table", "workspace", "scene", "counter", "tabletop", "desk"})


def _normalize_text(text: str) -> str:
    t = str(text).lower().replace("_", " ").replace("-", " ")
    t = re.sub(r"[^a-z0-9,;\s]", " ", t)
    return " ".join(t.split())


def _xy(obj: SceneObject) -> np.ndarray:
    return np.asarray(obj.pos_xyz[:2], dtype=np.float64)


def _label_match_score(label: str, phrase: str) -> int:
    """How well ``label`` names the noun phrase ``phrase`` (0 = not at all)."""
    lab = _normalize_text(label)
    if not lab:
        return 0
    if re.search(r"\b" + re.escape(lab) + r"\b", phrase):
        return 1000 + len(lab)
    lt = lab.split()
    pt = set(phrase.split())
    if all(tok in pt for tok in lt):
        return 500 + len(lab)
    if lt[-1] in pt or (lt[-1].endswith("s") and lt[-1][:-1] in pt) or (lt[-1] + "s") in pt:
        return 100 + len(lt[-1])
    return 0


def _best_label_matches(objects: Sequence[SceneObject], phrase: str) -> list[SceneObject]:
    scored = [(o, _label_match_score(o.label, phrase)) for o in objects]
    best = max((s for _, s in scored), default=0)
    if best <= 0:
        return []
    return [o for o, s in scored if s == best]


def _positional_cues(phrase: str) -> list[str]:
    cues: list[str] = []
    for tok in phrase.split():
        cue = _POSITIONAL_WORDS.get(tok)
        if cue is not None and cue not in cues:
            cues.append(cue)
    return cues


def _only_positional(phrase: str) -> bool:
    toks = [t for t in phrase.split() if t not in _DETERMINERS and t not in _SCENE_WORDS]
    return bool(toks) and all(t in _POSITIONAL_WORDS for t in toks)


def _positional_score(obj: SceneObject, cue: str, center_xy: np.ndarray) -> float:
    x, y = float(obj.pos_xyz[0]), float(obj.pos_xyz[1])
    if cue == "left":
        return y
    if cue == "right":
        return -y
    if cue == "front":
        return -x
    if cue == "back":
        return x
    return float(np.linalg.norm(_xy(obj) - center_xy))


def _resolve_reference(
    phrase: str,
    universe: Sequence[SceneObject],
    exclude_ids: set[str],
) -> list[SceneObject]:
    """Resolve a reference noun phrase (optionally with its own positional cue) to instances."""
    phrase = _normalize_text(phrase)
    pool = [o for o in universe if o.obj_id not in exclude_ids]
    matches = _best_label_matches(pool, phrase)
    if not matches:
        matches = _best_label_matches(universe, phrase)
    if not matches:
        return []
    if len(matches) > 1 and _positional_cues(phrase):
        ranked = disambiguate_scene_objects(matches, phrase, all_objects=universe)
        return ranked[:1]
    return matches


def _nearest_xy(obj: SceneObject, refs: Sequence[SceneObject]) -> tuple[float, Optional[SceneObject]]:
    best_d, best_r = float("inf"), None
    for r in refs:
        if r.obj_id == obj.obj_id:
            continue
        d = float(np.linalg.norm(_xy(obj) - _xy(r)))
        if d < best_d:
            best_d, best_r = d, r
    return best_d, best_r


def disambiguate_scene_objects(
    objects: Sequence[SceneObject],
    query: str,
    *,
    all_objects: Optional[Sequence[SceneObject]] = None,
) -> list[SceneObject]:
    """Rank the instances in ``objects`` that best match a natural-language ``query``.

    Resolves positional / relational cues in the arm world frame: ``left`` = min ``y``,
    ``right`` = max ``y``, ``front`` = max ``x``, ``back`` = min ``x``, ``center`` / ``middle`` =
    closest to the workspace median XY, ``between A and B`` = closest to the midpoint of ``A`` and
    ``B``, ``next to A`` / ``near A`` / ``beside A`` = closest to ``A``, ``on A`` = directly above
    ``A`` in XY with ``z > A.z``, ``in A`` = inside ``A``'s XY footprint, ``in front of A`` /
    ``behind A`` = ``+x`` / ``-x`` of ``A``.  Reference phrases may carry their own positional cue
    (``"next to the left plate"``).  ``all_objects`` (default ``objects``) supplies the reference
    objects and the workspace median.

    Only instances whose label names the query's head noun phrase are returned (all of
    ``objects`` when none do), ranked best first; ties break deterministically by ``obj_id``.
    """
    objs = list(objects)
    if not objs:
        return []
    universe = list(all_objects) if all_objects is not None else objs
    if not universe:
        universe = objs

    q = _normalize_text(query)
    q = _LEADING_VERB_RE.sub("", q, count=1)
    cut = _CLAUSE_CUT_RE.search(q)
    if cut is not None and cut.start() > 0:
        q = q[: cut.start()]
    q = q.strip()

    rel_m = _RELATION_RE.search(q)
    # Skip a leading positional "near"/"in"/"at" that is part of the head ("near black bowl" is rare);
    # a relation needs a non-empty head before it.
    while rel_m is not None and not q[: rel_m.start()].strip():
        rel_m = _RELATION_RE.search(q, rel_m.end())
    head = q[: rel_m.start()].strip() if rel_m is not None else q
    relation = " ".join(rel_m.group(1).split()) if rel_m is not None else ""
    rest = q[rel_m.end():].strip() if rel_m is not None else ""

    candidates = _best_label_matches(objs, head) or objs
    cand_ids = {o.obj_id for o in candidates}

    all_xy = np.asarray([_xy(o) for o in universe], dtype=np.float64)
    center_xy = np.median(all_xy, axis=0) if len(all_xy) else np.zeros(2)

    scores: dict[str, float] = {o.obj_id: 0.0 for o in candidates}

    # 1. Positional adjectives of the head phrase ("left black bowl")
    for cue in _positional_cues(head):
        for o in candidates:
            scores[o.obj_id] += _positional_score(o, cue, center_xy)

    # 2. Relational phrase
    if relation:
        positional_rest = _only_positional(rest) or (
            relation in ("on", "at", "from", "in") and _positional_cues(rest) and not _best_label_matches(
                [o for o in universe if o.obj_id not in cand_ids], _normalize_text(rest)
            )
        )
        if positional_rest:
            for cue in _positional_cues(rest):
                for o in candidates:
                    scores[o.obj_id] += _positional_score(o, cue, center_xy)
        elif relation == "between":
            parts = re.split(r"\band\b", rest, maxsplit=1)
            refs_a = _resolve_reference(parts[0], universe, cand_ids) if parts else []
            refs_b = _resolve_reference(parts[1], universe, cand_ids) if len(parts) > 1 else []
            for o in candidates:
                da, ra = _nearest_xy(o, refs_a)
                db, rb = _nearest_xy(o, refs_b)
                if ra is not None and rb is not None:
                    mid = 0.5 * (_xy(ra) + _xy(rb))
                    scores[o.obj_id] += float(np.linalg.norm(_xy(o) - mid))
                elif ra is not None:
                    scores[o.obj_id] += da
                elif rb is not None:
                    scores[o.obj_id] += db
        else:
            refs = _resolve_reference(rest, universe, cand_ids)
            if refs:
                for o in candidates:
                    d, r = _nearest_xy(o, refs)
                    if r is None:
                        scores[o.obj_id] += _REL_FAR_PENALTY
                        continue
                    r_rad = 0.5 * max(float(r.bbox_xyz[0]), float(r.bbox_xyz[1]))
                    footprint = max(0.04, r_rad + 0.02)
                    if relation in ("on", "onto", "on top of", "atop"):
                        above = float(o.pos_xyz[2]) > float(r.pos_xyz[2])
                        ok = above and d <= footprint
                        scores[o.obj_id] += d + (0.0 if ok else _REL_FAR_PENALTY)
                    elif relation in ("in", "inside"):
                        scores[o.obj_id] += d + (0.0 if d <= footprint else _REL_FAR_PENALTY)
                    elif relation == "in front of":
                        dx = float(o.pos_xyz[0]) - float(r.pos_xyz[0])
                        dy = abs(float(o.pos_xyz[1]) - float(r.pos_xyz[1]))
                        scores[o.obj_id] += abs(dx) + 0.5 * dy + (0.0 if dx > 0 else _REL_FAR_PENALTY)
                    elif relation == "behind":
                        dx = float(r.pos_xyz[0]) - float(o.pos_xyz[0])
                        dy = abs(float(o.pos_xyz[1]) - float(r.pos_xyz[1]))
                        scores[o.obj_id] += abs(dx) + 0.5 * dy + (0.0 if dx > 0 else _REL_FAR_PENALTY)
                    else:  # next to / near / beside / closest to / from / at
                        scores[o.obj_id] += d
            elif _positional_cues(rest):
                for cue in _positional_cues(rest):
                    for o in candidates:
                        scores[o.obj_id] += _positional_score(o, cue, center_xy)

    return sorted(candidates, key=lambda o: (round(scores[o.obj_id], 9), o.obj_id))
