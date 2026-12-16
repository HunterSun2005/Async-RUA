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
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from async_rua.contracts.types import ObjectStatus, RobotState, SceneObject

from .geometry_3d import FusedObservation3D

_INFEASIBLE_COST: float = 1e6


def _labels_compatible(label_a: str, label_b: str) -> bool:
    if label_a == label_b:
        return True
    green_elevated = {"green_cube", "green_cylinder"}
    if label_a in green_elevated and label_b in green_elevated:
        return True
    return False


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

    def to_scene_object(self, now_ts_ns: Optional[int] = None) -> SceneObject:
        age = self.age_ms
        if now_ts_ns is not None and self.status != "tracked":
            age = max(age, max(0, int((now_ts_ns - self.last_seen_ns) // 1_000_000)))
        return SceneObject(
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
        target_moved_threshold_m: float = 0.02,
        jump_confirm_frames: int = 2,
        fast_confirm_dist_m: float = 0.045,
        held_distance_m: float = 0.10,
        expected_labels: Optional[Sequence[str]] = None,
    ) -> None:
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
        moved_events: list[tuple[SceneObject, float]] = []

        with self._lock:
            self._last_update_ns = int(timestamp_ns)
            track_list = list(self._tracks.values())
            obs_list = list(observations)

            matched_tracks: set[int] = set()
            matched_obs: set[int] = set()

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
                    matched_obs.add(c)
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
                            # Do not let a low-conf shadow zone sliver hijack a real occluded zone
                            if obs.label.endswith(("_zone", "_pad")) and obs.conf < 0.85:
                                ox, oy = float(obs.pos_xyz[0]), float(obs.pos_xyz[1])
                                near_elev = any(
                                    (not other.label.endswith(("_zone", "_pad")))
                                    and other.label != "yellow_tray"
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
                            matched_obs.add(best_obs_idx)
                            event = self._update_matched_track(
                                tr, obs_list[best_obs_idx], timestamp_ns, robot_state
                            )
                            if event is not None:
                                moved_events.append(event)

            # Handle unmatched (occluded / missing) tracks — preserve exact obj_id & last pose
            to_purge: list[str] = []
            for i, tr in enumerate(track_list):
                if i in matched_tracks:
                    continue
                age_ms = max(0, int((timestamp_ns - tr.last_seen_ns) // 1_000_000))
                tr.age_ms = age_ms
                tr.missed_frames += 1
                tr.pending_jump_count = 0
                tr.pending_jump_pos = None

                if age_ms <= self.stale_timeout_ms:
                    tr.status = "occluded"
                    tau = max(600.0, float(self.stale_timeout_ms))
                    decayed = tr.peak_conf * math.exp(-age_ms / tau) - 0.015 * min(3, tr.missed_frames)
                    tr.conf = float(max(self.min_occluded_conf, min(tr.conf, decayed)))
                else:
                    tr.status = "stale"
                    extra_ms = float(age_ms - self.stale_timeout_ms)
                    tr.conf = float(max(0.05, self.min_occluded_conf * math.exp(-extra_ms / 3000.0)))
                    if self.purge_timeout_ms is not None and age_ms > self.purge_timeout_ms:
                        to_purge.append(tr.obj_id)

            for obj_id in to_purge:
                self._tracks.pop(obj_id, None)

            # Spawn new tracks for unmatched observations, guarding against shadow duplicates
            unmatched_by_label: dict[str, list[_Track]] = {}
            for i, tr in enumerate(track_list):
                if i not in matched_tracks and tr.obj_id in self._tracks:
                    unmatched_by_label.setdefault(tr.label, []).append(tr)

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
                    if unmatched_by_label.get(obs.label):
                        continue
                    # 2. Never spawn a phantom duplicate flat zone/pad track when one already exists.
                    if obs.label.endswith(("_zone", "_pad")) and existing_same:
                        continue

                # Extra guard: drop low-confidence flat zone shadow fragments sitting directly
                # beneath an elevated cube/cylinder of a different label.
                if obs.label.endswith(("_zone", "_pad")) and obs.conf < 0.85:
                    ox, oy = float(obs.pos_xyz[0]), float(obs.pos_xyz[1])
                    near_elev = any(
                        (not tr.label.endswith(("_zone", "_pad")))
                        and tr.label != "yellow_tray"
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

        return moved_events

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
        tr.peak_conf = float(obs.conf)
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
