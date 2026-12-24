"""Pure-CPU 20-30 Hz inter-keyframe 2D/3D mask tracker (Slow-Detect / Fast-Track hybrid).

`FastMaskTracker3D` keeps a lightweight per-object visual signature that is refreshed from slow
(~2 Hz) SAM3 keyframe detections and propagated on every fast (~20 Hz) perception tick:

- **Keyframe refresh** (`update_from_keyframe`): per detection it stores a local *ratio color
  histogram* (``P(object | HSV bin)`` computed against the surrounding background ring, a la
  Swain & Ballard back-projection), the 2D mask crop + bbox, the robust 3D centroid of the
  back-projected mask, and the mask's depth range.  Tracks are matched to the previous
  generation by label + 3D proximity so velocity estimates survive keyframe refreshes.
- **Fast tick** (`track_frame`): projects each constant-velocity-predicted 3D centroid through
  ``frame.calibration`` to obtain the predicted 2D ROI, then re-segments the object *locally*
  inside the ROI with ``color back-projection & depth window & ~robot_mask``, keeps the
  connected components overlapping the shifted previous mask, and re-measures the 3D centroid.

Everything is ``numpy`` + ``cv2`` on small ROIs: zero GPU / CUDA usage, so it never contends with
vLLM / DFlash2 on a shared GPU, and runs in well under 10 ms per 512x512 frame.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from async_rua.contracts.types import RGBDFrame, SceneObject

from .geometry_3d import (
    _fast_quantile_bounds,
    _partition_median,
    back_project_pixels,
    project_world_points,
    valid_depth_mask,
)
from .segmenters import Detection2D

# HSV quantization for ratio-histogram back-projection (H: 0..179, S/V: 0..255)
H_BINS: int = 16
S_BINS: int = 8
V_BINS: int = 8
N_BINS: int = H_BINS * S_BINS * V_BINS

#: Minimum P(object | color) for a pixel to be considered object-colored.
BACKPROJ_THRESHOLD: float = 0.5
#: Extra slack (m) around the previous mask's depth range for the fast depth window.
DEPTH_SLACK_M: float = 0.03
#: A tracked mask that shrinks below this share of its keyframe area is considered lost.
MIN_AREA_SHARE: float = 0.25
#: Maximum constant-velocity prediction horizon (s) and speed (m/s).
MAX_PREDICT_S: float = 0.6
MAX_SPEED_MPS: float = 1.0
VEL_EMA: float = 0.6
#: Consecutive fast-tick misses before a track is dropped until the next keyframe.
MAX_MISSES: int = 20
#: Label + 3D gate used to carry velocity across keyframe refreshes / associate world objects.
KEYFRAME_MATCH_M: float = 0.10
MIN_TRACK_PIXELS: int = 8


def _norm_label(label: str) -> str:
    return " ".join(str(label).replace("_", " ").replace("-", " ").lower().split())


def _hsv_bin_index(rgb_u8: np.ndarray) -> np.ndarray:
    """Joint HSV bin index in [0, 1024), using 16-bit intermediates."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb_u8, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    hue, sat, val = cv2.split(hsv)
    bins = hue.astype(np.uint16)
    bins *= H_BINS
    bins //= 180
    bins *= S_BINS
    bins += sat >> 5
    bins *= V_BINS
    bins += val >> 5
    return bins


def _robust_centroid(
    us: np.ndarray, vs: np.ndarray, d: np.ndarray, frame: RGBDFrame
) -> Optional[tuple[np.ndarray, float, float]]:
    """Median 3D centroid (MAD-filtered depth) plus robust depth range of mask pixels."""
    if len(d) < 1:
        return None
    if len(d) > 2048:
        idx = np.linspace(0, len(d) - 1, 2048, dtype=np.intp)
        us, vs, d = us[idx], vs[idx], d[idx]
    deviations = np.abs(d - _partition_median(d))
    mad = 1.4826 * float(_partition_median(deviations))
    keep = deviations <= max(0.04, 4.0 * mad)
    if not np.any(keep):
        return None
    us_k, vs_k, d_k = us[keep], vs[keep], d[keep]
    pts = back_project_pixels(us_k, vs_k, d_k, frame.calibration)
    centroid = _partition_median(pts)
    d_lo, d_hi = _fast_quantile_bounds(d_k, 2.0, 98.0)
    return centroid, float(d_lo), float(d_hi)


@dataclass
class _FastTrack:
    """Lightweight per-camera visual signature of one tracked object."""

    key: int
    label: str
    score: float
    color_rgb: tuple[float, float, float]
    ratio_lut: np.ndarray  # (N_BINS,) float32 P(object | color bin)
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive end)
    mask_crop: np.ndarray  # bool (y1 - y0, x1 - x0) at ``bbox``
    keyframe_area: int
    area: int
    centroid: np.ndarray  # (3,) world
    depth_lo: float
    depth_hi: float
    ts_ns: int
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    obj_id: Optional[str] = None
    misses: int = 0


class FastMaskTracker3D:
    """Thread-safe pure-CPU inter-keyframe tracker returning per-camera `Detection2D` masks."""

    def __init__(
        self,
        *,
        backproj_threshold: float = BACKPROJ_THRESHOLD,
        depth_slack_m: float = DEPTH_SLACK_M,
        min_area_share: float = MIN_AREA_SHARE,
        max_misses: int = MAX_MISSES,
    ) -> None:
        self.backproj_threshold = float(backproj_threshold)
        self.depth_slack_m = float(depth_slack_m)
        self.min_area_share = float(min_area_share)
        self.max_misses = max(1, int(max_misses))
        self._lock = threading.RLock()
        self._tracks: dict[str, list[_FastTrack]] = {}
        self._seeded_cams: set[str] = set()
        self._next_key: int = 1
        self.last_track_ms: float = 0.0

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def reset(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._seeded_cams.clear()
            self.last_track_ms = 0.0

    @property
    def seeded(self) -> bool:
        """Whether at least one keyframe has been applied (even if it detected nothing)."""
        with self._lock:
            return bool(self._seeded_cams)

    def is_seeded(self, cam_name: str) -> bool:
        with self._lock:
            return cam_name in self._seeded_cams

    def num_tracks(self, cam_name: Optional[str] = None) -> int:
        with self._lock:
            if cam_name is not None:
                return len(self._tracks.get(cam_name, []))
            return sum(len(v) for v in self._tracks.values())

    def tracked_centroids(self, cam_name: str) -> list[tuple[str, np.ndarray]]:
        with self._lock:
            return [(t.label, t.centroid.copy()) for t in self._tracks.get(cam_name, [])]

    # ------------------------------------------------------------------
    # Slow keyframe refresh
    # ------------------------------------------------------------------

    def update_from_keyframe(
        self,
        cam_name: str,
        frame: RGBDFrame,
        detections: Sequence[Detection2D],
        world_objects: Optional[Sequence[SceneObject]] = None,
    ) -> int:
        """Replace ``cam_name``'s tracks with signatures built from keyframe ``detections``.

        Returns the number of tracks created.  Previous tracks of the same label within
        ``KEYFRAME_MATCH_M`` keep their velocity estimate; ``world_objects`` (optional) attach
        persistent ``obj_id`` hints by label + 3D proximity.
        """
        rgb = np.asarray(frame.rgb)
        depth = np.asarray(frame.depth)
        h, w = depth.shape[:2]
        rm = frame.robot_mask
        robot = np.asarray(rm, dtype=bool) if rm is not None else None
        ts_ns = int(frame.monotonic_ns)

        new_tracks: list[_FastTrack] = []
        with self._lock:
            old_tracks = list(self._tracks.get(cam_name, []))
            used_old: set[int] = set()
            for det in detections:
                mask = np.asarray(det.mask, dtype=bool)
                if mask.shape != (h, w):
                    continue
                track = self._build_track(det, mask, rgb, depth, robot, frame, ts_ns)
                if track is None:
                    continue
                # Carry velocity from the closest previous same-label track
                best_i, best_d = -1, float("inf")
                for i, old in enumerate(old_tracks):
                    if i in used_old or _norm_label(old.label) != _norm_label(track.label):
                        continue
                    d_old = float(np.linalg.norm(old.centroid - track.centroid))
                    gate = KEYFRAME_MATCH_M + float(np.linalg.norm(old.velocity)) * min(
                        MAX_PREDICT_S, abs(ts_ns - old.ts_ns) / 1e9
                    )
                    if d_old <= gate and d_old < best_d:
                        best_i, best_d = i, d_old
                if best_i >= 0:
                    used_old.add(best_i)
                    track.velocity = old_tracks[best_i].velocity.copy()
                    track.obj_id = old_tracks[best_i].obj_id
                if world_objects:
                    best_obj, best_od = None, KEYFRAME_MATCH_M
                    for obj in world_objects:
                        if _norm_label(obj.label) != _norm_label(track.label):
                            continue
                        od = float(np.linalg.norm(np.asarray(obj.pos_xyz, dtype=np.float64) - track.centroid))
                        if od < best_od:
                            best_obj, best_od = obj, od
                    if best_obj is not None:
                        track.obj_id = best_obj.obj_id
                track.key = self._next_key
                self._next_key += 1
                new_tracks.append(track)
            self._tracks[cam_name] = new_tracks
            self._seeded_cams.add(cam_name)
        return len(new_tracks)

    def _build_track(
        self,
        det: Detection2D,
        mask: np.ndarray,
        rgb: np.ndarray,
        depth: np.ndarray,
        robot: Optional[np.ndarray],
        frame: RGBDFrame,
        ts_ns: int,
    ) -> Optional[_FastTrack]:
        h, w = mask.shape
        rows = np.any(mask, axis=1)
        if not np.any(rows):
            return None
        cols = np.any(mask, axis=0)
        ys = np.flatnonzero(rows)
        xs = np.flatnonzero(cols)
        x0, x1 = int(xs[0]), int(xs[-1]) + 1
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        bw, bh = x1 - x0, y1 - y0
        pad = int(max(6, 0.5 * max(bw, bh)))
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)

        m_roi = mask[ry0:ry1, rx0:rx1]
        d_roi = depth[ry0:ry1, rx0:rx1]
        valid = valid_depth_mask(d_roi)
        not_robot = ~robot[ry0:ry1, rx0:rx1] if robot is not None else np.ones_like(m_roi)
        obj_px = m_roi & not_robot
        if int(np.count_nonzero(obj_px)) < MIN_TRACK_PIXELS:
            return None
        bins = _hsv_bin_index(rgb[ry0:ry1, rx0:rx1])
        obj_hist = np.bincount(bins[obj_px], minlength=N_BINS).astype(np.float64)
        bg_px = (~m_roi) & not_robot
        bg_hist = np.bincount(bins[bg_px], minlength=N_BINS).astype(np.float64)
        obj_p = obj_hist / max(1.0, float(obj_hist.sum()))
        bg_p = bg_hist / max(1.0, float(bg_hist.sum()))
        ratio = (obj_p / (obj_p + bg_p + 1e-9)).astype(np.float32)
        ratio[obj_hist <= 0] = 0.0

        geo_px = obj_px & valid
        vs, us = np.nonzero(geo_px)
        if len(us) < MIN_TRACK_PIXELS:
            return None
        cen = _robust_centroid(
            us + rx0, vs + ry0, d_roi[vs, us], frame
        )
        if cen is None:
            return None
        centroid, d_lo, d_hi = cen
        area = int(np.count_nonzero(mask))
        return _FastTrack(
            key=0,
            label=det.label,
            score=float(det.score),
            color_rgb=tuple(float(c) for c in det.color_rgb),  # type: ignore[arg-type]
            ratio_lut=ratio,
            bbox=(x0, y0, x1, y1),
            mask_crop=mask[y0:y1, x0:x1].copy(),
            keyframe_area=area,
            area=area,
            centroid=np.asarray(centroid, dtype=np.float64),
            depth_lo=d_lo,
            depth_hi=d_hi,
            ts_ns=ts_ns,
        )

    # ------------------------------------------------------------------
    # Fast inter-keyframe tick
    # ------------------------------------------------------------------

    def track_frame(
        self,
        cam_name: str,
        frame: RGBDFrame,
        robot_mask: Optional[np.ndarray] = None,
    ) -> list[Detection2D]:
        """Propagate ``cam_name``'s tracks into ``frame`` (pure CPU, ROI-local)."""
        t0 = time.perf_counter()
        rgb = np.asarray(frame.rgb)
        depth = np.asarray(frame.depth)
        h, w = depth.shape[:2]
        rm = robot_mask if robot_mask is not None else frame.robot_mask
        robot = np.asarray(rm, dtype=bool) if rm is not None else None
        if robot is not None and robot.shape != (h, w):
            robot = None
        ts_ns = int(frame.monotonic_ns)

        out: list[Detection2D] = []
        with self._lock:
            tracks = self._tracks.get(cam_name, [])
            if not tracks:
                self.last_track_ms = (time.perf_counter() - t0) * 1000.0
                return []
            frame_bins = _hsv_bin_index(rgb)
            survivors: list[_FastTrack] = []
            for tr in tracks:
                det = self._track_one(tr, frame_bins, depth, robot, frame, ts_ns, h, w)
                if det is not None:
                    out.append(det)
                    survivors.append(tr)
                else:
                    tr.misses += 1
                    if tr.misses < self.max_misses:
                        survivors.append(tr)
            self._tracks[cam_name] = survivors
            self.last_track_ms = (time.perf_counter() - t0) * 1000.0
        return out

    def _track_one(
        self,
        tr: _FastTrack,
        frame_bins: np.ndarray,
        depth: np.ndarray,
        robot: Optional[np.ndarray],
        frame: RGBDFrame,
        ts_ns: int,
        h: int,
        w: int,
    ) -> Optional[Detection2D]:
        cal = frame.calibration
        dt = min(MAX_PREDICT_S, max(0.0, (ts_ns - tr.ts_ns) / 1e9))
        pred = tr.centroid + tr.velocity * dt
        uv, dep = project_world_points(np.stack([tr.centroid, pred]), cal)
        if not (np.all(np.isfinite(uv)) and dep[0] > 1e-3 and dep[1] > 1e-3):
            return None
        du = int(round(float(uv[1, 0] - uv[0, 0])))
        dv = int(round(float(uv[1, 1] - uv[0, 1])))
        dd = float(dep[1] - dep[0])

        x0, y0, x1, y1 = tr.bbox
        bw, bh = x1 - x0, y1 - y0
        margin = int(max(6, 0.35 * max(bw, bh)))
        px0, py0, px1, py1 = x0 + du, y0 + dv, x1 + du, y1 + dv
        rx0, ry0 = max(0, px0 - margin), max(0, py0 - margin)
        rx1, ry1 = min(w, px1 + margin), min(h, py1 + margin)
        if rx1 - rx0 < 2 or ry1 - ry0 < 2:
            return None

        # 1. Color back-projection & depth window & ~robot inside the predicted ROI
        bins = frame_bins[ry0:ry1, rx0:rx1]
        prob = tr.ratio_lut[bins]
        d_roi = depth[ry0:ry1, rx0:rx1]
        lo = tr.depth_lo + dd - self.depth_slack_m
        hi = tr.depth_hi + dd + self.depth_slack_m
        window = valid_depth_mask(d_roi) & (d_roi >= lo) & (d_roi <= hi)
        if robot is not None:
            window &= ~robot[ry0:ry1, rx0:rx1]
        cand = (prob >= self.backproj_threshold) & window
        if not np.any(cand):
            return None

        # 2. Shifted previous mask as spatial prior (placed inside ROI coordinates)
        prior = np.zeros(cand.shape, dtype=np.uint8)
        sx0, sy0 = px0 - rx0, py0 - ry0
        cx0, cy0 = max(0, sx0), max(0, sy0)
        cx1, cy1 = min(prior.shape[1], sx0 + bw), min(prior.shape[0], sy0 + bh)
        if cx1 > cx0 and cy1 > cy0:
            prior[cy0:cy1, cx0:cx1] = tr.mask_crop[cy0 - sy0 : cy1 - sy0, cx0 - sx0 : cx1 - sx0]
        rh, rw = cand.shape
        large = max(rw, rh) > 160
        components = cand.view(np.uint8)
        if large:
            size = ((rw + 1) // 2, (rh + 1) // 2)
            # Retain thin foreground features if any of the source pixels match.
            components = cv2.resize(components * 255, size, interpolation=cv2.INTER_AREA)
            prior = cv2.resize(prior * 255, size, interpolation=cv2.INTER_AREA)
        radius = int(0.15 * max(bw, bh)) // (2 if large else 1)
        k = min(15, 2 * max(2, radius) + 1)
        prior_d = cv2.dilate(prior, np.ones((k, k), np.uint8)).astype(bool)

        # 3. Connected components overlapping the prior
        # With 8-connectivity at most one distinct component can start per
        # 2x2 tile. Use OpenCV's serial 16-bit path whenever that bound fits.
        rows, cols = components.shape
        max_labels = ((rows + 1) // 2) * ((cols + 1) // 2) + 1
        ltype = cv2.CV_16U if max_labels < 65535 else cv2.CV_32S
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(components, connectivity=8, ltype=ltype)
        if n_cc <= 1:
            return None
        overlap = np.bincount(labels[prior_d], minlength=n_cc)
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = np.zeros(n_cc, dtype=bool)
        keep[1:] = (overlap[1:] >= np.maximum(3, 0.3 * areas[1:]))
        if not np.any(keep):
            return None
        new_roi = keep[labels]
        if large:
            restored = cv2.resize(new_roi.view(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
            new_roi = restored.view(bool) & cand
        area = int(np.count_nonzero(new_roi))
        if area < max(MIN_TRACK_PIXELS, int(self.min_area_share * tr.keyframe_area)):
            return None
        # Light hole closing (shading / specular gaps) restricted to the depth-valid window
        if area >= 40:
            closed = cv2.morphologyEx(new_roi.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
            new_roi = closed & window
            area = int(np.count_nonzero(new_roi))

        # 4. Re-measure 3D centroid, depth range, and update the constant-velocity model
        vs, us = np.nonzero(new_roi)
        cen = _robust_centroid(
            us + rx0,
            vs + ry0,
            d_roi[vs, us],
            frame,
        )
        if cen is None:
            return None
        centroid, d_lo, d_hi = cen
        dt_obs = (ts_ns - tr.ts_ns) / 1e9
        if dt_obs > 1e-3:
            inst_vel = (centroid - tr.centroid) / dt_obs
            speed = float(np.linalg.norm(inst_vel))
            if speed > MAX_SPEED_MPS:
                inst_vel *= MAX_SPEED_MPS / speed
            tr.velocity = VEL_EMA * inst_vel + (1.0 - VEL_EMA) * tr.velocity
        tr.centroid = centroid
        tr.depth_lo, tr.depth_hi = d_lo, d_hi
        tr.ts_ns = ts_ns
        tr.misses = 0

        bx0, bx1 = int(us.min()), int(us.max()) + 1
        by0, by1 = int(vs.min()), int(vs.max()) + 1
        tr.bbox = (bx0 + rx0, by0 + ry0, bx1 + rx0, by1 + ry0)
        tr.mask_crop = new_roi[by0:by1, bx0:bx1].copy()
        tr.area = area

        full = np.zeros((h, w), dtype=bool)
        full[ry0:ry1, rx0:rx1] = new_roi
        share = min(1.0, area / max(1.0, float(tr.keyframe_area)))
        score = float(tr.score) * (0.90 + 0.08 * share)
        return Detection2D(
            label=tr.label,
            mask=full,
            score=score,
            color_rgb=tr.color_rgb,
            bbox_2d=(tr.bbox[0], tr.bbox[1], tr.bbox[2] - 1, tr.bbox[3] - 1),
            area=area,
        )


__all__ = ["FastMaskTracker3D"]
