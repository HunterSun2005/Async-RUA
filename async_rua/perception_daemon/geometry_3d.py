"""3D pinhole geometry, MAD outlier rejection, and multi-view point cloud fusion.

Matches Fast-RUA's exact pinhole camera convention (`rua_harness/vision/rgbd.py` & `cameras.py`):
- Camera looks along its local ``-z`` axis, ``+y`` is up in the image, ``+x`` is right.
- Pixel ``(u, v) = (col, row)`` with ``(0, 0)`` at top-left.
- ``extrinsic_c2w`` is the 4x4 camera-to-world homogeneous transform ``[R | t; 0 0 0 1]``.

Back-projection:
    local_x = (u - cx) / fx * depth
    local_y = -(v - cy) / fy * depth
    local_z = -depth
    world_pts = local @ R.T + t

All computations operate strictly on rendered/captured RGB-D frames and camera
calibrations — never simulator ground truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from async_rua.contracts.types import CameraCalibration, RGBDFrame, RobotState, SceneObject

# Constants matching `harness/src/rua_harness/vision/rgbd.py`
NEAR_M: float = 0.02
FAR_M: float = 8.0
MIN_PIXELS: int = 12
OUTLIER_M: float = 0.04
OUTLIER_MADS: float = 4.0
SAME_M: float = 0.06
SAME_SHARE: float = 0.5
LOW_Q: float = 3.0
HIGH_Q: float = 97.0
ROUND_RATIO: float = 1.15
RING_GAP_PX: int = 2
RING_WIDTH_PX: int = 6
TOP_ONLY_THIN_M: float = 0.012
TOP_ONLY_MAX_HEIGHT_M: float = 0.16
#: A fused measurement whose visible vertical extent is at most FLAT_DZ_M and whose top lies within
#: FLAT_TOP_ABOVE_SUPPORT_M of its supporting surface is a flat surface patch (mat, zone, pad, tray).
FLAT_DZ_M: float = 0.015
FLAT_TOP_ABOVE_SUPPORT_M: float = 0.02
#: Surrounding-ring hardening: ring pixels farther than RING_BELOW_M below the object's bottom (table
#: edge drop to the floor, drawer interiors, basket walls) or above its top (walls, neighbours) are
#: background, and fewer than RING_MIN_CONSISTENT consistent ring points means "unknown".
RING_BELOW_M: float = 0.15
RING_ABOVE_M: float = 0.005
RING_CLUSTER_GAP_M: float = 0.012
RING_MIN_CONSISTENT: int = 10
#: Generic compact solid primitives that one camera may mistake for another (cube seen as cylinder).
_PRIMITIVE_SOLIDS: frozenset[str] = frozenset(
    {"cube", "cuboid", "block", "brick", "cylinder", "prism"}
)


def _fast_quantile_bounds(arr: np.ndarray, lo_q: float, hi_q: float) -> tuple[float, float]:
    """Linear percentiles (0..100) of a nonempty finite vector, without sorting it."""
    lo = (len(arr) - 1) * (lo_q / 100.0)
    hi = (len(arr) - 1) * (hi_q / 100.0)
    i, j = int(lo), int(hi)
    ii, jj = math.ceil(lo), math.ceil(hi)
    part = np.partition(arr, (i, ii, j, jj))
    a, b = float(part[i]), float(part[j])
    return a + (float(part[ii]) - a) * (lo - i), b + (float(part[jj]) - b) * (hi - j)


def _partition_median(arr: np.ndarray):
    """Median along the point axis for finite vectors and N x D clouds."""
    left, right = (len(arr) - 1) // 2, len(arr) // 2
    part = np.partition(arr.T, (left, right), axis=-1)
    return (part[..., left] + part[..., right]) * 0.5


def compact_points(points: np.ndarray) -> tuple[tuple[float, float, float], ...]:
    """Sample the deterministic raster order of the inlier pixels."""
    if len(points) > 128:
        points = points[np.linspace(0, len(points) - 1, 128, dtype=np.intp)]
    return tuple(map(tuple, points.tolist()))


def planar_geometry(xy: np.ndarray) -> tuple[
    Optional[tuple[float, float]], Optional[float], Optional[tuple[tuple[float, float], ...]]
]:
    """Fit the full footprint before simplifying its hull.

    Yaw is the Panda top-down ``yaw_rad`` (major axis modulo pi) so the gripper
    finger closing line ``[-sin(yaw), cos(yaw)]`` spans the narrow axis.
    """
    if len(xy) < 3:
        return None, None, None
    hull = cv2.convexHull(np.ascontiguousarray(xy, dtype=np.float32))
    _, (w, h), angle = cv2.minAreaRect(hull)
    if min(w, h) < 1e-5:
        return None, None, None
    yaw = math.radians(angle + (90 if w < h else 0))
    yaw = math.remainder(yaw, math.pi)
    if yaw <= -math.pi / 2:
        yaw += math.pi
    contour = hull
    epsilon = 0.0001
    while len(contour) > 32:
        contour = cv2.approxPolyDP(hull, epsilon, True)
        epsilon *= 1.5
    return (min(w, h), max(w, h)), yaw, tuple(map(tuple, contour.reshape(-1, 2).tolist()))


@dataclass(slots=True)
class ViewDetection3D:
    """Single-camera 2D detection lifted into world-frame 3D points."""

    cam_name: str
    label: str
    score: float
    color_rgb: tuple[float, float, float]
    points_world: np.ndarray  # (N, 3), immutable for the lifetime of this detection
    camera_origin: np.ndarray  # (3,) float64
    ring_z: Optional[float] = None
    area_px: int = 0
    points_xyz: Optional[tuple[tuple[float, float, float], ...]] = None
    obb_size_xy: Optional[tuple[float, float]] = None
    obb_yaw_rad: Optional[float] = None
    contour_xy: Optional[tuple[tuple[float, float], ...]] = None

    _median: Optional[np.ndarray] = field(default=None, init=False, repr=False, compare=False)
    _span: Optional[float] = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not len(self.points_world):
            return
        if self.points_xyz is None:
            self.points_xyz = compact_points(self.points_world)
        if self.obb_size_xy is None or self.obb_yaw_rad is None or self.contour_xy is None:
            size, yaw, contour = planar_geometry(self.points_world[:, :2])
            if self.obb_size_xy is None:
                self.obb_size_xy = size
            if self.obb_yaw_rad is None:
                self.obb_yaw_rad = yaw
            if self.contour_xy is None:
                self.contour_xy = contour

    @property
    def median_xyz(self) -> Optional[np.ndarray]:
        if self._median is None and len(self.points_world):
            self._median = _partition_median(self.points_world)
        return self._median

    @property
    def span_m(self) -> float:
        if self._span is None:
            self._span = 0.0
            if len(self.points_world) >= 2:
                for axis in self.points_world.T:
                    lo, hi = _fast_quantile_bounds(axis, LOW_Q, HIGH_Q)
                    self._span = max(self._span, hi - lo)
        return self._span


@dataclass(slots=True)
class FusedObservation3D:
    """Multi-view fused 3D object measurement ready for persistent tracking."""

    label: str
    pos_xyz: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    bbox_xyz: tuple[float, float, float]
    conf: float
    color_rgb: tuple[float, float, float]
    num_points: int
    views: list[str] = field(default_factory=list)
    points_xyz: Optional[tuple[tuple[float, float, float], ...]] = None
    obb_size_xy: Optional[tuple[float, float]] = None
    obb_yaw_rad: Optional[float] = None
    contour_xy: Optional[tuple[tuple[float, float], ...]] = None


def valid_depth_mask(
    depth: np.ndarray,
    *,
    near_m: float = NEAR_M,
    far_m: float = FAR_M,
) -> np.ndarray:
    """Boolean mask of finite depth values within ``(near_m, far_m)``."""
    d = np.asarray(depth)
    return np.isfinite(d) & (d > near_m) & (d < far_m)


def _extrinsic_rt(calibration: CameraCalibration) -> tuple[np.ndarray, np.ndarray]:
    ext = np.asarray(calibration.extrinsic_c2w, dtype=np.float64)
    if ext.shape != (4, 4):
        raise ValueError(f"extrinsic_c2w must be 4x4, got {ext.shape}")
    return ext[:3, :3], ext[:3, 3]


def back_project_pixels(
    us: np.ndarray,
    vs: np.ndarray,
    depths: np.ndarray,
    calibration: CameraCalibration,
) -> np.ndarray:
    """Back-project pixel coordinates ``(us, vs)`` and optical-axis depths into world XYZ ``(N, 3)``."""
    u = np.asarray(us, dtype=np.float64).reshape(-1)
    v = np.asarray(vs, dtype=np.float64).reshape(-1)
    d = np.asarray(depths, dtype=np.float64).reshape(-1)
    if len(u) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    local_x = (u - calibration.cx) / calibration.fx * d
    local_y = -(v - calibration.cy) / calibration.fy * d
    local_z = -d
    local = np.stack([local_x, local_y, local_z], axis=1)
    rot, trans = _extrinsic_rt(calibration)
    return local @ rot.T + trans


def project_world_points(
    world_pts: np.ndarray,
    calibration: CameraCalibration,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world XYZ ``(N, 3)`` into pixel ``(u, v)`` coordinates and optical-axis depths."""
    pts = np.asarray(world_pts, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    rot, trans = _extrinsic_rt(calibration)
    local = (pts - trans) @ rot
    depth = -local[:, 2]
    safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    u = calibration.fx * local[:, 0] / safe + calibration.cx
    v = -calibration.fy * local[:, 1] / safe + calibration.cy
    return np.stack([u, v], axis=1), depth


def back_project_depth_image(
    depth: np.ndarray,
    calibration: CameraCalibration,
    *,
    near_m: float = NEAR_M,
    far_m: float = FAR_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized full-frame depth back-projection.

    Returns ``(world_xyz, valid)`` where ``world_xyz`` has shape ``(H, W, 3)`` (float32)
    and ``valid`` has shape ``(H, W)`` (bool). Invalid pixels are zeroed.
    """
    d = np.asarray(depth, dtype=np.float32)
    h, w = d.shape
    valid = valid_depth_mask(d, near_m=near_m, far_m=far_m)
    us = np.arange(w, dtype=np.float32)[None, :]
    vs = np.arange(h, dtype=np.float32)[:, None]
    d_safe = np.where(valid, d, np.float32(0.0))
    inv_fx = np.float32(1.0 / calibration.fx)
    inv_fy = np.float32(1.0 / calibration.fy)
    local_x = (us - np.float32(calibration.cx)) * inv_fx * d_safe
    local_y = -(vs - np.float32(calibration.cy)) * inv_fy * d_safe
    local_z = -d_safe
    rot, trans = _extrinsic_rt(calibration)
    r32 = rot.astype(np.float32)
    t32 = trans.astype(np.float32)
    wx = local_x * r32[0, 0] + local_y * r32[0, 1] + local_z * r32[0, 2] + t32[0]
    wy = local_x * r32[1, 0] + local_y * r32[1, 1] + local_z * r32[1, 2] + t32[1]
    wz = local_x * r32[2, 0] + local_y * r32[2, 1] + local_z * r32[2, 2] + t32[2]
    world = np.stack([wx, wy, wz], axis=-1)
    world[~valid] = 0.0
    return world, valid


def back_project_world_z(
    depth: np.ndarray,
    calibration: CameraCalibration,
    *,
    near_m: float = NEAR_M,
    far_m: float = FAR_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized world-Z back-projection only (3x less work than full XYZ)."""
    d = np.asarray(depth, dtype=np.float32)
    h, w = d.shape
    valid = valid_depth_mask(d, near_m=near_m, far_m=far_m)
    us = np.arange(w, dtype=np.float32)[None, :]
    vs = np.arange(h, dtype=np.float32)[:, None]
    rot, trans = _extrinsic_rt(calibration)
    r20 = np.float32(rot[2, 0] / calibration.fx)
    r21 = np.float32(-rot[2, 1] / calibration.fy)
    r22 = np.float32(-rot[2, 2])
    tz = np.float32(trans[2])
    d_safe = np.where(valid, d, np.float32(0.0))
    wz = (
        (us - np.float32(calibration.cx)) * r20
        + (vs - np.float32(calibration.cy)) * r21
        + r22
    ) * d_safe + tz
    wz[~valid] = 0.0
    return wz, valid


def _mask_roi(
    mask: np.ndarray,
    pad: int = 2,
) -> Optional[tuple[int, int, int, int]]:
    """Fast tight bounding box ``(y0, y1, x0, x1)`` (exclusive end) padded within image bounds."""
    x, y, width, height = cv2.boundingRect(mask.view(np.uint8))
    if not width:
        return None
    h, w = mask.shape
    return max(0, y - pad), min(h, y + height + pad), max(0, x - pad), min(w, x + width + pad)


def back_project_mask(
    mask: np.ndarray,
    depth: np.ndarray,
    calibration: CameraCalibration,
    *,
    robot_mask: Optional[np.ndarray] = None,
    erode: bool = True,
    min_pixels: int = MIN_PIXELS,
    outlier_m: float = OUTLIER_M,
    outlier_mads: float = OUTLIER_MADS,
    max_points: int | None = 2048,
) -> np.ndarray:
    """Back-project a 2D boolean mask into world points with erosion & MAD outlier rejection.

    Matches `DepthView.points` in `harness/src/rua_harness/vision/rgbd.py`.
    Samples valid eroded pixels uniformly before MAD filtering. Use
    ``max_points=None`` to retain the full point cloud.
    """
    mask_bool = np.asarray(mask, dtype=bool)
    roi = _mask_roi(mask_bool, pad=2)
    if roi is None:
        return np.empty((0, 3), dtype=np.float32)
    y0, y1, x0, x1 = roi

    d_crop = np.asarray(depth[y0:y1, x0:x1])
    m = mask_bool[y0:y1, x0:x1] & valid_depth_mask(d_crop)
    if robot_mask is not None:
        rm = np.asarray(robot_mask, dtype=bool)
        if rm.shape != mask_bool.shape:
            raise ValueError(f"robot_mask shape {rm.shape} != mask shape {mask_bool.shape}")
        m &= ~rm[y0:y1, x0:x1]
    count = int(np.count_nonzero(m))
    if count == 0:
        return np.empty((0, 3), dtype=np.float32)

    if erode:
        inner = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if int(np.count_nonzero(inner)) >= max(min_pixels, int(0.3 * count)):
            m = inner

    indices = np.flatnonzero(m)
    if max_points is not None and len(indices) > max_points:
        indices = indices[np.linspace(0, len(indices) - 1, max_points, dtype=np.intp)]
    if not len(indices):
        return np.empty((0, 3), dtype=np.float32)
    vs, us = np.divmod(indices, m.shape[1])
    d = d_crop[vs, us].astype(np.float32, copy=False)
    deviations = np.abs(d - _partition_median(d))
    mad = 1.4826 * float(_partition_median(deviations))
    keep = deviations <= max(float(outlier_m), float(outlier_mads) * mad)
    d = d[keep]
    local = np.empty((len(d), 3), dtype=np.float32)
    local[:, 0] = (us[keep].astype(np.float32) + (x0 - calibration.cx)) * d / calibration.fx
    local[:, 1] = ((calibration.cy - y0) - vs[keep].astype(np.float32)) * d / calibration.fy
    local[:, 2] = -d
    rot, trans = _extrinsic_rt(calibration)
    world = local @ rot.T.astype(np.float32)
    world += trans.astype(np.float32)
    return world


def estimate_surrounding_ring_z(
    mask: np.ndarray,
    depth: np.ndarray,
    calibration: CameraCalibration,
    *,
    robot_mask: Optional[np.ndarray] = None,
    ring_gap: int = RING_GAP_PX,
    ring_width: int = RING_WIDTH_PX,
    obj_z_bounds: tuple[float, float] | None = None,
) -> Optional[float]:
    """Estimate the median world z of the pixel band surrounding ``mask``."""
    mask_bool = np.asarray(mask, dtype=bool)
    pad = ring_gap + ring_width + 2
    roi = _mask_roi(mask_bool, pad=pad)
    if roi is None:
        return None
    y0, y1, x0, x1 = roi

    m_u8 = mask_bool[y0:y1, x0:x1].astype(np.uint8)
    k_near = np.ones((2 * ring_gap + 1, 2 * ring_gap + 1), np.uint8)
    k_far = np.ones((2 * (ring_gap + ring_width) + 1, 2 * (ring_gap + ring_width) + 1), np.uint8)
    near = cv2.dilate(m_u8, k_near).astype(bool)
    far = cv2.dilate(m_u8, k_far).astype(bool)
    d_crop = np.asarray(depth[y0:y1, x0:x1])
    band = far & ~near & valid_depth_mask(d_crop)
    if robot_mask is not None:
        rm = np.asarray(robot_mask, dtype=bool)
        if rm.shape != mask_bool.shape:
            raise ValueError(f"robot_mask shape {rm.shape} != mask shape {mask_bool.shape}")
        band &= ~rm[y0:y1, x0:x1]
    vs, us = np.nonzero(band)
    if len(us) < MIN_PIXELS:
        return None
    rot, trans = _extrinsic_rt(calibration)
    ring_zs = trans[2] + d_crop[vs, us] * (
        (us + (x0 - calibration.cx)) * (rot[2, 0] / calibration.fx)
        + ((calibration.cy - y0) - vs) * (rot[2, 1] / calibration.fy) - rot[2, 2]
    )

    if obj_z_bounds is None:
        obj_m = m_u8.astype(bool) & valid_depth_mask(d_crop)
        if robot_mask is not None:
            obj_m &= ~rm[y0:y1, x0:x1]
        ovs, ous = np.nonzero(obj_m)
        if len(ous) >= 3:
            obj_pts = back_project_pixels(ous + x0, ovs + y0, d_crop[ovs, ous], calibration)
            obj_z_bounds = _fast_quantile_bounds(obj_pts[:, 2], LOW_Q, HIGH_Q)
    if obj_z_bounds is not None:
        obj_z_lo, obj_z_hi = obj_z_bounds
        in_range = (ring_zs >= float(obj_z_lo) - RING_BELOW_M) & (ring_zs <= float(obj_z_hi) + RING_ABOVE_M)
        ring_zs = ring_zs[in_range]
    return _consistent_ring_z(ring_zs)


def _consistent_ring_z(ring_zs: np.ndarray) -> Optional[float]:
    """Median z of the dominant consistent surface among ring heights (gap clustering + MAD)."""
    zs = np.sort(np.asarray(ring_zs, dtype=np.float64))
    if len(zs) < RING_MIN_CONSISTENT:
        return None
    # Split into surfaces at height gaps; keep the most populated one (ties -> the higher surface)
    breaks = np.flatnonzero(np.diff(zs) > RING_CLUSTER_GAP_M) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(zs)]])
    sizes = ends - starts
    best = int(np.flatnonzero(sizes == sizes.max())[-1])
    cluster = zs[starts[best] : ends[best]]
    med = float(np.median(cluster))
    mad = 1.4826 * float(np.median(np.abs(cluster - med)))
    cluster = cluster[np.abs(cluster - med) <= max(0.006, 3.0 * mad)]
    if len(cluster) < RING_MIN_CONSISTENT:
        return None
    return float(np.median(cluster))


_SIGNS = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def project_box_roi(frame: RGBDFrame, center: Sequence[float], half_extent: Sequence[float]
                    ) -> Optional[tuple[int, int, int, int]]:
    """Conservative half-open image bounds of an axis-aligned world box."""
    h, w = frame.depth.shape[:2]
    cal = frame.calibration
    corners = np.asarray(center) + _SIGNS * half_extent
    uv, corner_depth = project_world_points(corners, cal)
    in_front = corner_depth > NEAR_M
    if not np.any(in_front):
        return None
    uv_f = uv[in_front]
    if not np.all(in_front):
        # Part of the box is behind the camera: fall back to the full image extent
        u0, v0, u1, v1 = 0, 0, w, h
    else:
        u0 = int(math.floor(float(np.min(uv_f[:, 0])))) - 1
        u1 = int(math.ceil(float(np.max(uv_f[:, 0])))) + 2
        v0 = int(math.floor(float(np.min(uv_f[:, 1])))) - 1
        v1 = int(math.ceil(float(np.max(uv_f[:, 1])))) + 2
    u0, v0 = max(0, u0), max(0, v0)
    u1, v1 = min(w, u1), min(h, v1)
    if u1 <= u0 or v1 <= v0:
        return None

    return u0, v0, u1, v1


def build_held_object_mask(
    frame: RGBDFrame,
    robot_state: Optional[RobotState],
    *,
    held_radius_m: float = 0.085,
    depth_margin_m: float = 0.09,
    grasp_zone_z: tuple[float, float] = (-0.065, 0.055),
    table_z: Optional[float] = None,
    table_clearance_m: float = 0.022,
    dilate_px: int = 3,
) -> Optional[np.ndarray]:
    """Pixels of ``frame`` showing what the gripper currently holds (``(H, W)`` bool).

    Returns ``None`` when ``robot_state`` is missing or the gripper is not holding anything.
    The held object is modelled as a vertical cylinder of radius ``held_radius_m`` bounded in
    world Z to ``[z_lo, z_hi]`` around the grasp point ``robot_state.eef_pose[:3]`` (with no
    bottom spherical endcap). When ``table_z`` is provided, ``z_lo`` is clamped above
    ``table_z + table_clearance_m`` so tabletop zones and plates are never masked during
    placement descent. Its 3D bounding box is projected into ``frame.calibration`` to get the
    image footprint; inside it, a pixel belongs to the held object when its valid depth is
    consistent with the grasp point's camera distance (``|depth - d_tcp| <= depth_margin_m``)
    AND its back-projected world point lies inside the cylinder.
    The mask is dilated by ``dilate_px`` pixels to swallow silhouette edges.
    """
    if robot_state is None or not bool(robot_state.is_holding_object):
        return None
    if robot_state.eef_pose is None or len(robot_state.eef_pose) < 3:
        return None
    depth = np.asarray(frame.depth)
    h, w = depth.shape[:2]
    out = np.zeros((h, w), dtype=bool)
    cal = frame.calibration
    tcp = np.asarray(robot_state.eef_pose[:3], dtype=np.float64)
    r = float(max(1e-3, held_radius_m))
    z_lo = float(tcp[2] + min(grasp_zone_z))
    z_hi = float(tcp[2] + max(grasp_zone_z))
    if table_z is not None:
        z_lo = max(z_lo, float(table_z) + float(table_clearance_m))
    if z_hi <= z_lo:
        return out

    roi = project_box_roi(frame, (tcp[0], tcp[1], (z_lo + z_hi) / 2),
                          (r, r, (z_hi - z_lo) / 2))
    if roi is None:
        return out
    u0, v0, u1, v1 = roi
    _, d_tcp_arr = project_world_points(tcp[None, :], cal)
    d_tcp = float(d_tcp_arr[0])
    d_roi = depth[v0:v1, u0:u1]
    cand = valid_depth_mask(d_roi)
    if d_tcp > NEAR_M:
        cand &= np.abs(d_roi - d_tcp) <= float(depth_margin_m)
    vs, us = np.nonzero(cand)
    if len(us) == 0:
        return out
    pts = back_project_pixels(us + u0, vs + v0, d_roi[vs, us].astype(np.float64), cal)
    dx = pts[:, 0] - tcp[0]
    dy = pts[:, 1] - tcp[1]
    inside = ((dx * dx + dy * dy) <= r * r) & (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
    if not np.any(inside):
        return out
    out[vs[inside] + v0, us[inside] + u0] = True
    if dilate_px > 0:
        k = 2 * int(dilate_px) + 1
        patch = out[max(0, v0-dilate_px):v1+dilate_px, max(0, u0-dilate_px):u1+dilate_px]
        patch[:] = cv2.dilate(patch.view(np.uint8), np.ones((k, k), np.uint8))
    return out


def _label_tokens(label: str) -> list[str]:
    return str(label).replace("_", " ").replace("-", " ").lower().split()


def labels_compatible(label_a: str, label_b: str) -> bool:
    """Generic label compatibility for cross-view fusion / track association.

    Labels match when equal after normalization (case, ``_`` / ``-`` / whitespace), or when they
    share identical modifiers (e.g. color) and both head nouns are compact solid primitives that a
    single view can confuse (``"<c> cube"`` vs ``"<c> cylinder"``).
    """
    if label_a == label_b:
        return True
    ta, tb = _label_tokens(label_a), _label_tokens(label_b)
    if not ta or not tb:
        return False
    if ta == tb:
        return True
    return (
        len(ta) >= 2
        and ta[:-1] == tb[:-1]
        and ta[-1] in _PRIMITIVE_SOLIDS
        and tb[-1] in _PRIMITIVE_SOLIDS
    )


_labels_compatible = labels_compatible


def is_flat_scene_object(obj: SceneObject, *, table_z: float = 0.0) -> bool:
    """Whether a tracked object is a flat surface patch (thin bbox or centre hugging the table)."""
    return float(obj.bbox_xyz[2]) <= FLAT_DZ_M or (float(obj.pos_xyz[2]) - table_z) <= 0.5 * FLAT_DZ_M


def _color_distance(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> float:
    return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2)


def _yaw_to_quat_xyzw(yaw_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * yaw_rad
    qz = math.sin(half)
    qw = math.cos(half)
    if qw < 0.0:
        qz, qw = -qz, -qw
    return (0.0, 0.0, float(qz), float(qw))


def estimate_3d_box_and_centroid(
    points_world: np.ndarray,
    *,
    camera_origins: Optional[Sequence[np.ndarray]] = None,
    ring_zs: Optional[Sequence[float]] = None,
    table_z: float = 0.0,
    is_flat_hint: bool = False,
    is_holding_object: bool = False,
    gripper_xy: Optional[tuple[float, float]] = None,
    stacked_support_z: Optional[float] = None,
    is_bowl: bool = False,
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float, float],
]:
    """Compute 3D centroid, bounding box extent, and orientation from fused world points.

    Handles single-view and top-down visible surface bias:
    - Uses robust percentile bounds (``LOW_Q``..``HIGH_Q``) in the XY footprint rather than
      raw point median, preventing front side-face pixel density from pulling the XY center
      toward the camera.
    - When ``ring_zs`` (surrounding surface heights computed outside ``robot_mask``) are
      available and lie cleanly beneath the object top, anchors resting / top-only objects
      to ``support_z = surrounding_ring_z`` (supporting raised shelves, plates, and counters
      in LIBERO as well as flat tabletops), falling back to ``table_z`` only when surrounding
      ring depth is unavailable.
    - Preserves accurate elevated z for held objects (within 4 cm XY of a holding gripper)
      and stacked objects (``z_min > table_z + 0.035`` directly above another object).
    """
    pts = np.asarray(points_world, dtype=np.float64)
    if len(pts) == 0:
        raise ValueError("points_world must be non-empty")

    if len(pts) == 1:
        p = pts[0]
        return (
            (float(p[0]), float(p[1]), float(p[2])),
            (0.01, 0.01, 0.01),
            (0.0, 0.0, 0.0, 1.0),
        )

    # 1. XY footprint, PCA orientation, and bounding box
    xy = pts[:, :2]
    med_xy = _partition_median(xy)
    centered = xy - med_xy
    if len(xy) >= 4:
        cov = np.cov(centered.T)
        _, vecs = np.linalg.eigh(cov)
        axis_major = vecs[:, 1]
        axis_minor = vecs[:, 0]
        # Ensure right-handed basis in XY
        if axis_major[0] * axis_minor[1] - axis_major[1] * axis_minor[0] < 0.0:
            axis_minor = -axis_minor

    else:
        axis_major = np.array([1.0, 0.0])
        axis_minor = np.array([0.0, 1.0])

    maj_lo, maj_hi = _fast_quantile_bounds(centered @ axis_major, LOW_Q, HIGH_Q)
    min_lo, min_hi = _fast_quantile_bounds(centered @ axis_minor, LOW_Q, HIGH_Q)
    len_maj = max(0.004, maj_hi - maj_lo)
    len_min = max(0.004, min_hi - min_lo)
    is_round = len_maj / max(len_min, 1e-6) < ROUND_RATIO

    if is_round:
        # Use world-aligned bounds for symmetric / near-square footprints to avoid yaw jitter
        x_lo, x_hi = _fast_quantile_bounds(xy[:, 0], LOW_Q, HIGH_Q)
        y_lo, y_hi = _fast_quantile_bounds(xy[:, 1], LOW_Q, HIGH_Q)
        cx = 0.5 * float(x_lo + x_hi)
        cy = 0.5 * float(y_lo + y_hi)
        bbox_x = float(max(0.004, x_hi - x_lo))
        bbox_y = float(max(0.004, y_hi - y_lo))
        quat_xyzw = (0.0, 0.0, 0.0, 1.0)
    else:
        # Canonicalize local X axis to lie within (-pi/4, pi/4] of world +X so that
        # axis-aligned objects (whether elongated along X or Y) keep identity quaternion
        # and world-consistent (bbox_x, bbox_y) ordering without 90-degree flips.
        yaw_maj = math.atan2(float(axis_major[1]), float(axis_major[0]))
        while yaw_maj <= -0.5 * math.pi:
            yaw_maj += math.pi
        while yaw_maj > 0.5 * math.pi:
            yaw_maj -= math.pi

        if abs(yaw_maj) <= 0.25 * math.pi:
            local_x_axis = axis_major if axis_major[0] >= 0 else -axis_major
            bbox_x, bbox_y = len_maj, len_min
        else:
            local_x_axis = axis_minor if axis_minor[0] >= 0 else -axis_minor
            bbox_x, bbox_y = len_min, len_maj

        yaw_local = math.atan2(float(local_x_axis[1]), float(local_x_axis[0]))
        # Swapping or reversing PCA axes leaves the world-space midpoint unchanged.
        center_xy = med_xy + axis_major * (0.5 * (maj_lo + maj_hi)) + axis_minor * (0.5 * (min_lo + min_hi))
        cx, cy = float(center_xy[0]), float(center_xy[1])
        if abs(yaw_local) < math.radians(3.0):
            quat_xyzw = (0.0, 0.0, 0.0, 1.0)
        else:
            quat_xyzw = _yaw_to_quat_xyzw(yaw_local)

    # 2. Z extent and visible-surface / top-down bias compensation
    z_lo, z_hi = _fast_quantile_bounds(pts[:, 2], LOW_Q, HIGH_Q)
    z_min_raw = float(z_lo)
    z_max = float(z_hi)
    vis_dz = max(0.0, z_max - z_min_raw)

    has_ring_support = False
    support_z = table_z
    if ring_zs:
        valid_rings = [
            float(rz)
            for rz in ring_zs
            if math.isfinite(rz)
            and rz < z_max - 0.004
            # Bowl masks can include low pixels through the opening or below
            # the lip of an untracked plate. Trust a consistent raised ring.
            and (rz <= z_min_raw + 0.015 or (is_bowl and rz > table_z + 0.025))
            and rz >= table_z - 0.015
        ]
        if valid_rings:
            if is_bowl:
                # Another camera may see the tabletop beyond the plate.
                elevated = [rz for rz in valid_rings if rz > table_z + 0.025]
                valid_rings = elevated or valid_rings
            ring_med = float(np.median(valid_rings))
            has_ring_support = True
            if abs(ring_med - table_z) <= 0.005:
                support_z = table_z
            else:
                support_z = max(table_z, ring_med)

    is_held = (
        bool(is_holding_object)
        and gripper_xy is not None
        and math.hypot(cx - gripper_xy[0], cy - gripper_xy[1]) <= 0.04
    )

    if is_flat_hint:
        z_base = max(support_z, min(z_min_raw, z_max))
        if z_base - support_z < 0.010:
            z_base = support_z
        height = max(0.002, z_max - z_base)
        cz = z_base + 0.5 * height
    elif not is_held and is_bowl and support_z > table_z + 0.025:
        z_base = support_z
        height = z_max - z_base
        cz = z_base + 0.5 * height
    elif stacked_support_z is not None and z_min_raw > table_z + 0.035:
        # Stacked on top of another tracked object directly beneath in XY
        z_base = max(table_z, float(stacked_support_z))
        height = max(0.004, z_max - z_base)
        cz = z_base + 0.5 * height
    elif (
        not is_held
        and (z_max - support_z) <= 0.12
        and z_max > support_z + 0.004
        and (has_ring_support or (z_max - table_z) <= 0.12)
    ):
        # Resting object (not held by gripper, not stacked): anchor lower z bound to
        # surrounding surface `support_z` (from ring depth when available, falling back to
        # `table_z` only when ring depth is unavailable) so top-down wrist views, partially
        # arm-occluded views, and raised shelves/plates stay accurate without upward bias.
        z_base = support_z
        height = max(0.004, z_max - z_base)
        cz = 0.5 * (z_base + z_max)
    elif (
        not is_held
        and vis_dz < TOP_ONLY_THIN_M
        and (z_max - support_z) > TOP_ONLY_THIN_M
        and (z_max - support_z) <= TOP_ONLY_MAX_HEIGHT_M
    ):
        z_base = support_z
        height = max(0.004, z_max - z_base)
        cz = z_base + 0.5 * height
    else:
        z_base = max(z_min_raw, support_z if has_ring_support else table_z)
        if not is_held and z_base > support_z and (z_base - support_z) <= 0.020 and (z_max - support_z) > 0.022:
            z_base = support_z
        height = max(0.004, z_max - z_base)
        cz = z_base + 0.5 * height

    # 3. Single-view near-horizontal thin-face interior compensation
    if camera_origins is not None and len(camera_origins) == 1 and not is_flat_hint and height > 0.025:
        cam_o = np.asarray(camera_origins[0], dtype=np.float64)
        ray_xy = np.array([cx - cam_o[0], cy - cam_o[1]], dtype=np.float64)
        ray_norm = float(np.linalg.norm(ray_xy))
        if ray_norm > 1e-4:
            ray_dir = ray_xy / ray_norm
            along = (xy - np.array([cx, cy])) @ ray_dir
            near, far = _fast_quantile_bounds(along, LOW_Q, HIGH_Q)
            depth_thickness = far - near
            if depth_thickness < 0.010:
                nudge = min(0.010, 0.25 * min(max(bbox_x, bbox_y), height))
                cx += float(ray_dir[0] * nudge)
                cy += float(ray_dir[1] * nudge)

    return (
        (float(cx), float(cy), float(cz)),
        (float(bbox_x), float(bbox_y), float(height)),
        quat_xyzw,
    )


def _is_flat_measurement(
    z_lo: float,
    z_hi: float,
    ring_zs: Sequence[float],
    table_z: float,
) -> bool:
    """Flat surface patch: thin visible extent (``dz <= FLAT_DZ_M``) lying on its support surface."""
    if (z_hi - z_lo) > FLAT_DZ_M:
        return False
    support = table_z
    below = [float(rz) for rz in ring_zs if math.isfinite(rz) and rz <= z_lo + 0.015 and rz >= table_z - 0.015]
    if below:
        support = max(table_z, float(np.median(below)))
    return (z_hi - support) <= FLAT_TOP_ABOVE_SUPPORT_M


def fuse_multiview_detections(
    view_detections: Sequence[ViewDetection3D],
    *,
    same_m: float = SAME_M,
    same_share: float = SAME_SHARE,
    table_z: float = 0.0,
    robot_state: Optional[RobotState] = None,
    existing_objects: Optional[Sequence[SceneObject]] = None,
    workspace_bounds: Optional[dict[str, tuple[float, float]]] = None,
) -> list[FusedObservation3D]:
    """Fuse per-camera 3D detections of the same physical object across multiple views.

    Matches `rua_harness/vision/rgbd.py:_group`:
    - Processes candidates best-score first.
    - Groups at most one detection per camera when labels are compatible and 3D medians
      agree within ``max(same_m, same_share * max_span)`` (or color + tighter proximity).
    - Processes fused groups bottom-up in ``z_max`` so stacked cubes recognize the lower
      supporting object while non-stacked tabletop objects anchor cleanly to ``table_z``.
    """
    axis_indices = {"x": 0, "y": 1, "z": 2}
    bounds = [(axis_indices[axis], lo, hi) for axis, (lo, hi) in (workspace_bounds or {}).items()]
    valid_dets = [d for d in view_detections if len(d.points_world) > 0]
    if not valid_dets:
        return []

    groups: list[list[ViewDetection3D]] = []
    for det in sorted(valid_dets, key=lambda d: (-d.score, -len(d.points_world))):
        m = det.median_xyz
        if m is None or any(not lo <= m[i] <= hi for i, lo, hi in bounds):
            continue
        best_group: Optional[list[ViewDetection3D]] = None
        best_dist = float("inf")
        for g in groups:
            if any(o.cam_name == det.cam_name for o in g):
                continue
            if not any(_labels_compatible(det.label, o.label) for o in g):
                continue
            gm = g[0].median_xyz if len(g) == 1 else _partition_median(
                np.concatenate([o.points_world for o in g], axis=0)
            )
            max_span = max(det.span_m, max(o.span_m for o in g))
            gate = max(same_m, same_share * max_span)
            dist = float(np.linalg.norm(gm - m))
            if dist <= gate and dist < best_dist:
                if det.label != g[0].label and _color_distance(det.color_rgb, g[0].color_rgb) > 0.45:
                    continue
                best_dist = dist
                best_group = g
        if best_group is None:
            groups.append([det])
        else:
            best_group.append(det)

    is_holding = bool(robot_state is not None and robot_state.is_holding_object)
    gripper_xy: Optional[tuple[float, float]] = None
    if robot_state is not None and len(robot_state.eef_pose) >= 2:
        gripper_xy = (float(robot_state.eef_pose[0]), float(robot_state.eef_pose[1]))

    # Known elevated support surfaces: (label, x, y, radius_xy, z_top)
    supports: list[tuple[str, float, float, float, float]] = []
    if existing_objects:
        for obj in existing_objects:
            if is_flat_scene_object(obj, table_z=table_z):
                continue
            z_top = float(obj.pos_xyz[2]) + 0.5 * float(obj.bbox_xyz[2])
            if z_top > table_z + 0.025:
                rad = 0.5 * max(float(obj.bbox_xyz[0]), float(obj.bbox_xyz[1]))
                supports.append((obj.label, float(obj.pos_xyz[0]), float(obj.pos_xyz[1]), rad, z_top))

    # Prepare group point clouds and sort bottom-up by z_max so lower objects register as supports first
    prepared: list[tuple[float, float, np.ndarray, list[ViewDetection3D], ViewDetection3D]] = []
    for g in groups:
        pts = np.concatenate([o.points_world for o in g], axis=0)
        z_lo, z_hi = _fast_quantile_bounds(pts[:, 2], LOW_Q, HIGH_Q)
        best_view = max(g, key=lambda o: (o.score, len(o.points_world)))
        prepared.append((float(z_hi), float(z_lo), pts, g, best_view))
    prepared.sort(key=lambda item: item[0])

    fused: list[FusedObservation3D] = []
    for z_hi, z_lo, pts, g, best_view in prepared:
        label = best_view.label
        ring_zs = [o.ring_z for o in g if o.ring_z is not None]
        is_flat_hint = _is_flat_measurement(z_lo, z_hi, ring_zs, table_z)

        stacked_support_z: Optional[float] = None
        if not is_flat_hint and z_lo > table_z + 0.035 and supports:
            med_xy = _partition_median(pts[:, :2])
            for sup_label, sx, sy, srad, sz_top in supports:
                if sup_label == label:
                    continue
                if sz_top >= z_hi - 0.015 or sz_top > z_lo + 0.015:
                    continue
                if math.hypot(float(med_xy[0]) - sx, float(med_xy[1]) - sy) <= max(0.04, srad + 0.02):
                    if stacked_support_z is None or sz_top > stacked_support_z:
                        stacked_support_z = sz_top

        cam_origins = [o.camera_origin for o in g]
        pos_xyz, bbox_xyz, quat_xyzw = estimate_3d_box_and_centroid(
            pts,
            camera_origins=cam_origins,
            ring_zs=ring_zs,
            table_z=table_z,
            is_flat_hint=is_flat_hint,
            is_holding_object=is_holding,
            gripper_xy=gripper_xy,
            stacked_support_z=stacked_support_z,
            is_bowl="bowl" in label.lower(),
        )
        if any(not lo <= pos_xyz[i] <= hi for i, lo, hi in bounds):
            continue

        if not is_flat_hint:
            obj_z_top = pos_xyz[2] + 0.5 * bbox_xyz[2]
            if obj_z_top > table_z + 0.025:
                obj_rad = 0.5 * max(bbox_xyz[0], bbox_xyz[1])
                supports.append((label, pos_xyz[0], pos_xyz[1], obj_rad, obj_z_top))

        # Combine confidence across views: noisy-OR capped at 0.99
        miss_prob = 1.0
        for o in g:
            miss_prob *= max(0.0, 1.0 - min(0.99, max(0.0, o.score)))
        combined_conf = min(0.99, max(best_view.score, 1.0 - miss_prob))

        # Point-weighted average RGB color
        total_w = float(sum(len(o.points_world) for o in g))
        r = sum(o.color_rgb[0] * len(o.points_world) for o in g) / total_w
        gr = sum(o.color_rgb[1] * len(o.points_world) for o in g) / total_w
        b = sum(o.color_rgb[2] * len(o.points_world) for o in g) / total_w

        # Keep all four fields from the same view to avoid inconsistent axes
        # and contours or a widened footprint from camera registration error.
        shape = max(g, key=lambda o: (len(o.points_world), o.score))
        fused.append(
            FusedObservation3D(
                label=label,
                pos_xyz=pos_xyz,
                quat_xyzw=quat_xyzw,
                bbox_xyz=bbox_xyz,
                conf=float(combined_conf),
                color_rgb=(float(r), float(gr), float(b)),
                num_points=int(len(pts)),
                views=sorted({o.cam_name for o in g}),
                points_xyz=shape.points_xyz,
                obb_size_xy=shape.obb_size_xy,
                obb_yaw_rad=shape.obb_yaw_rad,
                contour_xy=shape.contour_xy,
            )
        )

    return suppress_cross_label_ghosts(fused)


def suppress_cross_label_ghosts(
    fused: Sequence[FusedObservation3D],
    *,
    dist_m: float = 0.035,
    z_dist_m: float = 0.035,
    low_conf: float = 0.50,
) -> list[FusedObservation3D]:
    """Suppress low-confidence cross-label duplicates sitting on the same 3D centroid."""
    ordered = sorted(fused, key=lambda o: (-o.conf, -o.num_points, o.label))
    kept: list[FusedObservation3D] = []
    for cand in ordered:
        duplicate = False
        cx, cy, cz = cand.pos_xyz
        for prev in kept:
            if _labels_compatible(cand.label, prev.label):
                continue
            px, py, pz = prev.pos_xyz
            if math.hypot(cx - px, cy - py) <= dist_m and abs(cz - pz) <= z_dist_m:
                if cand.conf <= low_conf or cand.conf <= prev.conf * 0.85:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(cand)
    return kept
