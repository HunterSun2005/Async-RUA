"""World-space features derived from tracked boxes or segmented surface samples."""
from __future__ import annotations

import math
from collections.abc import Iterable

import cv2
import numpy as np

from async_rua.contracts.types import RGBDFrame, SceneObject
from async_rua.contracts.types_v3 import SceneObjectV3, XYZ
from .geometry_3d import back_project_pixels, compact_points, planar_geometry, project_box_roi, valid_depth_mask
from .spatial_graph import LIBERO_FRAME, SpatialFrame, frame_from_calibration


def box_points(frame: RGBDFrame, obj: SceneObject, margin_m: float = 0., *,
               max_samples: int | None = None) -> np.ndarray:
    """Back-project only unmasked depth samples inside a padded world box."""
    half = np.asarray(obj.bbox_xyz) * .5 + margin_m
    roi = project_box_roi(frame, obj.pos_xyz, half)
    if roi is None:
        return np.empty((0, 3))
    x, y, right, bottom = roi
    depth = frame.depth[y:bottom, x:right]
    valid = valid_depth_mask(depth)
    if frame.robot_mask is not None:
        valid &= ~np.asarray(frame.robot_mask[y:bottom, x:right], dtype=bool)
    pixels = np.flatnonzero(valid)
    if max_samples and len(pixels) > max_samples:
        # Uniform deterministic subsampling keeps near-field wrist views within a tick.
        pixels = pixels[np.linspace(0, len(pixels)-1, max_samples, dtype=int)]
    v, u = np.divmod(pixels, depth.shape[1])
    points = back_project_pixels(u+x, v+y, depth[v, u], frame.calibration)
    return points[(np.abs(points - obj.pos_xyz) <= half + 1e-6).all(axis=1)]


def _wrap_half_pi(angle: float) -> float:
    """Wrap planar orientation into (-pi/2, pi/2] (symmetric parallel-jaw grasp)."""
    while angle <= -0.5 * math.pi:
        angle += math.pi
    while angle > 0.5 * math.pi:
        angle -= math.pi
    return angle


def principal_yaw_with_conf(points: np.ndarray, fallback: float) -> tuple[float, float]:
    """Return (major_axis_yaw_rad, confidence) from planar point-cloud covariance.

    This is the major-axis heading used by wrist refinement. Grasp affordances
    use the OBB's minor-axis heading.
    Confidence equals the eigenvalue anisotropy in [0, 1] scaled by sample support,
    returning 0.0 for nearly isotropic/round objects.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) < 8:
        return fallback, 0.0
    xy = pts[:, :2] - pts[:, :2].mean(axis=0)
    (xx, xy_cov), (_, yy) = xy.T @ xy
    trace = xx + yy
    if trace <= 1e-12:
        return fallback, 0.0
    aniso = math.hypot(xx - yy, 2 * xy_cov) / trace
    if aniso <= 0.15:
        return fallback, 0.0
    sample_scale = min(1.0, len(pts) / 16.0)
    return _wrap_half_pi(0.5 * math.atan2(2 * xy_cov, xx - yy)), float(min(1.0, aniso) * sample_scale)


def principal_yaw(points: np.ndarray, fallback: float) -> float:
    """Planar major axis, modulo pi. Round objects retain the registered heading."""
    return principal_yaw_with_conf(points, fallback)[0]


_RIM_GRASP_LABELS = ("bowl", "cup", "mug", "pot", "pan", "rim")
_MUG_CUP_LABELS = ("cup", "mug", "pot")
_SURFACE_NO_RIM_LABELS = (
    "plate", "tray", "basket", "stove", "burner", "table", "cabinet",
    "shelf", "drawer", "microwave", "caddy", "rack", "mat", "pad", "coaster", "fixture",
)


def _rim_anchors(
    center: tuple[float, float], rim_z: float, contour: np.ndarray, inset: float, axes: SpatialFrame,
) -> dict[str, XYZ]:
    """Intersect rays from inside the polygon with its edges, then move inward."""
    right, away = np.asarray(axes.right_xy), np.asarray(axes.away_xy)
    directions = np.array([(0, 1), (0, -1), (1, 0), (-1, 0), -away, away, -right, right], float)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    origin = np.asarray(center)
    polygon = np.asarray(contour, dtype=float)
    if cv2.pointPolygonTest(polygon.astype(np.float32), tuple(map(float, center)), False) <= 0:
        # A partial mask can put the smoothed track center outside the visible hull.
        origin = polygon.mean(axis=0)
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    offsets = ((polygon - origin) * normals).sum(axis=1)
    denom = directions @ normals.T
    distances = np.full_like(denom, np.inf)
    np.divide(offsets, denom, out=distances, where=np.abs(denom) > 1e-10)
    distances[distances <= 0] = np.inf
    radii = np.maximum(0., distances.min(axis=1) - inset)
    xy = origin + directions * radii[:, None]
    names = ("north", "south", "east", "west", "front", "back", "left", "right")
    return {"rim_" + name: (float(u), float(v), rim_z) for name, (u, v) in zip(names, xy)}


def compute_affordances(obj: SceneObject, short_id: str = "o1", *,
                        frame: RGBDFrame | None = None, points: np.ndarray | None = None,
                        tcp_xyz: XYZ = (0., 0., 0.),
                        camera_frame: SpatialFrame | None = None,
                        camera_axes: SpatialFrame | None = None,
                        affordance_profile: str = "v26") -> SceneObjectV3:
    out = SceneObjectV3.from_v1(obj, short_id=short_id)
    out.version = obj.last_seen_ns
    x, y, z = obj.pos_xyz
    w, d, h = obj.bbox_xyz
    qx, qy, qz, qw = obj.quat_xyzw
    yaw = math.atan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
    top = z + h/2
    width = min(w, d)
    yaw_conf = 0.0
    if isinstance(obj, SceneObjectV3):
        out.obb_size_xy, out.obb_yaw_rad = obj.obb_size_xy, obj.obb_yaw_rad
        out.contour_xy = obj.contour_xy
        if points is None:
            points = obj.points_xyz
    if points is None and frame is not None:
        points = box_points(frame, obj, max_samples=2000)
    pts = np.empty((0, 3))
    if points is not None:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
    upper_z = rim_top = top
    if len(pts):
        out.points_xyz = compact_points(pts)
        upper_z, rim_top, top = map(float, np.percentile(pts[:, 2], [75, 90, 95]))
        # Flat tabletop plates (e.g. z~2-4 mm) can have p95 just under SAFE_Z_RANGE[0]=5 mm.
        if z >= 0.0 and top >= 0.0:
            top = max(top, 0.0055)
        if out.obb_size_xy is None or out.obb_yaw_rad is None or out.contour_xy is None:
            size, angle, hull = planar_geometry(pts[:, :2])
            if out.obb_size_xy is None:
                out.obb_size_xy = size
            if out.obb_yaw_rad is None:
                out.obb_yaw_rad = angle
            if out.contour_xy is None:
                out.contour_xy = hull
    if out.obb_size_xy is not None:
        width = out.obb_size_xy[0]
    if out.obb_yaw_rad is not None:
        yaw = out.obb_yaw_rad
        if out.obb_size_xy is not None and len(pts) >= 12:
            ratio = out.obb_size_xy[1] / max(width, 1e-4)
            yaw_conf = min(1., max(0., (ratio - 1.15) / .20))
    out.top_z = top
    out.grasp_width, out.grasp_yaw, out.grasp_yaw_conf = width, yaw, yaw_conf
    anchors = out.anchors
    if len(pts):
        # Use the inferred support plane even for a mask showing only the top.
        z = (min(z - h/2, top) + top) / 2
        h = 2 * (top - z)
    anchors["center"] = (x, y, z)
    anchors["top"] = (x, y, top)
    anchors["grip"] = (x, y, max(z, top - 0.025))
    label = obj.label.lower()
    legacy = affordance_profile == "legacy"
    rim_object = (any(s in label for s in _RIM_GRASP_LABELS + ("plate", "tray", "basket")) if legacy
                  else any(s in label for s in _RIM_GRASP_LABELS)
                  and not any(s in label for s in _SURFACE_NO_RIM_LABELS))
    if rim_object:
        axes = camera_axes or camera_frame or (frame_from_calibration(frame.calibration) if frame else LIBERO_FRAME)
        drop_z = min(0.016 if any(s in label for s in _MUG_CUP_LABELS) else 0.012, 0.25 * h)
        if legacy:
            out.rim_z = top
        elif len(pts):
            out.rim_z = rim_top - drop_z
        else:
            out.rim_z = max(z, top - drop_z)
        contour = out.contour_xy
        if not legacy and len(pts) >= 12 and getattr(obj, "contour_xy", None) is None:
            upper = pts[pts[:, 2] >= upper_z]
            _, _, lip = planar_geometry(upper[:, :2])
            if lip is not None:
                contour = lip
        if not legacy and contour is not None and len(contour) >= 3:
            polygon = np.asarray(contour)
            min_span = out.obb_size_xy[0] if out.obb_size_xy else float(np.ptp(polygon, axis=0).min())
            inset = min(0.004, 0.06 * min_span)
        else:
            polygon = np.array([(x-w/2, y-d/2), (x+w/2, y-d/2), (x+w/2, y+d/2), (x-w/2, y+d/2)])
            inset = 0. if legacy else min(0.004, 0.06 * min(w, d))
        rim = _rim_anchors((x, y), out.rim_z, polygon, inset, axes)
        anchors.update(rim)
        # Keep the default nearest choice among the four historical world anchors.
        anchors["rim"] = anchors["rim_nearest"] = min(
            (rim["rim_" + side] for side in ("north", "south", "east", "west")),
            key=lambda p: math.dist(p, tcp_xyz),
        )
    if "handle" in label or "knob" in label:
        anchors["handle"] = obj.pos_xyz
    elif any(s in label for s in ("mug", "pan", "drawer", "door", "cabinet", "pot")):
        # Approximate the exposed face when there is no separate handle track.
        anchors["handle"] = min(((x-w/2, y, z), (x+w/2, y, z), (x, y-d/2, z), (x, y+d/2, z)),
                                key=lambda p: math.dist(p, tcp_xyz))
    return out


def enrich_scene(objects: Iterable[SceneObject], *, ids: dict[str, str] | None = None,
                 tcp_xyz: XYZ = (0., 0., 0.),
                 frame: RGBDFrame | None = None,
                 affordance_profile: str = "v26") -> list[SceneObjectV3]:
    """Pass the same id table across ticks so disappearing tracks never renumber survivors."""
    ids = {} if ids is None else ids
    scene = []
    for obj in sorted(objects, key=lambda o: o.obj_id):
        key = ids.setdefault(obj.obj_id, f"o{len(ids)+1}")
        scene.append(compute_affordances(
            obj, key, frame=frame, tcp_xyz=tcp_xyz, affordance_profile=affordance_profile
        ))
    return scene
