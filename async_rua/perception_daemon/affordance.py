"""World-space features derived from tracked boxes or segmented surface samples."""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from async_rua.contracts.types import RGBDFrame, SceneObject
from async_rua.contracts.types_v3 import SceneObjectV3, XYZ
from .geometry_3d import back_project_pixels, project_box_roi, valid_depth_mask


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


def principal_yaw(points: np.ndarray, fallback: float) -> float:
    """Planar major axis, modulo pi. Round objects retain the registered heading."""
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    (xx, xy_cov), (_, yy) = xy.T @ xy
    if math.hypot(xx - yy, 2 * xy_cov) <= .15 * (xx + yy):
        return fallback
    return .5 * math.atan2(2 * xy_cov, xx - yy)


_RIM_GRASP_LABELS = ("bowl", "cup", "mug", "pot", "pan", "rim")
_MUG_CUP_LABELS = ("cup", "mug", "pot")
_SURFACE_NO_RIM_LABELS = (
    "plate", "tray", "basket", "stove", "burner", "table", "cabinet",
    "shelf", "drawer", "microwave", "caddy", "rack", "mat", "pad", "coaster", "fixture",
)


def compute_affordances(obj: SceneObject, short_id: str = "o1", *,
                        frame: RGBDFrame | None = None, points: np.ndarray | None = None,
                        tcp_xyz: XYZ = (0., 0., 0.),
                        affordance_profile: str = "v26") -> SceneObjectV3:
    out = SceneObjectV3.from_v1(obj, short_id=short_id)
    out.version = obj.last_seen_ns
    x, y, z = obj.pos_xyz
    w, d, h = obj.bbox_xyz
    qx, qy, qz, qw = obj.quat_xyzw
    yaw = math.atan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
    top = z + h/2
    width = min(w, d)
    if points is None and frame is not None:
        points = box_points(frame, obj)
    if points is not None:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) >= 12:
            low, high = np.percentile(pts, [2, 98], axis=0)
            top = float(high[2])
            core = pts[((pts >= low) & (pts <= high)).all(axis=1)]
            if len(core) >= 8:
                yaw = principal_yaw(core, yaw)
                span = float(np.ptp(core[:, :2] @ [-math.sin(yaw), math.cos(yaw)]))
                if span > .001:
                    width = span
    out.top_z = top
    out.grasp_width, out.grasp_yaw = width, yaw
    anchors = out.anchors
    anchors["top"] = (x, y, top)
    anchors["grip"] = (x, y, max(z, top - 0.025))
    label = obj.label.lower()
    if affordance_profile == "legacy":
        if any(s in label for s in ("bowl", "cup", "mug", "pot", "plate", "pan", "tray", "basket", "rim")):
            out.rim_z = top
            rim = dict(north=(x, y+d/2, top), south=(x, y-d/2, top),
                       east=(x+w/2, y, top), west=(x-w/2, y, top))
            anchors.update({"rim_" + k: v for k, v in rim.items()})
            anchors["rim"] = anchors["rim_nearest"] = min(rim.values(), key=lambda p: math.dist(p, tcp_xyz))
    else:
        if (any(s in label for s in _RIM_GRASP_LABELS)
                and not any(s in label for s in _SURFACE_NO_RIM_LABELS)):
            drop_z = min(0.016, 0.25 * h) if any(s in label for s in _MUG_CUP_LABELS) else min(0.012, 0.25 * h)
            inset_xy = min(0.004, 0.06 * min(w, d))
            rim_z = max(z, top - drop_z)
            rx = max(0.005, w / 2 - inset_xy)
            ry = max(0.005, d / 2 - inset_xy)
            out.rim_z = rim_z
            rim = dict(north=(x, y+ry, rim_z), south=(x, y-ry, rim_z),
                       east=(x+rx, y, rim_z), west=(x-rx, y, rim_z))
            anchors.update({"rim_" + k: v for k, v in rim.items()})
            anchors["rim"] = anchors["rim_nearest"] = min(rim.values(), key=lambda p: math.dist(p, tcp_xyz))
    if "handle" in label or "knob" in label:
        anchors["handle"] = obj.pos_xyz
    elif any(s in label for s in ("mug", "pan", "drawer", "door", "cabinet", "pot")):
        # Approximate the exposed face when there is no separate handle track.
        anchors["handle"] = min(((x-w/2, y, z), (x+w/2, y, z), (x, y-d/2, z), (x, y+d/2, z)),
                                key=lambda p: math.dist(p, tcp_xyz))
    return out


def enrich_scene(objects: Iterable[SceneObject], *, ids: dict[str, str] | None = None,
                 tcp_xyz: XYZ = (0., 0., 0.),
                 affordance_profile: str = "v26") -> list[SceneObjectV3]:
    """Pass the same id table across ticks so disappearing tracks never renumber survivors."""
    ids = {} if ids is None else ids
    scene = []
    for obj in sorted(objects, key=lambda o: o.obj_id):
        key = ids.setdefault(obj.obj_id, f"o{len(ids)+1}")
        scene.append(compute_affordances(obj, key, tcp_xyz=tcp_xyz, affordance_profile=affordance_profile))
    return scene
