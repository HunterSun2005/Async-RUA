"""Tabletop topology in viewer-aligned coordinates via SpatialFrame."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

from async_rua.contracts.types_v3 import SceneObjectV3


@dataclass(frozen=True, slots=True)
class SpatialFrame:
    """Viewer-plane right and away (into-scene) unit vectors in world XY."""

    right_xy: tuple[float, float] = (0.0, 1.0)
    away_xy: tuple[float, float] = (-1.0, 0.0)


# LIBERO / FR3 agentview looks from +x toward the robot at origin:
# image right is +y (robot left), image up/away is -x (toward robot).
LIBERO_FRAME = SpatialFrame(right_xy=(0.0, 1.0), away_xy=(-1.0, 0.0))
# Legacy synthetic tabletop frame (+x right, +y away from viewer).
TABLE_XY_FRAME = SpatialFrame(right_xy=(1.0, 0.0), away_xy=(0.0, 1.0))


def frame_from_calibration(cal: Any) -> SpatialFrame:
    """Project camera +X (image right) and +Z (optical axis forward/away) onto world XY."""
    extr = getattr(cal, "extrinsic_c2w", None)
    if extr is None:
        return LIBERO_FRAME
    rot = np.asarray(extr, dtype=float)[:3, :3]
    if rot.shape != (3, 3):
        return LIBERO_FRAME
    rx, ry = float(rot[0, 0]), float(rot[1, 0])
    # Camera optical axis pointing forward/away into the scene (-Z in c2w).
    ax, ay = float(-rot[0, 2]), float(-rot[1, 2])
    rn = math.hypot(rx, ry)
    an = math.hypot(ax, ay)
    if rn < 1e-4 or an < 1e-4:
        return LIBERO_FRAME
    return SpatialFrame(right_xy=(rx / rn, ry / rn), away_xy=(ax / an, ay / an))


def _same_label_roles(objects: list[SceneObjectV3], frame: SpatialFrame) -> dict[str, str]:
    """Assign at most one concise disambiguation role per object in same-label groups."""
    active = [o for o in objects if o.status != "stale"]
    if not active:
        return {}
    all_r = [o.pos_xyz[0] * frame.right_xy[0] + o.pos_xyz[1] * frame.right_xy[1] for o in active]
    all_a = [o.pos_xyz[0] * frame.away_xy[0] + o.pos_xyz[1] * frame.away_xy[1] for o in active]
    med_r = float(np.median(all_r))
    med_a = float(np.median(all_a))

    by_label: dict[str, list[SceneObjectV3]] = defaultdict(list)
    for o in active:
        key = " ".join(o.label.lower().split())
        if key:
            by_label[key].append(o)

    roles: dict[str, str] = {}
    for group in by_label.values():
        if len(group) < 2:
            continue
        coords = []
        for o in group:
            r = o.pos_xyz[0] * frame.right_xy[0] + o.pos_xyz[1] * frame.right_xy[1]
            a = o.pos_xyz[0] * frame.away_xy[0] + o.pos_xyz[1] * frame.away_xy[1]
            coords.append((o.short_id, r, a, math.hypot(r - med_r, a - med_a)))
        if len(group) >= 3:
            by_center = sorted(coords, key=lambda c: c[3])
            if by_center[1][3] - by_center[0][3] >= 0.04:
                roles[by_center[0][0]] = "at_center"
        by_r = sorted(coords, key=lambda c: c[1])
        if by_r[1][1] - by_r[0][1] >= 0.04 and by_r[0][0] not in roles:
            roles[by_r[0][0]] = "leftmost"
        if by_r[-1][1] - by_r[-2][1] >= 0.04 and by_r[-1][0] not in roles:
            roles[by_r[-1][0]] = "rightmost"
        by_a = sorted(coords, key=lambda c: c[2])
        if by_a[1][2] - by_a[0][2] >= 0.04 and by_a[0][0] not in roles:
            roles[by_a[0][0]] = "frontmost"
        if by_a[-1][2] - by_a[-2][2] >= 0.04 and by_a[-1][0] not in roles:
            roles[by_a[-1][0]] = "backmost"
    return roles


def annotate_relations(
    objects: list[SceneObjectV3],
    *,
    frame: SpatialFrame = LIBERO_FRAME,
    max_rels_per_obj: int = 6,
    dup_max_rels_per_obj: int = 8,
) -> list[SceneObjectV3]:
    """Annotate in place using viewer-aligned XY axes and priority pruning."""
    roles = _same_label_roles(objects, frame)
    rx, ry = frame.right_xy
    ax, ay = frame.away_xy
    duplicate_labels = {
        label for label, group in _groups_by_label(objects).items() if len(group) >= 2
    }

    for obj in objects:
        rel = obj.relations
        rel.clear()
        if obj.status == "stale":
            continue
        x, y, z = obj.pos_xyz
        w, d, h = obj.bbox_xyz
        span_r = abs(w * rx) + abs(d * ry)
        span_a = abs(w * ax) + abs(d * ay)

        on_rels: list[str] = []
        spatial_rels: list[tuple[float, str]] = []
        peers: list[tuple[str, float, float]] = []

        for other in objects:
            if obj is other or other.status == "stale":
                continue
            ox, oy, oz = other.pos_xyz
            ow, od, oh = other.bbox_xyz
            dx, dy = ox - x, oy - y
            key = other.short_id
            top = other.top_z if other.top_z is not None else oz + oh / 2
            thin_support = oh <= 0.035
            z_tol = 0.032 if thin_support else 0.028
            xy_bonus = 0.0
            if obj.status == "occluded" or other.status == "occluded":
                z_tol += 0.010
                xy_bonus = 0.015 if obj.status == "occluded" else 0.009
            xy_x = (w / 2 + 0.015 if thin_support else 0.025) + xy_bonus
            xy_y = (d / 2 + 0.015 if thin_support else 0.025) + xy_bonus
            stacked = (
                z > oz + 0.008
                and abs((z - h / 2) - top) <= z_tol
                and abs(dx) <= ow / 2 + xy_x
                and abs(dy) <= od / 2 + xy_y
            )
            if stacked:
                on_rels.append("on:" + key)
                continue

            o_span_r = abs(ow * rx) + abs(od * ry)
            o_span_a = abs(ow * ax) + abs(od * ay)
            d_right = dx * rx + dy * ry
            d_away = dx * ax + dy * ay
            dist_xy = math.hypot(dx, dy)
            if d_right > max(0.015, (o_span_r + span_r) / 4):
                spatial_rels.append((dist_xy, "left_of:" + key))
            if d_away > max(0.015, (o_span_a + span_a) / 4):
                spatial_rels.append((dist_xy, "front_of:" + key))
            if abs((z - h / 2) - (oz - oh / 2)) < 0.025 and dx * dx + dy * dy > 0.0004:
                peers.append((key, dx, dy))

        between_rels: list[str] = []
        for (a, ax_p, ay_p), (b, bx_p, by_p) in combinations(sorted(peers), 2):
            # Opposite rays within ~17 degrees, including diagonal layouts.
            dot = ax_p * bx_p + ay_p * by_p
            if dot < 0 and abs(ax_p * by_p - ay_p * bx_p) <= -0.3 * dot:
                between_rels.append(f"between({a},{b})")

        ordered: list[str] = []
        ordered.extend(on_rels)
        if obj.short_id in roles:
            ordered.append(roles[obj.short_id])
        label_key = " ".join(obj.label.lower().split())
        if label_key in duplicate_labels:
            nearest = None
            for other in objects:
                if other is obj or other.status == "stale":
                    continue
                other_label = " ".join(other.label.lower().split())
                if other_label == label_key:
                    continue
                distance = math.dist(obj.pos_xyz[:2], other.pos_xyz[:2])
                if distance <= 0.25 and (nearest is None or distance < nearest[0]):
                    nearest = (distance, other.short_id)
            if nearest is not None and "on:" + nearest[1] not in on_rels:
                ordered.append("near:" + nearest[1])
        ordered.extend(between_rels)
        spatial_rels.sort(key=lambda item: item[0])
        ordered.extend(r for _, r in spatial_rels)
        limit = dup_max_rels_per_obj if label_key in duplicate_labels and max_rels_per_obj > 0 else max_rels_per_obj
        rel.extend(ordered[:limit] if limit > 0 else ordered)
    return objects


def _groups_by_label(objects: list[SceneObjectV3]) -> dict[str, list[SceneObjectV3]]:
    groups: dict[str, list[SceneObjectV3]] = defaultdict(list)
    for obj in objects:
        if obj.status != "stale":
            label = " ".join(obj.label.lower().split())
            if label:
                groups[label].append(obj)
    return groups
