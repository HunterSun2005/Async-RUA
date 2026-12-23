"""Reconstruct the observations visible before an assistant turn using only prompt text."""
from __future__ import annotations

import math
import re

_XYZ = r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)"
_OBJECT = re.compile(r"(o\d+)\s+(.+?)\s+" + _XYZ + r"\s+(\w+)\s+id=([\d.]+)(?:\s+([\w,]+))?")
_TCP = re.compile(r"\btcp=" + _XYZ + r"(?:\s+holding=([01])\s+width=(\d+))?")


def _metres(xyz):
    return [int(x)/1000 for x in xyz]


def reconstruct_turn_context_from_messages(messages, assistant_index) -> dict:
    """Apply S2 and S4 rows in order, ignoring assistant actions and predicted TCPs.

    The scene lists anchor names without their coordinates. Using the object centre
    for those anchors preserves same-anchor offsets but approximates comparisons
    across anchors. Neither object nor wrist orientation is observable in the text.
    """
    objects = {}
    pose, holding, width = None, False, None
    for message in messages[:assistant_index]:
        if message.get("role", "user") != "user":
            continue
        content = message["content"]
        if isinstance(content, list):
            content = "\n".join(part["text"] for part in content if "text" in part)
        for line in content.splitlines():
            line = line.strip()
            obj = _OBJECT.match(line)
            if obj:
                oid, label, x, y, z, status, conf, names = obj.groups()
                xyz = _metres((x, y, z))
                anchors = {name: xyz for name in (names or "center").split(",")}
                anchors["center"] = xyz
                objects[oid] = dict(short_id=oid, obj_id=oid, label=label, status=status,
                                    pos_xyz=xyz, top_z=xyz[2], rim_z=xyz[2] if "rim" in anchors else None,
                                    anchors=anchors, quat_xyzw=[0, 0, 0, 1], bbox_xyz=[0, 0, 0],
                                    age_ms=0, id_conf=float(conf), conf=float(conf))
                continue
            tcp = _TCP.search(line)
            if tcp and not line.startswith("[PREDICTED_END]") and (tcp[4] or line.startswith("!FLUSH")):
                pose = [*_metres(tcp.groups()[:3]), 0, 0, 0, 1]
                if tcp[4] is not None:
                    holding, width = tcp[4] == "1", int(tcp[5])/1000

    delta = None
    held = next((o for o in objects.values() if o["status"] == "held"), None)
    if holding and held and pose:
        xy = [held["pos_xyz"][k]-pose[k] for k in (0, 1)]
        if math.hypot(*xy) <= .08:
            delta = xy
    return dict(objects=list(objects.values()), eef_pose=pose, holding=holding, gripper_width=width,
                held_delta_xy=delta, place_frame="obj", bound_source="text", anchors_partial=True)
