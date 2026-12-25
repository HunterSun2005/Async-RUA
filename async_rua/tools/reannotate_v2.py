"""Cache initial SAM3 measurements and derive persistent, object-relative SFT views."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from async_rua.contracts.types import RGBDFrame, RobotState, SceneObject
from async_rua.contracts.types_v3 import PlanSegment, RefSpec
from async_rua.perception_daemon.affordance import compute_affordances
from async_rua.perception_daemon.geometry_3d import (
    ViewDetection3D, back_project_mask, estimate_surrounding_ring_z,
    fuse_multiview_detections, project_world_points,
)
from async_rua.perception_daemon.segmenters import (
    Sam3Segmenter, expand_seed_query_labels, extract_query_labels_from_instruction,
)
from async_rua.perception_daemon.spatial_graph import LIBERO_FRAME, annotate_relations, frame_from_calibration
from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.scheduler.streaming_engine import BindingError, LateBinder
from async_rua.tools import estimate_tokens, read_jsonl, scene_objects, write_row
from async_rua.tools.transpile_trace import (
    _arc_axis, _arc_point, _mm, _mode, _motions, _nearest, _orientation, _push_line,
    canonical_turns, compact_action_line,
)

CAM = "agentview"
DEFAULT_URL = "http://127.0.0.1:18301"


_SHARED_SERVER = None

_CAMERA_RIMS = ("rim_front", "rim_back", "rim_left", "rim_right")
_CONTAINER_LABELS = ("basket", "bowl", "plate", "tray", "box", "drawer", "cabinet", "caddy",
                     "bin", "pot", "rack", "microwave", "basin", "mug", "cup")
_TALL_FIXTURE_LABELS = ("cabinet", "microwave", "shelf", "rack", "stove")


def is_container_label(label: str) -> bool:
    text = str(label).casefold()
    return any(token in text for token in _CONTAINER_LABELS)


def is_oow_object(obj_or_dict, *, x_min=.04, x_max=.95, y_abs=.60,
                  z_max_table=.36, z_max_fixture=.50) -> bool:
    if isinstance(obj_or_dict, dict):
        xyz = obj_or_dict.get("pos_xyz", obj_or_dict.get("xyz", ()))
        status = obj_or_dict.get("status", "tracked")
        label = obj_or_dict.get("label", "")
    else:
        xyz = getattr(obj_or_dict, "pos_xyz", ())
        status = getattr(obj_or_dict, "status", "tracked")
        label = getattr(obj_or_dict, "label", "")
    if status == "held" or len(xyz) < 3:
        return False
    x, y, z = map(float, xyz[:3])
    z_max = z_max_fixture if any(token in str(label).casefold() for token in _TALL_FIXTURE_LABELS) else z_max_table
    return x < x_min or x > x_max or abs(y) > y_abs or z < -.05 or z > z_max


def extract_placement_landmark(instruction: str) -> str | None:
    text = " ".join(str(instruction).casefold().split())
    verbs = list(re.finditer(r"\b(?:place|put|set|drop|insert|stack|move)\b", text))
    if not verbs:
        return None
    clause = text[verbs[-1].start():]
    clause = re.split(r"\band\s+(?:close|turn|open|push)\b", clause, maxsplit=1)[0]
    prep = re.compile(
        r"\b(?:to\s+the\s+(?:left|right)\s+of|in\s+front\s+of|behind|next\s+to|inside|into|onto|under|near|beside|to|on|in)\b"
    )
    matches = list(prep.finditer(clause))
    if not matches:
        return None
    phrase = clause[matches[-1].end():].strip(" ,.")
    known = set(_CONTAINER_LABELS) | {"stove", "shelf", "table", "counter", "sink"}
    noun_matches = [m for m in re.finditer(r"\b[a-z][a-z-]*\b", phrase)
                    if m.group(0) in known]
    if noun_matches:
        return noun_matches[0].group(0)
    words = re.findall(r"[a-z][a-z-]*", phrase)
    return words[-1] if words else None


def _usable_label(label):
    label = label.strip().casefold()
    return bool(label) and not label.startswith("at (") and not re.search(r"points\s*\+\s*box", label)


def _initial_frame(ep):
    from rua_harness.benches.libero.server import Server
    from async_rua.sim_wallclock.libero_adapter import libero_camera_dict_to_calibration

    srv = _SHARED_SERVER
    owns = srv is None
    if owns:
        srv = Server()
    try:
        facts = srv.open(ep["task_id"], ep["seed"], profile="libero")["facts"]
        state = srv.sim.init_states[facts["init_state"]]
        digest = hashlib.sha256(np.asarray(state, dtype="<f8").tobytes()).hexdigest()
        if digest != ep["init_state_sha256"]:
            raise ValueError(f"initial state mismatch for {ep['episode_id']}")
        obs = srv.sim.observe(cams=[CAM], robot_mask=True)
        cal = libero_camera_dict_to_calibration(CAM, obs["cameras"][CAM])
        return RGBDFrame(cam_name=CAM, frame_seq=0, monotonic_ns=0, calibration=cal,
                         rgb=obs["images"][CAM], rgb_jpeg=b"", depth=obs["depth"][CAM],
                         robot_mask=obs["robot"][CAM])
    finally:
        if owns:
            srv.op_close()


def _pixel_hit(frame, target):
    uv, depth = project_world_points([target], frame.calibration)
    if depth[0] <= 0 or not np.isfinite(uv).all():
        return None
    h, w = frame.depth.shape[:2]
    u, v = (round((float(x)+.5)*384/n-.5) for x, n in zip(uv[0], (w, h)))
    key = (CAM, 0)
    binder = LateBinder(frames={key: frame}, frame_sizes={key: (384, 384)})
    try:
        # Share native_pixel, robot exclusion, depth patch and back-projection with inference.
        ref = RefSpec("pixel", cam=CAM, u=u, v=v, frame_seq=0)
        x, y = binder.native_pixel(ref, frame)
        patch = frame.depth[max(0, y-1):y+2, max(0, x-1):x+2]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if len(valid) < 3 or np.ptp(valid) > .02:
            # Do not pin a foreground guess across a depth discontinuity for an entire episode.
            return None
        bp = binder._pixel(ref, 0).xyz_m
    except BindingError:
        return None
    err = math.dist(bp[:2], target[:2])
    dz = float(target[2]-bp[2])
    if err <= .020 and abs(dz) <= .25:
        return dict(u=u, v=v, bp_xyz=[round(float(x), 5) for x in bp],
                    xy_err_mm=round(err*1000, 1), dz_mm=round(dz*1000))
    return None


def _cache_row(ep, segmenter, *, affordance_profile="v26"):
    if affordance_profile not in ("v26", "legacy"):
        raise ValueError("invalid affordance profile")
    frame = _initial_frame(ep)
    labels = [s for s in extract_query_labels_from_instruction(ep["instruction"]) if _usable_label(s)]
    cal = frame.calibration
    origin = np.asarray(cal.extrinsic_c2w)[:3, 3]
    views = []
    for det in segmenter.segment(frame, expected_labels=labels):
        if not _usable_label(det.label):
            continue
        points = back_project_mask(det.mask, frame.depth, cal, robot_mask=frame.robot_mask)
        if len(points):
            ring = estimate_surrounding_ring_z(det.mask, frame.depth, cal, robot_mask=frame.robot_mask)
            views.append(ViewDetection3D(CAM, det.label, det.score, det.color_rgb, points,
                                         origin, ring_z=ring, area_px=det.area))
    objects = [SceneObject(f"sam3_{i:03d}", o.label, o.pos_xyz, o.quat_xyzw, o.bbox_xyz,
                           o.conf, 0, "tracked", color_rgb=o.color_rgb)
               for i, o in enumerate(fuse_multiview_detections(views))]
    s_frame = frame_from_calibration(cal)
    tcp = ep["snapshots"][0]["eef_pose"][:3]
    scene = []
    for i, obj in enumerate(sorted(objects, key=lambda o: o.obj_id), 1):
        enriched = compute_affordances(obj, f"o{i}", tcp_xyz=tcp, affordance_profile=affordance_profile)
        enriched.grasp_yaw = None  # PCA describes a feature, not the demonstrated wrist command.
        scene.append(enriched)
    scene = annotate_relations(scene, frame=s_frame)
    pixels = {
        o.short_id: [hit["u"], hit["v"]]
        for o in scene
        if (hit := (_pixel_hit(frame, o.anchors.get("top", o.pos_xyz)) or _pixel_hit(frame, o.pos_xyz)))
    }
    hits = {}
    for i, name, args, *_ in _motions(ep, indexed=True):
        if name == "goto" and (hit := _pixel_hit(frame, args["xyz"])):
            hits[str(i)] = hit
    row = {k: ep[k] for k in ("episode_id", "suite", "task_id", "seed", "init_state_sha256", "instruction")}
    calibration = frame.calibration
    if calibration is None:
        calibration_dict = {}
    elif hasattr(calibration, "__dataclass_fields__"):
        calibration_dict = asdict(calibration)
    else:
        calibration_dict = dict(vars(calibration))
    return dict(row, query_labels=labels, affordance_profile=affordance_profile,
                camera_calibrations={CAM: calibration_dict} if calibration is not None else {},
                sam3_objects=[asdict(o) for o in scene],
                obj_pixels=pixels, rpc_pixel_hits=hits)


def build_sam3_v2_cache(verified_jsonl: Path, output_jsonl: Path, *, sam3_url: str = DEFAULT_URL,
                        limit: int | None = None, affordance_profile: str = "v26",
                        seed_distractor_prompts: bool = False) -> dict:
    """Append at most limit new episodes. Failed measurements remain retryable."""
    if verified_jsonl.resolve() == output_jsonl.resolve() or (limit is not None and limit < 0):
        raise ValueError("expected distinct paths and non-negative limit")
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    seen = {r["episode_id"] for r in read_jsonl(output_jsonl)} if output_jsonl.exists() else set()
    needs_separator = False
    if seen:
        with output_jsonl.open("rb") as existing:
            existing.seek(-1, 2)
            needs_separator = existing.read(1) != b"\n"
    pending = [ep for ep in read_jsonl(verified_jsonl) if ep["episode_id"] not in seen]
    # Group pending episodes by task_id so Server.open() reuses the loaded MuJoCo env (0.05s vs 1.6s).
    pending.sort(key=lambda ep: (ep["task_id"], ep["seed"], ep["episode_id"]))
    if limit is not None:
        pending = pending[:limit]
    global _SHARED_SERVER
    written = 0
    srv = None
    if pending:
        try:
            from rua_harness.benches.libero.server import Server
            srv = Server()
        except ImportError:
            srv = None
    prev_srv = _SHARED_SERVER
    _SHARED_SERVER = srv
    try:
        with Sam3Segmenter(url=sam3_url, prompt_fallback=True) as segmenter, output_jsonl.open("a") as out:
            for ep in pending:
                row = _cache_row(ep, segmenter, affordance_profile=affordance_profile)
                if seed_distractor_prompts:
                    row["query_labels"] = expand_seed_query_labels(row["query_labels"], enable_distractors=True)
                if needs_separator:
                    out.write("\n")
                    needs_separator = False
                write_row(out, row)
                out.flush()
                seen.add(ep["episode_id"])
                written += 1
                if written % 50 == 0 or written == len(pending):
                    print(f"[reannotate_v2] {written}/{len(pending)} new (total {len(seen)})", flush=True)
    finally:
        _SHARED_SERVER = prev_srv
        if srv is not None:
            srv.op_close()
    return dict(written=written, total=len(seen))


def _translate(obj, tcp, holding):
    delta = [x-y for x, y in zip(tcp, obj.pos_xyz)]
    anchors = {k: tuple(x+d for x, d in zip(v, delta)) for k, v in obj.anchors.items()}
    return replace(obj, pos_xyz=tuple(tcp), anchors=anchors, status="held" if holding else "tracked",
                   top_z=None if obj.top_z is None else obj.top_z+delta[2],
                   rim_z=None if obj.rim_z is None else obj.rim_z+delta[2])


def persistent_scene(ep, cache_entry, *, seed=0, filter_oow=False):
    """Also usable on raw correction traces, whose failed RPC cannot be transpiled."""
    cache = cache_entry or {}
    for key in ("episode_id", "init_state_sha256", "task_id", "suite", "seed", "instruction"):
        if key in cache and cache[key] != ep[key]:
            raise ValueError(f"cache {key} mismatch for {ep['episode_id']}")
    rng = random.Random(f"scene/{seed}/{ep['episode_id']}")
    sam = [o for o in scene_objects(dict(objects=cache.get("sam3_objects", [])))
           if _usable_label(o.label) and (not filter_oow or not is_oow_object(o))]
    scene = list(sam)
    used = {o.short_id for o in scene}
    for o in scene_objects(ep["snapshots"][0]):
        if (not _usable_label(o.label) or (filter_oow and is_oow_object(o)
                or any(math.dist(o.pos_xyz, s.pos_xyz) <= .06 for s in sam))):
            continue
        oid = o.short_id
        if sam or not oid or oid in used:
            oid = next(f"o{i}" for i in range(1, len(used)+2) if f"o{i}" not in used)
        used.add(oid)
        conf = round(rng.uniform(.55, .92), 2) if o.id_conf == 1 else o.id_conf
        enriched = compute_affordances(o, oid, tcp_xyz=ep["snapshots"][0]["eef_pose"][:3],
                                       affordance_profile="v26")
        scene.append(replace(enriched, id_conf=conf, status="tracked", grasp_yaw=None))
    snaps = []
    held_id = None
    prev = False
    for snap in ep["snapshots"]:
        tcp = snap["eef_pose"][:3]
        holding = snap.get("holding", False)
        if holding and not prev:
            nearest = min(((math.dist(o.pos_xyz, tcp), o.short_id) for o in scene
                           if o.status != "held"), default=None)
            if nearest and nearest[0] <= .10:
                held_id = nearest[1]
        scene = [_translate(o, tcp, holding) if o.short_id == held_id else o for o in scene]
        if not holding:
            held_id = None
        prev = holding
        scene = annotate_relations([replace(o, relations=[], age_ms=rng.randint(10, 45)) for o in scene])
        snap_out = dict(snap, objects=[asdict(o) for o in scene],
                          pixels={CAM: cache.get("obj_pixels", {})},
                          rpc_pixel_hits=cache.get("rpc_pixel_hits", {}))
        if "camera_calibrations" not in snap_out:
            calibrations = cache.get("camera_calibrations") or cache.get("cameras")
            if calibrations:
                snap_out["camera_calibrations"] = calibrations
        snaps.append(snap_out)
    return dict(ep, snapshots=snaps)


def _same_category(a, b):
    # GT names can be abbreviated versions of the detector prompt (e.g. black bowl).
    left, right = (set(o.label.casefold().split()) for o in (a, b))
    return bool(left and right and (left <= right or right <= left))


def persistent_scene_v25(ep, cache_entry, *, seed=0, filter_oow=False):
    """Associate each GT track once, then transport held geometry at a rigid offset."""
    cache = cache_entry or {}
    for key in ("episode_id", "init_state_sha256", "task_id", "suite", "seed", "instruction"):
        if key in cache and cache[key] != ep[key]:
            raise ValueError(f"cache {key} mismatch for {ep['episode_id']}")
    sam = [replace(o, grasp_yaw=None) for o in scene_objects(dict(objects=cache.get("sam3_objects", [])))
           if _usable_label(o.label) and (not filter_oow or not is_oow_object(o))]
    scene = list(sam)
    used = {o.short_id for o in sam}
    matches = {}
    for snap in ep["snapshots"]:
        for gt in scene_objects(snap):
            if (gt.obj_id in matches or not _usable_label(gt.label)
                    or (filter_oow and is_oow_object(gt))):
                continue
            near = [o for o in sam if math.dist(o.pos_xyz, gt.pos_xyz) <= .06]
            if near:
                match = min((o for o in near if _same_category(gt, o)),
                            key=lambda o: math.dist(o.pos_xyz, gt.pos_xyz), default=None)
                # A nearby different class suppresses a fallback, but cannot assume its role.
                matches[gt.obj_id] = match.short_id if match else None
                continue
            oid = gt.short_id
            if not oid or oid in used:
                oid = next(f"o{i}" for i in range(1, len(used)+2) if f"o{i}" not in used)
            used.add(oid)
            matches[gt.obj_id] = oid
            enriched = compute_affordances(gt, oid, tcp_xyz=snap["eef_pose"][:3], affordance_profile="v26")
            scene.append(replace(enriched, id_conf=.80, conf=.80, status="tracked", grasp_yaw=None))

    held_id = None
    previous = False
    snaps = []
    matched_ids = set(matches.values())
    for snap in ep["snapshots"]:
        tcp = snap["eef_pose"][:3]
        holding = bool(snap.get("holding"))
        if holding and not previous:
            contact = snap.get("pinched_body")
            contact_ids = {matches.get(o.obj_id) for o in scene_objects(snap)
                           if contact is not None and contact in (o.obj_id, o.short_id,
                                                                  getattr(o, "body_id", None))}
            nearby = [o for o in scene if o.status not in ("held", "stale")
                      and math.dist(o.pos_xyz, tcp) <= .10 + 1e-12]
            held = min(nearby, key=lambda o: (o.short_id not in contact_ids,
                                              o.short_id not in matched_ids,
                                              math.dist(o.pos_xyz, tcp)), default=None)
            if held:
                held_id = held.short_id
                grasp_delta = tuple(x-y for x, y in zip(held.pos_xyz, tcp))
        if held_id is not None:
            center = tuple(x+d for x, d in zip(tcp, grasp_delta))
            scene = [_translate(o, center, holding) if o.short_id == held_id else o for o in scene]
            if not holding:
                held_id = None
        previous = holding
        scene = annotate_relations([replace(o, relations=[]) for o in scene], frame=LIBERO_FRAME)
        snap_out = dict(snap, objects=[asdict(o) for o in scene],
                          pixels={CAM: cache.get("obj_pixels", {})},
                          rpc_pixel_hits=cache.get("rpc_pixel_hits", {}))
        if "camera_calibrations" not in snap_out:
            calibrations = cache.get("camera_calibrations") or cache.get("cameras")
            if calibrations:
                snap_out["camera_calibrations"] = calibrations
        snaps.append(snap_out)
    return dict(ep, snapshots=snaps, gt_to_scene=matches)


def resolve_ref_no_xyz(point, objects, *, motion="move", pixel_hit=None,
                       anchor_radius_m=.22, pure_anchor_radius_m=.022):
    """Return a reference and vertical residual, or None to lower to relative motion."""
    surface = motion in ("carry", "place")
    dims = 2 if surface else 3
    candidates = []
    for o in objects:
        if o.status in ("held", "stale"):
            continue
        anchors = {"center": o.pos_xyz, **o.anchors}
        for name, z in (("top", o.top_z), ("rim", o.rim_z)):
            if z is not None:
                anchors.setdefault(name, (*o.pos_xyz[:2], z))
        for name, xyz in anchors.items():
            candidates.append((math.dist(point[:dims], xyz[:dims]), math.dist(point, xyz),
                               name not in ("rim", "handle", "top"), f"{o.short_id}.{name}", xyz))
    nearest = min(candidates, default=None)
    if not nearest or nearest[0] > anchor_radius_m + 1e-12:
        if pixel_hit and pixel_hit["xy_err_mm"] <= 15 and (motion != "move" or abs(pixel_hit["dz_mm"]) <= 15):
            return f"px(agentview,{pixel_hit['u']},{pixel_hit['v']},f=0)", pixel_hit["dz_mm"] if surface else 0
        if not nearest or motion == "move":
            return None
    dist, _, _, ref, xyz = nearest
    dx, dy, dz = (x-y for x, y in zip(point, xyz))
    if dist > pure_anchor_radius_m + 1e-12:
        ref += "+" + _mm((dx, dy, 0 if surface else dz))
    elif motion == "move" and dist > .002:
        # Keep the pure anchor as the reference. Move supports a separate residual
        # so snapping to a nearby feature need not change a controller waypoint.
        ref += ",off=" + _mm((dx, dy, dz))
    return ref, round(dz*1000) if surface else 0


def clean_pixel_hit(hit, motion, *, grasp_fallback=False):
    xy_limit = 20 if grasp_fallback else 15
    z_limit = 25 if grasp_fallback else 15 if motion == "move" else math.inf
    return bool(hit and 0 <= hit.get("xy_err_mm", math.inf) <= xy_limit
                and abs(hit.get("dz_mm", math.inf)) <= z_limit
                and all(type(hit.get(k)) is int and 0 <= hit[k] < 384 for k in ("u", "v")))


_CARDINAL_RIMS = ("rim_north", "rim_south", "rim_east", "rim_west")


def _anchors(obj, motion, *, holding=False, v27=False):
    anchors = {"center": obj.pos_xyz, **obj.anchors}
    if obj.top_z is not None:
        anchors.setdefault("top", (*obj.pos_xyz[:2], obj.top_z))
        anchors.setdefault("grip", (*obj.pos_xyz[:2], max(obj.pos_xyz[2], obj.top_z-.025)))
    if v27 and motion in ("carry", "place") and is_container_label(obj.label):
        names = ("top",)
    elif v27 and motion == "move" and holding and is_container_label(obj.label):
        names = ("top",)
    elif motion in ("move", "carry", "place"):
        names = ("top", "center")
    elif motion in ("grasp", "approach"):
        container = any(k in obj.label.casefold() for k in ("bowl", "cup", "mug", "pot"))
        if v27 and container and any(k in anchors for k in _CAMERA_RIMS):
            names = _CAMERA_RIMS
        elif container and any(k in anchors for k in _CARDINAL_RIMS):
            names = _CARDINAL_RIMS
        else:
            names = ("grip", "top", "center", "handle")
    else:
        names = [k for k in anchors if k not in ("rim", "rim_nearest")]
    return [(k, anchors[k]) for k in names if k in anchors]


def resolve_ref_v25(point, objects, *, motion="move", pixel_hit=None,
                    anchor_radius_m=.08, pure_anchor_radius_m=.020,
                    offset_quant_mm=5, role_oid=None, holding=False, place_oid=None,
                    prefer_surface_top=False, v27=False, landmark_label=None):
    """Return (bounded reference, vertical clearance in mm), or no binding."""
    surface = motion in ("carry", "place")
    candidates = []
    for obj in scene_objects(dict(objects=objects)):
        if obj.status in ("held", "stale") or obj.id_conf < .30:
            continue
        destination = motion == "move" and holding and obj.short_id == place_oid
        if not destination and role_oid is not None and role_oid != obj.short_id:
            continue
        for rank, (name, xyz) in enumerate(_anchors(obj, motion, holding=holding, v27=v27)):
            xy = math.dist(point[:2], xyz[:2])
            landmark = bool(v27 and holding and landmark_label
                           and landmark_label in obj.label.casefold() and xy <= .30 + 1e-12)
            dist = xy if surface or landmark else math.dist(point, xyz)
            preferred = (destination and name == "top") or landmark
            if motion == "move":
                if xy > (.30 if preferred else .15) + 1e-12 or abs(point[2]-xyz[2]) > .25 + 1e-12:
                    continue
            elif dist > (.14 if surface else anchor_radius_m) + 1e-12:
                continue
            allow_deep_top = (v27 and name == "top" and is_container_label(obj.label)
                              and (motion in ("carry", "place") or (motion == "move" and holding)))
            if (surface and name == "top" and point[2] < xyz[2] - .005
                    and not allow_deep_top
                    and not (prefer_surface_top and xy <= pure_anchor_radius_m + 1e-12)):
                # L0 can try a centered drop at zero clearance. Finer encodings
                # can recover a deeper placement by using the center height.
                continue
            candidates.append((not preferred, dist, rank, obj.short_id, name, xyz))
    if not candidates:
        if clean_pixel_hit(pixel_hit, motion, grasp_fallback=motion in ("approach", "grasp")):
            dz = max(0, round(pixel_hit.get("dz_mm", 0))) if surface else 0
            return f"px(agentview,{pixel_hit['u']},{pixel_hit['v']})", dz
        return None
    _, dist, _, oid, anchor, xyz = min(candidates)
    ref = f"{oid}.{anchor}"
    dx, dy, dz = (x-y for x, y in zip(point, xyz))
    if dist > pure_anchor_radius_m + 1e-12:
        residual = (dx, dy, 0 if surface else dz)
        off = tuple(round(v*1000/offset_quant_mm)*offset_quant_mm for v in residual)
        if any(off):
            ref += "+(" + ",".join(map(str, off)) + ")"
    return ref, max(0, round(dz*1000)) if surface else 0


def _checked(line):
    line = compact_action_line(line)
    parse_action_line(line)
    if "xyz(" in line:
        raise AssertionError(line)
    return line


def _move(point, tcp, resolved, suffix):
    ref = resolved[0] if resolved else "here,off=" + _mm(x-y for x, y in zip(point, tcp))
    return f"move({ref}{suffix})"


def reground_episode_v2(ep: dict, cache_entry: dict | None, *, anchor_radius_m: float = .22,
                        pure_anchor_radius_m: float = .022, seed: int = 0) -> dict:
    view = persistent_scene(ep, cache_entry, seed=seed)
    snaps = view["snapshots"]
    scenes = [scene_objects(s) for s in snaps]
    motions = list(_motions(view, indexed=True))
    waypoints = ep.get("encoding") == "waypoints"
    lines, indices, rpc_indices = [], [], []
    holding = snaps[0].get("holding", False)
    tcp = snaps[0]["eef_pose"][:3]

    def emit(line, s, rpc):
        lines.append(_checked(line))
        indices.append(s)
        rpc_indices.append(rpc)

    def resolve(point, s, rpc, motion):
        return resolve_ref_no_xyz(point, scenes[s], motion=motion,
                                  pixel_hit=snaps[s]["rpc_pixel_hits"].get(str(rpc)),
                                  anchor_radius_m=anchor_radius_m, pure_anchor_radius_m=pure_anchor_radius_m)

    def probe(point, measured, s, rpc):
        if measured is not None:
            nearest = _nearest(point, scenes[measured])
            if nearest and nearest[0] > .015 + 1e-12:
                emit(f"probe({nearest[2]}.{nearest[3]})", s, rpc)

    i = 0
    while i < len(motions):
        rpc, name, args, s, measured, outcome = motions[i]
        point = args.get("xyz")
        if not waypoints:
            tcp = snaps[s]["eef_pose"][:3]
        yaw = f',yaw={round(args["yaw"]*10)}' if "yaw" in args else ""
        if not waypoints and name == "goto" and i+2 < len(motions) and motions[i+1][1] == "goto":
            j, _, down, ds, m2, _ = motions[i+1]
            k, grip, grip_args, gs, _, result = motions[i+2]
            target = down["xyz"]
            dz = point[2]-target[2]
            pick = not holding and grip == "close" and .02-1e-12 <= dz <= .20+1e-12
            place = holding and grip == "open" and dz > 0
            if (pick or place) and math.dist(point[:2], target[:2]) < .03-1e-12:
                probe(target, m2 if m2 is not None else measured, s, j)
                first = resolve(target, s, j, "approach" if pick else "carry")
                second = resolve(target, ds, j, "grasp" if pick else "place")
                width = round(grip_args.get("width_m", 0 if pick else .08)*1000)
                if not first or not second:
                    emit(_move(point, tcp, None, yaw), s, rpc)
                    emit(_move(target, snaps[ds]["eef_pose"][:3] if ds != s else point, None,
                               f',yaw={round(down["yaw"]*10)}' if "yaw" in down else ""), ds, j)
                    emit(f"grasp(here,w={width})" if pick else f"release(w={width})", gs, k)
                elif pick:
                    if "yaw" in down:
                        yaw = f',yaw={round(down["yaw"]*10)}'
                    emit(f"approach({first[0]},dz={round(dz*1000)}{yaw})", s, j)
                    w = f",w={width}" if width else ""
                    emit(f'grasp({second[0]},mode="{_mode(target, scenes[ds])}"{w})', ds, j)
                else:
                    emit(f"carry({first[0]},dz={round(dz*1000)+first[1]})", s, j)
                    emit(f"place({second[0]},dz={second[1]})", ds, j)
                holding = pick if result is None else result
                i += 3
                continue
        if name == "goto":
            delta = args.get("by", (0, 0, 0))
            if not waypoints and holding and delta[0] == delta[1] == 0 and round(delta[2]*1000) > 0:
                emit(f"lift(dz={round(delta[2]*1000)})", s, rpc)
            else:
                if waypoints:
                    yaw = "," + _orientation(dict(pitch=90, roll=0, yaw=0) | args)
                else:
                    probe(point, measured, s, rpc)
                emit(_move(point, tcp, resolve(point, s, rpc, "move"), yaw), s, rpc)
            tcp = point
        elif name == "push_pull":
            emit(_push_line(args), s, rpc)
            tcp = args["xyz"]
        elif name == "arc":
            center = args["center"]
            ref = resolve(center, s, rpc, "arc")
            axis = args.get("axis", "z")
            deg = float(args.get("deg", args.get("angle")))
            if not isinstance(axis, str):
                axis_i, = [n for n, x in enumerate(axis) if x]
                deg *= 1 if axis[axis_i] > 0 else -1
                axis = "xyz"[axis_i]
            suffix = "" if axis == "z" else f',axis="{axis}"'
            emit(f"arc({ref[0]},deg={deg:g}{suffix})" if ref else _move(center, tcp, None, ""), s, rpc)
        elif name in ("open", "close"):
            holding = name == "close"
            width = round(1000*args.get("width_m", 0 if holding else .08))
            emit(f"grasp(here,w={width})" if holding else f"release(w={width})", s, rpc)
        elif name == "wait":
            emit(f'wait({args["ms"]})', s, rpc)
        else:
            raise ValueError(f"unsupported v2 RPC {name}")
        if outcome is not None:
            holding = outcome
        i += 1
    turns = ["\n".join(lines[j:j+3]) for j in range(0, len(lines), 3)]
    return dict(view, lines=lines, snapshot_indices=indices, rpc_indices=rpc_indices,
                turns=turns, token_estimates=[estimate_tokens(t) for t in turns])


def _vertical(args):
    return "q" not in args and args.get("pitch", 90) == 90 and args.get("roll", 0) == 0


def _wrist_suffix(args):
    if "q" in args:
        return ",q=(" + ",".join(map(str, args["q"])) + ")"
    if _vertical(args) and "yaw" not in args:
        return ""
    return "," + _orientation(dict(pitch=90, roll=0, yaw=0) | args)


def held_delta_xy(objects, tcp, oid=None):
    """Match StreamingEngineV3._settle's object-center offset and 8 cm guard."""
    obj = next((o for o in objects if (o.status == "held" if oid is None
                                       else oid in (o.short_id, o.obj_id))), None)
    if obj is not None:
        delta = (obj.pos_xyz[0]-tcp[0], obj.pos_xyz[1]-tcp[1])
        if math.hypot(*delta) <= .08:
            return delta
    return None


def bind_v25(view, i, state, *, binder=None):
    """Use the runtime binder, including its confidence, age, and offset checks."""
    action = parse_action_line(view["lines"][i])
    snap = view["snapshots"][view["snapshot_indices"][i]]
    ref = action.ref
    geometry = {}
    if ref and ref.kind == "pixel":
        # The cache stores the result of LateBinder._pixel on the pinned initial RGBD.
        rpc = view["rpc_indices"][i]
        hit = snap["rpc_pixel_hits"].get(str(rpc))
        if not hit or (ref.cam, ref.u, ref.v) != (CAM, hit["u"], hit["v"]) or "bp_xyz" not in hit:
            raise BindingError("missing pixel back-projection")
        geometry["hit"] = hit["bp_xyz"]
        ref = RefSpec("geom", geom_id="hit")
    seg = PlanSegment(str(i), "v25", 1, i, action.name, action.tier, ref, action.args)
    seg.requirements.min_id_conf = .30
    objects = scene_objects(snap)
    if binder is None:
        binder = LateBinder(clock_ns=lambda: 0, place_frame=view.get("place_frame", "obj"))
        binder.held_delta_xy = held_delta_xy(objects, state.eef_pose)
    binder.registry = objects
    binder.geometry = geometry
    seg.binding = binder.bind(seg, state)
    return seg.to_action_command()


def verify_reground_geometry(ep_view):
    """Compare lowered endpoints to source RPC targets, including folded hover heights."""
    errors, contacts, unbound = [], [], []
    for i, (line, s) in enumerate(zip(ep_view["lines"], ep_view["snapshot_indices"], strict=True)):
        snap = ep_view["snapshots"][s]
        pose = snap["eef_pose"]
        state = RobotState(0, pose, [0.]*6, 0., snap.get("gripper_width", 0.), [0.]*6,
                           is_holding_object=bool(snap.get("holding")))
        try:
            cmd = bind_v25(ep_view, i, state)
        except BindingError:
            unbound.append(i)
            continue
        if cmd.name == "push_pull":
            actual = [x+d for x, d in zip(pose, cmd.args["delta_xyz"])]
        elif cmd.name == "arc":
            actual = _arc_point(pose, cmd.args["target_xyz"], cmd.args.get("axis", "z"), cmd.args["deg"])
        elif "target_xyz" in cmd.args:
            actual = list(cmd.args["target_xyz"])
            actual[2] += cmd.args.get("z_offset_m", 0)
        elif cmd.name == "lift":
            actual = [*pose[:2], pose[2]+cmd.args["delta_z"]]
        else:
            continue
        if "source_targets" in ep_view:
            expected = ep_view["source_targets"][i]
        else:
            rpc = ep_view["rpc_indices"][i]
            args = ep_view["rpcs"][rpc]["args"]
            expected = args.get("xyz", args.get("target_xyz", pose[:3]))
        err = math.dist(actual, expected)
        errors.append(err)
        if cmd.name in ("grasp", "place_on"):
            contacts.append(err)
    maximum = max(errors, default=0.)
    audit = dict(max_grasp_place_err_m=max(contacts, default=0.), max_err_m=maximum,
                 p90_err_m=sorted(errors)[math.ceil(.9*len(errors))-1] if errors else 0.,
                 unbound_indices=unbound,
                 needs_physics_replay=bool(unbound or ep_view.get("folded_from_waypoints")
                                           or ep_view.get("soft_unresolved_grasp")
                                           or any(line.startswith(("push_pull(", "arc(")) for line in ep_view["lines"])
                                           or maximum > .010 + 1e-12))
    ep_view["geometry_audit"] = audit
    return audit


def reground_episode_v25(ep, cache_entry, *, seed=0, ladder_level="L0", place_frame="obj", v27=False):
    """Lower each vertical segment independently. L2 keeps the original waypoints."""
    if ladder_level not in ("L0", "L1", "L2"):
        raise ValueError("ladder_level must be L0, L1 or L2")
    if place_frame not in ("obj", "tcp"):
        raise ValueError("place_frame must be obj or tcp")
    pure, quant = {"L0": (.020, 5), "L1": (.010, 1), "L2": (0, 1)}[ladder_level]
    view = persistent_scene_v25(ep, cache_entry, seed=seed, filter_oow=v27)
    snaps = view["snapshots"]
    scenes = [scene_objects(s) for s in snaps]
    corrections = []
    motions = list(_motions(view, indexed=True, adjustments=corrections,
                            allow_short_contact_noop=v27))
    landmark_label = extract_placement_landmark(ep.get("instruction", "")) if v27 else None
    if corrections:
        view["adjustments"] = [a for a in view.get("adjustments", [])
                                if a["kind"] not in ("contact_stop", "contact_stop_noop")] + corrections
    lines, indices, rpc_indices, targets = [], [], [], []
    holding = bool(snaps[0].get("holding"))
    folded = False
    unresolved_grasps = []
    soft_unresolved_grasp = []
    last_goto = None
    gt = {}
    for snap in ep["snapshots"]:
        for obj in scene_objects(snap):
            if obj.obj_id in view["gt_to_scene"] and obj.obj_id not in gt and _usable_label(obj.label):
                gt[obj.obj_id] = compute_affordances(obj, obj.short_id, tcp_xyz=snap["eef_pose"][:3],
                                                      affordance_profile="v26")

    def role_at(point, s, motion):
        held = {o.short_id for o in scenes[s] if o.status == "held"}
        surface = motion in ("carry", "place")
        dims = 2 if surface else 3
        candidates = []
        for obj in gt.values():
            oid = view["gt_to_scene"][obj.obj_id]
            if oid in held:
                continue
            is_landmark = bool(v27 and holding and motion == "move" and landmark_label
                               and landmark_label in obj.label.casefold())
            obj_dims = 2 if (surface or is_landmark) else dims
            distances = [(math.dist(point[:obj_dims], a[:obj_dims]), oid, name)
                         for name, a in _anchors(obj, motion, holding=holding, v27=v27)]
            if not distances:
                continue
            distance = min(item[0] for item in distances)
            cutoff = .20 if is_landmark else (.14 if surface else .08)
            if distance <= cutoff + 1e-12:
                candidates.append((not is_landmark, distance, obj.obj_id, oid))
        if candidates:
            # The GT role is known even when the only nearby SAM label disagrees.
            return min(candidates)[3] or "unmatched"
        return None

    def emit(line, s, rpc, expected=None):
        lines.append(_checked(line))
        indices.append(s)
        rpc_indices.append(rpc)
        targets.append(expected)

    def resolve(point, s, rpc, motion, role=None, *, place_oid=None):
        hit = snaps[s]["rpc_pixel_hits"].get(str(rpc))
        if ladder_level == "L2" and hit and "bp_xyz" not in hit:
            hit = None
        return resolve_ref_v25(point, scenes[s], motion=motion, pixel_hit=hit, role_oid=role,
                               holding=holding, place_oid=place_oid,
                               prefer_surface_top=place_frame == "obj" and ladder_level == "L0",
                               pure_anchor_radius_m=pure, offset_quant_mm=quant,
                               v27=v27, landmark_label=landmark_label)

    def place_point(target, s):
        delta = held_delta_xy(scenes[s], snaps[s]["eef_pose"]) if place_frame == "obj" else None
        if delta is None:
            return target
        return (target[0]+delta[0], target[1]+delta[1], target[2])

    def carry_clearance(ref, resolved_dz, hover_z, down_z, s):
        if not v27:
            return round((hover_z - down_z) * 1000) + resolved_dz
        match = re.match(r"(o\d+)\.([^.()+]+)", ref)
        anchor_z = None
        if match:
            obj = next((o for o in scenes[s] if o.short_id == match.group(1)), None)
            if obj is not None:
                anchor_z = obj.top_z if match.group(2) == "top" else obj.anchors.get(match.group(2), obj.pos_xyz)[2]
        if anchor_z is None:
            anchor_z = hover_z - resolved_dz / 1000
        return max(resolved_dz + 10, round((hover_z - anchor_z) * 1000))

    def next_place_oid(start, s):
        # Look ahead only to the next release. Bind its role in the current scene.
        target = None
        for _, name, args, *_ in motions[start:]:
            if name == "goto":
                target = args["xyz"]
            elif name == "close":
                break
            elif name == "open":
                if target is not None:
                    point = place_point(target, s)
                    role = role_at(point, s, "place")
                    ref = resolve_ref_v25(point, scenes[s], motion="place", role_oid=role)
                    if ref:
                        return ref[0].split(".", 1)[0]
                break
        if (v27 and holding and ep.get("success") is True and target is not None):
            point = place_point(target, s)
            role = role_at(point, s, "place")
            ref = resolve_ref_v25(point, scenes[s], motion="place", role_oid=role,
                                  holding=holding, v27=True, landmark_label=landmark_label,
                                  prefer_surface_top=place_frame == "obj" and ladder_level == "L0",
                                  pure_anchor_radius_m=pure, offset_quant_mm=quant)
            if ref:
                return ref[0].split(".", 1)[0]
        return None

    def grasp(ref, point, s, width):
        if ".rim_" in ref:
            mode = "rim"
        elif ".handle" in ref:
            mode = "handle"
        else:
            mode = _mode(point, scenes[s]) if ref.startswith("px(") else "center"
        w = f",w={width}" if width else ""
        return f'grasp({ref},mode="{mode}"{w})'

    i = 0
    while i < len(motions):
        rpc, name, args, s, _, outcome = motions[i]
        tcp = snaps[s]["eef_pose"][:3]
        if last_goto and last_goto[2] == s:
            tcp = last_goto[1]["xyz"]
        if name == "goto":
            point = args["xyz"]
            vertical = _vertical(args)
            trailing_waits = all(item[1] == "wait" for item in motions[i+1:])
            if (v27 and ladder_level != "L2" and holding and ep.get("success") is True and vertical
                    and (i + 1 == len(motions) - 1 or trailing_waits)
                    and (i == len(motions) - 1 or motions[i+1][1] == "wait")
                    and (i == 0 or motions[i-1][1] != "goto")):
                goal = place_point(point, s)
                role = role_at(goal, s, "place")
                ref = resolve(goal, s, rpc, "place", role)
                if ref:
                    emit(f"place({ref[0]},dz={ref[1]})", s, rpc, point)
                    holding = False
                    folded = True
                    last_goto = None
                    i += 1
                    continue
            if (v27 and ladder_level != "L2" and holding and ep.get("success") is True and vertical
                    and i + 1 < len(motions) and motions[i+1][1] == "goto"
                    and _vertical(motions[i+1][2])):
                _, _, down_args, down_s, _, _ = motions[i+1]
                down = down_args["xyz"]
                dz = point[2] - down[2]
                tail = motions[i+2:]
                terminal_pair = (not tail or all(item[1] == "wait" for item in tail))
                if (terminal_pair and dz >= .01 - 1e-12
                        and math.dist(point[:2], down[:2]) <= .06 + 1e-12):
                    goal = place_point(down, down_s)
                    role = role_at(goal, down_s, "place")
                    ref = resolve(goal, down_s, motions[i+1][0], "place", role)
                    if ref:
                        emit(f"carry({ref[0]},dz={carry_clearance(ref[0], ref[1], point[2], down[2], down_s)})", s,
                             motions[i+1][0], point)
                        emit(f"place({ref[0]},dz={ref[1]})", down_s,
                             motions[i+1][0], down)
                        holding = False
                        folded = True
                        last_goto = None
                        i += 2
                        continue
            if (ladder_level != "L2" and vertical and i+2 < len(motions)
                    and motions[i+1][1] == "goto" and _vertical(motions[i+1][2])):
                j, _, down, ds, _, _ = motions[i+1]
                _, grip, grip_args, _, _, result = motions[i+2]
                target = down["xyz"]
                dz = point[2]-target[2]
                pick = not holding and grip == "close" and dz <= .25+1e-12
                place = holding and grip == "open"
                min_dz = .01 if v27 else .02
                max_xy = .06 if v27 else .04
                if (pick or place) and dz >= min_dz-1e-12 and math.dist(point[:2], target[:2]) <= max_xy+1e-12:
                    motion = "grasp" if pick else "place"
                    goal = target if pick else place_point(target, s)
                    ref = resolve(goal, s, j, motion, role_at(goal, s, motion))
                    if ref:
                        if pick:
                            width = round(grip_args.get("width_m", 0)*1000)
                            emit(f"approach({ref[0]},dz={round(dz*1000)}{_wrist_suffix(down)})", s, j, point)
                            emit(grasp(ref[0], target, ds, width), ds, j, target)
                        else:
                            emit(f"carry({ref[0]},dz={carry_clearance(ref[0], ref[1], point[2], target[2], ds)})", s, j, point)
                            emit(f"place({ref[0]},dz={ref[1]})", ds, j, target)
                        holding = pick if result is None else result
                        folded = True
                        last_goto = None
                        i += 3
                        continue
            by = args.get("by")
            explicit = by and by[0] == by[1] == 0 and by[2] > 0
            implicit = math.dist(point[:2], tcp[:2]) < .015-1e-12 and point[2]-tcp[2] >= .030-1e-12
            if ladder_level != "L2" and (explicit or implicit):
                height = by[2] if explicit else point[2]-tcp[2]
                emit(f"lift(dz={max(1, round(height*1000))})", s, rpc, point)
                folded = True
            else:
                destination = next_place_oid(i, s) if holding else None
                # A move needs a geometric origin, even when the detector did
                # not recognize the grasp role. Keep role matching strict at contact.
                role = role_at(point, s, "move")
                ref = resolve(point, s, rpc, "move", None if role == "unmatched" else role,
                              place_oid=destination)
                emit(_move(point, tcp, ref, _wrist_suffix(args)), s, rpc, point)
            last_goto = rpc, args, s
        elif name == "close":
            width = round(args.get("width_m", 0)*1000)
            adjacent = last_goto and last_goto[0] == rpc-1
            j, prior, _ = last_goto if adjacent else (rpc, args, s)
            point = prior.get("xyz", tcp)
            role = role_at(point, s, "grasp")
            ref = resolve(point, s, j, "grasp", role)
            if ref is None and j != rpc:
                j = rpc
                ref = resolve(point, s, j, "grasp", role)
            if ref:
                emit(grasp(ref[0], point, s, width), s, j, point)
            else:
                prev = parse_action_line(lines[-1]) if adjacent else None
                controlled = prev and prev.name == "move" and prev.ref.kind in ("anchor", "offset", "pixel")
                (soft_unresolved_grasp if controlled else unresolved_grasps).append(rpc)
                emit(f"grasp(here,w={width})", s, rpc, tcp)
            holding = True
            last_goto = None
        elif name == "open":
            emit(f'release(w={round(args.get("width_m", .08)*1000)})', s, rpc)
            holding = False
            last_goto = None
        elif name == "push_pull":
            emit(_push_line(args), s, rpc, args["xyz"])
            last_goto = None
        elif name == "arc":
            center = args["center"]
            ref = resolve(center, s, rpc, "arc", role_at(center, s, "arc"))
            if not ref:
                raise BindingError("no bounded arc center")
            axis, sign = _arc_axis(args.get("axis", "z"))
            deg = sign * float(args.get("deg", args.get("angle")))
            suffix = "" if axis == "z" else f',axis="{axis}"'
            endpoint = args.get("xyz", _arc_point(tcp, center, axis, deg))
            emit(f"arc({ref[0]},deg={deg:g}{suffix})", s, rpc, endpoint)
            last_goto = None
        elif name == "wait":
            emit(f'wait({args["ms"]})', s, rpc)
        else:
            raise ValueError(f"unsupported v25 RPC {name}")
        if outcome is not None:
            holding = outcome
        i += 1
    if v27 and folded and lines and parse_action_line(lines[-1]).name == "place":
        final = dict(view["snapshots"][-1], holding=False, gripper_width=.08)
        final["objects"] = [dict(obj, status="tracked") if isinstance(obj, dict) and obj.get("status") == "held"
                              else obj for obj in final.get("objects", ())]
        view["snapshots"][-1] = final
    turns = ["\n".join(lines[a:b]) for a, b in canonical_turns(lines, indices, ep["rpcs"])]
    view.update(lines=lines, snapshot_indices=indices, rpc_indices=rpc_indices, source_targets=targets,
                turns=turns, token_estimates=[estimate_tokens(t) for t in turns],
                folded_from_waypoints=folded and ep.get("encoding") == "waypoints",
                ladder_level=ladder_level, unresolved_grasps=unresolved_grasps,
                soft_unresolved_grasp=soft_unresolved_grasp, place_frame=place_frame)
    verify_reground_geometry(view)
    return view


def reground_correction_lines_v2(raw_v2: dict, rpc_i: int, orig_lines: Sequence[str]) -> tuple[str, str]:
    """Keep corrective targets distinct even if both fall inside one pure-anchor ball."""
    def ground(i, line, *, relative=False):
        action = parse_action_line(line)
        if action.name == "release":
            return _checked(line)
        snap = raw_v2["snapshots"][i]
        point = [x/1000 for x in action.ref.xyz_mm]
        call = ast.parse(line, mode="eval").body
        suffix = line[call.args[0].end_col_offset:-1]
        if relative:
            off = ",".join(str(x-y*1000) for x, y in zip(action.ref.xyz_mm, snap["eef_pose"]))
            return _checked(f"move(here,off=({off}){suffix})")
        ref = resolve_ref_no_xyz(point, scene_objects(snap), pure_anchor_radius_m=0)
        return _checked(_move(point, snap["eef_pose"][:3], ref, suffix))

    failed, fixed = orig_lines
    first = ground(rpc_i, failed)
    second = ground(rpc_i+1, fixed)
    if first == second:
        second = ground(rpc_i+1, fixed, relative=True)
    if first == second:
        # Equal displacements from different launch poses may still be distinct
        # absolute targets. Name the reference explicitly without perturbing it.
        second = _checked(second.replace("move(here,", "move(ref=here,", 1))
    return first, second


def reground_correction_lines_v25(view, rpc_i, lines, *, v27=False):
    """Keep both observed targets distinct, including sub-mm corrections."""
    result = []
    for i, line in enumerate(lines, rpc_i):
        action = parse_action_line(line)
        if action.name == "release":
            result.append(_checked(line))
            continue
        snap = view["snapshots"][i]
        point = [x/1000 for x in action.ref.xyz_mm]
        resolved = resolve_ref_v25(point, scene_objects(snap), pure_anchor_radius_m=0, offset_quant_mm=1,
                                   holding=bool(snap.get("holding")), v27=v27)
        call = ast.parse(line, mode="eval").body
        suffix = line[call.args[0].end_col_offset:-1]
        target = _checked(_move(point, snap["eef_pose"][:3], resolved, suffix))
        if target in result:
            delta = tuple(round(x-y*1000, 4) for x, y in zip(action.ref.xyz_mm, snap["eef_pose"]))
            target = _checked(f"move(ref=here,off={delta}{suffix})")
        result.append(target)
    return tuple(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sam3-url", default=DEFAULT_URL)
    parser.add_argument("--affordance-profile", choices=("v26", "legacy"), default="v26")
    parser.add_argument("--seed-distractor-prompts", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    print(json.dumps(build_sam3_v2_cache(args.verified, args.output, sam3_url=args.sam3_url,
                                         limit=args.limit, affordance_profile=args.affordance_profile,
                                         seed_distractor_prompts=args.seed_distractor_prompts)))


if __name__ == "__main__":
    main()
