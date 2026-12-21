"""Cache initial SAM3 measurements and derive persistent, object-relative SFT views."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from async_rua.contracts.types import RGBDFrame, SceneObject
from async_rua.contracts.types_v3 import RefSpec
from async_rua.perception_daemon.affordance import enrich_scene
from async_rua.perception_daemon.geometry_3d import (
    ViewDetection3D, back_project_mask, estimate_surrounding_ring_z,
    fuse_multiview_detections, project_world_points,
)
from async_rua.perception_daemon.segmenters import Sam3Segmenter, extract_query_labels_from_instruction
from async_rua.perception_daemon.spatial_graph import annotate_relations
from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.scheduler.streaming_engine import BindingError, LateBinder
from async_rua.tools import estimate_tokens, read_jsonl, scene_objects, write_row
from async_rua.tools.transpile_trace import _mm, _mode, _motions, _nearest, _orientation, compact_action_line

CAM = "agentview"
DEFAULT_URL = "http://127.0.0.1:18301"


_SHARED_SERVER = None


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
        bp = binder._pixel(RefSpec("pixel", cam=CAM, u=u, v=v, frame_seq=0), 0).xyz_m
    except BindingError:
        return None
    err = math.dist(bp[:2], target[:2])
    dz = float(target[2]-bp[2])
    if err <= .018 and abs(dz) <= .25:
        return dict(u=u, v=v, bp_xyz=[round(float(x), 5) for x in bp],
                    xy_err_mm=round(err*1000, 1), dz_mm=round(dz*1000))
    return None


def _cache_row(ep, segmenter):
    frame = _initial_frame(ep)
    labels = extract_query_labels_from_instruction(ep["instruction"])
    cal = frame.calibration
    origin = np.asarray(cal.extrinsic_c2w)[:3, 3]
    views = []
    for det in segmenter.segment(frame, expected_labels=labels):
        points = back_project_mask(det.mask, frame.depth, cal, robot_mask=frame.robot_mask)
        if len(points):
            ring = estimate_surrounding_ring_z(det.mask, frame.depth, cal, robot_mask=frame.robot_mask)
            views.append(ViewDetection3D(CAM, det.label, det.score, det.color_rgb, points,
                                         origin, ring_z=ring, area_px=det.area))
    objects = [SceneObject(f"sam3_{i}", o.label, o.pos_xyz, o.quat_xyzw, o.bbox_xyz,
                           o.conf, 0, "tracked", color_rgb=o.color_rgb)
               for i, o in enumerate(fuse_multiview_detections(views))]
    scene = annotate_relations(enrich_scene(objects, tcp_xyz=ep["snapshots"][0]["eef_pose"][:3]))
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
    return dict(row, query_labels=labels, sam3_objects=[asdict(o) for o in scene],
                obj_pixels=pixels, rpc_pixel_hits=hits)


def build_sam3_v2_cache(verified_jsonl: Path, output_jsonl: Path, *, sam3_url: str = DEFAULT_URL,
                        limit: int | None = None) -> dict:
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
                row = _cache_row(ep, segmenter)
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


def persistent_scene(ep, cache_entry, *, seed=0):
    """Also usable on raw correction traces, whose failed RPC cannot be transpiled."""
    cache = cache_entry or {}
    for key in ("episode_id", "init_state_sha256", "task_id", "suite", "seed", "instruction"):
        if key in cache and cache[key] != ep[key]:
            raise ValueError(f"cache {key} mismatch for {ep['episode_id']}")
    rng = random.Random(f"scene/{seed}/{ep['episode_id']}")
    sam = [o for o in scene_objects(dict(objects=cache.get("sam3_objects", [])))
           if not o.label.strip().startswith("at (")]
    scene = list(sam)
    used = {o.short_id for o in scene}
    for o in scene_objects(ep["snapshots"][0]):
        if o.label.strip().startswith("at (") or any(math.dist(o.pos_xyz, s.pos_xyz) <= .06 for s in sam):
            continue
        oid = o.short_id
        if sam or not oid or oid in used:
            oid = next(f"o{i}" for i in range(1, len(used)+2) if f"o{i}" not in used)
        used.add(oid)
        conf = round(rng.uniform(.55, .92), 2) if o.id_conf == 1 else o.id_conf
        scene.append(replace(o, short_id=oid, id_conf=conf, status="tracked"))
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
        snaps.append(dict(snap, objects=[asdict(o) for o in scene],
                          pixels={CAM: cache.get("obj_pixels", {})},
                          rpc_pixel_hits=cache.get("rpc_pixel_hits", {})))
    return dict(ep, snapshots=snaps)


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sam3-url", default=DEFAULT_URL)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    print(json.dumps(build_sam3_v2_cache(args.verified, args.output, sam3_url=args.sam3_url, limit=args.limit)))


if __name__ == "__main__":
    main()
