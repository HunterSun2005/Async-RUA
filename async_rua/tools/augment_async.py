"""Pack successful replay-verified trajectories into append-only multimodal SFT episodes."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import io
import json
import math
import random
import re
import tokenize
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from PIL import Image

from async_rua.context_manager.kv_prompt_v3 import AppendOnlyContextManagerV3
from async_rua.contracts.mocks import MockRobotHAL
from async_rua.contracts.types import FlushEvent
from async_rua.contracts.types_v3 import PlanSegment
from async_rua.perception_daemon.spatial_graph import annotate_relations
from async_rua.scheduler.action_line_parser import parse_action_line, parse_action_lines
from async_rua.scheduler.streaming_engine import BindingError, LateBinder
from async_rua.tools import check_metadata, dataset_output, read_jsonl, scene_objects, task_identity, write_row
from async_rua.perception_daemon.som_overlay import encode_frame_jpeg
from async_rua.tools.import_official import (SOURCE as OFFICIAL_SOURCE, V25_SFT_DATASET,
    V26_SFT_DATASET, V26_SLICES, V27_SFT_DATASET, V27_NEW_SLICES, V27_SLICES)
from async_rua.tools.transpile_trace import _fmt_compact_number, canonical_turns

RATIOS = dict(lookahead_resample=.35, post_t2_spec=.15, heartbeat_keep=.12,
              flush_recovery=.20, longtail_robustness=.18)


RATIOS_V2 = dict(lookahead_resample=.25, post_t2_spec=.12, heartbeat_keep=.08,
                 flush_recovery=.15, longtail_robustness=.10,
                 px_missing_target=.18, probe_missing_target=.12)
# Keep v25's even/odd split of the post-grasp budget, with explicit v26 labels.
RATIOS_V26 = dict(RATIOS_V2, post_t2_spec=RATIOS_V2["post_t2_spec"]/2,
                  grasp_miss_retry=RATIOS_V2["post_t2_spec"]/2,
                  premature_done_guard=.45, l2_replan_retry=.35, dispatch_rejected_recovery=.20)
RATIOS_V27 = dict(RATIOS_V26, px_missing_target=max(RATIOS_V26.get("px_missing_target", 0), .20),
                  post_release_verify=.14, speculative_done_guard=.14, second_object_reacquire=.14)


_MISSING_SLICES = {"px_missing_target", "probe_missing_target"}
MIN_PIXEL_CONF = .35


def _hash_number(*parts):
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest(), 16)


def _verified(ep):
    if ep.get("source") == OFFICIAL_SOURCE and (
            ep.get("split") != "eval" or ep.get("physics_verified") is not True):
        return False
    return all(ep.get(k) is True for k in ("success", "transpile_valid", "replay_verified"))


def _images(snapshot, tier, initial=False, *, objects=(), som_mode="off"):
    cameras = ["agentview"] if initial else {"S0": [], "S1": ["wrist"], "S2": ["wrist", "agentview"]}[tier]
    images = []
    for cam in cameras:
        path = snapshot["frames"][cam]
        size = 256 if tier == "S1" else 384
        if som_mode != "off" and cam == "agentview":
            cal = (snapshot.get("camera_calibrations", {}).get(cam)
                   or snapshot.get("cameras", {}).get(cam)
                   or snapshot.get("calibration"))
            images.append(encode_frame_jpeg(path, size=size, objects=objects, cal=cal,
                                            som_mode=som_mode, quality=82))
        else:
            with Image.open(io.BytesIO(path) if isinstance(path, bytes) else path) as image:
                buffer = io.BytesIO()
                image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(buffer, "JPEG", quality=82)
                images.append(buffer.getvalue())
    return images


def _predicted_end(active, snapshot, scene):
    """Use only the launch observation, never a future settled TCP or image."""
    pose = snapshot.get("eef_pose")
    if not pose or active.name == "arc":
        return None
    state = replace(MockRobotHAL().get_state(), eef_pose=pose)
    try:
        target = LateBinder(scene, clock_ns=lambda: 0).bind(active, state)
    except BindingError:
        return None
    xyz = list(target.xyz_m if target else pose[:3])
    xyz[2] += active.args.get("dz", {"approach": 80, "carry": 100, "lift": 120}.get(active.name, 0))/1000
    return xyz


def _shift_scene(scene, oid, drift_mm):
    def shift(xyz):
        return (xyz[0] + drift_mm/1000, *xyz[1:])

    moved = [replace(o, pos_xyz=shift(o.pos_xyz), anchors={k: shift(v) for k, v in o.anchors.items()},
                     relations=[]) if o.short_id == oid else replace(o, relations=[]) for o in scene]
    return annotate_relations(moved)


class _Pack:
    def __init__(self, ep, objects, *, v25=False, geom_sink: list[dict] | None = None,
                 som_mode: str = "off", prompt_profile: str = "v26"):
        self.ep = ep
        # The official path and recovery renderers forward a shallow episode copy.
        self.geom_sink = geom_sink if geom_sink is not None else ep.get("_geom_sink")
        self.v25 = bool(v25)
        self.som_mode = som_mode
        self.prompt_profile = prompt_profile
        self.ctx = AppendOnlyContextManagerV3(ep["instruction"], objects,
                                             _images(ep["snapshots"][0], "S2", initial=True,
                                                     objects=objects, som_mode=som_mode),
                                             prompt_profile=prompt_profile)
        self.sections = ["S1", "S2"]
        self.turns = []
        self.count = 0
        self.epoch = 1
        self.drift = None
        self.counterfactual_turn = None
        self.pending = []
        self.last_settled = None
        self.held_ids = {o.short_id for o in objects if o.status == "held"}

    def settle(self, segments, failed=False):
        for seg in segments:
            seg.state = "failed" if failed else "done"
            self.last_settled = None if failed else seg.name
            self.ctx.record_settled(seg)
            self.sections.append("S3")

    def flush(self, seg, snapshot, level, attempt, *, reason=None):
        name, default_reason = [("L0_REPLAN", "ref_ambiguous"), ("L1_SOFT_HOLD", "target_moving"),
                                ("L2_COMPLIANT_ABORT", "contact")][level]
        reason = reason or default_reason
        purged = [seg.seg_id, *(s.seg_id for s in self.pending)]
        self.pending = []
        if reason != "speculative_done_after_barrier" or self.last_settled not in ("place", "release"):
            self.last_settled = None
        event = FlushEvent(self.epoch, self.epoch+1, name, reason, snapshot["eef_pose"],
                           [2, 0, 16, 0, 0, 0] if level == 2 else None, purged, 0)
        self.ctx.record_flush(event, retry_count=attempt)
        self.sections.append("S3")
        self.epoch += 1

    def turn(self, lines, snap, *, active=None, h=0, predict="-", note="", tier="S0",
             objects=None, defer=False, v25=False, frame_seq=None, defer_at=None, refresh=(),
             replace_active=False, allow_unsettled_done: bool = False):
        v25 = v25 or self.v25
        reply = "\n".join(lines)
        actions = parse_action_lines(reply)
        if v25 and any(a.name == "done" and a.args.get("status") == "ok" for a in actions):
            allowed = _allow_holding_done(self.ep) and self.last_settled == "insert"
            if (not allow_unsettled_done and (len(actions) != 1 or active or self.pending or not self.last_settled
                    or self.last_settled == "done"
                    or snap.get("holding") not in ((0, 1) if allowed else (0,)))):
                raise ValueError("done requires a settled, released terminal observation")
        queue = [active, *self.pending] if active else []
        scene = scene_objects(snap) if objects is None else objects
        if self.drift:
            scene = _shift_scene(scene, *self.drift)
        if v25:
            # Opening at the placement pose changes status without moving the object.
            held = {o.short_id for o in scene if o.status == "held"}
            refresh = set(refresh) | (self.held_ids ^ held)
            self.held_ids = held
        end = _predicted_end(active, snap, scene) if active else None
        delta, positions = self.ctx.prepare_delta(scene, queue, h, predict, predicted_tcp=end, refresh=refresh)
        if frame_seq is not None and v25:
            header, sep, rest = delta.partition("\n")
            delta = f"{header} imgs=[agentview:{frame_seq}]{sep}{rest}"
        if v25 or (not active and "gripper_width" in snap):
            tcp = tuple(round(x*1000) for x in snap["eef_pose"][:3])
            # A successful terminal open may interrupt the host before it reports holding.
            holding = bool(snap.get("holding")) if v25 else snap["holding"]
            width = round(snap.get("gripper_width", 0)*1000)
            delta += f"\ntcp={tcp} holding={int(holding)} width={width}"
        if note:
            delta += "\n" + note
        self.ctx.append_turn(delta, reply, tier, _images(snap, tier, objects=scene,
                                                        som_mode=self.som_mode), positions=positions)
        self.sections.extend(["S4", "S4"])
        self.turns.append(dict(assistant_index=len(self.sections)-1, vision_tier=tier,
                               prefix_sha256=hashlib.sha256(self.ctx.prefix_bytes()).hexdigest()))
        if self.geom_sink is not None:
            from async_rua.tools.reannotate_v2 import held_delta_xy

            pose = list(map(float, snap["eef_pose"]))
            holding = bool(snap.get("holding"))
            offset = held_delta_xy(scene, pose) if holding else None
            context = dict(self.turns[-1], eef_pose=pose, holding=holding,
                           gripper_width=float(snap.get("gripper_width") or 0),
                           place_frame="obj", held_delta_xy=list(map(float, offset)) if offset else None,
                           objects=[asdict(o) for o in scene],
                           frame_sizes={"agentview": [384, 384], "wrist": [384 if tier == "S2" else 256]*2})
            hits = {f"agentview:{hit['u']}:{hit['v']}": hit["bp_xyz"]
                    for hit in snap.get("rpc_pixel_hits", {}).values() if hit and hit.get("bp_xyz") is not None}
            if hits:
                context["pixel_hits"] = hits
            self.geom_sink.append(context)
        if active:
            if not replace_active:
                self.settle([active, *self.pending])
            self.pending = []
        segments = []
        for action in actions:
            self.count += 1
            if v25:
                digest = hashlib.sha256(f"{self.ep['episode_id']}/{self.count}/{len(self.turns)}".encode()).hexdigest()[:10]
                seg_id = "s_" + digest
            else:
                seg_id = f"s{self.count}"
            segments.append(PlanSegment(seg_id, f"p{len(self.turns)}", self.epoch,
                                        len(segments), action.name, action.tier, action.ref, action.args))
        if defer or defer_at is not None:
            idx = len(segments)-1 if defer_at is None else defer_at
            self.settle(segments[:idx])
            self.pending = segments[idx+1:]
            progress = (0., .1, .28, .41, .6)[_hash_number(segments[idx].seg_id) % 5] if v25 else .55
            return replace(segments[idx], state="active", progress=progress)
        self.settle(segments)

    def result(self, kind, variant):
        row = {k: self.ep[k] for k in ("episode_id", "suite", "task_id", "seed", "source",
                                      "split", "init_state_sha256")}
        if row["split"] == "validation_diagnostic":
            row["selection_use"] = False
        if row["source"] == OFFICIAL_SOURCE:
            row.update(revision=self.ep["revision"], source_sha256=self.ep["source_sha256"],
                       parent_physics_verified=self.ep.get("physics_verified") is True,
                       parent_encoding=self.ep.get("encoding"),
                       parent_edits=sorted({a["kind"] for a in self.ep.get("repair_edits", [])}),
                       parent_source_recoveries=self.ep.get("source_recoveries", []),
                       parent_adjustments=sorted({a["kind"] for a in self.ep.get("adjustments", [])}))
        if self.v25:
            row.update(dataset=V27_SFT_DATASET if self.prompt_profile == "v27" else V25_SFT_DATASET,
                       ladder_level=self.ep.get("ladder_level"),
                       v25_physics_verified=self.ep.get("v25_physics_verified", False),
                       geometry_audit=self.ep.get("geometry_audit"))
            if _allow_holding_done(self.ep):
                row["metadata"] = {"allow_holding_done": True}
        if self.ep.get("o_perm"):
            row["o_perm"] = True
            if self.ep.get("o_perm_map") is not None:
                row["o_perm_map"] = self.ep["o_perm_map"]
        messages = self.ctx.build_messages()
        loss_mask = [int(m["role"] == "assistant") for m in messages]
        if self.v25 and self.counterfactual_turn is not None:
            for turn_index, turn in enumerate(self.turns):
                if turn_index < self.counterfactual_turn:
                    loss_mask[turn["assistant_index"]] = 0
        return dict(**row, augmentation=kind, variant=variant, messages=messages,
                    sections=self.sections, turns=self.turns, s1_sha256=self.ctx.get_static_prefix_hash(),
                    estimated_tokens=self.ctx.estimated_tokens, assistant_only=True,
                    loss_mask=loss_mask)


def build_clean_pack(ep, *, profile="v26", seed=0, action_range=None, geom_sink: list[dict] | None = None):
    """Render one verified path, optionally restricted to a frozen export window."""
    from async_rua.tools.export_official import _path_pack, _turns

    start, end = action_range if action_range is not None else (0, len(ep["lines"]))
    turns = [(a, b) for a, b in _turns(ep, profile=profile) if start <= a and b <= end]
    if not turns or turns[0][0] != start or turns[-1][1] != end:
        raise ValueError("invalid clean pack action range")
    return _path_pack(dict(ep, _geom_sink=geom_sink), turns, profile=profile, seed=seed)


def _move_clearance(active, ref_text, dz_mm):
    ox, oy, oz = active.args.get("off", (0, 0, 0))
    off = ",".join(_fmt_compact_number(v, 1) for v in (ox, oy, oz + dz_mm))
    parts = [ref_text, f"off=({off})"]
    if "yaw" in active.args:
        parts.append(f"yaw={_fmt_compact_number(active.args['yaw'], 2)}")
    elif "q" in active.args:
        q_str = ",".join(_fmt_compact_number(v, 4) for v in active.args["q"])
        parts.append(f"q=({q_str})")
    return f"move({','.join(parts)})"


def _missing_targets(actions, ep):
    snaps = ep["snapshots"]
    labels = {o.short_id: o.label.strip() for o in scene_objects(snaps[0])
              if o.label and not o.label.strip().startswith("at (")}
    pixels = {}
    action_pixels = {}
    referenced = {}
    blocked_px = set()
    for i, action in enumerate(actions):
        oid = action.ref.obj_id if action.ref else None
        if not oid:
            continue
        referenced[oid] = labels.get(oid, "")
        s = ep["snapshot_indices"][i]
        snap = snaps[s]
        rpc = ep["rpc_indices"][i] if "rpc_indices" in ep else snap.get("rpc_index", s)
        hit = None
        obj_px = None
        for source in (snap, snaps[0]):
            if hit is None:
                hit = source.get("rpc_pixel_hits", {}).get(str(rpc))
            if obj_px is None:
                obj_px = source.get("pixels", {}).get("agentview", {}).get(oid)
        if hit is not None:
            uv = [hit["u"], hit["v"]]
            action_pixels[i] = (uv, True)
            pixels.setdefault(oid, uv)
        else:
            if obj_px is not None:
                action_pixels[i] = (obj_px, False)
                pixels.setdefault(oid, obj_px)
            if (action.ref.kind == "offset" and action.name != "move"
                    and math.hypot(*action.ref.offset_mm[:2]) > 25):
                blocked_px.add(oid)
    clean_pixels = {oid: uv for oid, uv in pixels.items() if oid not in blocked_px}
    return referenced, clean_pixels, action_pixels


def _pixel_line(line, action, px, *, from_hit=False, v25=False):
    call = ast.parse(line, mode="eval").body
    node = call.args[0] if call.args else next(k.value for k in call.keywords if k.arg == "ref")
    if v25 and action.name == "move":
        # The hit measures the final target. Preserve orientation only.
        args = [px]
        for key in ("yaw", "q"):
            if key in action.args:
                args.append(f"{key}={action.args[key]}".replace(" ", ""))
        return f"move({','.join(args)})"
    if not from_hit and action.name == "move" and action.ref.kind == "offset":
        # px cannot carry a reference offset. Keep the displacement on move.
        off = action.args.get("off", (0, 0, 0))
        total = tuple(x+y for x, y in zip(off, action.ref.offset_mm))
        return _move_clearance(replace(action, args=dict(action.args, off=total)), px, 0)
    return line[:node.col_offset] + px + line[node.end_col_offset:]


def _without(scene, target):
    return annotate_relations([replace(o, relations=[]) for o in scene if o.short_id != target])


def _eligible(actions, *, ep=None, include_v2=False, v25=False, v26=False, v27=False):
    if v27:
        classic = _eligible_v25(actions, ep)
        if "post_t2_spec" in classic:
            classic.append("grasp_miss_retry")
        classic += list(_events_v26(actions))
        in_flight_holding = bool(ep and any(s.get("holding") in (True, 1)
                                           for s in ep.get("snapshots", [])))
        has_release = any(a.name in ("place", "release") for a in actions)
        if has_release:
            classic.append("post_release_verify")
        if has_release or (in_flight_holding and any(a.name in ("carry", "move") for a in actions)):
            classic.append("speculative_done_guard")
        if _second_object_pairs(actions):
            classic.append("second_object_reacquire")
        return list(dict.fromkeys(classic))
    if v26:
        classic = _eligible_v25(actions, ep)
        if "post_t2_spec" in classic:
            classic.append("grasp_miss_retry")
        return classic + list(_events_v26(actions))
    if v25:
        return _eligible_v25(actions, ep)
    kinds = ["longtail_robustness"]
    if any(a.tier == "T1_BLENDABLE" for a in actions[:-1]):
        kinds.append("lookahead_resample")
    if any(a.name == "grasp" and b.name in ("lift", "carry", "move") for a, b in zip(actions, actions[1:])):
        kinds.append("post_t2_spec")
    if any(a.name in ("approach", "carry", "move") for a in actions):
        kinds.extend(("heartbeat_keep", "flush_recovery"))
    if include_v2 and ep is not None:
        labels, pixels, _ = _missing_targets(actions, ep)
        if pixels:
            kinds.append("px_missing_target")
        if any(labels.values()):
            kinds.append("probe_missing_target")
    return kinds


def verified_turn_v25(pack, ep, start, end, *, seed=0, **kwargs):
    """Render a canonical turn identically for the verified path and every repeated prefix."""
    lines = ep["lines"]
    snap = ep["snapshots"][ep["snapshot_indices"][start]]
    draw = _hash_number("tier", seed, ep["episode_id"], start) % 100
    if not start:
        tier = "S1" if draw < 75 else "S2"
    elif parse_action_line(lines[start-1]).tier == "T2_BARRIER":
        tier = "S2" if draw < 35 else ("S1" if draw < 65 else "S0")
    else:
        tier = "S0" if draw < 70 else "S1"
    return pack.turn(lines[start:end], snap, tier=tier, **kwargs)


def _allow_holding_done(ep):
    return ep.get("metadata", {}).get("allow_holding_done", ep.get("allow_holding_done")) is True


def permute_episode_object_ids(ep: dict, rng: random.Random) -> dict:
    """Apply a deterministic, syntax-safe permutation to all short object ids."""
    out = dict(ep)
    out["snapshots"] = copy.deepcopy(ep.get("snapshots", []))
    ids = set()
    for snap in out["snapshots"]:
        for obj in snap.get("objects", snap.get("scene_objects", [])):
            sid = obj.get("short_id") if isinstance(obj, dict) else getattr(obj, "short_id", "")
            if re.match(r"^o\d+$", str(sid)):
                ids.add(str(sid))
    for line in ep.get("lines", []):
        ids.update(re.findall(r"\bo\d+\b", line))
    old = sorted(ids, key=lambda x: int(x[1:]))
    if len(old) < 2:
        return dict(ep)
    shuffled = old[:]
    rng.shuffle(shuffled)
    if shuffled == old:
        shuffled = shuffled[1:] + shuffled[:1]
    mapping = dict(zip(old, shuffled))
    for snap in out["snapshots"]:
        objects = snap.get("objects", snap.get("scene_objects", []))
        for obj in objects:
            if isinstance(obj, dict):
                sid = obj.get("short_id")
                if sid in mapping:
                    obj["short_id"] = mapping[sid]
                if "relations" in obj:
                    obj["relations"] = [re.sub(r"\bo\d+\b", lambda m: mapping.get(m.group(), m.group()), r)
                                        for r in obj["relations"]]
            else:
                sid = getattr(obj, "short_id", None)
                if sid in mapping:
                    try:
                        obj.short_id = mapping[sid]
                    except (AttributeError, TypeError):
                        pass
                if hasattr(obj, "relations"):
                    obj.relations[:] = [re.sub(r"\bo\d+\b", lambda m: mapping.get(m.group(), m.group()), r)
                                        for r in obj.relations]
        pixels = snap.get("pixels")
        if isinstance(pixels, dict):
            for camera, px_map in list(pixels.items()):
                if isinstance(px_map, dict):
                    pixels[camera] = {mapping.get(k, k): v for k, v in px_map.items()}
    replaced = []
    for line in ep.get("lines", []):
        stream = io.StringIO(line)
        tokens = []
        try:
            for tok in tokenize.generate_tokens(stream.readline):
                if tok.type == tokenize.NAME and tok.string in mapping:
                    tok = tok._replace(string=mapping[tok.string])
                tokens.append(tok)
            replaced.append(tokenize.untokenize(tokens))
        except (tokenize.TokenError, IndentationError):
            replaced.append(line)
    for line in replaced:
        parse_action_line(line)
    out["lines"] = replaced
    out["o_perm"] = True
    out["o_perm_map"] = mapping
    return out


def terminal_eligible(ep):
    """A launch frame or a missing host holding measurement cannot confirm release."""
    final = ep["snapshots"][-1]
    if (ep.get("success") is not True or not ep.get("snapshot_indices")
            or ep["snapshot_indices"][-1] >= len(ep["snapshots"]) - 1
            or final.get("in_flight_cmd") or final.get("in_flight")
            or any(k in final and not final[k] for k in ("success", "terminal", "goal_reached", "settled"))):
        return False
    last = parse_action_line(ep["lines"][-1])
    if last.name == "done":
        return False
    return final.get("holding") in (False, 0) or (
        final.get("holding") in (True, 1) and _allow_holding_done(ep) and last.name == "insert")


def terminal_v25(pack, ep, seed, kind, variant):
    selected = ep.get("_include_done")
    if selected is None:
        selected = _hash_number("done", seed, ep["episode_id"], kind, variant) % 100 < 58
    if selected and not pack.pending and terminal_eligible(ep):
        final = ep["snapshots"][-1]
        pack.turn(['done("ok")'], final, tier="S0" if final.get("_synthetic_release") else "S2")
        return True
    return False


def _missing_classes(actions, ep):
    """Classify a track as pixel-eligible only if every replacement has a clean hit."""
    from async_rua.tools.reannotate_v2 import clean_pixel_hit

    initial = ep["snapshots"][0]
    objects = {o.short_id: o for o in scene_objects(initial)}
    labels = Counter(o.label.strip().casefold() for o in objects.values())
    targets, hits, blocked = {}, {}, set()
    for i, action in enumerate(actions):
        oid = action.ref.obj_id if action.ref else None
        obj = objects.get(oid)
        if not obj or not obj.label.strip() or obj.label.strip().startswith("at ("):
            continue
        targets[oid] = obj
        snap = ep["snapshots"][ep["snapshot_indices"][i]]
        rpc = ep["rpc_indices"][i] if "rpc_indices" in ep else snap.get("rpc_index", i)
        hits_by_rpc = snap.get("rpc_pixel_hits", {})
        hit = hits_by_rpc.get(str(rpc)) or initial.get("rpc_pixel_hits", {}).get(str(rpc))
        track = next((o for o in scene_objects(snap) if o.short_id == oid), None)
        if (labels[obj.label.strip().casefold()] != 1 or obj.id_conf < MIN_PIXEL_CONF or obj.status != "tracked"
                or not track or track.id_conf < MIN_PIXEL_CONF or track.status != "tracked"
                or not clean_pixel_hit(hit, action.name)):
            blocked.add(oid)
        else:
            hits[i] = hit
    return {k: v for k, v in targets.items() if k not in blocked}, {
        k: v for k, v in targets.items() if k in blocked}, hits


def _event_indices(actions, kind):
    if kind in ("post_t2_spec", "grasp_miss_retry"):
        return [i for i, a in enumerate(actions[:-1]) if a.name == "grasp" and a.ref.obj_id
                and actions[i+1].name in ("lift", "carry", "move")]
    if kind == "lookahead_resample":
        return [i for i, a in enumerate(actions[:-1]) if a.tier == "T1_BLENDABLE"]
    if kind in ("heartbeat_keep", "flush_recovery"):
        return [i for i, a in enumerate(actions) if a.name in ("approach", "carry", "move")]
    if kind == "longtail_robustness":
        return [i for i, a in enumerate(actions) if a.ref and a.ref.obj_id]
    return []


def _eligible_v25(actions, ep):
    kinds = [k for k in RATIOS if _event_indices(actions, k)]
    if ep is not None:
        px, probe, _ = _missing_classes(actions, ep)
        if px:
            kinds.append("px_missing_target")
        if probe:
            kinds.append("probe_missing_target")
    return kinds


def _missing_v25(ep, actions, turns, kind, seed, variant, *, geom_sink=None,
                 profile="v25", som_mode="off"):
    px, probe, hits = _missing_classes(actions, ep)
    choices = px if kind == "px_missing_target" else probe
    if not choices:
        raise ValueError(f"no eligible target for {kind}")
    oid = list(choices)[variant % len(choices)]
    initial = ep["snapshots"][0]
    scene = scene_objects(initial)
    if kind == "probe_missing_target":
        # Show the loss of tracking even when another instance has the same label.
        target = choices[oid]
        status = "stale" if target.status == "occluded" else "occluded"
        scene = annotate_relations([replace(o, status=status if o.short_id == oid else o.status, relations=[])
                                    for o in scene])
        pack = _Pack(ep, scene, v25=True, geom_sink=geom_sink,
                     prompt_profile="v27" if profile == "v27" else "v26", som_mode=som_mode)
        pack.turn([f"probe(q={json.dumps(target.label, ensure_ascii=False)})"], initial,
                  tier="S2", objects=scene)
        for a, b in turns:
            verified_turn_v25(pack, ep, a, b, seed=seed, refresh=[oid] if a == 0 else ())
    else:
        pack = _Pack(ep, _without(scene, oid), v25=True, geom_sink=geom_sink,
                     prompt_profile="v27" if profile == "v27" else "v26", som_mode=som_mode)
        for a, b in turns:
            snap = ep["snapshots"][ep["snapshot_indices"][a]]
            seq = 1 + _hash_number("px", seed, ep["episode_id"], oid, variant, a) % 180
            frame = f",f={seq}" if seq % 10 >= 6 else ""
            reply = []
            for i in range(a, b):
                line, action = ep["lines"][i], actions[i]
                if action.ref and action.ref.obj_id == oid:
                    hit = hits[i]
                    pixel = f"px(agentview,{hit['u']},{hit['v']}{frame})"
                    line = _pixel_line(line, action, pixel, from_hit=True, v25=True)
                    if action.name in ("place", "carry"):
                        # Recompute clearance from the measured depth, not the old anchor.
                        dz = max(0, hit.get("dz_mm", 0))
                        if action.name == "carry":
                            heights = ep.get("source_targets")
                            if heights and hit.get("bp_xyz"):
                                dz = max(0, round(1000*(heights[i][2]-hit["bp_xyz"][2])))
                            else:
                                dz += action.args.get("dz", 100)
                        line = f"{action.name}({pixel},dz={dz})"
                reply.append(line)
            # Cache hits were measured in the initial agentview, even for later RPCs.
            needs_image = not a or any("px(" in line for line in reply)
            if needs_image:
                snap = dict(snap, frames=dict(snap["frames"], agentview=initial["frames"]["agentview"]))
            pack.turn(reply, snap, objects=_without(scene_objects(snap), oid),
                      tier="S2" if needs_image else "S0", frame_seq=seq if needs_image else None)
    return pack, oid


def _retry_line(action, clearance):
    if action.name == "move":
        if action.ref.kind == "here":
            return _move_clearance(action, "here", clearance)
        if not action.ref.obj_id:
            return action.raw
        ref = action.ref
        dx, dy, dz = ref.offset_mm
        expr = f"{ref.obj_id}.{ref.anchor}+({dx},{dy},{dz+clearance})"
        call = ast.parse(action.raw, mode="eval").body
        return action.raw[:call.args[0].col_offset] + expr + action.raw[call.args[0].end_col_offset:]
    ref = _ref_expr(action)
    if action.name == "carry":
        return f'carry({ref},dz={action.args.get("dz", 100)},clear={action.args.get("clear", 180)+clearance})'
    return f'approach({ref},dz={action.args.get("dz", 80)+clearance})'


def _events_v26(actions):
    """Pair each grasp with its actual opening, including a folded place+release."""
    grasps = [i for i, a in enumerate(actions) if a.name == "grasp"]
    events = {}
    pairs = []
    for n, g in enumerate(grasps):
        stop = grasps[n+1] if n+1 < len(grasps) else len(actions)
        for p in range(g+1, stop):
            a = actions[p]
            if (a.name == "place" and a.args.get("release", 1)) or (
                    a.name == "release" and a.args.get("w", 80) > 0):
                pairs.append((g, p))
                break
    guards = {}
    if len(pairs) >= 2:
        guards["A1"] = (pairs[1][0], pairs[0][1])
    grounded = [(g, p) for g, p in pairs if actions[g].ref.obj_id and
                any(a.name in ("move", "carry", "place") and a.ref.obj_id
                    and a.ref.obj_id != actions[g].ref.obj_id for a in actions[g+1:p+1])]
    if grounded:
        guards["A2"] = grounded[0]
        if len(grasps) == 1:
            guards["A3"] = grounded[0]
    if guards:
        events["premature_done_guard"] = guards
    anchored = [i for i in grasps if actions[i].ref.obj_id]
    if anchored:
        events["l2_replan_retry"] = anchored
    targets = [i for i, a in enumerate(actions) if a.name in ("approach", "move", "carry", "grasp")
               and a.ref.obj_id]
    if targets:
        events["dispatch_rejected_recovery"] = targets
    return events


def _second_object_pairs(actions):
    """Find two grasp/opening pairs with an actual motion chain to the second target."""
    grasps = [i for i, a in enumerate(actions) if a.name == "grasp"]
    pairs = []
    for n, g in enumerate(grasps):
        stop = grasps[n + 1] if n + 1 < len(grasps) else len(actions)
        for p in range(g + 1, stop):
            a = actions[p]
            if (a.name == "place" and a.args.get("release", 1)) or (a.name == "release" and a.args.get("w", 80) > 0):
                pairs.append((g, p))
                break
    for first, second in zip(pairs, pairs[1:]):
        g1, p1 = first
        g2, p2 = second
        if (p1 < g2 and actions[g2].ref and actions[g2].ref.obj_id
                and any(a.name in ("approach", "move") for a in actions[p1 + 1:g2])):
            return first, second
    return None


_OPPOSITE_RIM = dict(rim_west="rim_east", rim_east="rim_west",
                     rim_north="rim_south", rim_south="rim_north")
_CAMERA_OPPOSITE_RIM = dict(rim_front="rim_back", rim_back="rim_front",
                            rim_left="rim_right", rim_right="rim_left")
_RETRY_ANCHOR = dict(_OPPOSITE_RIM, grip="center", center="grip", top="grip")


def _ref_expr(action):
    call = ast.parse(action.raw, mode="eval").body
    node = call.args[0] if call.args else next(k.value for k in call.keywords if k.arg == "ref")
    return ast.get_source_segment(action.raw, node)


def _regrasp(action, scene, *, opposite=False):
    if not opposite:
        return [f"approach({_ref_expr(action)},dz=110)", action.raw]
    oid = action.ref.obj_id
    obj = next(o for o in scene if o.short_id == oid)
    anchor = action.ref.anchor
    if anchor in _CAMERA_OPPOSITE_RIM and anchor in obj.anchors:
        if opposite:
            alt_anchor = _CAMERA_OPPOSITE_RIM[anchor]
            if alt_anchor in obj.anchors:
                anchor = alt_anchor
            else:
                sides = [k for k in _CAMERA_OPPOSITE_RIM if k in obj.anchors]
                if sides:
                    anchor = max(sides, key=lambda k: math.dist(obj.anchors[anchor], obj.anchors[k]))
    elif anchor in ("rim", "rim_nearest") and anchor in obj.anchors:
        sides = [k for k in _OPPOSITE_RIM if k in obj.anchors]
        if sides:
            anchor = min(sides, key=lambda k: math.dist(obj.anchors[anchor], obj.anchors[k]))
    anchor = _RETRY_ANCHOR.get(anchor, anchor)
    mode = "rim" if anchor.startswith("rim") else ("handle" if anchor == "handle" else "center")
    ref = f"{oid}.{anchor}"
    return [f"approach({ref},dz=110)", f'grasp({ref},mode="{mode}",w={action.args.get("w", 0)})']


def _dispatch_retry(actions, i, snap, *, profile: str = "v26"):
    oid = actions[i].ref.obj_id
    obj = next(o for o in scene_objects(snap) if o.short_id == oid)
    same = [a for a in actions if a.ref and a.ref.obj_id == oid]
    if snap.get("holding"):
        target = next((a for a in same if a.name in ("carry", "place")), actions[i])
        return f"carry({_ref_expr(target)},dz=100)"

    label = obj.label.casefold().replace("_", " ").replace("-", " ").split()
    container = any(k in label for k in ("drawer", "cabinet", "bowl", "cup", "mug", "pot", "pan", "basket"))
    for name in ("grasp", "approach"):
        for a in same:
            if a.name == name and (not container or a.ref.anchor == "handle" or a.ref.anchor.startswith("rim")):
                return f"approach({_ref_expr(a)},dz=90)"
    if container:
        order = ((*_CAMERA_OPPOSITE_RIM, "rim_nearest", "rim", *_OPPOSITE_RIM, "handle")
                 if profile == "v27"
                 else ("rim_nearest", "rim", *_CAMERA_OPPOSITE_RIM, *_OPPOSITE_RIM, "handle"))
        anchor = next((k for k in order if k in obj.anchors), None)
        if not anchor:
            return f"probe(q={json.dumps(obj.label, ensure_ascii=False)})"
    else:
        anchor = "grip" if "grip" in obj.anchors else "top"
    return f"approach({oid}.{anchor},dz=90)"


def _dropped_scene(snap, oid, goal, rng):
    from async_rua.tools.reannotate_v2 import _translate

    scene = [replace(o, status="tracked" if o.status == "held" else o.status, relations=[])
             for o in scene_objects(snap)]
    obj = next(o for o in scene if o.short_id == oid)
    surface = next(o for o in scene if o.short_id == goal)
    # Move outwards along the nearest edge, including when already off-centre.
    margins = [surface.bbox_xyz[k]/2 - abs(obj.pos_xyz[k]-surface.pos_xyz[k]) for k in (0, 1)]
    axis = min(range(2), key=margins.__getitem__)
    minimum = max(55, math.floor(1000*margins[axis])+1)
    # An abort may happen earlier in the transfer, outside a wide tray.
    delta = minimum+5 if minimum > 80 else rng.randint(minimum, 80)
    xyz = list(obj.pos_xyz)
    xyz[axis] += math.copysign(delta/1000, xyz[axis]-surface.pos_xyz[axis])
    scene[scene.index(obj)] = _translate(obj, xyz, False)
    for o in annotate_relations(scene):
        o.relations[:] = [r for r in o.relations if not r.startswith(("on:", "in:"))]
    return scene, delta


def _augment_v26(ep, actions, kind, seed, variant, subtype, *, geom_sink=None,
                 profile="v26", som_mode="off"):
    events = _events_v26(actions).get(kind)
    if not events:
        raise ValueError(f"no eligible action for {kind}")
    snaps, indices = ep["snapshots"], ep["snapshot_indices"]
    turns = canonical_turns(ep["lines"], indices, ep.get("rpcs", ()))
    pack = _Pack(ep, scene_objects(snaps[0]), v25=True, geom_sink=geom_sink,
                 som_mode=som_mode, prompt_profile=profile)
    details = {}

    def prefix(i, *, interrupt=False):
        for left, right in turns:
            if right <= i:
                verified_turn_v25(pack, ep, left, right, seed=seed)
            elif interrupt:
                return verified_turn_v25(pack, ep, left, i+1, seed=seed, defer=True)
            else:
                if left < i:
                    verified_turn_v25(pack, ep, left, i, seed=seed)
                break

    def decision(lines, snap, scene, *, tier="S2"):
        pack.counterfactual_turn = len(pack.turns)
        pack.turn(lines, snap, tier=tier, objects=scene, refresh=[o.short_id for o in scene])

    if kind == "premature_done_guard":
        requested = subtype
        subtype = subtype or list(events)[variant % len(events)]
        if subtype not in events:
            raise ValueError(f"no eligible action for {subtype}")
        g, p = events[subtype]
        review = snaps[indices[p+1]] if p+1 < len(indices) else snaps[-1]
        if subtype == "A1":
            prefix(p+1)
            # Skip waits or retreat motions belonging to the preceding object.
            start = g
            while start > p+1 and g-start < 2:
                before = actions[start-1]
                if before.name not in ("approach", "move") or before.ref.obj_id != actions[g].ref.obj_id:
                    break
                start -= 1
            decision(ep["lines"][start:g+1], review, scene_objects(review))
        else:
            oid = actions[g].ref.obj_id
            goal = next(a.ref.obj_id for a in reversed(actions[g+1:p+1])
                        if a.name in ("place", "carry", "move") and a.ref.obj_id and a.ref.obj_id != oid)
            rng = random.Random(f"drop/{seed}/{ep['episode_id']}/{variant}/{subtype}")
            scene, delta = _dropped_scene(review, oid, goal, rng)
            if subtype == "A3" and (delta > 80 or review.get("holding") not in (False, 0)):
                if requested:
                    raise ValueError("A3 requires a released object within 80 mm of the edge")
                subtype = "A2"
            details["offset_mm"] = delta
            if subtype == "A2":
                # Interrupt a contact motion, never the subsequent gripper opening.
                impact = next(i for i in range(p, g-1, -1) if actions[i].name in ("place", "move", "grasp"))
                active = prefix(impact, interrupt=True)
                contact = dict(snaps[indices[impact]], holding=True)
                pack.flush(active, contact, 2, 1, reason="force_limit_exceeded: 16.12N > 15.00N")
                pack.turn(["release(w=80)"], contact, tier="S0")
            else:
                prefix(p+1)
            review = dict(review, holding=False, gripper_width=.08)
            decision(_regrasp(actions[g], scene), review, scene, tier="S0")
            # Replay the demonstrated transfer up to this opening, including offsets,
            # orientations and explicit releases. The displaced scene has no real images.
            after = snaps[indices[g+1]]
            held = [replace(o, status="held", relations=[]) if o.short_id == oid else o for o in scene]
            obj = next(o for o in held if o.short_id == oid)
            original = next(o for o in scene_objects(after) if o.short_id == oid)
            tcp = [x + new - old for x, new, old in zip(after["eef_pose"][:3], obj.pos_xyz, original.pos_xyz)]
            closed = dict(after, holding=True, eef_pose=[*tcp, *after["eef_pose"][3:]])
            for left, right in turns:
                if g < left <= p:
                    snap = closed if left == g+1 else snaps[indices[left]]
                    pack.turn(ep["lines"][left:right], snap, tier="S0",
                              objects=held if left == g+1 else None, refresh=[oid])
        details["subtype"] = subtype
    elif kind == "l2_replan_retry":
        g = events[(variant//3) % len(events)]
        reason = ("force_limit_exceeded", "retry_budget_exceeded", "commit_need_holding")[variant % 3]
        i = g
        if reason == "commit_need_holding":
            i = g+1
            while i < len(actions) and actions[i].name not in ("carry", "place", "grasp", "release"):
                i += 1
            if i == len(actions) or actions[i].name not in ("carry", "place"):
                i = g
        snap = snaps[indices[i]]
        if i == g and reason == "commit_need_holding":
            prefix(g+1)
            active = pack.turn(["carry(here,dz=100)"], snap, defer=True)
        else:
            active = prefix(i, interrupt=True)
        force = reason == "force_limit_exceeded"
        pack.flush(active, snap, 2 if force else 0, 2 if force else 0,
                   reason="force_limit_exceeded: 18.00N > 15.00N" if force else reason)
        scene = [replace(o, status="tracked", relations=[]) if o.status == "held" else o
                 for o in scene_objects(snap)]
        if profile == "v27" and reason == "force_limit_exceeded":
            oid = actions[g].ref.obj_id
            # Keep the counterfactual observation probe-only so the old grasp
            # cannot be pre-bound before the refreshed scene is available.
            decision([f"probe({oid})" if oid else 'look("wrist")'],
                     dict(snap, holding=False, gripper_width=.08), scene)
            retry = _regrasp(actions[g], scene, opposite=True)
            retry[0] = retry[0].replace("dz=110", "dz=120")
            pack.turn(retry, dict(snap, holding=False, gripper_width=.08), tier="S0",
                      objects=scene, refresh=[o.short_id for o in scene])
        else:
            decision(_regrasp(actions[g], scene, opposite=True), dict(snap, holding=False, gripper_width=.08), scene)
        details["reason"] = reason
    else:
        i = events[(variant//2) % len(events)]
        prefix(i)
        snap = snaps[indices[i]]
        oid = actions[i].ref.obj_id
        reason = "dispatch_rejected:" + ("invalid_arg_target_xyz" if variant % 2 else "unreachable_target")
        bad = f"approach({_ref_expr(actions[i])},dz=-900)" if variant % 2 else f"move({oid}.center+(900,0,0))"
        failed = pack.turn([bad], snap, defer=True)
        pack.flush(failed, snap, 0, 0, reason=reason)
        reply = _dispatch_retry(actions, i, snap, profile=profile)
        decision([reply], snap, scene_objects(snap))
        details["reason"] = reason
    row = pack.result(kind, variant)
    row.update(details, dataset=V27_SFT_DATASET if profile == "v27" else V26_SFT_DATASET, complete=False, async_augmented=True,
               counterfactual_turn=pack.counterfactual_turn)
    return row


def _augment_v25(ep, actions, kind, seed, variant, *, v26=False, geom_sink=None,
                 profile="v25", som_mode="off"):
    lines, snaps = ep["lines"], ep["snapshots"]
    turns = canonical_turns(lines, ep["snapshot_indices"], ep.get("rpcs", ()))
    rng = random.Random(f"{seed}/{ep['episode_id']}/{kind}/{variant}")
    target = None
    if kind in _MISSING_SLICES:
        pack, target = _missing_v25(ep, actions, turns, kind, seed, variant,
                                    geom_sink=geom_sink, profile=profile, som_mode=som_mode)
    else:
        pack = _Pack(ep, scene_objects(snaps[0]), v25=True, geom_sink=geom_sink,
                     prompt_profile="v27" if profile == "v27" else "v26", som_mode=som_mode)
        candidates = _event_indices(actions, kind)
        if kind == "lookahead_resample":
            # Prefer an active segment with an empty queue so planning can continue.
            candidates = [i for i in candidates if any(i == end-1 for _, end in turns)] or candidates
        if not candidates:
            raise ValueError(f"no eligible action for {kind}")
        i = rng.choice(candidates)
        event = next(j for j, (a, b) in enumerate(turns) if a <= i < b)
        a, b = turns[event]
        for left, right in turns[:event]:
            verified_turn_v25(pack, ep, left, right, seed=seed)
        s = ep["snapshot_indices"][i]
        snap = snaps[s]
        action = actions[i]
        oid = action.ref.obj_id if action.ref else None
        if kind == "longtail_robustness":
            # The first differing decision sees the track actually go stale.
            pack.counterfactual_turn = len(pack.turns)
            launch = snaps[ep["snapshot_indices"][a]]
            scene = [replace(o, status="stale" if variant % 2 else "occluded")
                     if o.short_id == oid else o for o in scene_objects(launch)]
            pack.turn(['look("wrist")'], launch, objects=scene, tier="S1", refresh=[oid])
            verified_turn_v25(pack, ep, a, b, seed=seed, refresh=[oid])
        else:
            active = verified_turn_v25(pack, ep, a, b, seed=seed, defer_at=i-a)
            pack.counterfactual_turn = len(pack.turns)
            if kind == "grasp_miss_retry" or (not v26 and kind == "post_t2_spec" and variant % 2):
                kind = "grasp_miss_retry"
                failed = dict(snaps[ep["snapshot_indices"][i+1]], gripper_width=.002, holding=False,
                              objects=snap["objects"])
                pack.settle([active], failed=True)
                pack.flush(active, failed, 0, 1, reason="grasp_failed")
                retry_tier = "S0" if v26 else "S2"
                pack.turn(["release(w=80)"], failed, tier=retry_tier)
                ref = f"{oid}.{action.ref.anchor}"
                mode = action.args.get("mode", "rim" if action.ref.anchor.startswith("rim") else "center")
                pack.turn([f"approach({ref},dz=95)", f'grasp({ref},mode="{mode}")'],
                          dict(failed, gripper_width=.08), tier=retry_tier)
            elif kind in ("post_t2_spec", "lookahead_resample"):
                # Never speculate beyond a queued, unsettled barrier.
                reply = ["keep()"]
                if not pack.pending and event+1 < len(turns):
                    event += 1
                    left, right = turns[event]
                    reply = lines[left:right]
                pack.turn(reply, snap, active=active, h=rng.randint(300, 2000))
            elif kind == "heartbeat_keep":
                if variant % 2 and oid:
                    drift = rng.randint(26, 45)
                    pack.drift = (oid, drift)
                    pack.turn([_retry_line(action, 25), *lines[i+1:b]], snap, active=active, h=700,
                              replace_active=True,
                              note=f"heartbeat {oid} drift=({drift},0,0)mm")
                else:
                    pack.turn(["keep()"], snap, active=active, h=900, note="heartbeat target stable")
            else:
                pack.flush(active, snap, variant % 3, 1)
                pack.turn([_retry_line(action, 40), *lines[i+1:b]], snap, tier="S1")
        for left, right in turns[event+1:]:
            verified_turn_v25(pack, ep, left, right, seed=seed)
    terminal_v25(pack, ep, seed, kind, variant)
    row = pack.result(kind, variant)
    row.update(complete=True, async_augmented=True)
    if target:
        row["missing_target"] = target
    return row


def _augment_v27_slice(ep, actions, kind, seed, variant, *, som_mode="id_pill", geom_sink=None):
    """Construct the three long-horizon v2.7 counterfactuals."""
    snaps, indices = ep["snapshots"], ep["snapshot_indices"]
    pack = _Pack(ep, scene_objects(snaps[0]), v25=True, geom_sink=geom_sink,
                 som_mode=som_mode, prompt_profile="v27")

    turns = canonical_turns(ep["lines"], indices, ep.get("rpcs", ()))

    def emit(i, line=None, *, tier="S0", snap=None, **kwargs):
        pack.turn([line or ep["lines"][i]], snap or snaps[indices[i]], tier=tier,
                  **kwargs)

    def prefix_through(end_i):
        """Render the verified canonical prefix through action end_i."""
        for left, right in turns:
            if left > end_i:
                break
            end = min(right, end_i + 1)
            if end > left:
                verified_turn_v25(pack, ep, left, end, seed=seed)

    def remaining_from(start_i):
        for left, right in turns:
            if right <= start_i:
                continue
            begin = max(left, start_i)
            verified_turn_v25(pack, ep, begin, right, seed=seed)

    releases = [i for i, a in enumerate(actions)
                if a.name in ("place", "release") and
                ((a.name == "release" and a.args.get("w", 80) > 0) or
                 (a.name == "place" and a.args.get("release", 1)))]
    details = {}
    if kind == "post_release_verify":
        if not releases:
            raise ValueError("no release action")
        mid = [r for r in releases if r + 1 < len(actions)]
        term = [r for r in releases if r + 1 == len(actions)]
        if mid and (not term or variant % 4 == 3):
            i = mid[(variant // 4) % len(mid)]
            outcome = "continue_next_target"
        else:
            i = term[0] if term else releases[variant % len(releases)]
            outcome = None
        prefix_through(i)
        post_idx = indices[i + 1] if i + 1 < len(indices) else min(len(snaps) - 1, indices[i] + 1)
        review = dict(snaps[post_idx], holding=False,
                      gripper_width=max(float(snaps[post_idx].get("gripper_width") or .08), .075))
        review_scene = [replace(o, status="tracked") if o.status == "held" else o for o in scene_objects(review)]
        placed_oid = None
        for g in range(i - 1, -1, -1):
            if actions[g].name == "grasp" and actions[g].ref and actions[g].ref.obj_id:
                placed_oid = actions[g].ref.obj_id
                break
        goal_oid = next((a.ref.obj_id for a in actions[(g + 1 if placed_oid and 'g' in locals() else 0):i + 1]
                         if a.ref and a.ref.obj_id and a.ref.obj_id != placed_oid and
                         any(o.short_id == a.ref.obj_id for o in review_scene)), None)
        pre_scene = [replace(o, status="occluded") if o.short_id == placed_oid else o for o in review_scene]
        pack.counterfactual_turn = len(pack.turns)
        pack.turn(['look("agent")'], review, tier="S1", objects=pre_scene,
                  refresh=[o.short_id for o in pre_scene])
        if i + 1 < len(actions):
            outcome = "continue_next_target"
            begin = i + 1
            for left, right in turns:
                if right > i + 1:
                    begin = max(left, i + 1)
                    pack.turn(ep["lines"][begin:right], review, tier="S2", objects=review_scene,
                              refresh=[o.short_id for o in review_scene])
                    remaining_from(right)
                    break
        elif (variant % 3 == 2 or not terminal_eligible(ep)) and placed_oid and goal_oid:
            outcome = "missed_regrasp"
            dropped, _ = _dropped_scene(review, placed_oid, goal_oid,
                                        random.Random(f"prv_drop/{seed}/{ep['episode_id']}/{variant}"))
            g = next((j for j in range(i - 1, -1, -1) if actions[j].name == "grasp"), None)
            pack.turn(_regrasp(actions[g], dropped), review, tier="S0", objects=dropped,
                      refresh=[o.short_id for o in dropped])
            after = snaps[indices[min(g + 1, len(indices) - 1)]]
            held = [replace(o, status="held", relations=[]) if o.short_id == placed_oid else o for o in dropped]
            obj = next(o for o in held if o.short_id == placed_oid)
            orig = next((o for o in scene_objects(after) if o.short_id == placed_oid), obj)
            tcp = [x + new - old for x, new, old in zip(after["eef_pose"][:3], obj.pos_xyz, orig.pos_xyz)]
            closed = dict(after, holding=True, eef_pose=[*tcp, *after["eef_pose"][3:]])
            for left, right in turns:
                if g < left <= i:
                    snap_t = closed if left == g + 1 else dict(snaps[indices[left]], holding=True)
                    pack.turn(ep["lines"][left:right], snap_t, tier="S0",
                              objects=held if left == g + 1 else None, refresh=[placed_oid])
        elif terminal_eligible(ep):
            outcome = "verified_done"
            pack.turn(['done("ok")'], review, tier="S2", objects=review_scene,
                      refresh=[o.short_id for o in review_scene])
        elif review.get("holding") in (False, 0):
            outcome = "wait_fallback"
            pack.turn(["wait(200)"], review, tier="S2", objects=review_scene,
                      refresh=[o.short_id for o in review_scene])
        details["verify_outcome"] = outcome
    elif kind == "speculative_done_guard":
        hold_motions = [i for i, a in enumerate(actions) if a.name in ("carry", "move")]
        subtype = None
        if releases and variant % 2 == 0:
            i = releases[(variant // 2) % len(releases)]
            if i + 1 < len(actions) or terminal_eligible(ep):
                subtype = "speculative_done_after_barrier"
            else:
                viable = [r for r in releases if r + 1 < len(actions)]
                if viable:
                    i, subtype = viable[(variant // 2) % len(viable)], "speculative_done_after_barrier"
        if subtype is None:
            subtype = "done_while_holding"
            candidates = releases or hold_motions
            if not candidates:
                raise ValueError("no speculative completion")
            i = candidates[(variant // 2) % len(candidates)]
        if not (releases or hold_motions):
            raise ValueError("no speculative completion")
        details["subtype"] = subtype
        prefix_through(i - 1)
        launch = dict(snaps[indices[i]], holding=True,
                      gripper_width=min(float(snaps[indices[i]].get("gripper_width") or .02), .04))
        if subtype == "speculative_done_after_barrier":
            active = pack.turn([ep["lines"][i]], launch, tier="S0", defer=True)
            bad_done = pack.turn(['done("ok")'], launch, active=active, h=450, tier="S0", defer=True,
                                 allow_unsettled_done=True)
            post_idx = indices[i + 1] if i + 1 < len(indices) else min(len(snaps) - 1, indices[i] + 1)
            post = dict(snaps[post_idx], holding=False,
                        gripper_width=max(float(snaps[post_idx].get("gripper_width") or .08), .075))
            post_scene = [replace(o, status="tracked") if o.status == "held" else o for o in scene_objects(post)]
            pack.flush(bad_done, post, 0, 0, reason="speculative_done_after_barrier")
            pack.counterfactual_turn = len(pack.turns)
            if i + 1 < len(actions):
                for left, right in turns:
                    if right > i + 1:
                        begin = max(left, i + 1)
                        pack.turn(ep["lines"][begin:right], post, tier="S2", objects=post_scene,
                                  refresh=[o.short_id for o in post_scene])
                        remaining_from(right)
                        break
            elif terminal_eligible(ep):
                pack.turn(['done("ok")'], post, tier="S2", objects=post_scene,
                          refresh=[o.short_id for o in post_scene])
        else:
            bad_done = pack.turn(['done("ok")'], launch, tier="S0", defer=True,
                                 allow_unsettled_done=True)
            pack.flush(bad_done, launch, 0, 0, reason="done_while_holding")
            pack.counterfactual_turn = len(pack.turns)
            action = actions[i]
            if action.name in ("place", "release"):
                completion = ep["lines"][i]
            else:
                completion = f"place({_ref_expr(action) if action.ref else 'here'},dz=20,release=1)"
            pack.turn([completion], launch, tier="S1", objects=scene_objects(launch))
            if action.name in ("place", "release") and i + 1 < len(actions):
                remaining_from(i + 1)
    elif kind == "second_object_reacquire":
        pairs = _second_object_pairs(actions)
        if not pairs:
            raise ValueError("no second object")
        (first_i, settle), (second_i, _) = pairs
        second_oid = actions[second_i].ref.obj_id
        prefix_through(settle)
        raw = snaps[indices[settle + 1]]
        review = dict(raw, holding=False, gripper_width=max(float(raw.get("gripper_width") or .08), .075))
        clean_scene = [replace(o, status="tracked") if o.status == "held" else o for o in scene_objects(review)]
        degraded = "stale" if variant % 2 else "occluded"
        degraded_scene = annotate_relations([replace(o, status=degraded, id_conf=min(o.id_conf, .32), relations=[])
                                             if o.short_id == second_oid else replace(o, relations=[])
                                             for o in clean_scene])
        pack.counterfactual_turn = len(pack.turns)
        pack.turn(['look("agent")'], review, tier="S1", objects=degraded_scene,
                  refresh=[o.short_id for o in degraded_scene])
        if variant % 3 != 2:
            pack.turn([f"probe({second_oid})"], review, tier="S2", objects=degraded_scene)
        for left, right in turns:
            if right > settle + 1:
                begin = max(left, settle + 1)
                pack.turn(ep["lines"][begin:right], review, tier="S2", objects=clean_scene,
                          refresh=[second_oid, *(o.short_id for o in clean_scene)])
                remaining_from(right)
                break
        if ep.get("_include_done") is True:
            terminal_v25(pack, ep, seed, kind, variant)
    else:
        raise ValueError(f"unknown v27 slice {kind}")
    row = pack.result(kind, variant)
    row.update(details, dataset=V27_SFT_DATASET, complete=False, async_augmented=True,
               counterfactual_turn=pack.counterfactual_turn)
    return row


def augment_episode(ep, kind, *, seed=0, variant=0, profile=None, v25=False, subtype=None,
                    geom_sink: list[dict] | None = None, allow_heldout_eval: bool = False,
                    som_mode=None, o_perm: bool = False):
    """One coherent counterfactual per pack. Variant alternates positive/negative examples."""
    if hasattr(ep, "to_dict"):
        ep = ep.to_dict()
    if profile == "v27" and o_perm:
        ep = permute_episode_object_ids(ep, random.Random((seed, ep.get("episode_id"), kind, variant).__repr__()))
    if som_mode is None:
        som_mode = "id_pill" if profile == "v27" else "off"
    diagnostic = allow_heldout_eval and ep.get("split") in ("validation", "eval", "validation_diagnostic")
    if diagnostic:
        # Verify the original replay under its upstream eval contract.
        ep = dict(ep, split="eval")
    elif ep.get("split") in ("validation", "validation_diagnostic"):
        raise ValueError("validation augmentation requires allow_heldout_eval=True")
    check_metadata(ep)
    if not _verified(ep):
        raise ValueError("only successful replay-verified episodes are eligible")
    if diagnostic:
        ep["split"] = "validation_diagnostic"
    rng = random.Random(f"{seed}/{ep['episode_id']}/{kind}/{variant}")
    lines, snaps = list(ep["lines"]), ep["snapshots"]
    actions = [parse_action_line(s) for s in lines]
    if profile == "v27" and kind in V27_NEW_SLICES:
        return _augment_v27_slice(ep, actions, kind, seed, variant, som_mode=som_mode, geom_sink=geom_sink)
    if kind in V26_SLICES:
        return _augment_v26(ep, actions, kind, seed, variant, subtype, geom_sink=geom_sink,
                            profile="v27" if profile == "v27" else "v26", som_mode=som_mode)
    if profile in ("v26", "v27"):
        return dict(_augment_v25(ep, actions, kind, seed, variant, v26=True, geom_sink=geom_sink,
                                 profile="v27" if profile == "v27" else "v26", som_mode=som_mode),
                    dataset=V27_SFT_DATASET if profile == "v27" else V26_SFT_DATASET)
    if v25 or profile == "v25":
        return _augment_v25(ep, actions, kind, seed, variant, geom_sink=geom_sink)
    if not actions or kind not in _eligible(actions, ep=ep, include_v2=kind in _MISSING_SLICES):
        raise ValueError(f"no eligible action for {kind}")

    def snapshot(i):
        return snaps[ep["snapshot_indices"][i]]

    objects = scene_objects(snaps[0])
    target = next((a.ref.obj_id for a in actions if a.ref and a.ref.obj_id), None)
    action_pixels = {}
    if kind in _MISSING_SLICES:
        labels, pixels, action_pixels = _missing_targets(actions, ep)
        choices = list(pixels) if kind == "px_missing_target" else [k for k, v in labels.items() if v]
        if kind == "probe_missing_target" and variant % 2:
            choices = [k for k in choices if k in pixels] or choices
        target = choices[variant % len(choices)]
        objects = _without(objects, target)
    pixel = snaps[0].get("pixels", {}).get("wrist", {}).get(target)
    articulated = any(a.name == "arc" for a in actions)
    masked = kind == "longtail_robustness" and variant % 3 == 2 and pixel and not articulated
    if kind == "longtail_robustness" and not articulated:
        objects = [replace(o, status="stale" if variant % 3 else "occluded") if o.short_id == target else o
                   for o in objects if not (masked and o.short_id == target)]
        # A remaining object's relations must not disclose a removed track.
        objects = annotate_relations([replace(o, relations=[]) for o in objects])
    pack = _Pack(ep, objects, geom_sink=geom_sink)

    def chunks(start, end):
        for j in range(start, end, 3):
            pack.turn(lines[j:min(j+3, end)], snapshot(j))

    if kind in _MISSING_SLICES:
        seq = snaps[0].get("frame_seqs", {}).get("agentview", 0)
        if target in pixels:
            u, v = pixels[target]
            px = f"px(agentview,{u},{v},f={seq})"
        if kind == "probe_missing_target":
            query = json.dumps(labels[target], ensure_ascii=False)
            arg = px + "," if variant % 2 and target in pixels else ""
            pack.turn([f"probe({arg}q={query})"], snaps[0], tier="S2", objects=objects,
                      note=f"agentview f={seq} target not in scene table")
            pack.turn(lines[:2], snaps[0], tier="S2", note=f"probe discovered {target}")
            chunks(2, len(lines))
        else:
            last = 0
            for i, action in enumerate(actions):
                if action.ref and action.ref.obj_id == target:
                    (u_i, v_i), from_hit = action_pixels.get(i, (pixels[target], False))
                    px_i = f"px(agentview,{u_i},{v_i},f={seq})"
                    lines[i] = _pixel_line(lines[i], action, px_i, from_hit=from_hit)
                    last = i
            for j in range(0, last+1, 3):
                snap = snaps[0] if not j else snapshot(j)
                pack.turn(lines[j:min(j+3, last+1)], snap, objects=_without(scene_objects(snap), target),
                          tier="S0" if j else "S2",
                          note="" if j else f"agentview f={seq} target not in scene table")
            chunks(last+1, len(lines))
        return pack.result(kind, variant)

    if kind == "longtail_robustness":
        if articulated:
            j = next(i for i, a in enumerate(actions) if a.name == "arc")
            chunks(0, j)
            if j == 0:
                pack.turn(['look("wrist")'], snapshot(j))
            pack.turn([lines[j]], snapshot(j), tier="S2", note="articulated joint")
            chunks(j+1, len(lines))
        elif masked:
            # No object id, row or target label in the delta. Use the corresponding wrist view.
            u, v = pixel
            snap = snaps[0]
            seq = snap["frame_seqs"]["wrist"]
            pack.turn(['look("wrist")'], snap, objects=objects)
            pack.turn([f"approach(px(wrist,{u},{v},f={seq}),dz=80)"], snap, objects=objects,
                      tier="S1", note=f"wrist f={seq} target missing from registry")
        else:
            reply = f"probe({target})" if target and variant % 3 == 0 else 'look("wrist")'
            pack.turn([reply], snaps[0], objects=objects, note="target occluded or stale")
            pack.turn(lines[:2], snaps[0], tier="S1", note=f"{target or 'target'} reacquired")
            chunks(2, len(lines))
        return pack.result(kind, variant)

    if kind == "lookahead_resample":
        i = rng.choice([j for j, a in enumerate(actions[:-1]) if a.tier == "T1_BLENDABLE"])
    elif kind == "post_t2_spec":
        preferred = [j for j, a in enumerate(actions[:-1]) if a.name == "grasp"
                     and actions[j+1].name in ("lift", "carry")]
        i = preferred[0] if preferred else next(
            j for j, a in enumerate(actions[:-1]) if a.name == "grasp" and actions[j+1].name == "move")
    else:
        preferred = [j for j, a in enumerate(actions) if a.name in ("approach", "carry")]
        candidates = preferred or [j for j, a in enumerate(actions) if a.name == "move"]
        i = rng.choice(candidates)
    start = max(0, i-1)
    chunks(0, start)
    snap = snapshot(i)
    active = pack.turn(lines[start:i+1], snapshot(start), defer=True)
    ref = active.ref
    oid = ref.obj_id if ref else None
    name = active.name
    # Retain offsets when changing strategy or retrying a grasp.
    expr = ast.parse(lines[i], mode="eval").body
    ref_text = (ast.unparse(expr.args[0]).replace(", ", ",").replace(" + ", "+").replace(" @ ", "@")
                if ref else "here")
    next_i = i + 1
    if kind == "lookahead_resample" or (kind == "post_t2_spec" and variant % 2 == 0):
        predict = "GRASP_HOLDING" if name == "grasp" else "AT_GOAL"
        pack.turn(lines[next_i:next_i+2], snap, active=active, predict=predict, h=rng.randint(300, 2000))
        next_i += 2
    elif kind == "post_t2_spec":
        pack.settle([active], failed=True)
        pack.turn([f"approach({ref_text},dz=95)", lines[i]], snap, tier="S1",
                  note="[SETTLED] grasp holding=false")
    elif kind == "heartbeat_keep":
        if variant % 2 == 0 or not oid:
            pack.turn(["keep()"], snap, active=active, h=900, note="heartbeat target stable")
        else:
            drift = rng.randint(26, 45)
            pack.drift = (oid, drift)
            replan_line = (_move_clearance(active, ref_text, 25) if name == "move"
                           else f"{name}({ref_text},dz={active.args.get('dz', 80)+25})")
            pack.turn([replan_line], snap, active=active, h=700,
                      note=f"heartbeat {oid} drift=({drift},0,0)mm")
    else:
        level = variant % 3
        pack.flush(active, snap, level, 1)
        if name == "move":
            retry = _move_clearance(active, ref_text, 40)
        elif name == "carry":
            retry = f"carry({ref_text},dz={active.args.get('dz', 100)},clear={active.args.get('clear', 180)+60})"
        else:
            retry = f"approach({ref_text},dz={active.args.get('dz', 80)+40})"
        again = level == 2 or variant % 2 == 1
        second = pack.turn([retry], snap, tier="S1", defer=again)
        if again:
            pack.flush(second, snap, level, 2)
            obj = next((o for o in scene_objects(snap) if o.short_id == oid), None)
            recovery = [f"probe({oid})", retry] if oid else ['look("wrist")', retry]
            if name == "approach" and obj and ref.anchor.startswith("rim") and ref.anchor in obj.anchors:
                camera_sides = [k for k in obj.anchors if k in _CAMERA_OPPOSITE_RIM]
                if ref.anchor in _CAMERA_OPPOSITE_RIM and camera_sides:
                    preferred = _CAMERA_OPPOSITE_RIM.get(ref.anchor)
                    sides = [preferred] if preferred in obj.anchors else camera_sides
                else:
                    sides = [k for k in obj.anchors if k in {"rim_north", "rim_south", "rim_east", "rim_west"}]
                if sides:
                    other = max(sides, key=lambda k: math.dist(obj.anchors[k], obj.anchors[ref.anchor]))
                    alt = f"{oid}.{other}"
                    recovery = [f"approach({alt},dz=120)"]
                    if next_i < len(actions) and actions[next_i].name == "grasp" and actions[next_i].ref == ref:
                        lines[next_i] = f'grasp({alt},mode="rim")'
            pack.turn(recovery, snap, tier="S2", note="change strategy before retry")
    chunks(next_i, len(lines))
    return pack.result(kind, variant)


def augment_dataset(source, output, *, seed=0, ratios=None, all_slices=False, summary=None,
                    profile=None, v25=False, som_mode=None, o_perm: bool = False):
    summary = Path(summary or str(output)+".stats.json")
    if len({Path(source).resolve(), Path(output).resolve(), summary.resolve()}) != 3:
        raise ValueError("input, output and stats paths must be distinct")
    v27 = profile == "v27"
    v26 = profile in ("v26", "v27")
    v25 = bool(v25 or profile in ("v25", "v26", "v27"))
    if ratios is None:
        ratios = RATIOS_V27 if v27 else RATIOS_V26 if v26 else RATIOS_V2 if v25 else RATIOS
    allowed_ratios = RATIOS_V27 if v27 else RATIOS_V26 if v26 else RATIOS_V2
    if (not ratios or set(ratios)-set(allowed_ratios) or any(not math.isfinite(v) or v < 0 for v in ratios.values())
            or not sum(ratios.values())):
        raise ValueError("invalid augmentation weights")
    rng = random.Random(seed)
    counts, turns, skipped = Counter(), 0, 0
    splits = {}
    with dataset_output(output) as out:
        for ep in read_jsonl(source):
            check_metadata(ep)
            for key in (ep["init_state_sha256"], task_identity(ep)):
                if splits.setdefault(key, ep["split"]) != ep["split"]:
                    raise ValueError("cross-split leakage")
            if not _verified(ep):
                skipped += 1
                continue
            eligible = _eligible([parse_action_line(s) for s in ep["lines"]], ep=ep,
                                 include_v2=bool(set(ratios)-set(RATIOS)), v25=v25, v26=v26, v27=v27)
            choices = [k for k in eligible if ratios.get(k, 0)]
            if not choices:
                skipped += 1
                continue
            selected = choices if all_slices else rng.choices(choices, [ratios[k] for k in choices])
            for kind in selected:
                row = augment_episode(ep, kind, seed=seed, variant=counts[kind], v25=v25,
                                      profile=profile, som_mode=som_mode, o_perm=o_perm)
                write_row(out, row)
                counts[kind] += 1
                turns += len(row["turns"])
    stats = dict(seed=seed, ratios=ratios, packs=sum(counts.values()), turns=turns,
                 skipped=skipped, slices=dict(counts))
    summary.write_text(json.dumps(stats, indent=2)+"\n")
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--summary")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--all-slices", action="store_true")
    p.add_argument("--ratios", type=json.loads, help="JSON object of slice weights")
    p.add_argument("--profile", choices=("v1", "v2", "v25", "v26", "v27"), default=None)
    p.add_argument("--som-mode", choices=("off", "id_pill"), default=None)
    p.add_argument("--o-perm", action="store_true")
    p.add_argument("--v25", action="store_true")
    args = vars(p.parse_args(argv))
    print(json.dumps(augment_dataset(args.pop("input"), **args)))


if __name__ == "__main__":
    main()
