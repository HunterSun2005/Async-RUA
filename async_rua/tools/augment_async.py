"""Pack successful replay-verified trajectories into append-only multimodal SFT episodes."""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import random
from collections import Counter
from dataclasses import replace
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
from async_rua.tools.import_official import SOURCE as OFFICIAL_SOURCE
from async_rua.tools.transpile_trace import _fmt_compact_number

RATIOS = dict(lookahead_resample=.35, post_t2_spec=.15, heartbeat_keep=.12,
              flush_recovery=.20, longtail_robustness=.18)


RATIOS_V2 = dict(lookahead_resample=.25, post_t2_spec=.12, heartbeat_keep=.08,
                 flush_recovery=.15, longtail_robustness=.10,
                 px_missing_target=.18, probe_missing_target=.12)


_MISSING_SLICES = {"px_missing_target", "probe_missing_target"}


def _verified(ep):
    if ep.get("source") == OFFICIAL_SOURCE and (
            ep.get("split") != "eval" or ep.get("physics_verified") is not True):
        return False
    return all(ep.get(k) is True for k in ("success", "transpile_valid", "replay_verified"))


def _images(snapshot, tier, initial=False):
    cameras = ["agentview"] if initial else {"S0": [], "S1": ["wrist"], "S2": ["wrist", "agentview"]}[tier]
    images = []
    for cam in cameras:
        path = snapshot["frames"][cam]
        with Image.open(path) as image:
            size = 256 if tier == "S1" else 384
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
    def __init__(self, ep, objects):
        self.ep = ep
        self.ctx = AppendOnlyContextManagerV3(ep["instruction"], objects,
                                             _images(ep["snapshots"][0], "S2", initial=True))
        self.sections = ["S1", "S2"]
        self.turns = []
        self.count = 0
        self.epoch = 1
        self.drift = None

    def settle(self, segments, failed=False):
        for seg in segments:
            seg.state = "failed" if failed else "done"
            self.ctx.record_settled(seg)
            self.sections.append("S3")

    def flush(self, seg, snapshot, level, attempt):
        name, reason = [("L0_REPLAN", "ref_ambiguous"), ("L1_SOFT_HOLD", "target_moving"),
                        ("L2_COMPLIANT_ABORT", "contact")][level]
        event = FlushEvent(self.epoch, self.epoch+1, name, reason, snapshot["eef_pose"],
                           [2, 0, 16, 0, 0, 0] if level == 2 else None, [seg.seg_id], 0)
        self.ctx.record_flush(event, retry_count=attempt)
        self.sections.append("S3")
        self.epoch += 1

    def turn(self, lines, snap, *, active=None, h=0, predict="-", note="", tier="S0",
             objects=None, defer=False):
        reply = "\n".join(lines)
        actions = parse_action_lines(reply)
        queue = [active] if active else []
        scene = scene_objects(snap) if objects is None else objects
        if self.drift:
            scene = _shift_scene(scene, *self.drift)
        end = _predicted_end(active, snap, scene) if active else None
        delta, positions = self.ctx.prepare_delta(scene, queue, h, predict, predicted_tcp=end)
        if not active and "gripper_width" in snap:
            tcp = tuple(round(x*1000) for x in snap["eef_pose"][:3])
            delta += f"\ntcp={tcp} holding={int(snap['holding'])} width={round(snap['gripper_width']*1000)}"
        if note:
            delta += "\n" + note
        self.ctx.append_turn(delta, reply, tier, _images(snap, tier), positions=positions)
        self.sections.extend(["S4", "S4"])
        self.turns.append(dict(assistant_index=len(self.sections)-1, vision_tier=tier,
                               prefix_sha256=hashlib.sha256(self.ctx.prefix_bytes()).hexdigest()))
        if active:
            self.settle([active])
        segments = []
        for action in actions:
            self.count += 1
            segments.append(PlanSegment(f"s{self.count}", f"p{len(self.turns)}", self.epoch,
                                        len(segments), action.name, action.tier, action.ref, action.args))
        self.settle(segments[:-1] if defer else segments)
        if defer:
            return replace(segments[-1], state="active", progress=.55)

    def result(self, kind, variant):
        row = {k: self.ep[k] for k in ("episode_id", "suite", "task_id", "seed", "source",
                                      "split", "init_state_sha256")}
        if row["source"] == OFFICIAL_SOURCE:
            row.update(revision=self.ep["revision"], source_sha256=self.ep["source_sha256"],
                       parent_physics_verified=self.ep.get("physics_verified") is True,
                       parent_encoding=self.ep.get("encoding"),
                       parent_edits=sorted({a["kind"] for a in self.ep.get("repair_edits", [])}),
                       parent_source_recoveries=self.ep.get("source_recoveries", []),
                       parent_adjustments=sorted({a["kind"] for a in self.ep.get("adjustments", [])}))
        messages = self.ctx.build_messages()
        return dict(**row, augmentation=kind, variant=variant, messages=messages,
                    sections=self.sections, turns=self.turns, s1_sha256=self.ctx.get_static_prefix_hash(),
                    estimated_tokens=self.ctx.estimated_tokens, assistant_only=True,
                    loss_mask=[int(m["role"] == "assistant") for m in messages])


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


def _pixel_line(line, action, px, *, from_hit=False):
    call = ast.parse(line, mode="eval").body
    node = call.args[0] if call.args else next(k.value for k in call.keywords if k.arg == "ref")
    if not from_hit and action.name == "move" and action.ref.kind == "offset":
        # px cannot carry a reference offset. Keep the displacement on move.
        off = action.args.get("off", (0, 0, 0))
        total = tuple(x+y for x, y in zip(off, action.ref.offset_mm))
        return _move_clearance(replace(action, args=dict(action.args, off=total)), px, 0)
    return line[:node.col_offset] + px + line[node.end_col_offset:]


def _without(scene, target):
    return annotate_relations([replace(o, relations=[]) for o in scene if o.short_id != target])


def _eligible(actions, *, ep=None, include_v2=False):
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


def augment_episode(ep, kind, *, seed=0, variant=0):
    """One coherent counterfactual per pack. Variant alternates positive/negative examples."""
    if hasattr(ep, "to_dict"):
        ep = ep.to_dict()
    check_metadata(ep)
    if not _verified(ep):
        raise ValueError("only successful replay-verified episodes are eligible")
    rng = random.Random(f"{seed}/{ep['episode_id']}/{kind}/{variant}")
    lines, snaps = list(ep["lines"]), ep["snapshots"]
    actions = [parse_action_line(s) for s in lines]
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
    pack = _Pack(ep, objects)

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


def augment_dataset(source, output, *, seed=0, ratios=None, all_slices=False, summary=None):
    summary = Path(summary or str(output)+".stats.json")
    if len({Path(source).resolve(), Path(output).resolve(), summary.resolve()}) != 3:
        raise ValueError("input, output and stats paths must be distinct")
    ratios = RATIOS if ratios is None else ratios
    if (not ratios or set(ratios)-set(RATIOS_V2) or any(not math.isfinite(v) or v < 0 for v in ratios.values())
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
                                 include_v2=bool(set(ratios)-set(RATIOS)))
            choices = [k for k in eligible if ratios.get(k, 0)]
            if not choices:
                skipped += 1
                continue
            selected = choices if all_slices else rng.choices(choices, [ratios[k] for k in choices])
            for kind in selected:
                row = augment_episode(ep, kind, seed=seed, variant=counts[kind])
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
    args = vars(p.parse_args(argv))
    print(json.dumps(augment_dataset(args.pop("input"), **args)))


if __name__ == "__main__":
    main()
