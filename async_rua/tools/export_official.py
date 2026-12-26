"""Export a separate, task-disjoint SFT experiment from the official LIBERO-PRO training release."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from async_rua.context_manager.kv_prompt_v3 import AppendOnlyContextManagerV3, PROTOCOL_V27
from async_rua.perception_daemon.spatial_graph import annotate_relations
from async_rua.scheduler.action_line_parser import parse_action_line, parse_action_lines
from async_rua.tools import check_metadata, read_jsonl, scene_objects, write_row
from async_rua.tools.augment_async import (
    MIN_PIXEL_CONF, RATIOS, RATIOS_V2, RATIOS_V26, RATIOS_V27, _Pack, _allow_holding_done, _eligible, _verified,
    augment_episode, permute_episode_object_ids,
    terminal_eligible, terminal_v25, verified_turn_v25,
)
from async_rua.tools.import_official import (
    ASYNC_SFT_DATASET, SFT_DATASET, V2_SFT_DATASET, V25_SFT_DATASET, V26_SFT_DATASET, V27_SFT_DATASET,
    SOURCE, V26_SLICES, V27_SLICES, V27_NEW_SLICES, _turn_counts,
)
from async_rua.tools.official_corrections import correction_pair, recovery_pack
from async_rua.tools.reannotate_v2 import (
    _translate, is_container_label, is_oow_object, persistent_scene, persistent_scene_v25,
    reground_correction_lines_v2, reground_correction_lines_v25, reground_episode_v2, reground_episode_v25,
)
from async_rua.tools.replay_official import check_translation, run_parallel_ladder_v25
from async_rua.tools.train_qlora_v3 import QLoRAConfigV3, _images, _token_auditor, validate_pack
from async_rua.tools.transpile_trace import canonical_turns, compact_action_line, transpile_episode

FIXED_VAL_FAMILIES_V1 = frozenset({
    "libero_spatial_t5", "libero_object_t0", "libero_object_t1", "libero_goal_t8", "libero_10_t6",
})

V26_CLASSIC_MINIMUMS = dict(lookahead_resample=150, heartbeat_keep=60, flush_recovery=60,
                           probe_missing_target=50, px_missing_target=30)
V26_SLICE_TARGETS = dict(V26_CLASSIC_MINIMUMS, post_t2_spec=80, flush_recovery=80,
                         probe_missing_target=60, px_missing_target=40, premature_done_guard=150)


def _sha256(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _family(ep):
    task = str(ep["task_id"])
    variant = re.fullmatch(r"(libero_(?:spatial|object|goal|10))_(?:swap|lan|object|task)_(t\d+)", task)
    return f"{variant[1]}_{variant[2]}" if variant else task


def _text(message):
    content = message["content"]
    return content if isinstance(content, str) else content[0]["text"]


def _upgrade_extra_pack_v27(row):
    """Upgrade an external pack's protocol and known 3W scene geometry in-place."""
    changed = False
    messages = row.get("messages", [])
    if messages and messages[0].get("role") == "system":
        if messages[0].get("content") != PROTOCOL_V27:
            messages[0]["content"] = PROTOCOL_V27
            changed = True
        row["s1_sha256"] = AppendOnlyContextManagerV3("", prompt_profile="v27").get_static_prefix_hash()
    pattern = re.compile(r"^(o\d+\s+.+?\s+\(([-0-9]+),([-0-9]+),([-0-9]+)\)\s+\w+\s+id=[0-9.]+)(?!\s+sz=)(\s+.*)?$")
    source = row.get("source")
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            texts = [x.get("text", "") if isinstance(x, dict) else "" for x in content]
        elif isinstance(content, str):
            texts = [content]
        else:
            continue
        for ti, text_value in enumerate(texts):
            lines = text_value.splitlines()
            out = []
            local = False
            for line in lines:
                m = pattern.match(line)
                if m and source == "mujoco_3w_press":
                    label = m.group(0).split("(", 1)[0].split(None, 1)[1].strip().casefold()
                    z = int(m.group(4))
                    dims = {"white cover": (46, 56, 24), "start spot": (44, 54, 24)}.get(label)
                    if label == "fixture":
                        dims = (44, 68, max(1, 2 * abs(z)))
                    if dims:
                        line = m.group(1) + f" sz={dims[0]}x{dims[1]}x{dims[2]}" + (m.group(5) or "")
                        local = True
                out.append(line)
            new_text = "\n".join(out)
            if local:
                changed = True
                if isinstance(content, list):
                    content[ti]["text"] = new_text
                else:
                    msg["content"] = new_text
    if changed:
        digest = hashlib.sha256()
        by_idx = {t["assistant_index"]: t for t in row.get("turns", ())}
        for idx, msg in enumerate(messages):
            digest.update(json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
            if idx in by_idx:
                by_idx[idx]["prefix_sha256"] = digest.hexdigest()
    return row


def _keys(ep):
    # Recover the exact task card for external v3 packs, even when metadata disagrees.
    instruction = (_text(ep["messages"][1]).split("\nS2 scene mm\n")[0].removeprefix("Task ")
                   if "messages" in ep else ep["instruction"])
    text = " ".join(instruction.casefold().split())
    return ("family:"+_family(ep), "instruction:"+text, "initial:"+ep["init_state_sha256"])


def partition(episodes, fraction=.1, *, corrections=None, frozen_val_families=None):
    """Join linked families before choosing a deterministic validation subset in each base suite."""
    if not 0 < fraction < 1:
        raise ValueError("invalid validation fraction")
    linked = {}
    for ep in episodes:
        keys = _keys(ep)
        group = set(keys)
        for key in keys:
            group.update(linked.get(key, ()))
        for key in group:
            linked[key] = group
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    for ep in episodes:
        family = _keys(ep)[0]
        group = min(k for k in linked[family] if k.startswith("family:"))
        groups[group].append(ep["episode_id"])
        counts[group][ep["suite"]] += 1
        if corrections and ep["episode_id"] in corrections:
            counts[group]["recovery"] += len(corrections[ep["episode_id"]])
    by_base = defaultdict(list)
    for group in sorted(groups):
        by_base[group.rsplit("_", 1)[0]].append(group)
    validation = set()
    if frozen_val_families is not None:
        fixed = {"family:"+f for f in frozen_val_families}
        validation.update(g for g in groups if linked[g] & fixed)
    for names in (() if frozen_val_families is not None else by_base.values()):
        if len(names) == 1:
            continue
        # At most ten base tasks per suite. Score all nontrivial group subsets
        # without consulting model predictions or breaking up a linked group.
        total = sum((counts[name] for name in names), Counter())

        def score(subset, total=total):
            held = sum((counts[name] for name in subset), Counter())
            missing = sum(held[k] in (0, total[k]) for k in total if k != "recovery")
            deviation = sum(abs(held[k]/total[k]-fraction) for k in total)
            return missing, deviation, subset

        candidates = (s for n in range(1, len(names)) for s in combinations(names, n))
        validation.update(min(candidates, key=score))
    if not validation:
        raise ValueError("not enough independent task groups for validation")
    result = {eid: "validation" if g in validation else "train" for g, ids in groups.items() for eid in ids}
    seen = {}
    for ep in episodes:
        split = result[ep["episode_id"]]
        if any(seen.setdefault(k, split) != split for k in _keys(ep)):
            raise ValueError("cross-split overlap")
    return result


def _turns(ep, *, profile=None):
    """Never plan past a gripper barrier or consume the next teacher observation early."""
    if profile in ("v25", "v26", "v27"):
        yield from canonical_turns(ep["lines"], ep["snapshot_indices"], ep.get("rpcs", ()))
        return
    indices = ep["snapshot_indices"]
    start = 0
    for i, line in enumerate(ep["lines"]):
        action = parse_action_line(line)
        if action.name == "py":
            raise ValueError("Python action in verified path")
        if i > start and (ep["rpcs"][indices[start]]["turn"] != ep["rpcs"][indices[i]]["turn"]
                          or (action.ref and action.ref.obj_id)):
            yield start, i
            start = i
        if i + 1 - start == 3 or action.tier == "T2_BARRIER":
            yield start, i + 1
            start = i + 1
    if start < len(indices):
        yield start, len(indices)


def _path_pack(ep, turns, *, profile=None, seed=0, som_mode=None):
    indices = ep["snapshot_indices"]
    first = turns[0][0]
    initial = ep["snapshots"][indices[first]]
    modern = profile in ("v25", "v26", "v27")
    prompt_profile = "v27" if profile == "v27" else "v26"
    pack = _Pack(dict(ep, snapshots=[initial]), scene_objects(initial), v25=modern,
                 som_mode=("id_pill" if profile == "v27" and som_mode is None else som_mode or "off"),
                 prompt_profile=prompt_profile)
    for start, end in turns:
        if modern:
            verified_turn_v25(pack, ep, start, end, seed=seed)
        else:
            pack.turn(ep["lines"][start:end], ep["snapshots"][indices[start]], tier="S2")
    complete = turns[-1][1] == len(ep["lines"])
    terminal = modern and complete and terminal_v25(pack, ep, seed, "verified_path", first)
    row = pack.result("verified_path", first)
    row["action_range"] = [first, turns[-1][1]]
    row["launch_steps"] = [ep["snapshots"][indices[i]]["step"] for i, _ in turns]
    if profile == "v27":
        row["dataset"] = V27_SFT_DATASET
    elif profile == "v26":
        row["dataset"] = V26_SFT_DATASET
    if modern:
        row["complete"] = complete
        if terminal:
            row["launch_steps"].append(ep["snapshots"][-1]["step"])
    return row


def _measure(row, audit):
    size, labels = audit(row["messages"], list(_images(row["messages"])), row["loss_mask"])
    row.update(total_tokens=size, supervised_tokens=labels)
    return size


def clean_packs(ep, audit, limit, *, profile=None, seed=0, som_mode=None):
    """If a long episode needs multiple packs, start each at its own observed state."""
    def window(turns):
        row = _path_pack(ep, turns, profile=profile, seed=seed, som_mode=som_mode)
        if _measure(row, audit) <= limit:
            yield row
        elif len(turns) == 1:
            raise ValueError(f"single turn exceeds context limit in {ep['episode_id']}")
        else:
            middle = len(turns)//2
            yield from window(turns[:middle])
            yield from window(turns[middle:])

    if not ep["lines"] or len(ep["lines"]) != len(ep["snapshot_indices"]):
        raise ValueError("missing launch observations")
    yield from window(list(_turns(ep, profile=profile)))


def _load(run, source, index, *, allow_short_contact_noop=False):
    manifest = json.loads((run/"input.json").read_text())
    if manifest != dict(sha256=_sha256(source), mode="p0"):
        raise ValueError("unexpected replay source")
    expected = _turn_counts(index)
    episodes = {}
    reports = {}
    for original, report in zip(read_jsonl(source), read_jsonl(run/"audit.jsonl"), strict=True):
        eid = original["episode_id"]
        if (eid in reports or eid != report["episode_id"] or original["source"] != SOURCE
                or original["split"] != "eval" or original["source_success"] is not True
                or original["source_sha256"] != report["source_sha256"]
                or len(original["decisions"]) != expected[eid]):
            raise ValueError(f"source or upstream train index mismatch for {eid}")
        reports[eid] = report
        if report["stage"] == "verified":
            episodes[eid] = original
    if not episodes:
        raise ValueError("no verified episodes")
    for eid, ep in zip(episodes, read_jsonl(run/"verified.jsonl"), strict=True):
        original, report = episodes[eid], reports[eid]
        check_metadata(ep)
        if (not _verified(ep) or report.get("physical") is not True
                or ep["init_state_sha256"] != report["init_state_sha256"]
                or any(ep[k] != original[k] for k in _IDENTITY)
                or ep != json.loads((run/report["directory"]/"verified.jsonl").read_text())):
            raise ValueError(f"unverified or mismatched path for {eid}")
        replay = transpile_episode(ep, verify_replay=True, preserve_waypoints=ep["encoding"] == "waypoints",
                                   allow_short_contact_noop=allow_short_contact_noop)
        check_translation(replay)
        if (not replay.replay_verified or replay.lines != ep["lines"]
                or replay.snapshot_indices != ep["snapshot_indices"]):
            raise ValueError(f"action mismatch in {eid}")
        episodes[eid] = ep
    return episodes, reports


_IDENTITY = ("episode_id", "source", "revision", "suite", "task_id", "seed", "source_sha256", "split")


def _apply_sam3_noise(ep, *, seed=0):
    """Replace placeholder id_conf=1.00 with realistic SAM3 confidence/age without altering 3D positions."""
    base_rng = random.Random(f"sam3/{seed}/{ep['episode_id']}")
    base_conf = {}
    snapshots = []
    for s_idx, snap in enumerate(ep["snapshots"]):
        objects = snap.get("objects")
        if not objects:
            snapshots.append(snap)
            continue
        snap_rng = random.Random(f"sam3/{seed}/{ep['episode_id']}/{s_idx}")
        new_objects = []
        for obj in objects:
            o = dict(obj)
            key = o.get("short_id") or o.get("obj_id") or ""
            if key not in base_conf:
                base_conf[key] = base_rng.uniform(0.52, 0.94)
            id_conf = round(min(0.96, max(0.50, base_conf[key] + snap_rng.uniform(-0.03, 0.03))), 2)
            o["id_conf"] = id_conf
            o["conf"] = round(min(0.98, max(id_conf, id_conf + snap_rng.uniform(0.0, 0.05))), 2)
            o["age_ms"] = snap_rng.randint(5, 45)
            new_objects.append(o)
        snapshots.append(dict(snap, objects=new_objects))
    return dict(ep, snapshots=snapshots)


def _prepare_episode(ep, *, compact_floats=False, sam3_noise=False, seed=0):
    view = ep
    if compact_floats:
        view = dict(view, lines=[compact_action_line(line) for line in view["lines"]])
    if sam3_noise:
        view = _apply_sam3_noise(view, seed=seed)
    return view


def _select_async_slices(actions, count, *, seed=0, split="train", episode_id="", ep=None, v2_slices=False,
                         v25=False, v26=False, v27=False, eligible=None):
    """Draw distinct eligible kinds first, reserving at most one v26 counterfactual."""
    if count <= 0:
        return []
    if eligible is None:
        eligible = _eligible(actions, ep=ep, include_v2=(v2_slices or v25), v25=v25, v26=v26, v27=v27)
    ratios = RATIOS_V27 if v27 else RATIOS_V26 if v26 else RATIOS_V2 if (v2_slices or v25) else RATIOS
    rng = random.Random(f"slices/{seed}/{split}/{episode_id}")
    chosen = []
    if v26 or v27:
        slice_kinds = V27_SLICES if v27 else V26_SLICES
        counterfactuals = [k for k in slice_kinds if k in eligible]
        if counterfactuals:
            if count == 1:
                return [counterfactuals[0]]
            chosen = rng.choices(counterfactuals, weights=[ratios[k] for k in counterfactuals])
    slice_kinds = V27_SLICES if v27 else V26_SLICES
    classic = [k for k in eligible if k not in slice_kinds and ratios.get(k, 0) > 0]
    pool = classic.copy()
    while pool and len(chosen) < count:
        weights = [ratios[k] for k in pool]
        pick = rng.choices(pool, weights=weights, k=1)[0]
        chosen.append(pick)
        pool.remove(pick)
        if (v26 or v27) and not pool and len(chosen) < count:
            # A short trajectory may only support one or two kinds. Use new variants.
            pool = classic.copy()
    return chosen


def _corrections(run, episodes, reports, *, include_sources=False, validate_source_s1=True):
    source = run/"corrections.jsonl"
    stats = json.loads(Path(str(source)+".stats.json").read_text())
    verified = {(r["episode_id"], r["index"]): r for r in stats["audit"] if r["verified"]}
    if len(verified) != stats["verified"]:
        raise ValueError("inconsistent correction count")
    corrections = defaultdict(list)
    for row in read_jsonl(source):
        eid = row["episode_id"]
        parent, report = episodes[eid], reports[eid]
        i, j = row["source_rpc_indices"]
        folder = run/report["directory"]
        if report.get("repair_type") == "measurement":
            folder /= "candidate"
        raw, = read_jsonl(folder/"raw.jsonl")
        expected = verified.pop((eid, i))
        lines = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
        if (any(row[k] != parent[k] or raw[k] != parent[k] for k in (*_IDENTITY, "init_state_sha256"))
                or j != i+1 or row["source_steps"] != expected["steps"] or lines != expected["lines"]
                or lines != list(correction_pair(raw, i)) or row["augmentation"] != "observed_recovery"):
            raise ValueError(f"correction mismatch in {eid}")
        if validate_source_s1:
            validate_pack(row, train=False)
        corrections[eid].append((row, raw, i, lines) if include_sources else row)
    if verified:
        raise ValueError("missing verified correction")
    return corrections


def _count_refs(row, counts):
    kinds = dict(anchor="obj_anchor", offset="obj_offset", pixel="px", here="here", absolute="xyz")
    for message in row["messages"]:
        if message["role"] != "assistant":
            continue
        for line in message["content"].splitlines():
            action = parse_action_line(line)
            if action.name == "probe":
                counts["probe_calls"] += 1
            if "xyz(" in line:
                counts["xyz"] += 1
            elif action.ref:
                counts[kinds.get(action.ref.kind, "other")] += 1


def audit_v25_dataset(train_path, val_path):
    """Audit hard v2.5 publication gates and return manifest-ready metrics."""
    counts = Counter()
    tiers = Counter(dict.fromkeys(("S0", "S1", "S2"), 0))
    prefixes, conflicts = {}, set()
    for training, path in ((True, train_path), (False, val_path)):
        for row in read_jsonl(path):
            tiers.update(t["vision_tier"] for t in row.get("turns", ()))
            digest = hashlib.sha256()
            failed = False
            retry = row.get("augmentation") == "grasp_miss_retry"
            mask = row.get("loss_mask")
            last = None
            for i, message in enumerate(row["messages"]):
                content = message["content"]
                text = content if isinstance(content, str) else content[0]["text"]
                if message["role"] == "assistant":
                    if training:
                        key = (row["episode_id"], digest.digest())
                        if prefixes.setdefault(key, text) != text:
                            conflicts.add(key)
                    actions = [parse_action_line(line) for line in text.splitlines()]
                    if failed or (retry and (mask is None or mask[i])):
                        counts["miss"] += 1
                        counts["released"] += actions[0].name == "release" and actions[0].args.get("w") == 80
                        failed = retry = False
                    for action in actions:
                        last = action
                        ref = action.ref
                        if not ref:
                            continue
                        counts["xyz"] += ref.kind == "absolute"
                        counts["approach_here"] += action.name == "approach" and ref.kind == "here"
                        counts["anchor_off"] += action.name == "move" and bool(ref.obj_id) and "off" in action.args
                        counts["negative_place"] += action.name == "place" and action.args.get("dz", 0) < 0
                        if action.name == "grasp":
                            counts["grasp"] += 1
                            counts["grasp_here"] += ref.kind == "here"
                        if ref.kind == "pixel":
                            counts["px"] += 1
                            counts["f0"] += ref.frame_seq == 0
                elif message["role"] == "user":
                    if "[IN_FLIGHT]" in text:
                        counts["flight"] += 1
                        # The predicted endpoint is not the current TCP measurement.
                        counts["tcp"] += any(line.startswith("tcp=") and "holding=" in line and "width=" in line
                                             for line in text.splitlines())
                    if text.endswith(" grasp failed") or "grasp_failed" in text:
                        failed = True
                if training:
                    digest.update(json.dumps(message, sort_keys=True, ensure_ascii=False,
                                             separators=(",", ":")).encode()+b"\n")
            if failed or retry:
                counts["miss"] += 1
            if row.get("complete", row.get("augmentation") != "observed_recovery"):
                counts["complete"] += 1
                counts["done"] += bool(last and last.name == "done" and last.args.get("status") == "ok")

    def ratio(num, den, empty=0.):
        return counts[num]/counts[den] if counts[den] else empty

    metrics = dict(xyz=counts["xyz"], prompt_label_conflicts=len(conflicts),
                   approach_here_count=counts["approach_here"],
                   move_anchor_with_off_count=counts["anchor_off"],
                   negative_place_dz_count=counts["negative_place"],
                   grasp_here_ratio=ratio("grasp_here", "grasp"), px_f0_ratio=ratio("f0", "px"),
                   inflight_tcp_ratio=ratio("tcp", "flight", 1.),
                   grasp_miss_release_first_ratio=ratio("released", "miss", 1.),
                   done_pack_ratio=ratio("done", "complete"), tier_distribution=dict(tiers),
                   complete_packs=counts["complete"], inflight_turns=counts["flight"],
                   grasp_misses=counts["miss"])
    hard = {
        "xyz": metrics["xyz"] == 0,
        "prompt_label_conflicts": metrics["prompt_label_conflicts"] == 0,
        "approach_here_count": metrics["approach_here_count"] == 0,
        "move_anchor_with_off_count": metrics["move_anchor_with_off_count"] == 0,
        "negative_place_dz_count": metrics["negative_place_dz_count"] == 0,
        "grasp_here_ratio": metrics["grasp_here_ratio"] <= .05,
        "px_f0_ratio": metrics["px_f0_ratio"] <= .05,
        "inflight_tcp_ratio": metrics["inflight_tcp_ratio"] == 1.0,
        "grasp_miss_release_first_ratio": metrics["grasp_miss_release_first_ratio"] == 1.0,
        "done_pack_ratio": .55 <= metrics["done_pack_ratio"] <= .85,
    }
    metrics["passed"] = all(hard.values())
    metrics["checks"] = hard
    if not metrics["passed"]:
        failed = ", ".join(k for k, value in hard.items() if not value)
        raise AssertionError(f"v25 dataset gate failed: {failed}")
    return metrics


def _jitter_episode(ep, *, split, augmentation, seed=0, variant=0):
    """One reproducible rigid calibration error per track, across all observations."""
    if split != "train" or augmentation in ("verified_path", "observed_recovery"):
        return ep
    snapshots = []
    for snap in ep["snapshots"]:
        scene = []
        for obj in scene_objects(snap):
            rng = random.Random(f"jitter/{seed}/{ep['episode_id']}/{augmentation}/{variant}/{obj.short_id}")
            delta = [min(2*s, max(-2*s, rng.gauss(0, s))) for s in (.003, .003, .002)]
            pos = tuple(x+d for x, d in zip(obj.pos_xyz, delta))
            scale = rng.uniform(.96, 1.04)
            shifted = _translate(obj, pos, obj.status == "held")
            if not is_oow_object(obj) and is_oow_object(shifted):
                shifted = obj
            confidence = min(1., max(0., obj.id_conf+rng.uniform(-.025, .025)))
            # Jitter must not flip a preselected track between pixel and probe eligibility.
            if (confidence < MIN_PIXEL_CONF) != (obj.id_conf < MIN_PIXEL_CONF):
                confidence = obj.id_conf
            scene.append(replace(shifted, status=obj.status, relations=[],
                                 bbox_xyz=tuple(w*scale for w in obj.bbox_xyz),
                                 id_conf=confidence,
                                 age_ms=max(0, obj.age_ms+rng.randint(-5, 5))))
        snapshots.append(dict(snap, objects=[asdict(o) for o in annotate_relations(scene)]))
    return dict(ep, snapshots=snapshots)


def _terminal_counts(row):
    if not row.get("complete", row.get("augmentation") != "observed_recovery"):
        return 0, 0
    for i in range(len(row["messages"])-1, -1, -1):
        msg = row["messages"][i]
        if msg["role"] == "assistant" and row["loss_mask"][i]:
            last = parse_action_line(_text(msg).splitlines()[-1])
            return 1, int(last.name == "done" and last.args.get("status") == "ok")
    raise ValueError("no supervised turn")


def _check_split(row, split, owners):
    if row["split"] != split:
        raise ValueError(f"unexpected {row['split']} pack in {split}")
    for key in (*_keys(row), "episode:"+row["episode_id"]):
        if owners.setdefault(key, split) != split:
            raise ValueError(f"cross-split overlap: {key}")


def _normalize_terminal_v26(ep):
    """Keep the observed launch and the inferred post-release state separate."""
    snaps, indices, lines = ep["snapshots"], ep["snapshot_indices"], ep["lines"]
    if not (ep.get("success") is True and snaps and indices and lines and indices[-1] < len(snaps)-1):
        return
    last = parse_action_line(lines[-1])
    final = snaps[-1]
    opened = last.name == "release" or (last.name == "place" and last.args.get("release", 1))
    if opened and final.get("holding") is None:
        post = dict(final, holding=False, gripper_width=max(float(final.get("gripper_width") or .08), .075))
        snaps[-1] = post
    elif last.name in ("move", "carry") and final.get("holding") in (True, 1):
        lines.append("release(w=80)")
        indices.append(len(snaps)-1)
        if ep.get("rpc_indices"):
            ep["rpc_indices"].append(ep["rpc_indices"][-1]+1)
        post = dict(final, holding=False, gripper_width=.08, _synthetic_release=True)
        snaps.append(post)
    else:
        return
    post["objects"] = deepcopy(final.get("objects", []))
    for obj in post["objects"]:
        if isinstance(obj, dict):
            if obj.get("status") == "held":
                obj["status"] = "tracked"
        elif obj.status == "held":
            obj.status = "tracked"


V27_SLICE_TARGETS = dict(V26_CLASSIC_MINIMUMS, px_missing_target=75, premature_done_guard=150,
                         **{kind: 30 for kind in V27_NEW_SLICES})


def _balance_v26_slices(plan, available, seed, *, v27=False):
    """Correct shortfalls by exchanging eligible slots within the same stratum."""
    counts = Counter(k for kinds in plan.values() for k in kinds)
    slices = V27_SLICES if v27 else V26_SLICES
    ratios = RATIOS_V27 if v27 else RATIOS_V26
    floors = V27_SLICE_TARGETS if v27 else V26_SLICE_TARGETS
    n_counter = sum(counts[k] for k in slices)
    weight_sum = sum(ratios[k] for k in slices)
    targets = {k: round(n_counter * ratios[k] / weight_sum) for k in slices}
    targets[slices[-1]] += n_counter - sum(targets.values())
    if len(available) + sum(counts.values()) >= 1000:
        for kind, floor in floors.items():
            targets[kind] = max(targets.get(kind, 0), floor)

    # Try the most restricted slices first. Never displace another slice below its floor.
    order = sorted(available)
    random.Random(f"quotas/{seed}").shuffle(order)
    supply = Counter(k for kinds in available.values() for k in kinds)
    for kind in sorted(targets, key=lambda k: supply[k]):
        for eid in order:
            if counts[kind] >= targets[kind]:
                break
            kinds = plan[eid]
            if kind not in available[eid] or kind in kinds:
                continue
            donors = [k for k in kinds if (k in slices) == (kind in slices)
                      and counts[k] > targets.get(k, 0)]
            if donors:
                old = max(donors, key=lambda k: counts[k]-targets.get(k, 0))
                kinds[kinds.index(old)] = kind
                counts[old] -= 1
                counts[kind] += 1


def _slice_slots(kinds):
    """Give repeated variants independent terminal decisions on short trajectories."""
    seen = Counter()
    for kind in kinds:
        seen[kind] += 1
        yield kind, kind if seen[kind] == 1 else f"{kind}/{seen[kind]}"


def _plan_v26(views, assignments, count, extras, seed, *, v27=False):
    """Reserve a deterministic done quota across complete packs, including fixed external labels."""
    plan, available = {}, {}
    for eid, ep in views.items():
        plan[eid] = []
        if assignments[eid] == "train" and count:
            actions = [parse_action_line(line) for line in ep["lines"]]
            available[eid] = _eligible(actions, ep=ep, v26=True, v27=v27)
            plan[eid] = _select_async_slices(actions, count, seed=seed, episode_id=eid, ep=ep,
                                             v26=True, v27=v27, eligible=available[eid])
    if count >= 2:
        _balance_v26_slices(plan, available, seed, v27=v27)

    candidates = defaultdict(list)
    totals = Counter()
    external_done = 0
    for eid, ep in views.items():
        split = assignments[eid]
        slices = V27_SLICES if v27 else V26_SLICES
        for kind, slot in _slice_slots(("verified_path", *plan[eid])):
            if kind not in slices:
                totals[split] += 1
                if terminal_eligible(ep):
                    candidates[split].append((eid, slot))
    for path in extras:
        for row in read_jsonl(path):
            if row.get("split") != "train":
                raise ValueError("extra packs must be train")
            complete, ok = _terminal_counts(row)
            totals["train"] += complete
            external_done += ok
    # External additions must never change even one validation label.
    for split, pool in candidates.items():
        pool.sort()
        random.Random(f"terminal/{split}/{seed}").shuffle(pool)
    selected = set(candidates["validation"][:round(.58*totals["validation"])])
    remaining = round(.58*sum(totals.values()))-external_done-len(selected)
    selected.update(candidates["train"][:max(0, remaining)])
    return plan, selected


def _s2_image_keys(text, images):
    if text.startswith("S2 "):
        for block in images:
            yield hashlib.sha256(block["image_url"]["url"].encode()).digest()


def audit_v26_dataset(train_jsonl, val_jsonl, manifest):
    """Check the exact staged bytes before publication. Prefix identity spans all parents."""
    if not isinstance(manifest, dict):
        manifest = json.loads(Path(manifest).read_text())
    counts, guards, slices = Counter(), Counter(), Counter()
    prefixes, conflicts, owners, families = {}, set(), {}, set()
    done_images, guard_images = set(), set()
    for split, path in (("train", train_jsonl), ("validation", val_jsonl)):
        for row in read_jsonl(path):
            _check_split(row, split, owners)
            if split == "validation":
                families.add(_family(row))
            else:
                counts["train_packs"] += 1
                slices[row["augmentation"]] += 1
            complete, done = _terminal_counts(row)
            counts.update(complete=complete, done=done)
            digest = hashlib.sha256()
            previous = None
            last_user = ""
            last_images = ()
            held_ids = set()
            guard = row.get("augmentation") == "premature_done_guard"
            mask_started = False
            masked_prefix = False
            for message, learn in zip(row["messages"], row["loss_mask"], strict=True):
                text = _text(message)
                if message["role"] == "user":
                    last_user = text
                    content = message["content"]
                    last_images = content[1:] if isinstance(content, list) else ()
                    for oid, status in re.findall(r"^(o\d+) .+? \([^\n]*?\) (\w+)\b", text, re.M):
                        if status == "held":
                            held_ids.add(oid)
                        else:
                            held_ids.discard(oid)
                    if held_ids and re.search(r"\bholding=0\b", text):
                        counts["held_status_with_holding0"] += 1
                if message["role"] == "assistant":
                    if learn:
                        key = digest.digest()
                        if prefixes.setdefault(key, text) != text:
                            conflicts.add(key)
                        if guard:
                            subtype = row.get("subtype")
                            tier = "S0" if subtype in ("A2", "A3") else "S2"
                            if (not masked_prefix or not text or not last_user.startswith(tier+" ")
                                    or (tier == "S0" and last_images)):
                                counts["invalid_guard_review"] += 1
                            if not mask_started and split == "train":
                                guards[subtype] += 1
                            guard_images.update(_s2_image_keys(last_user, last_images))
                        mask_started = True
                    elif guard and mask_started:
                        raise AssertionError("premature_done_guard has a masked corrective turn")
                    else:
                        masked_prefix = True
                    for line in text.splitlines():
                        action = parse_action_line(line)
                        ref = action.ref
                        counts["xyz"] += bool(ref and ref.kind == "absolute")
                        if not learn:
                            continue
                        counts[action.name + "_count"] += 1
                        if action.name == "move":
                            counts["move_here"] += ref.kind == "here"
                        if action.name == "place":
                            counts["place_rim"] += (ref.anchor or "").startswith("rim")
                            if split == "train":
                                counts["train_place"] += 1
                                counts["place_dz10"] += action.args.get("dz", 10) == 10
                        if action.name == "done" and action.args.get("status") == "ok":
                            done_images.update(_s2_image_keys(last_user, last_images))
                            held = re.search(r"\bholding=([01])\b", last_user)
                            permitted = previous == "insert" and _allow_holding_done(row)
                            if not held or (held[1] == "1" and not permitted):
                                counts["holding_done"] += 1
                            if guard:
                                counts["guard_done"] += 1
                        previous = action.name
                digest.update(json.dumps(message, sort_keys=True, ensure_ascii=False,
                                         separators=(",", ":")).encode()+b"\n")
    if "verified_episodes" in manifest and "v25_episodes" in manifest:
        retention = manifest["v25_episodes"]/max(1, manifest["verified_episodes"])
    else:
        retention = manifest["ladder_retention_rate"]
    metrics = dict(ladder_retention_rate=retention, move_here_ratio=counts["move_here"]/max(1, counts["move_count"]),
                   surface_place_rim_ratio=counts["place_rim"]/max(1, counts["place_count"]),
                   xyz_count=counts["xyz"], prompt_label_conflicts=len(conflicts),
                   pick_place_holding_done_count=counts["holding_done"], val_families=sorted(families),
                   train_packs=counts["train_packs"], held_status_with_holding0=counts["held_status_with_holding0"],
                   s2_done_guard_image_conflicts=len(done_images & guard_images),
                   train_place_count=counts["train_place"], place_dz10_count=counts["place_dz10"],
                   place_dz10_ratio=counts["place_dz10"]/max(1, counts["train_place"]),
                   invalid_guard_review=counts["invalid_guard_review"],
                   premature_done_guard=sum(guards.values()), guard_subtypes=dict(guards),
                   guard_done_count=counts["guard_done"], complete_packs=counts["complete"],
                   done_pack_ratio=counts["done"]/max(1, counts["complete"]),
                   push_pull_count=counts["push_pull_count"], arc_count=counts["arc_count"],
                   push_pull_arc_count=counts["push_pull_count"]+counts["arc_count"],
                   insert_count=counts["insert_count"],
                   **{k: slices[k] for k in RATIOS_V26 if k not in V26_SLICES})
    checks = dict(ladder_retention_rate=.90 <= retention <= 1, move_here_ratio=metrics["move_here_ratio"] <= .20,
                  surface_place_rim_ratio=metrics["surface_place_rim_ratio"] == 0,
                  xyz_count=metrics["xyz_count"] == 0, prompt_label_conflicts=not conflicts,
                  pick_place_holding_done_count=not counts["holding_done"],
                  val_families=families == FIXED_VAL_FAMILIES_V1,
                  held_status_with_holding0=not counts["held_status_with_holding0"],
                  s2_done_guard_image_conflicts=metrics["s2_done_guard_image_conflicts"] == 0,
                  place_dz10_ratio=metrics["place_dz10_ratio"] <= .20,
                  invalid_guard_review=not counts["invalid_guard_review"],
                  premature_done_guard=metrics["premature_done_guard"] >= 150,
                  guard_done_count=not counts["guard_done"], done_pack_ratio=.50 <= metrics["done_pack_ratio"] <= .65)
    if counts["train_packs"] >= 1000:
        checks.update({k: slices[k] >= minimum for k, minimum in V26_CLASSIC_MINIMUMS.items()})
    failed = [f"{k}={metrics[k]}" for k, ok in checks.items() if not ok]
    if failed:
        raise AssertionError("v26 dataset gate failed: " + ", ".join(failed))
    return dict(metrics, checks=checks, passed=True)


def audit_v27_dataset(train_jsonl, val_jsonl, manifest):
    """Apply the v26 publication checks plus the Phase B1 hard lint gates."""
    if not isinstance(manifest, dict):
        manifest = json.loads(Path(manifest).read_text())
    counts, guards, slices = Counter(), Counter(), Counter()
    prefixes, conflicts, owners, families = {}, set(), {}, set()
    done_images, guard_images = set(), set()
    all_rows = {"train": [], "validation": []}
    for split, path in (("train", train_jsonl), ("validation", val_jsonl)):
        for row in read_jsonl(path):
            all_rows[split].append(row)
            _check_split(row, split, owners)
            if split == "validation":
                families.add(_family(row))
            else:
                counts["train_packs"] += 1
                slices[row["augmentation"]] += 1
            complete, done = _terminal_counts(row)
            counts.update(complete=complete, done=done)
            digest = hashlib.sha256()
            previous = None
            last_user = ""
            last_images = ()
            held_ids = set()
            scene_labels = {}
            release_preceded_by_move = []
            row_actions = []
            guard = row.get("augmentation") == "premature_done_guard"
            mask_started = False
            masked_prefix = False
            for message, learn in zip(row["messages"], row["loss_mask"], strict=True):
                text = _text(message)
                if message["role"] == "user":
                    last_user = text
                    content = message["content"]
                    last_images = content[1:] if isinstance(content, list) else ()
                    for match in re.finditer(
                            r"^(o\d+)\s+(.+?)\s+\(([-+0-9.eE]+),\s*([-+0-9.eE]+),\s*([-+0-9.eE]+)\)\s+(\w+)\b",
                            text, re.M):
                        oid, label, x, y, z, status = match.groups()
                        scene_labels[oid] = label.strip()
                        obj = dict(label=label, pos_xyz=(float(x)/1000, float(y)/1000, float(z)/1000),
                                   status=status)
                        if not (row.get("augmentation") in ("premature_done_guard", "l2_replan_retry") and masked_prefix):
                            counts["oow_object_count"] += is_oow_object(obj)
                        counts["dirty_label_count"] += ("’" in label or "‘" in label or label.endswith(" not"))
                        if status == "held":
                            held_ids.add(oid)
                        else:
                            held_ids.discard(oid)
                    if held_ids and re.search(r"\bholding=0\b", text):
                        counts["held_status_with_holding0"] += 1
                if message["role"] == "assistant":
                    if learn:
                        key = digest.digest()
                        if prefixes.setdefault(key, text) != text:
                            conflicts.add(key)
                        if guard:
                            subtype = row.get("subtype")
                            tier = "S0" if subtype in ("A2", "A3") else "S2"
                            if (not masked_prefix or not text or not last_user.startswith(tier+" ")
                                    or (tier == "S0" and last_images)):
                                counts["invalid_guard_review"] += 1
                            if not mask_started and split == "train":
                                guards[subtype] += 1
                            guard_images.update(_s2_image_keys(last_user, last_images))
                        mask_started = True
                    elif guard and mask_started:
                        raise AssertionError("premature_done_guard has a masked corrective turn")
                    else:
                        masked_prefix = True
                    for line in text.splitlines():
                        action = parse_action_line(line)
                        ref = action.ref
                        counts["xyz"] += bool(ref and ref.kind == "absolute")
                        if not learn:
                            continue
                        row_actions.append(action)
                        counts[action.name + "_count"] += 1
                        if action.name == "move":
                            counts["move_here"] += ref.kind == "here"
                            if ref and ref.obj_id and ref.anchor == "center" and re.search(
                                    r"\bholding=1\b", last_user):
                                if is_container_label(scene_labels.get(ref.obj_id, "")):
                                    counts["container_center_move_count"] += 1
                        if action.name in ("place", "carry") and ref and ref.obj_id and ref.anchor == "center":
                            if is_container_label(scene_labels.get(ref.obj_id, "")):
                                counts["container_center_place_count"] += 1
                        if action.name == "place":
                            counts["place_rim"] += (ref.anchor or "").startswith("rim")
                            if split == "train":
                                counts["train_place"] += 1
                                counts["place_dz10"] += action.args.get("dz", 10) == 10
                        if action.name == "release":
                            release_preceded_by_move.append(previous in ("move", "carry"))
                        if action.name == "done" and action.args.get("status") == "ok":
                            done_images.update(_s2_image_keys(last_user, last_images))
                            held = re.search(r"\bholding=([01])\b", last_user)
                            permitted = previous == "insert" and _allow_holding_done(row)
                            if not held or (held[1] == "1" and not permitted):
                                counts["holding_done"] += 1
                            if guard:
                                counts["guard_done"] += 1
                        previous = action.name
                digest.update(json.dumps(message, sort_keys=True, ensure_ascii=False,
                                         separators=(",", ":")).encode()+b"\n")
            if any(action.name in ("push_pull", "arc") for action in row_actions):
                counts["articulated_pack"] += 1
            elif release_preceded_by_move and row.get("augmentation") not in (
                    "observed_recovery", "premature_done_guard", "speculative_done_guard"):
                counts["release_count_pick_place"] += len(release_preceded_by_move)
                counts["move_before_release_count"] += sum(release_preceded_by_move)
    if "verified_episodes" in manifest and "v25_episodes" in manifest:
        retention = manifest["v25_episodes"]/max(1, manifest["verified_episodes"])
    else:
        retention = manifest.get("ladder_retention_rate", 1.)
    release_den = counts["place_count"] + counts["release_count_pick_place"]
    motion_den = counts["move_count"] + counts["carry_count"] + counts["place_count"]
    # Phase B1 hard gates are computed independently of the legacy counters above.
    for row in all_rows["train"] + all_rows["validation"]:
        messages, mask = row.get("messages", []), row.get("loss_mask", [])
        if row.get("augmentation") == "speculative_done_guard":
            try:
                idx = next(i for i, learn in enumerate(mask) if learn == 1 and messages[i]["role"] == "assistant")
                uidx = idx - 1
                while uidx >= 0 and messages[uidx]["role"] != "user":
                    uidx -= 1
                utxt = _text(messages[uidx]) if uidx >= 0 else ""
                nimg = len(messages[uidx].get("content", [])[1:]) if uidx >= 0 and isinstance(messages[uidx].get("content"), list) else 0
                flush = next((_text(messages[k]) for k in range(uidx - 1, -1, -1)
                              if messages[k]["role"] == "user" and _text(messages[k]).startswith("!FLUSH ")), "")
                acts = parse_action_lines(_text(messages[idx]))
                reason = ("speculative_done_after_barrier"
                          if ("why=speculative_done_after_barrier" in flush or "reason=speculative_done_after_barrier" in flush)
                          else ("done_while_holding"
                                if ("why=done_while_holding" in flush or "reason=done_while_holding" in flush)
                                else None))
                ok = bool(flush) and (" L0 " in flush or "L0_REPLAN" in flush)
                if reason == "speculative_done_after_barrier":
                    ok &= utxt.startswith("S2 ") and nimg == 2 and "holding=0" in utxt and acts and acts[0].name not in ("place", "release")
                elif reason == "done_while_holding":
                    ok &= utxt.startswith("S1 ") and nimg == 1 and "holding=1" in utxt and any(a.name in ("place", "release") for a in acts) and all(a.name != "done" for a in acts)
                else:
                    ok = False
                if not ok:
                    counts["speculative_guard_runtime_mismatch"] += 1
            except (StopIteration, IndexError, ValueError):
                counts["speculative_guard_runtime_mismatch"] += 1
        for m in messages:
            if m.get("role") == "user":
                txt = _text(m)
                counts["synthetic_hint_leakage_count"] += sum(txt.count(h) for h in (
                    "verify placement settled", "complete release before done",
                    "first object placed; second target remains", "camera-relative rim retry"))
        if row.get("augmentation") == "second_object_reacquire":
            sas = [a for m, learn in zip(messages, mask) if m.get("role") == "assistant" and learn for a in parse_action_lines(_text(m))]
            first = next((j for j, a in enumerate(sas) if a.name == "grasp"), None)
            if first is None or not any(a.name in ("approach", "move") for a in sas[:first]):
                counts["second_target_missing_approach_count"] += 1
        if row.get("augmentation") == "post_release_verify" and row.get("split") == "train":
            sas = [a for m, learn in zip(messages, mask) if m.get("role") == "assistant" and learn for a in parse_action_lines(_text(m))]
            if sas and sas[-1].name == "look":
                counts["post_release_verify_dangling_look_count"] += 1
            counts["post_release_verify_done_count"] += sum(a.name == "done" and a.args.get("status") == "ok" for a in sas)
        if manifest.get("som_mode") == "id_pill" or row.get("dataset") == V27_SFT_DATASET:
            if manifest.get("som_mode") == "id_pill" and row.get("dataset") != V27_SFT_DATASET:
                counts["external_pack_format_mismatch"] += 1
            for m in messages:
                if m.get("role") != "user":
                    continue
                for line in _text(m).splitlines():
                    if re.match(r"^o\d+\s+.+?\s+\([-+0-9.eE]+,\s*[-+0-9.eE]+,\s*[-+0-9.eE]+\)\s+\w+\s+id=[0-9.]+", line) and not re.search(r"\bsz=\d+x\d+x\d+\b", line):
                        counts["external_pack_format_mismatch"] += 1
    for row in all_rows["train"] + all_rows["validation"]:
        messages, mask = row.get("messages", []), row.get("loss_mask", [])
        for i, (m, learn) in enumerate(zip(messages, mask)):
            if m.get("role") != "assistant" or not learn:
                continue
            acts = parse_action_lines(_text(m))
            if not acts or not all(a.name in ("look", "probe", "wait") for a in acts):
                continue
            u = i - 1
            while u >= 0 and messages[u].get("role") != "user": u -= 1
            if u < 0 or "queue=[]" not in _text(messages[u]) or "tcp=" not in _text(messages[u]): continue
            m1 = re.search(r"tcp=\((-?\d+),\s*(-?\d+),\s*(-?\d+)\)", _text(messages[u]))
            if not m1: continue
            j = next((k for k in range(i + 1, len(messages))
                      if messages[k].get("role") == "user" and _text(messages[k]).startswith(("S0 ", "S1 ", "S2 "))), None)
            if j is None or any(messages[k].get("role") == "user" and _text(messages[k]).startswith("!FLUSH ") for k in range(i + 1, j)):
                continue
            txt2 = _text(messages[j]); m2 = re.search(r"tcp=\((-?\d+),\s*(-?\d+),\s*(-?\d+)\)", txt2)
            if m2 and "queue=[]" in txt2 and math.dist(tuple(map(float, m1.groups())), tuple(map(float, m2.groups()))) > 25:
                counts["unexplained_perception_tcp_jump_count"] += 1
    metrics = dict(
        ladder_retention_rate=retention,
        move_here_ratio=counts["move_here"]/max(1, motion_den),
        move_before_release_count=counts["move_before_release_count"],
        move_before_release_calls=release_den,
        move_before_release_ratio=counts["move_before_release_count"]/max(1, release_den),
        surface_place_rim_ratio=counts["place_rim"]/max(1, counts["place_count"]),
        xyz_count=counts["xyz"], prompt_label_conflicts=len(conflicts),
        container_center_move_count=counts["container_center_move_count"],
        container_center_place_count=counts["container_center_place_count"],
        oow_object_count=counts["oow_object_count"], dirty_label_count=counts["dirty_label_count"],
        pick_place_holding_done_count=counts["holding_done"],
        val_families=sorted(families), train_packs=counts["train_packs"],
        articulated_pack=counts["articulated_pack"],
        held_status_with_holding0=counts["held_status_with_holding0"],
        s2_done_guard_image_conflicts=len(done_images & guard_images),
        train_place_count=counts["train_place"], place_dz10_count=counts["place_dz10"],
        place_dz10_ratio=counts["place_dz10"]/max(1, counts["train_place"]),
        invalid_guard_review=counts["invalid_guard_review"],
        premature_done_guard=sum(guards.values()), guard_subtypes=dict(guards),
        guard_done_count=counts["guard_done"], complete_packs=counts["complete"],
        done_pack_ratio=counts["done"]/max(1, counts["complete"]),
        speculative_guard_runtime_mismatch=counts["speculative_guard_runtime_mismatch"],
        unexplained_perception_tcp_jump_count=counts["unexplained_perception_tcp_jump_count"],
        second_target_missing_approach_count=counts["second_target_missing_approach_count"],
        synthetic_hint_leakage_count=counts["synthetic_hint_leakage_count"],
        post_release_verify_done_count=counts["post_release_verify_done_count"],
        post_release_verify_dangling_look_count=counts["post_release_verify_dangling_look_count"],
        external_pack_format_mismatch=counts["external_pack_format_mismatch"],
        **{k: slices[k] for k in RATIOS_V27 if k not in V27_SLICES},
    )
    checks = dict(
        ladder_retention_rate=.90 <= retention <= 1,
        container_center_move_count=metrics["container_center_move_count"] == 0,
        container_center_place_count=metrics["container_center_place_count"] == 0,
        move_before_release_ratio=metrics["move_before_release_ratio"] <= .20,
        oow_object_count=metrics["oow_object_count"] == 0,
        dirty_label_count=metrics["dirty_label_count"] == 0,
        move_here_ratio=metrics["move_here_ratio"] <= .12,
        surface_place_rim_ratio=metrics["surface_place_rim_ratio"] == 0,
        xyz_count=metrics["xyz_count"] == 0,
        prompt_label_conflicts=metrics["prompt_label_conflicts"] == 0,
        val_families=families == FIXED_VAL_FAMILIES_V1,
        held_status_with_holding0=metrics["held_status_with_holding0"] == 0,
        pick_place_holding_done_count=metrics["pick_place_holding_done_count"] == 0,
        guard_done_count=metrics["guard_done_count"] == 0,
        s2_done_guard_image_conflicts=metrics["s2_done_guard_image_conflicts"] == 0,
        place_dz10_ratio=metrics["place_dz10_ratio"] <= .20,
        invalid_guard_review=metrics["invalid_guard_review"] == 0,
        premature_done_guard=metrics["premature_done_guard"] >= 150,
        done_pack_ratio=.50 <= metrics["done_pack_ratio"] <= .65,
        speculative_guard_runtime_mismatch=metrics["speculative_guard_runtime_mismatch"] == 0,
        unexplained_perception_tcp_jump_count=metrics["unexplained_perception_tcp_jump_count"] == 0,
        second_target_missing_approach_count=metrics["second_target_missing_approach_count"] == 0,
        synthetic_hint_leakage_count=metrics["synthetic_hint_leakage_count"] == 0,
        post_release_verify_dangling_look_count=metrics["post_release_verify_dangling_look_count"] == 0,
        post_release_verify_done_count=(metrics["post_release_verify_done_count"] > 0
                                        if counts["train_packs"] >= 1000 or slices["post_release_verify"] >= 10 else True),
        external_pack_format_mismatch=metrics["external_pack_format_mismatch"] == 0,
    )
    if manifest.get("som_mode") == "id_pill":
        expected_s1 = AppendOnlyContextManagerV3("", prompt_profile="v27").get_static_prefix_hash()
        checks["s1_sha256"] = all(
            row.get("s1_sha256") == expected_s1
            for path in (train_jsonl, val_jsonl) for row in read_jsonl(path)
        )
    if counts["train_packs"] >= 1000:
        checks.update({k: slices[k] >= V27_SLICE_TARGETS[k] for k in V27_SLICE_TARGETS})
    failed = [f"{key}={metrics.get(key, slices.get(key))}" for key, ok in checks.items() if not ok]
    if failed:
        raise AssertionError("v27 dataset gate failed: " + ", ".join(failed))
    return dict(metrics, checks=checks, passed=True)


def export(run, source, index, output, model, fraction=.1, limit=QLoRAConfigV3.max_seq_len,
           *, compact_floats=False, async_aug_per_episode=None, sam3_noise=False, seed=0,
           dataset_name=None, sam3_v2_cache: Path | None = None, no_xyz: bool = False,
           v2_slices: bool = False, profile=None, physics_workers=0,
           frozen_val_families=None, extra_train_packs=(), som_mode=None, o_perm=True):
    if output.exists():
        raise FileExistsError(output)
    v26 = profile == "v26"
    v27 = profile == "v27"
    if som_mode is None:
        som_mode = "id_pill" if v27 else "off"
    if async_aug_per_episode is None:
        async_aug_per_episode = 3 if (v26 or v27) else 0
    if frozen_val_families is True or ((v26 or v27) and frozen_val_families is None):
        frozen_val_families = FIXED_VAL_FAMILIES_V1
    if isinstance(frozen_val_families, str):
        frozen_val_families = frozen_val_families.split(",")
    extra_train_packs = tuple(map(Path, extra_train_packs or ()))
    if async_aug_per_episode < 0:
        raise ValueError("async_aug_per_episode must be non-negative")
    if profile not in (None, "v1", "v2", "v25", "v26", "v27") or physics_workers < 0:
        raise ValueError("invalid profile or physics worker count")
    v25 = profile in ("v25", "v26", "v27")
    if physics_workers and not v25:
        raise ValueError("physics_workers requires profile=v25, v26 or v27")
    reground = no_xyz or sam3_v2_cache is not None or profile == "v2" or v25
    v2_slices = v2_slices or profile == "v2"
    profile_dataset = V2_SFT_DATASET if reground or v2_slices else ASYNC_SFT_DATASET
    if v25:
        profile_dataset = V27_SFT_DATASET if v27 else V26_SFT_DATASET if v26 else V25_SFT_DATASET
    derived = async_aug_per_episode or reground or v2_slices
    dataset = dataset_name or (profile_dataset if derived else SFT_DATASET)
    if derived and dataset != profile_dataset:
        raise ValueError(f"requested export requires dataset={profile_dataset}")
    cache = {}
    if sam3_v2_cache is not None:
        for entry in read_jsonl(sam3_v2_cache):
            eid = entry["episode_id"]
            if eid in cache:
                raise ValueError(f"duplicate SAM3 cache entry {eid}")
            cache[eid] = entry
    if v27:
        episodes, reports = _load(run, source, index, allow_short_contact_noop=True)
    else:
        episodes, reports = _load(run, source, index)
    assignments = None
    if frozen_val_families is not None:
        assignments = partition(list(episodes.values()), fraction, frozen_val_families=frozen_val_families)
    if v25:
        if v27:
            resolved, ladder_histogram = run_parallel_ladder_v25(
                episodes, cache, workers=physics_workers, seed=seed, v27=True)
        else:
            resolved, ladder_histogram = run_parallel_ladder_v25(
                episodes, cache, workers=physics_workers, seed=seed)
        ladder_views = {view["episode_id"]: view for view in resolved}
        if not ladder_views:
            raise ValueError("no episodes passed the v25 ladder")
    corrections_with_src = _corrections(
        run, episodes, reports, include_sources=True, validate_source_s1=not reground,
    )
    corrections = {eid: [item[0] for item in items] for eid, items in corrections_with_src.items()}
    eligible = ladder_views if v25 else episodes
    if v26 or v27:
        for ep in eligible.values():
            _normalize_terminal_v26(ep)
    if assignments is None:
        assignments = partition(list(eligible.values()), fraction, corrections=corrections)
    owners = {}
    for eid, ep in episodes.items():
        if eid in assignments:
            _check_split(dict(ep, split=assignments[eid]), assignments[eid], owners)
    if v26 or v27:
        plan, terminals = _plan_v26(eligible, assignments, async_aug_per_episode, extra_train_packs, seed,
                                    v27=v27)
    audit = _token_auditor(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = dict(dataset=dataset, source=SOURCE, revision=sorted({e["revision"] for e in episodes.values()}),
                   input_episodes=len(reports), verified_episodes=len(episodes), input_sha256=_sha256(source),
                   train_index_sha256=_sha256(index), tokenizer_sha256=_sha256(model/"tokenizer.json"),
                   template_sha256=_sha256(model/"chat_template.jinja"), max_seq_len=limit,
                   validation_fraction_target=fraction, stratify_by=["suite", "observed_recovery"],
                   split_keys=["task family", "instruction", "initial state"],
                   compact_floats=compact_floats, async_aug_per_episode=async_aug_per_episode,
                   sam3_noise=sam3_noise, seed=seed, splits={})
    if v27:
        summary.update(som_mode=som_mode, o_perm=bool(o_perm))
    if reground or v2_slices:
        summary.update(no_xyz=no_xyz, v2_slices=v2_slices,
                       sam3_v2_cache_sha256=_sha256(sam3_v2_cache) if sam3_v2_cache else None)
    if frozen_val_families is not None:
        summary.update(frozen_val_families=sorted(frozen_val_families), stratify_by=["fixed task family"])
    if extra_train_packs:
        summary["extra_train_packs"] = [dict(path=str(p), sha256=_sha256(p)) for p in extra_train_packs]
    if v26 or v27:
        summary.update(ladder_retention_rate=len(eligible)/len(episodes), train_perception_jitter=True)
    if v25:
        summary.update(profile=profile, no_xyz=True, physics_workers=physics_workers,
                       ladder_histogram=ladder_histogram, v25_episodes=len(ladder_views),
                       v25_physics_verified=sum(v["v25_physics_verified"] for v in ladder_views.values()))
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        with (stage/"partitions.jsonl").open("w") as ledger:
            for eid, report in reports.items():
                rejected = v25 and eid in episodes and eid not in ladder_views
                write_row(ledger, dict(episode_id=eid, task_id=report["task"], seed=report["seed"],
                                       init_state_sha256=report["init_state_sha256"], source_sha256=report["source_sha256"],
                                       split=assignments.get(eid, "excluded"),
                                       stage="v25_rejected" if rejected else report["stage"],
                                       reason="no verified encoding" if rejected else report["reason"],
                                       repair=report.get("repair_type")))
        for split in ("train", "validation"):
            path = stage/f"{split}.jsonl"
            stats = Counter()
            aug_counts = Counter()
            refs = Counter(dict.fromkeys(("obj_anchor", "obj_offset", "px", "here", "xyz", "probe_calls", "other"), 0))
            tasks = set()
            with path.open("w") as stream:
                def publish(row):
                    validate_pack(row, train=split == "train", official_sft=v26 or v27 or row["source"] == SOURCE)
                    stats["packs"] += 1
                    stats[row["augmentation"]] += 1
                    stats["turns"] += len(row["turns"])
                    stats["supervised_turns"] += sum(row["loss_mask"])
                    for turn in row["turns"]:
                        stats[f"tier_{turn['vision_tier']}"] += 1
                    stats["tokens"] += row["total_tokens"]
                    stats["supervised_tokens"] += row["supervised_tokens"]
                    stats["longest_pack"] = max(stats["longest_pack"], row["total_tokens"])
                    _count_refs(row, refs)
                    write_row(stream, row)

                for eid, ep in eligible.items():
                    if assignments.get(eid) != split:
                        continue
                    tasks.add(ep["task_id"])
                    stats["episodes"] += 1
                    if v25:
                        ep_view = ladder_views[eid]
                    elif reground:
                        ep_view = reground_episode_v2(ep, cache.get(eid), seed=seed)
                    else:
                        ep_view = _prepare_episode(ep, compact_floats=compact_floats,
                                                   sam3_noise=sam3_noise, seed=seed)
                    if v26 or v27:
                        ep_view = dict(ep_view, _include_done=(eid, "verified_path") in terminals)
                    rows = list(clean_packs(ep_view, audit, limit, profile=profile, seed=seed,
                                            som_mode=som_mode))
                    packed_lines = [line for r in rows for m in r["messages"] if m["role"] == "assistant"
                                    for line in m["content"].splitlines()]
                    if v25 and packed_lines[-1:] == ['done("ok")']:
                        packed_lines.pop()
                    if packed_lines != ep_view["lines"]:
                        raise ValueError(f"incomplete packed episode {eid}")
                    stats["actions"] += len(ep_view["lines"])
                    for orig_row, raw, rpc_i, orig_lines in corrections_with_src.get(eid, ()):
                        if v25:
                            raw_view = persistent_scene_v25(raw, cache.get(eid), seed=seed, filter_oow=v27)
                            c_lines = reground_correction_lines_v25(raw_view, rpc_i, orig_lines, v27=v27)
                            row = recovery_pack(raw_view, rpc_i, c_lines,
                                                som_mode=som_mode or ("id_pill" if v27 else "off"),
                                                prompt_profile="v27" if v27 else "v26")
                        elif reground:
                            raw_view = persistent_scene(raw, cache.get(eid), seed=seed)
                            c_lines = reground_correction_lines_v2(raw_view, rpc_i, orig_lines)
                            row = recovery_pack(raw_view, rpc_i, c_lines,
                                                som_mode=som_mode or "off", prompt_profile="v26")
                        elif compact_floats or sam3_noise:
                            raw_view = _apply_sam3_noise(raw, seed=seed) if sam3_noise else raw
                            c_lines = tuple(compact_action_line(l) for l in orig_lines) if compact_floats else tuple(orig_lines)
                            if c_lines[0] == c_lines[1]:
                                c_lines = tuple(orig_lines)
                            row = recovery_pack(raw_view, rpc_i, c_lines,
                                                som_mode=som_mode or "off", prompt_profile="v26")
                        else:
                            row = orig_row
                        if _measure(row, audit) > limit:
                            raise ValueError(f"correction exceeds context limit in {eid}")
                        rows.append(row)
                    if async_aug_per_episode > 0:
                        actions = [parse_action_line(l) for l in ep_view["lines"]]
                        kinds = plan[eid] if (v26 or v27) else _select_async_slices(
                            actions, async_aug_per_episode, seed=seed, split=split, episode_id=eid,
                            ep=ep_view, v2_slices=v2_slices, v25=v25, v27=v27)
                        for kind, slot in _slice_slots(kinds):
                            variant = aug_counts[kind]
                            aug_view = ep_view
                            if v26 or v27:
                                aug_view = _jitter_episode(dict(ep_view, _include_done=(eid, slot) in terminals),
                                                           split=split, augmentation=kind, seed=seed, variant=variant)
                            aug_row = augment_episode(
                                aug_view, kind, seed=seed, variant=variant, profile=profile,
                                som_mode=som_mode, o_perm=bool(v27 and split == "train" and o_perm))
                            aug_row["async_augmented"] = True
                            if _measure(aug_row, audit) > limit:
                                raise ValueError(f"augmented {kind} exceeds context limit in {eid}")
                            aug_counts[kind] += 1
                            rows.append(aug_row)
                    for row in rows:
                        row.update(dataset=dataset, source_split="train", p2_split=ep["split"],
                                   source_success=ep["source_success"], split=split)
                        publish(row)
                if split == "train":
                    external_ids = set()
                    for extra in extra_train_packs:
                        for row in read_jsonl(extra):
                            _check_split(row, "train", owners)
                            if row["source"] == "mujoco_3w_press" and row.get("seal_success") is not True:
                                raise ValueError("unverified 3W press pack")
                            if v26 or v27:
                                row["dataset"] = dataset
                            if v27:
                                _upgrade_extra_pack_v27(row)
                            if v27 and row.get("messages") and row["messages"][0].get("role") == "system":
                                if row["messages"][0].get("content") != PROTOCOL_V27:
                                    row["messages"][0]["content"] = PROTOCOL_V27
                                    row["s1_sha256"] = AppendOnlyContextManagerV3(
                                        "", prompt_profile="v27").get_static_prefix_hash()
                                    turns_by_idx = {t["assistant_index"]: t for t in row.get("turns", ())}
                                    prefix_digest = hashlib.sha256()
                                    for msg_idx, msg in enumerate(row["messages"]):
                                        prefix_digest.update(
                                            json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
                                        )
                                        if msg_idx in turns_by_idx:
                                            turns_by_idx[msg_idx]["prefix_sha256"] = prefix_digest.hexdigest()
                            if _measure(row, audit) > limit:
                                raise ValueError(f"extra pack exceeds context limit in {row['episode_id']}")
                            publish(row)
                            tasks.add(row["task_id"])
                            external_ids.add(row["episode_id"])
                            stats["extra_train_packs"] += 1
                    stats["episodes"] += len(external_ids - episodes.keys())
            summary["splits"][split] = dict(stats, tasks=len(tasks), sha256=_sha256(path), ref_breakdown=dict(refs))
            if no_xyz and refs["xyz"]:
                raise AssertionError(f"{split} contains {refs['xyz']} absolute references")
        if v27:
            summary["v27_audit"] = audit_v27_dataset(stage/"train.jsonl", stage/"validation.jsonl", summary)
        elif v26:
            summary["v26_audit"] = audit_v26_dataset(stage/"train.jsonl", stage/"validation.jsonl", summary)
        if profile == "v25":
            summary["v25_audit"] = audit_v25_dataset(stage/"train.jsonl", stage/"validation.jsonl")
        (stage/"manifest.json").write_text(json.dumps(summary, indent=2)+"\n")
        stage.rename(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--train-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=.1)
    parser.add_argument("--compact-floats", action="store_true",
                        help="Round long float literals to 0.1 mm coords and 4-dp unit quaternions")
    parser.add_argument("--async-aug-per-episode", type=int, default=None,
                        help="Add N deterministic async counterfactual slices per episode")
    parser.add_argument("--sam3-noise", action="store_true",
                        help="Replace placeholder id_conf=1.00 with realistic SAM3 confidence/age")
    parser.add_argument("--sam3-v2-cache", type=Path)
    parser.add_argument("--no-xyz", action="store_true")
    parser.add_argument("--v2-slices", action="store_true")
    parser.add_argument("--profile", choices=("v1", "v2", "v25", "v26", "v27"), default=None)
    parser.add_argument("--som-mode", choices=("off", "id_pill"), default=None)
    parser.add_argument("--no-o-perm", action="store_true")
    parser.add_argument("--frozen-val-families", nargs="*", metavar="FAMILY",
                        help="Freeze linked validation families before the ladder (default v26 fixed five)")
    parser.add_argument("--extra-train-packs", nargs="+", type=Path, default=[], metavar="JSONL")
    parser.add_argument("--physics-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset-name", default=None)
    args = parser.parse_args()
    print(json.dumps(export(
        args.run, args.input, args.train_index, args.output_dir, args.model,
        args.validation_fraction, compact_floats=args.compact_floats,
        async_aug_per_episode=args.async_aug_per_episode,
        sam3_v2_cache=args.sam3_v2_cache, no_xyz=args.no_xyz, v2_slices=args.v2_slices,
        sam3_noise=args.sam3_noise, seed=args.seed, dataset_name=args.dataset_name,
        profile=args.profile, physics_workers=args.physics_workers, extra_train_packs=args.extra_train_packs,
        som_mode=args.som_mode, o_perm=not args.no_o_perm,
        frozen_val_families=(None if args.frozen_val_families is None else
                             {f for item in args.frozen_val_families for f in item.split(",")} or FIXED_VAL_FAMILIES_V1),
    )))
