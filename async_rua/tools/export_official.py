"""Export a separate, task-disjoint SFT experiment from the official LIBERO-PRO training release."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.tools import check_metadata, read_jsonl, scene_objects, write_row
from async_rua.tools.augment_async import (
    RATIOS, RATIOS_V2, _Pack, _eligible, _verified, augment_episode, terminal_v25, verified_turn_v25,
)
from async_rua.tools.import_official import (
    ASYNC_SFT_DATASET, SFT_DATASET, V2_SFT_DATASET, V25_SFT_DATASET, SOURCE, _turn_counts,
)
from async_rua.tools.official_corrections import correction_pair, recovery_pack
from async_rua.tools.reannotate_v2 import (
    persistent_scene, persistent_scene_v25, reground_correction_lines_v2, reground_correction_lines_v25,
    reground_episode_v2,
)
from async_rua.tools.replay_official import check_translation, run_parallel_ladder_v25
from async_rua.tools.train_qlora_v3 import QLoRAConfigV3, _images, _token_auditor, validate_pack
from async_rua.tools.transpile_trace import canonical_turns, compact_action_line, transpile_episode


def _sha256(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _keys(ep):
    # Keep the same base task together across seeds, swap, lan, object and task variants.
    base, _, number = ep["task_id"].rsplit("_", 2)
    text = " ".join(ep["instruction"].lower().split())
    return ("family:"+base+"_"+number, "instruction:"+text, "initial:"+ep["init_state_sha256"])


def partition(episodes, fraction=.1, *, corrections=None):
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
    for names in by_base.values():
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
    if profile == "v25":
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


def _path_pack(ep, turns, *, profile=None, seed=0):
    indices = ep["snapshot_indices"]
    first = turns[0][0]
    initial = ep["snapshots"][indices[first]]
    pack = _Pack(dict(ep, snapshots=[initial]), scene_objects(initial), v25=profile == "v25")
    for start, end in turns:
        if profile == "v25":
            verified_turn_v25(pack, ep, start, end, seed=seed)
        else:
            pack.turn(ep["lines"][start:end], ep["snapshots"][indices[start]], tier="S2")
    complete = turns[-1][1] == len(ep["lines"])
    terminal = profile == "v25" and complete and terminal_v25(pack, ep, seed, "verified_path", first)
    row = pack.result("verified_path", first)
    row["action_range"] = [first, turns[-1][1]]
    row["launch_steps"] = [ep["snapshots"][indices[i]]["step"] for i, _ in turns]
    if profile == "v25":
        row["complete"] = complete
        if terminal:
            row["launch_steps"].append(ep["snapshots"][-1]["step"])
    return row


def _measure(row, audit):
    size, labels = audit(row["messages"], list(_images(row["messages"])), row["loss_mask"])
    row.update(total_tokens=size, supervised_tokens=labels)
    return size


def clean_packs(ep, audit, limit, *, profile=None, seed=0):
    """If a long episode needs multiple packs, start each at its own observed state."""
    def window(turns):
        row = _path_pack(ep, turns, profile=profile, seed=seed)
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


def _load(run, source, index):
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
        replay = transpile_episode(ep, verify_replay=True, preserve_waypoints=ep["encoding"] == "waypoints")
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
                         v25=False):
    """Deterministic weighted sampling without replacement from RATIOS."""
    if count <= 0:
        return []
    rng = random.Random(f"slices/{seed}/{split}/{episode_id}")
    ratios = RATIOS_V2 if (v2_slices or v25) else RATIOS
    pool = [k for k in _eligible(actions, ep=ep, include_v2=(v2_slices or v25), v25=v25)
            if ratios.get(k, 0) > 0]
    chosen = []
    while pool and len(chosen) < count:
        weights = [ratios[k] for k in pool]
        pick = rng.choices(pool, weights=weights, k=1)[0]
        chosen.append(pick)
        pool.remove(pick)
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


def export(run, source, index, output, model, fraction=.1, limit=QLoRAConfigV3.max_seq_len,
           *, compact_floats=False, async_aug_per_episode=0, sam3_noise=False, seed=0,
           dataset_name=None, sam3_v2_cache: Path | None = None, no_xyz: bool = False,
           v2_slices: bool = False, profile=None, physics_workers=0):
    if output.exists():
        raise FileExistsError(output)
    if async_aug_per_episode < 0:
        raise ValueError("async_aug_per_episode must be non-negative")
    if profile not in (None, "v1", "v2", "v25") or physics_workers < 0:
        raise ValueError("invalid profile or physics worker count")
    v25 = profile == "v25"
    if physics_workers and not v25:
        raise ValueError("physics_workers requires profile=v25")
    reground = no_xyz or sam3_v2_cache is not None or profile in ("v2", "v25")
    v2_slices = v2_slices or profile == "v2"
    profile_dataset = V2_SFT_DATASET if reground or v2_slices else ASYNC_SFT_DATASET
    if v25:
        profile_dataset = V25_SFT_DATASET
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
    episodes, reports = _load(run, source, index)
    if v25:
        resolved, ladder_histogram = run_parallel_ladder_v25(episodes, cache, workers=physics_workers, seed=seed)
        ladder_views = {view["episode_id"]: view for view in resolved}
        if not ladder_views:
            raise ValueError("no episodes passed the v25 ladder")
    corrections_with_src = _corrections(
        run, episodes, reports, include_sources=True, validate_source_s1=not reground,
    )
    corrections = {eid: [item[0] for item in items] for eid, items in corrections_with_src.items()}
    eligible = ladder_views if v25 else episodes
    assignments = partition(list(eligible.values()), fraction, corrections=corrections)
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
    if reground or v2_slices:
        summary.update(no_xyz=no_xyz, v2_slices=v2_slices,
                       sam3_v2_cache_sha256=_sha256(sam3_v2_cache) if sam3_v2_cache else None)
    if profile == "v25":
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
                for eid, ep in episodes.items():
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
                    rows = list(clean_packs(ep_view, audit, limit, profile=profile, seed=seed))
                    packed_lines = [line for r in rows for m in r["messages"] if m["role"] == "assistant"
                                    for line in m["content"].splitlines()]
                    if v25 and packed_lines[-1:] == ['done("ok")']:
                        packed_lines.pop()
                    if packed_lines != ep_view["lines"]:
                        raise ValueError(f"incomplete packed episode {eid}")
                    stats["actions"] += len(ep_view["lines"])
                    for orig_row, raw, rpc_i, orig_lines in corrections_with_src.get(eid, ()):
                        if v25:
                            raw_view = persistent_scene_v25(raw, cache.get(eid), seed=seed)
                            c_lines = reground_correction_lines_v25(raw_view, rpc_i, orig_lines)
                            row = recovery_pack(raw_view, rpc_i, c_lines)
                        elif reground:
                            raw_view = persistent_scene(raw, cache.get(eid), seed=seed)
                            c_lines = reground_correction_lines_v2(raw_view, rpc_i, orig_lines)
                            row = recovery_pack(raw_view, rpc_i, c_lines)
                        elif compact_floats or sam3_noise:
                            raw_view = _apply_sam3_noise(raw, seed=seed) if sam3_noise else raw
                            c_lines = tuple(compact_action_line(l) for l in orig_lines) if compact_floats else tuple(orig_lines)
                            if c_lines[0] == c_lines[1]:
                                c_lines = tuple(orig_lines)
                            row = recovery_pack(raw_view, rpc_i, c_lines)
                        else:
                            row = orig_row
                        if _measure(row, audit) > limit:
                            raise ValueError(f"correction exceeds context limit in {eid}")
                        rows.append(row)
                    if async_aug_per_episode > 0:
                        actions = [parse_action_line(l) for l in ep_view["lines"]]
                        for kind in _select_async_slices(actions, async_aug_per_episode,
                                                         seed=seed, split=split, episode_id=eid,
                                                         ep=ep_view, v2_slices=v2_slices,
                                                         v25=v25):
                            aug_row = augment_episode(ep_view, kind, seed=seed, variant=aug_counts[kind],
                                                      profile=profile)
                            aug_row["async_augmented"] = True
                            if _measure(aug_row, audit) > limit:
                                raise ValueError(f"augmented {kind} exceeds context limit in {eid}")
                            aug_counts[kind] += 1
                            rows.append(aug_row)
                    for row in rows:
                        row.update(dataset=dataset, source_split="train", p2_split=ep["split"],
                                   source_success=ep["source_success"], split=split)
                        validate_pack(row, train=split == "train", official_sft=True)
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
            summary["splits"][split] = dict(stats, tasks=len(tasks), sha256=_sha256(path), ref_breakdown=dict(refs))
            if no_xyz and refs["xyz"]:
                raise AssertionError(f"{split} contains {refs['xyz']} absolute references")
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
    parser.add_argument("--async-aug-per-episode", type=int, default=0,
                        help="Add N deterministic async counterfactual slices per episode")
    parser.add_argument("--sam3-noise", action="store_true",
                        help="Replace placeholder id_conf=1.00 with realistic SAM3 confidence/age")
    parser.add_argument("--sam3-v2-cache", type=Path)
    parser.add_argument("--no-xyz", action="store_true")
    parser.add_argument("--v2-slices", action="store_true")
    parser.add_argument("--profile", choices=("v1", "v2", "v25"), default=None)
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
        profile=args.profile, physics_workers=args.physics_workers,
    )))
