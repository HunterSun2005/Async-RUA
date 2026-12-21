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
from async_rua.tools.augment_async import RATIOS, RATIOS_V2, _Pack, _eligible, _verified, augment_episode
from async_rua.tools.import_official import ASYNC_SFT_DATASET, SFT_DATASET, V2_SFT_DATASET, SOURCE, _turn_counts
from async_rua.tools.official_corrections import correction_pair, recovery_pack
from async_rua.tools.reannotate_v2 import persistent_scene, reground_correction_lines_v2, reground_episode_v2
from async_rua.tools.replay_official import check_translation
from async_rua.tools.train_qlora_v3 import QLoRAConfigV3, _images, _token_auditor, validate_pack
from async_rua.tools.transpile_trace import compact_action_line, transpile_episode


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


def _turns(ep):
    """Never plan past a gripper barrier or consume the next teacher observation early."""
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
        if i+1-start == 3 or action.tier == "T2_BARRIER":
            yield start, i+1
            start = i+1
    if start < len(indices):
        yield start, len(indices)


def _path_pack(ep, turns):
    indices = ep["snapshot_indices"]
    first = turns[0][0]
    initial = ep["snapshots"][indices[first]]
    pack = _Pack(dict(ep, snapshots=[initial]), scene_objects(initial))
    for start, end in turns:
        pack.turn(ep["lines"][start:end], ep["snapshots"][indices[start]], tier="S2")
    row = pack.result("verified_path", first)
    row["action_range"] = [first, turns[-1][1]]
    row["launch_steps"] = [ep["snapshots"][indices[i]]["step"] for i, _ in turns]
    return row


def _measure(row, audit):
    size, labels = audit(row["messages"], list(_images(row["messages"])), row["loss_mask"])
    row.update(total_tokens=size, supervised_tokens=labels)
    return size


def clean_packs(ep, audit, limit):
    """If a long episode needs multiple packs, start each at its own observed state."""
    def window(turns):
        row = _path_pack(ep, turns)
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
    yield from window(list(_turns(ep)))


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


def _select_async_slices(actions, count, *, seed=0, split="train", episode_id="", ep=None, v2_slices=False):
    """Deterministic weighted sampling without replacement from RATIOS."""
    if count <= 0:
        return []
    rng = random.Random(f"slices/{seed}/{split}/{episode_id}")
    ratios = RATIOS_V2 if v2_slices else RATIOS
    pool = [k for k in _eligible(actions, ep=ep, include_v2=v2_slices) if ratios.get(k, 0) > 0]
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


def export(run, source, index, output, model, fraction=.1, limit=QLoRAConfigV3.max_seq_len,
           *, compact_floats=False, async_aug_per_episode=0, sam3_noise=False, seed=0,
           dataset_name=None, sam3_v2_cache: Path | None = None, no_xyz: bool = False,
           v2_slices: bool = False):
    if output.exists():
        raise FileExistsError(output)
    if async_aug_per_episode < 0:
        raise ValueError("async_aug_per_episode must be non-negative")
    reground = no_xyz or sam3_v2_cache is not None
    profile = V2_SFT_DATASET if reground or v2_slices else ASYNC_SFT_DATASET
    dataset = dataset_name or (profile if async_aug_per_episode or reground or v2_slices else SFT_DATASET)
    if (async_aug_per_episode or reground or v2_slices) and dataset != profile:
        raise ValueError(f"requested export requires dataset={profile}")
    cache = {}
    if sam3_v2_cache is not None:
        for entry in read_jsonl(sam3_v2_cache):
            eid = entry["episode_id"]
            if eid in cache:
                raise ValueError(f"duplicate SAM3 cache entry {eid}")
            cache[eid] = entry
    episodes, reports = _load(run, source, index)
    corrections_with_src = _corrections(
        run, episodes, reports, include_sources=True, validate_source_s1=not reground,
    )
    corrections = {eid: [item[0] for item in items] for eid, items in corrections_with_src.items()}
    assignments = partition(list(episodes.values()), fraction, corrections=corrections)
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
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        with (stage/"partitions.jsonl").open("w") as ledger:
            for eid, report in reports.items():
                write_row(ledger, dict(episode_id=eid, task_id=report["task"], seed=report["seed"],
                                       init_state_sha256=report["init_state_sha256"], source_sha256=report["source_sha256"],
                                       split=assignments.get(eid, "excluded"), stage=report["stage"],
                                       reason=report["reason"], repair=report.get("repair_type")))
        for split in ("train", "validation"):
            path = stage/f"{split}.jsonl"
            stats = Counter()
            aug_counts = Counter()
            refs = Counter(dict.fromkeys(("obj_anchor", "obj_offset", "px", "here", "xyz", "probe_calls", "other"), 0))
            tasks = set()
            with path.open("w") as stream:
                for eid, ep in episodes.items():
                    if assignments[eid] != split:
                        continue
                    tasks.add(ep["task_id"])
                    stats["episodes"] += 1
                    if reground:
                        ep_view = reground_episode_v2(ep, cache.get(eid), seed=seed)
                    else:
                        ep_view = _prepare_episode(ep, compact_floats=compact_floats,
                                                   sam3_noise=sam3_noise, seed=seed)
                    rows = list(clean_packs(ep_view, audit, limit))
                    if [line for r in rows for m in r["messages"] if m["role"] == "assistant"
                            for line in m["content"].splitlines()] != ep_view["lines"]:
                        raise ValueError(f"incomplete packed episode {eid}")
                    stats["actions"] += len(ep_view["lines"])
                    for orig_row, raw, rpc_i, orig_lines in corrections_with_src.get(eid, ()):
                        if reground:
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
                                                         ep=ep_view, v2_slices=v2_slices):
                            aug_row = augment_episode(ep_view, kind, seed=seed, variant=aug_counts[kind])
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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset-name", default=None)
    args = parser.parse_args()
    print(json.dumps(export(
        args.run, args.input, args.train_index, args.output_dir, args.model,
        args.validation_fraction, compact_floats=args.compact_floats,
        async_aug_per_episode=args.async_aug_per_episode,
        sam3_v2_cache=args.sam3_v2_cache, no_xyz=args.no_xyz, v2_slices=args.v2_slices,
        sam3_noise=args.sam3_noise, seed=args.seed, dataset_name=args.dataset_name,
    )))
