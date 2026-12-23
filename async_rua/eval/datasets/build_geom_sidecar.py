"""Rebuild exact per-turn geometry for a frozen v26 validation export."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from async_rua.tools import dataset_output, export_official as ex, read_jsonl, write_row
from async_rua.tools.augment_async import augment_episode, build_clean_pack
from async_rua.tools.reannotate_v2 import reground_episode_v25


def _check_identity(row, parent):
    for key in ("episode_id", "init_state_sha256", "source_sha256", "task_id", "seed", "suite", "source", "revision"):
        if key in parent and row.get(key) != parent[key]:
            raise ValueError(f"{key} mismatch for {parent['episode_id']}")


@contextmanager
def _frozen_validation(directory):
    path = directory/"validation.jsonl"
    digest = ex._sha256(path)
    manifest_path = directory/"manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    expected = manifest.get("splits", {}).get("validation", {}).get("sha256")
    if expected is not None and digest != expected:
        raise ValueError("validation.jsonl SHA-256 differs from the export manifest")
    ledger = {}
    for entry in read_jsonl(directory/"partitions.jsonl"):
        eid = entry["episode_id"]
        if eid in ledger:
            raise ValueError(f"duplicate partition for {eid}")
        ledger[eid] = entry
    # The fixed split was assigned before the ladder, so it also contains rejected parents.
    accepted = {eid for eid, entry in ledger.items()
                if entry["split"] == "validation" and entry.get("stage", "verified") == "verified"}
    rows = list(read_jsonl(path))
    seen = set()
    for row in rows:
        eid = row["episode_id"]
        if row["split"] != "validation" or eid not in accepted:
            raise ValueError(f"unexpected validation episode {eid}")
        _check_identity(row, ledger[eid])
        key = (eid, row["augmentation"], row["variant"])
        if key in seen:
            raise ValueError(f"duplicate validation pack {key}")
        seen.add(key)
    if not rows or {r["episode_id"] for r in rows if r["augmentation"] == "verified_path"} != accepted:
        raise ValueError("verified validation episodes do not match the partition ledger")
    try:
        yield rows, manifest, digest
    finally:
        if ex._sha256(path) != digest:
            raise AssertionError("validation.jsonl changed during evaluation export")


def _selected(path, ids):
    selected = {}
    for row in read_jsonl(path):
        eid = row["episode_id"]
        if eid in ids:
            if eid in selected:
                raise ValueError(f"duplicate {eid} in {path}")
            selected[eid] = row
    return selected


def _load_views(rows, manifest, run_dir, sam3_cache, *, physics_workers=0):
    """Replay the validation ladder, or load its recorded winning levels with zero workers."""
    if physics_workers < 0:
        raise ValueError("physics_workers must be non-negative")
    seed = manifest.get("seed", 0)
    paths = {r["episode_id"]: r for r in rows if r["augmentation"] == "verified_path"}
    parents = _selected(run_dir/"verified.jsonl", paths)
    if parents.keys() != paths.keys():
        raise ValueError(f"missing verified episodes: {sorted(paths.keys()-parents.keys())}")
    for eid, ep in parents.items():
        ex.check_metadata(ep)
        if not ex._verified(ep):
            raise ValueError(f"unverified validation parent {eid}")
        _check_identity(ep, paths[eid])
    cache = {}
    expected = manifest.get("sam3_v2_cache_sha256")
    if expected and (sam3_cache is None or ex._sha256(Path(sam3_cache)) != expected):
        raise ValueError("SAM3 cache SHA-256 differs from the export manifest")
    if sam3_cache is not None:
        cache = _selected(sam3_cache, paths)
    views = {}
    if physics_workers or not all(r.get("ladder_level") for r in paths.values()):
        resolved, _ = ex.run_parallel_ladder_v25(parents, cache, workers=physics_workers, seed=seed)
        views = {v["episode_id"]: v for v in resolved}
    for eid, parent in parents.items():
        level = paths[eid].get("ladder_level")
        # A new physics run can choose a different passing encoding. Only the
        # original winning level represents the frozen observation/action sequence.
        if level and views.get(eid, {}).get("ladder_level") != level:
            view = reground_episode_v25(parent, cache.get(eid), seed=seed, ladder_level=level)
            view["v25_physics_verified"] = paths[eid]["v25_physics_verified"]
            view["_loaded_frozen_level"] = True
            views[eid] = view
    if views.keys() != paths.keys():
        raise ValueError(f"validation ladder mismatch: {sorted(paths.keys() ^ views.keys())}")
    for eid, ep in views.items():
        _check_identity(ep, paths[eid])
        ex._normalize_terminal_v26(ep)
    return views, cache


def _recovery(row, run_dir, report, cache_entry, seed, sink):
    # The exporter's bulk correction reader requires every training parent. Read
    # just the raw trace for this frozen correction and reuse its rendering path.
    folder = run_dir/report["directory"]
    if report.get("repair_type") == "measurement":
        folder /= "candidate"
    raw, = read_jsonl(folder/"raw.jsonl")
    _check_identity(raw, row)
    i, j = row["source_rpc_indices"]
    if j != i+1 or row["variant"] != i or not row.get("recovery_verified"):
        raise ValueError(f"invalid recovery for {row['episode_id']}")
    lines = ex.correction_pair(raw, i)
    view = ex.persistent_scene_v25(raw, cache_entry, seed=seed)
    lines = ex.reground_correction_lines_v25(view, i, lines)
    return ex.recovery_pack(dict(view, _geom_sink=sink), i, lines)


def _sidecar_rows(pack, sink):
    key = {k: pack[k] for k in ("episode_id", "augmentation", "variant")}
    if len(sink) != len(pack["turns"]) or not sink:
        raise ValueError(f"geometry turn count mismatch for {key}")
    seen = set()
    for turn, context in zip(pack["turns"], sink, strict=True):
        index = turn["assistant_index"]
        if index in seen or any(turn[k] != context[k] for k in ("assistant_index", "prefix_sha256", "vision_tier")):
            raise ValueError(f"prefix mismatch for {key} at assistant_index={index}")
        seen.add(index)
        yield dict(key, **context, bound_source="sidecar")


def _rebuild(rows, views, cache, run_dir, seed):
    recovery_ids = {r["episode_id"] for r in rows if r["augmentation"] == "observed_recovery"}
    reports = _selected(run_dir/"audit.jsonl", recovery_ids) if recovery_ids else {}
    _, terminals = ex._plan_v26(views, dict.fromkeys(views, "validation"), 0, (), seed)
    for row in rows:
        eid, kind = row["episode_id"], row["augmentation"]
        sink = []
        if kind == "verified_path":
            ep = dict(views[eid], _include_done=(eid, kind) in terminals)
            build_clean_pack(ep, seed=seed, action_range=row["action_range"], geom_sink=sink)
        elif kind == "observed_recovery":
            _recovery(row, run_dir, reports[eid], cache.get(eid), seed, sink)
        else:
            ep = dict(views[eid], _include_done=bool(ex._terminal_counts(row)[1]))
            augment_episode(ep, kind, seed=seed, variant=row["variant"], profile="v26",
                            subtype=row.get("subtype"), allow_heldout_eval=True, geom_sink=sink)
        yield from _sidecar_rows(row, sink)


def build_geom_sidecar(dataset_dir, *, run_dir, sam3_cache, output_path=None, physics_workers=4):
    directory, run = Path(dataset_dir), Path(run_dir)
    output = Path(output_path) if output_path is not None else directory/"validation.geom.jsonl"
    summary_path = output.with_suffix(".manifest.json")
    protected = {directory/name for name in ("validation.jsonl", "train.jsonl", "partitions.jsonl",
                                             "manifest.json", "SHA256SUMS")}
    if output == summary_path or {output.resolve(), summary_path.resolve()} & {p.resolve() for p in protected}:
        raise ValueError("sidecar outputs must be distinct from dataset inputs")
    with dataset_output(output) as stream, _frozen_validation(directory) as (rows, manifest, digest):
        views, cache = _load_views(rows, manifest, run, sam3_cache, physics_workers=physics_workers)
        count = 0
        for context in _rebuild(rows, views, cache, run, manifest.get("seed", 0)):
            write_row(stream, context)
            count += 1
    summary = dict(validation_sha256=digest, sha256=ex._sha256(output), episodes=len(views),
                   packs=len(rows), turns=count, prefix_matches=count, prefix_match_rate=1.,
                   physics_workers=physics_workers,
                   loaded_frozen_levels=sorted(eid for eid, ep in views.items() if ep.get("_loaded_frozen_level")),
                   ladder_histogram=dict(Counter(v["ladder_level"] for v in views.values())))
    with dataset_output(summary_path) as stream:
        stream.write(json.dumps(summary, indent=2)+"\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--sam3-cache", type=Path, required=True)
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--physics-workers", type=int, default=4,
                        help="Use 0 to reload the ladder levels recorded in validation.jsonl")
    print(json.dumps(build_geom_sidecar(**vars(parser.parse_args(argv))), indent=2))


if __name__ == "__main__":
    main()
