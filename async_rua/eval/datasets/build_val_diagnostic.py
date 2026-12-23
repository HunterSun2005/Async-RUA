"""Generate counterfactual v26 diagnostics from frozen validation parents only."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from async_rua.eval.datasets.build_geom_sidecar import (
    _check_identity, _frozen_validation, _load_views, _sidecar_rows,
)
from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.tools import export_official as ex, read_jsonl, write_row
from async_rua.tools.augment_async import (
    RATIOS_V26, _eligible, _events_v26, augment_episode, build_clean_pack,
)


def _audit_train(directory, rows):
    # _check_split checks family and case/whitespace-normalized task text
    # independently, as well as the initial state digest and episode ID.
    owners = {}
    for row in read_jsonl(directory/"train.jsonl"):
        ex._check_split(row, "train", owners)
    if not owners:
        raise ValueError("empty training leakage audit input")
    for row in rows:
        ex._check_split(row, "validation", owners)
    return owners


def _diagnostic_packs(views, seed, max_per_slice, with_3w):
    # Rotate guard subtypes and choose a different parent for each pack in a
    # slice. Other retry reasons already cycle with variant in augment_episode.
    pools = {kind: defaultdict(list) for kind in RATIOS_V26}
    inserts = []
    for eid, ep in sorted(views.items()):
        actions = [parse_action_line(line) for line in ep["lines"]]
        if ep["source"] == "mujoco_3w_press":
            if with_3w and any(a.name == "insert" for a in actions):
                inserts.append(eid)
            continue
        for kind in _eligible(actions, ep=ep, v26=True):
            if kind == "premature_done_guard":
                for subtype in _events_v26(actions)[kind]:
                    pools[kind][subtype].append(eid)
            else:
                pools[kind][None].append(eid)

    for kind, groups in pools.items():
        rng = random.Random(f"diagnostic/{seed}/{kind}")
        for group in groups.values():
            rng.shuffle(group)
        used = set()
        while len(used) < max_per_slice and any(groups.values()):
            for subtype in sorted(groups):
                group = groups[subtype]
                while group and len(used) < max_per_slice:
                    eid = group.pop()
                    if eid in used:
                        continue
                    sink = []
                    try:
                        pack = augment_episode(views[eid], kind, seed=seed, variant=len(used), subtype=subtype,
                                               allow_heldout_eval=True, profile="v26", geom_sink=sink)
                    except ValueError as exc:
                        # A3 eligibility also depends on the measured tray edge and release.
                        if subtype == "A3" and str(exc).startswith("A3 requires a released object"):
                            continue
                        raise
                    used.add(eid)
                    yield pack, sink
                    break

    # Only future, explicitly partitioned 3W holdouts may contribute insert turns.
    for eid in inserts[:max_per_slice]:
        sink = []
        pack = build_clean_pack(dict(views[eid], split="validation_diagnostic"), seed=seed, geom_sink=sink)
        pack["augmentation"] = "insert_holdout"
        yield pack, sink


def build_val_diagnostic(dataset_dir, output_dir, *, run_dir, sam3_cache, seed=2026,
                         max_per_slice=45, with_3w=False):
    directory, output = Path(dataset_dir), Path(output_dir)
    if output.resolve() == directory.resolve():
        raise ValueError("diagnostic output must be separate from the source dataset")
    if max_per_slice < 1:
        raise ValueError("max_per_slice must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        packs, geom = stage/"val_diagnostic.jsonl", stage/"val_diagnostic.geom.jsonl"
        with _frozen_validation(directory) as (rows, manifest, digest):
            owners = _audit_train(directory, rows)
            views, _ = _load_views(rows, manifest, Path(run_dir), sam3_cache)
            base = manifest.get("dataset") or rows[0].get("dataset") or directory.name
            dataset = f"{base}_diag"
            slices = Counter(dict.fromkeys(RATIOS_V26, 0))
            subtypes, reasons = Counter(), Counter()
            turns = 0
            with packs.open("w", encoding="utf-8") as stream, geom.open("w", encoding="utf-8") as sidecar:
                for row, sink in _diagnostic_packs(views, seed, max_per_slice, with_3w):
                    _check_identity(row, views[row["episode_id"]])
                    if row["split"] != "validation_diagnostic" or row.get("selection_use") is not False:
                        raise ValueError("unsafe diagnostic split")
                    ex._check_split(dict(row, split="validation"), "validation", owners)
                    row["dataset"] = dataset
                    write_row(stream, row)
                    for context in _sidecar_rows(row, sink):
                        write_row(sidecar, context)
                        turns += 1
                    slices[row["augmentation"]] += 1
                    if "subtype" in row:
                        subtypes[row["subtype"]] += 1
                    if "reason" in row:
                        reasons[row["reason"]] += 1
            if not turns:
                raise ValueError("no eligible validation diagnostics")
        summary = dict(dataset=dataset, split="validation_diagnostic", selection_use=False,
                       validation_sha256=digest, seed=seed, max_per_slice=max_per_slice,
                       with_3w=with_3w, insert_holdout_packs=slices["insert_holdout"],
                       train_perception_jitter=False, leakage_audit={"passed": True},
                       packs=sum(slices.values()), turns=turns, slices=dict(slices),
                       guard_subtypes=dict(subtypes), retry_reasons=dict(reasons),
                       sha256=ex._sha256(packs), geom_sha256=ex._sha256(geom))
        report = stage/"manifest.json"
        report.write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
        sums = stage/"SHA256SUMS"
        sums.write_text("".join(f"{ex._sha256(path)}  {path.name}\n" for path in (packs, geom, report)),
                        encoding="utf-8")
        output.mkdir(parents=True, exist_ok=True)
        for path in (packs, geom, report, sums):
            path.replace(output/path.name)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--sam3-cache", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-per-slice", type=int, default=45)
    parser.add_argument("--with-3w", action="store_true")
    print(json.dumps(build_val_diagnostic(**vars(parser.parse_args(argv))), indent=2))


if __name__ == "__main__":
    main()
