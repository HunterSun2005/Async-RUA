"""Parallel, resumable local LIBERO-PRO replay. Only a full run publishes aggregate JSONL."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import shutil
import time
from collections import Counter
from pathlib import Path

from async_rua.tools import dataset_output, read_jsonl, write_row
from async_rua.tools.replay_official import run_p0, summarize


def _save(path, row):
    with dataset_output(path) as stream:
        write_row(stream, row)


def _worker(job):
    root, index, episode = job
    folder = root/f"{index:05d}"
    if folder.exists():
        folder.rename(root/f"incomplete-{index:05d}-{time.time_ns()}")
    folder.mkdir()
    report = run_p0(episode, folder)
    report.update(directory=folder.name, source_sha256=episode["source_sha256"])
    _save(folder/"report.json", report)
    return index, report


def _check(ep, report, folder):
    if (report["directory"] != folder.name or report["episode_id"] != ep["episode_id"]
            or report["task"] != ep["task_id"] or report["seed"] != ep["seed"]
            or report["source_sha256"] != ep["source_sha256"]):
        raise ValueError(f"report mismatch in {folder}")
    if report["stage"] == "verified":
        row, = read_jsonl(folder/"verified.jsonl")
        if (not all(row.get(k) is True for k in ("success", "transpile_valid", "replay_verified", "physics_verified"))
                or report.get("physical") is not True or row["init_state_sha256"] != report["init_state_sha256"]
                or any(row[k] != ep[k] for k in ("source", "revision", "suite", "task_id", "seed",
                                                 "episode_id", "split", "source_sha256"))):
            raise ValueError(f"verified trajectory mismatch in {folder}")


def _reuse(root, pilot, episodes):
    """Copy the completed pilot and rebase paths so it can subsequently be archived."""
    for i, report in enumerate(read_jsonl(pilot/"audit.jsonl")):
        folder = root/f"{i:05d}"
        if (folder/"report.json").exists():
            continue
        src = pilot/folder.name
        ep = episodes[i]
        raw = src/"raw.jsonl"
        if raw.exists():
            trace, = read_jsonl(raw)
            if trace["source_sha256"] != ep["source_sha256"] or trace["init_state_sha256"] != report["init_state_sha256"]:
                raise ValueError("pilot source mismatch")
        else:
            # No trace to check for incomplete reconstructions. Replay them.
            continue
        report.update(source_sha256=ep["source_sha256"], reused=True)
        _check(ep, report, src)
        if folder.exists():
            folder.rename(root/f"incomplete-{i:05d}-{time.time_ns()}")
        shutil.copytree(src, folder)
        for path in folder.rglob("*.jsonl"):
            path.write_text(path.read_text().replace(str(src)+"/", str(folder)+"/")
                            .replace(f'"{src}"', f'"{folder}"'))
        _save(folder/"report.json", report)


def batch(source, root, jobs, pilot=None):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root/"input.json"
    identity = dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(), mode="p0")
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("resume input mismatch")
    elif any(root.iterdir()):
        raise ValueError("expected empty or resumable run directory")
    else:
        _save(manifest, identity)
    episodes = list(read_jsonl(source))
    if not episodes or len({ep["episode_id"] for ep in episodes}) != len(episodes):
        raise ValueError("missing or duplicate episodes")
    if pilot:
        _reuse(root, pilot.resolve(), episodes)
    reports = {}
    pending = []
    for i, ep in enumerate(episodes):
        path = root/f"{i:05d}"/"report.json"
        if path.exists():
            reports[i], = read_jsonl(path)
            _check(ep, reports[i], path.parent)
        else:
            pending.append((root, i, ep))
    print("complete", len(reports), "pending", len(pending), flush=True)
    if pending:
        with mp.get_context("spawn").Pool(jobs, maxtasksperchild=60) as pool:
            for i, report in pool.imap_unordered(_worker, pending):
                reports[i] = report
                print(f"{len(reports)}/{len(episodes)}", report["episode_id"], report["stage"],
                      report["reason"][:120], flush=True)
    ordered = [reports[i] for i in range(len(episodes))]
    with dataset_output(root/"audit.jsonl") as audit, dataset_output(root/"verified.jsonl") as verified:
        for ep, report in zip(episodes, ordered, strict=True):
            folder = root/report["directory"]
            _check(ep, report, folder)
            write_row(audit, report)
            if report["stage"] == "verified":
                verified.write((folder/"verified.jsonl").read_text())
    summary = summarize(ordered)
    summary.update(repairs=dict(Counter(r["repair_type"] for r in ordered if "repair_type" in r)),
                   original=summarize([r.get("original", r) for r in ordered]))
    _save(root/"summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(batch(args.input, args.output_dir, args.jobs, args.pilot)))
