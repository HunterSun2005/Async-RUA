"""Normalize Fast-RUA-SFT-Action decision prefixes into inert LIBERO-PRO episodes."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from itertools import groupby
from pathlib import Path

from async_rua.tools import dataset_output, read_jsonl, write_row

SOURCE = "Haodong082399/Fast-RUA-SFT-Action"
SFT_DATASET = "fast_rua_libero_pro_p0"
ASYNC_SFT_DATASET = "v3_official_pro_sft"
V2_SFT_DATASET = "v3_official_pro_sft_v2"
V25_SFT_DATASET = "v3_official_pro_sft_v25"
V26_SFT_DATASET = "v3_official_pro_sft_v26"
V27_SFT_DATASET = "v3_official_pro_sft_v27"
V26_SLICES = ("premature_done_guard", "l2_replan_retry", "dispatch_rejected_recovery")
V27_NEW_SLICES = ("post_release_verify", "speculative_done_guard", "second_object_reacquire")
V27_SLICES = V26_SLICES + V27_NEW_SLICES
_ASYNC_AUGMENTATIONS = frozenset({
    "lookahead_resample",
    "post_t2_spec",
    "heartbeat_keep",
    "flush_recovery",
    "longtail_robustness",
})
TASK = re.compile(r"(?:(libero_(?:spatial|object|goal|10)_(?:swap|object|lan|task))_t[0-9]|(libero_90)_t(?:[0-9]|[1-8][0-9]))")
EPISODE = re.compile(r"(?:libero/libero/ep[0-9]{5}|libero_90/libero_90/ep[0-9]{5})")


def identity(meta):
    """Do not use meta.suite (the exporter writes 'libero' for every variant)."""
    match = TASK.fullmatch(meta["task"])
    seed = meta["seed"]
    is_90 = bool(match and match.group(2))
    episode_ok = bool(meta.get("episode") and EPISODE.fullmatch(meta["episode"]))
    if not is_90:
        episode_ok = bool(re.fullmatch(r"libero/libero/ep[0-9]{5}", meta["episode"]))
    if (not match or not episode_ok or type(seed) is not int
            or not 0 <= seed < (100 if is_90 else 10) or meta["benchmark"] != "libero"
            or meta.get("suite", "libero") not in (("libero", "libero_90") if is_90 else ("libero",))):
        raise ValueError("invalid LIBERO-PRO identity")
    if meta["episode_success"] is not True:
        raise ValueError("source episode not successful")
    return ("libero_90" if is_90 else match.group(1)), meta["task"], seed


def check_sft_metadata(row):
    """Accept only the separate, verified upstream training experiment."""
    dataset = row.get("dataset")
    if dataset in (V26_SFT_DATASET, V27_SFT_DATASET) and row["source"] != SOURCE:
        # Mixed v2.6 training also admits the ordinary P2 training suites.
        from async_rua.tools import check_metadata
        check_metadata(row, train=True)
        if row.get("source_split", "train") != "train" or row.get("p2_split", "train") != "train":
            raise ValueError("held-out source split")
        if row["source"] == "mujoco_3w_press" and row.get("seal_success") is not True:
            raise ValueError("unverified 3W press pack")
        return
    suite, _, _ = identity(dict(benchmark="libero", episode=row["episode_id"], task=row["task_id"],
                                seed=row["seed"], episode_success=row.get("source_success")))
    if (dataset not in (SFT_DATASET, ASYNC_SFT_DATASET, V2_SFT_DATASET, V25_SFT_DATASET, V26_SFT_DATASET, V27_SFT_DATASET)
            or row["source"] != SOURCE or row["suite"] != suite
            or row.get("p2_split") != "eval" or row.get("source_split") != "train"
            or row["split"] not in ("train", "validation")
            or not re.fullmatch(r"[0-9a-f]{40}", row.get("revision", ""))
            or not re.fullmatch(r"[0-9a-f]{64}", row.get("source_sha256", ""))):
        raise ValueError("invalid official SFT provenance")
    aug = row.get("augmentation")
    if aug == "observed_recovery":
        if row.get("recovery_verified") is not True or row.get("parent_encoding") != "raw_rpc":
            raise ValueError("unverified correction")
    elif aug == "verified_path":
        if row.get("parent_physics_verified") is not True:
            raise ValueError("unverified official SFT path")
    elif ((dataset != SFT_DATASET and aug in _ASYNC_AUGMENTATIONS)
          or (dataset in (V2_SFT_DATASET, V25_SFT_DATASET, V26_SFT_DATASET, V27_SFT_DATASET)
              and aug in ("px_missing_target", "probe_missing_target"))
          or (dataset in (V25_SFT_DATASET, V26_SFT_DATASET, V27_SFT_DATASET)
              and aug in ("grasp_miss_retry", "done_terminal"))
          or (dataset in (V26_SFT_DATASET, V27_SFT_DATASET)
              and aug in (V27_SLICES if dataset == V27_SFT_DATASET else V26_SLICES))):
        if row.get("parent_physics_verified") is not True or row.get("async_augmented") is not True:
            raise ValueError("unverified async official SFT path")
    else:
        raise ValueError("unverified official SFT path")


def _decision(message):
    if message["role"] != "assistant" or len(message["tool_calls"]) != 1:
        raise ValueError("expected one terminal Python call")
    call = message["tool_calls"][0]
    fn = call["function"]
    args = fn["arguments"]
    if isinstance(args, str):
        args = json.loads(args)
    code = args["code"]
    if fn["name"] != "python" or not isinstance(code, str) or not 0 < len(code) <= 16384:
        raise ValueError("invalid Python decision")
    if not isinstance(call["id"], str) or not call["id"]:
        raise ValueError("invalid call id")
    return call["id"], code


def normalize(rows, revision):
    """Use one new decision per row. Its printed output arrives in the NEXT prefix."""
    turns = []
    digest = hashlib.sha256()
    for index, row in enumerate(rows):
        meta = row["meta"]
        if not index:
            episode = meta["episode"]
            key = identity(meta)
            task_card = row["messages"][1]["content"][0]["text"]
            if f"Task: {meta['task']} " not in task_card:
                raise ValueError("task card mismatch")
        if (key != identity(meta) or meta["episode"] != episode or meta["turn_index"] != index
                or row["id"] != f"{episode}/t{index:03d}"):
            raise ValueError("missing, duplicate or inconsistent decision")
        messages = row["messages"]
        if not index and any(m["role"] == "assistant" for m in messages[:-1]):
            raise ValueError("missing leading decisions")
        if index:
            prev = max(i for i, m in enumerate(messages[:-1]) if m["role"] == "assistant")
            if _decision(messages[prev]) != (turns[-1]["call_id"], turns[-1]["code"]):
                raise ValueError("history mismatch")
            outputs = [m for m in messages[prev+1:-1] if m["role"] == "tool"]
            if len(outputs) != 1 or outputs[0]["tool_call_id"] != turns[-1]["call_id"]:
                raise ValueError("tool reply mismatch")
            output = outputs[0]["content"]
            if not isinstance(output, str):
                raise ValueError("invalid tool output")
            turns[-1]["output"] = output
        call_id, code = _decision(messages[-1])
        if any(turn["call_id"] == call_id for turn in turns):
            raise ValueError("duplicate call id")
        ast.parse(code)
        turns.append(dict(id=row["id"], call_id=call_id, code=code, output=None))
        digest.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode())
    if not turns:
        raise ValueError("empty episode")
    suite, task, seed = key
    return dict(episode_id=episode, suite=suite, task_id=task, seed=seed,
                source=SOURCE, revision=revision, source_sha256=digest.hexdigest(),
                source_success=True, split="eval", decisions=turns)


def _turn_counts(index):
    counts = Counter()
    for entry in read_jsonl(index):
        episode, _, turn = entry["id"].rpartition("/")
        if EPISODE.fullmatch(episode):
            if turn != f"t{counts[episode]:03d}":
                raise ValueError(f"invalid index ordering for {episode}")
            counts[episode] += 1
    if not counts:
        raise ValueError("no LIBERO decisions in release index")
    return counts


def import_file(source, output, revision, *, index=None):
    """The release groups decisions by episode. Fail closed on interleaved input."""
    stats = Counter()
    suites = Counter()
    seen, keys = set(), set()
    expected = _turn_counts(index) if index else None
    rows = (r for r in read_jsonl(source) if r["meta"]["benchmark"] == "libero")
    with dataset_output(output) as out, dataset_output(str(output)+".rejects.jsonl") as rejects:
        for episode, group in groupby(rows, lambda r: r["meta"]["episode"]):
            if episode in seen:
                raise ValueError(f"non-contiguous episode {episode}")
            seen.add(episode)
            try:
                ep = normalize(group, revision)
                if expected is not None and len(ep["decisions"]) != expected[episode]:
                    raise ValueError("incomplete episode against release index")
                key = (ep["task_id"], ep["seed"])
                if key in keys:
                    raise ValueError("duplicate task and seed")
                keys.add(key)
            except (ValueError, KeyError, TypeError, SyntaxError, IndexError, RecursionError) as exc:
                stats["rejected"] += 1
                write_row(rejects, dict(episode_id=episode, reason=str(exc)))
                continue
            stats["episodes"] += 1
            stats["turns"] += len(ep["decisions"])
            suites[ep["suite"]] += 1
            write_row(out, ep)
        if not stats["episodes"]:
            raise ValueError("no valid LIBERO decisions")
    return dict(stats, suites=dict(suites))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--index", type=Path, help="Published train.index.jsonl to detect missing final decisions")
    p.add_argument("--revision", required=True, help="Dataset revision or local release identifier")
    args = p.parse_args(argv)
    if any(path and path.resolve() in (args.output.resolve(), Path(str(args.output)+".rejects.jsonl").resolve())
           for path in (args.input, args.index)):
        p.error("input and output must be distinct")
    print(json.dumps(import_file(args.input, args.output, args.revision, index=args.index)))


if __name__ == "__main__":
    main()
