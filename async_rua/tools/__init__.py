"""Offline Stage P2 tools. Run from the repository root.

    python -m async_rua.tools.collect_teacher --backend mujoco --episodes 4 --output raw.jsonl
    python -m async_rua.tools.transpile_trace --input raw.jsonl --output rpc.jsonl --verify-replay
    python -m async_rua.tools.augment_async --input rpc.jsonl --output sft.jsonl --all-slices
    python -m async_rua.tools.train_qlora_v3 --dataset sft.jsonl --model "$BASE" --dry-run
    python -m async_rua.tools.train_qlora_v3 --dataset sft.jsonl --model "$BASE" --output adapter
    python -m async_rua.tools.merge_lora_fp8 --base "$BASE" --adapter adapter --output fp8
    python -m async_rua.tools.eval_gates_v3 audit --train sft.jsonl --input heldout.jsonl

Omit --all-slices for the weighted training mix. Split before augmentation.
The automatic LIBERO-90 horizon is 400 control steps when absent from the harness.
"""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

TRAIN_SUITES = {"mujoco", "libero_90"}
EVAL_SUITES = {"libero_spatial", "libero_object", "libero_goal", "libero_10"}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number} expected JSON object")
                yield row


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


@contextmanager
def dataset_output(path):
    """Publish a derived dataset only after the last source row passes validation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def check_metadata(row, *, train=False, official_sft=False):
    for key in ("episode_id", "suite", "task_id", "seed", "init_state_sha256", "source", "split"):
        if row.get(key) in (None, ""):
            raise ValueError(f"missing {key}")
    if not re.fullmatch("[0-9a-f]{64}", row["init_state_sha256"]):
        raise ValueError("invalid init_state_sha256")
    if row["split"] not in ("train", "eval", "validation", "test"):
        raise ValueError("invalid split")
    if train and row["split"] != "train":
        raise ValueError("held-out data cannot enter training")
    if official_sft:
        from async_rua.tools.import_official import check_sft_metadata

        check_sft_metadata(row)
    elif row["split"] == "train":
        from async_rua.tools.import_official import SOURCE

        if row["suite"] not in TRAIN_SUITES or row["source"] == SOURCE or row.get("p2_split") == "eval":
            raise ValueError("held-out data cannot enter training")


def task_identity(row):
    """Normalize the harness's libero_90_t4 and the CLI's integer task id 4."""
    suite = row["suite"].lower()
    task = str(row["task_id"]).removeprefix(suite+"_t")
    return suite, task, int(row["seed"])


def estimate_tokens(text):
    """Lightweight fallback for offline tools without the checkpoint tokenizer."""
    return len(re.findall(r"[a-zA-Z]{1,6}|\d{1,3}|[^\s\da-zA-Z]|\n", text))


def scene_objects(snapshot):
    from async_rua.contracts.types_v3 import SceneObjectV3

    return [o if isinstance(o, SceneObjectV3) else SceneObjectV3(**o)
            for o in snapshot.get("objects", snapshot.get("scene_objects", []))]
