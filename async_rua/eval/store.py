"""Durable local evaluation archives."""

import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1] / "artifacts/evals"


def _data(value):
    return value.to_dict() if hasattr(value, "to_dict") else value


def atomic_write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as tmp:
        try:
            json.dump(_data(data), tmp, indent=2, ensure_ascii=False, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_data(row), ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("a", encoding="utf8") as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        out.write(line)
        out.flush()
        os.fsync(out.fileno())


def append_result(run_dir, record):
    append_jsonl(Path(run_dir) / "results.jsonl", record)


def read_jsonl(path):
    with Path(path).open(encoding="utf8") as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def load_completed_keys(run_dir):
    path = Path(run_dir) / "results.jsonl"
    return (
        {(str(r["task_id"]), int(r.get("seed", 0)), int(r.get("attempt", 0))) for r in read_jsonl(path)}
        if path.exists()
        else set()
    )


def register_run_in_index(index_path, meta_summary):
    append_jsonl(index_path, meta_summary)


def create_run_dir(model_tag, suite, git_sha, *, root=ROOT, now=None):
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    for key in (model_tag, suite, git_sha):
        if not key or key in (".", "..") or Path(key).name != key:
            raise ValueError(f"Invalid archive component {key!r}")
    run = Path(root) / model_tag / suite / f"{stamp}_{git_sha[:7]}"
    run.mkdir(parents=True)
    for directory in ("records", "videos"):
        (run / directory).mkdir()
    (run / "results.jsonl").touch()
    return run


def write_report(run_dir, report, markdown, *, gate=None):
    run = Path(run_dir)
    for name, data in (
        ("run_meta", report.meta),
        ("gate", report.gate if gate is None else gate),
        ("attribution", report.attribution),
    ):
        atomic_write_json(run / f"{name}.json", data)
    (run / "report.md").write_text(markdown, encoding="utf8")
