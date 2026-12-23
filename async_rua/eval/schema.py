"""JSON contracts shared by evaluation runners and read-only analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from typing import Literal

EVAL_SCHEMA_VERSION = "async_rua.eval.v1"
HardwareClass = Literal["throughput", "realtime_exclusive"]
SAFETY_KEYS = ("l2_attempts", "l2_recovered", "stale_commands", "ghosts", "l3_false_triggers")


class JsonRecord:
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, row):
        return cls(**{f.name: row[f.name] for f in fields(cls) if f.name in row})


@dataclass
class RunMeta(JsonRecord):
    schema_version: str = EVAL_SCHEMA_VERSION
    run_id: str = ""
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    suite: str = ""
    gate: str = ""
    hw_class: HardwareClass = "throughput"
    clock_mode: str = ""
    model_tag: str = ""
    served_name: str = ""
    checkpoint_path: str = ""
    git_sha: str = ""
    git_dirty: bool = False
    perception_stack_version: str = ""
    servers: dict = field(default_factory=dict)
    hardware: dict = field(default_factory=dict)
    contamination: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)
    legacy: bool = False
    comparability_notes: list[str] = field(default_factory=list)


@dataclass
class EvalEpisodeRecord(JsonRecord):
    episode_id: str = ""
    task_id: str = ""
    suite: str = ""
    seed: int = 0
    tag: str = ""
    instruction: str = ""
    mode: str = ""
    clock_mode: str = ""
    success: bool = False
    wall_time_s: float = 0.0
    steps: int = 0
    total_commands: int = 0
    blended_commands: int = 0
    flush_count: int = 0
    aborted_inferences: int = 0
    prefix_cache_hit_rate: float = 0.0
    warm_prefix_cache_hit_rate: float | None = None
    ttfa_s: float | None = None
    policy_ttfa_s: float | None = None
    perception_seed_s: float | None = None
    e2e_ttfa_s: float | None = None
    overlap: float | None = None
    overlap_v2: float | None = None
    overlap_legacy: float | None = None
    total_infer_overlap: float | None = None
    safety: dict = field(default_factory=lambda: dict.fromkeys(SAFETY_KEYS, 0))
    exit_reason: str = ""
    record_path: str | None = None
    failure: dict | None = None
    details: dict = field(default_factory=dict)
    attempt: int = 0

    @classmethod
    def from_task_eval_dict(cls, row, **envelope):
        details = row.get("details") or {}
        data = {**details, **row, **envelope}
        data.setdefault("clock_mode", details.get("libero_clock_mode", ""))
        if data.get("overlap_v2") is None:
            data.setdefault("overlap_legacy", data.get("overlap"))
        counters = data.get("safety") or {}
        data["safety"] = {k: int(counters.get(k, data.get(k)) or 0) for k in SAFETY_KEYS}
        data["details"] = dict(row)
        record = cls.from_dict(data)
        if not record.episode_id:
            record.episode_id = f"{record.task_id}:{record.seed}:{record.attempt}"
        return record


from_task_eval_dict = EvalEpisodeRecord.from_task_eval_dict


@dataclass
class GateSummary(JsonRecord):
    gate: str = ""
    passed: bool | None = None
    metrics: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class EvalRunReport(JsonRecord):
    meta: RunMeta = field(default_factory=RunMeta)
    episodes: list[EvalEpisodeRecord] = field(default_factory=list)
    gate: GateSummary = field(default_factory=GateSummary)
    attribution: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, row):
        return cls(
            RunMeta.from_dict(row.get("meta", {})),
            [EvalEpisodeRecord.from_dict(r) for r in row.get("episodes", [])],
            GateSummary.from_dict(row.get("gate", {})),
            row.get("attribution", {}),
            row.get("summary", {}),
        )
