"""Fixed v1 suites and v26 task-family exposure."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .schema import HardwareClass

PARTITIONS = Path(__file__).resolve().parents[1] / "artifacts/v3_official_pro_sft_v26/partitions.jsonl"
# Mirror export_official.FIXED_VAL_FAMILIES_V1 without importing training dependencies.
FIXED_VAL_FAMILIES_V1 = frozenset(
    {
        "libero_spatial_t5",
        "libero_object_t0",
        "libero_object_t1",
        "libero_goal_t8",
        "libero_10_t6",
    }
)
TAGS = ("seen", "unseen_frozen", "seen_sparse", "unseen_excluded")
_V26 = {
    "libero_10": (21, 27, 2, 0, 15, 14, 0, 24, 23, 0),
    "libero_goal": (15, 12, 22, 35, 18, 27, 12, 12, 0, 25),
    "libero_spatial": (20, 20, 19, 19, 26, 0, 29, 20, 24, 23),
    "libero_object": (0, 0, 29, 31, 25, 34, 27, 31, 27, 31),
}


@lru_cache
def _counts(path):
    if not path.is_file():
        return {f"{s}_t{i}": n for s, counts in _V26.items() for i, n in enumerate(counts)}
    counts = Counter()
    with path.open() as stream:
        for row in map(json.loads, filter(str.strip, stream)):
            if row["split"] == "train":
                family = re.sub(
                    r"^(libero_(?:10|spatial|object|goal))_(?:lan|object|swap|task)(_t\d+)$",
                    r"\1\2",
                    row["task_id"],
                )
                counts[family] += 1
    return counts


def task_tag(task_id, partitions_path=None):
    if task_id in FIXED_VAL_FAMILIES_V1:
        return "unseen_frozen"
    count = _counts(Path(partitions_path or PARTITIONS)).get(task_id, 0)
    return "seen" if count >= 8 else "seen_sparse" if count else "unseen_excluded"


@dataclass(frozen=True)
class EpisodeSpec:
    suite: str
    task_id: int
    seed: int
    tag: str

    @property
    def family(self):
        return f"{self.suite}_t{self.task_id}"


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    version: str
    gate: str
    runner: str
    clock_mode: str
    hw_class: HardwareClass
    base_tasks: tuple[tuple[str, int], ...] = ()
    default_seeds: tuple[int, ...] = (0,)
    timeout_s: float = 90.0
    max_steps: int = 20
    repeats: int = 1


def _tasks(suite, ids):
    return tuple((suite, i) for i in ids)


_SMOKE = _tasks("libero_spatial", (0, 5)) + (("libero_object", 0), ("libero_goal", 8))
_CORE = (
    _tasks("libero_spatial", range(6))
    + _tasks("libero_object", (0, 1))
    + (("libero_goal", 8), ("libero_10", 6))
)
_SPECS = (
    *(
        SuiteSpec(name, "v1", "G0", "g0_offline", "offline", "throughput")
        for name in ("g0_frozen", "g0_diag")
    ),
    SuiteSpec("g1_smoke", "v1", "G1", "libero_pool", "eval_pause_idle", "throughput", _SMOKE, timeout_s=240),
    SuiteSpec("g1_core10", "v1", "G1", "libero_pool", "eval_pause_idle", "throughput", _CORE, (0, 1, 2), 240),
    *(
        SuiteSpec(name, "v1", "G2", "libero_serial", "wallclock_realtime", "realtime_exclusive", tasks)
        for name, tasks in (
            ("g2_core10", _CORE),
            ("libero_10_full", _tasks("libero_10", range(10))),
            ("libero_spatial_10", _tasks("libero_spatial", range(10))),
        )
    ),
    SuiteSpec("g3_faults", "v1", "G3", "g3_faults", "wallclock_realtime", "realtime_exclusive"),
    *(
        SuiteSpec(
            name,
            "v1",
            "3W",
            runner,
            "eval_pause_idle",
            "realtime_exclusive",
            timeout_s=180 if runner == "staged_3w" else 120,
            repeats=3,
        )
        for name, runner in (("3w_staged", "staged_3w"), ("3w_single_arm", "fr3_single_arm"))
    ),
)
SUITES = {s.name: s for s in _SPECS}


def get_suite(name):
    return SUITES[name]


def list_suites():
    return list(_SPECS)


def expand_episodes(suite_spec, seeds=None):
    spec = get_suite(suite_spec) if isinstance(suite_spec, str) else suite_spec
    seeds = spec.default_seeds if seeds is None else tuple(seeds)
    return [
        EpisodeSpec(s, i, seed, task_tag(f"{s}_t{i}"))
        for s, i in spec.base_tasks
        for seed in seeds
        for _ in range(spec.repeats)
    ]


def stratified_summary(records):
    from .compare import wilson_ci

    rows = [r if isinstance(r, dict) else r.to_dict() for r in records]

    def stats(group):
        n = len(group)
        k = sum(bool(r["success"]) for r in group)
        return dict(n=n, successes=k, success_rate=k / n if n else None, wilson_ci=wilson_ci(k, n))

    return dict(
        overall=stats(rows),
        by_tag={
            tag: stats([r for r in rows if (r.get("tag") or task_tag(r["task_id"])) == tag]) for tag in TAGS
        },
    )
