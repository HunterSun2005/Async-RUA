"""Priority-ordered failure attribution from result and optional trace evidence."""

import re
from collections import Counter
from pathlib import Path

from .store import read_jsonl
from .timeline_view import read_events, is_flush

_READONLY = {"keep", "keep_going", "look", "wait", "probe", "done", "replan"}


def _subgoal_met(name, payload):
    """Require a manipulation outcome beyond resuming arm motion."""
    if name == "grasp":
        return payload.get("holding") is True
    if name in ("release", "place", "place_on"):
        return payload.get("holding") is not True
    return name in ("insert", "compliant_insert", "push_pull")


def resolve_record(row, records_dir=None):
    path = row.get("record_path")
    if records_dir:
        directory = Path(records_dir)
        if path and (directory / Path(path).name).is_file():
            return directory / Path(path).name
        if row.get("task_id"):
            matches = list(directory.glob(f"{row['task_id']}_*.jsonl"))
            if len(matches) == 1:
                return matches[0]
    if path and Path(path).is_file():
        return Path(path)
    return None


class FailureTaxonomy:
    causes = (
        "infra_error",
        "l3_estop",
        "sam3_seed_miss",
        "parse_invalid",
        "dispatch_rejected_loop",
        "l2_collision_unrecovered",
        "premature_done",
        "grasp_miss_or_slip",
        "ref_ambiguous_drift",
        "placement_or_insert_offset",
        "horizon_or_timeout",
        "unknown_residual",
    )

    @classmethod
    def classify(cls, episode_dict, timeline_events=()):
        row = episode_dict
        details = row.get("details") or {}
        data = {**(details.get("details") or {}), **details, **(row.get("safety") or {}), **row}
        timeline_events = list(timeline_events)
        counts = Counter()
        turns = attempts = recovered = subgoals = 0
        pending = pending_subgoal = grasp = placed = missed = early = False
        recovery_epoch = None
        failed_binds = set()
        last_bind = {}
        # Prefer the execution event with holding evidence over its lifecycle mirror.
        settled_ids = {
            e["payload"]["seg_id"] for e in timeline_events
            if e.get("event_type") == "settled" and (e.get("payload") or {}).get("seg_id")
        }
        scene = data.get("s2_scene")
        target = data.get("target_label") or data.get("target")
        missing = bool(data.get("missing_target"))
        seeded = data.get("seeded")
        exit_reason = data.get("exit_reason")
        goal = data.get("goal_details") or {}

        def observe(kind, p, *, paired=False):
            signals = {
                kind,
                str(p.get("error", "")),
                str(p.get("reason", "")),
                str(p.get("exit_reason", "")),
                str(p.get("level", "")),
            }
            for key in (
                "exception",
                "hal_error",
                "parse_error",
                "retry_budget_exceeded",
                "grasp_failed",
                "commit_need_holding",
                "target_moving",
                "ref_ambiguous",
                "done_guard_rejected",
            ):
                if p.get(key):
                    signals.add(key)
            signals = {signal.split(":")[0] for signal in signals}
            if paired:
                signals.discard("ref_ambiguous")
            counts.update(signals)
            if any(s.startswith("dispatch_rejected") for s in signals):
                counts["reject"] += 1
            if re.search(
                r"(?i)http(?:/\d\.\d)?[\s:_-]*5\d\d",
                str(p.get("error", "")) + " " + str(p.get("reason", "")) + " " + " ".join(signals),
            ) or any(
                str(p.get(k, "")).startswith("5") and len(str(p[k])) == 3
                for k in ("status", "status_code", "http_status")
            ):
                counts["http5"] += 1
            return "ref_ambiguous" in signals

        early = observe("", data)
        if not timeline_events:
            for reason in data.get("flush_reasons") or []:
                observe("", {"reason": reason})
        for event in timeline_events:
            kind = event.get("event_type", "")
            p = event.get("payload") or {}
            epoch = p.get("epoch_id", p.get("epoch", event.get("epoch_id", event.get("epoch"))))
            seg_id = p.get("seg_id", event.get("seg_id"))
            paired = False
            if str(p.get("reason", "")).split(":")[0] == "ref_ambiguous":
                if kind == "bind_failed" and seg_id is not None:
                    last_bind[epoch] = seg_id
                    failed_binds.add((epoch, seg_id))
                elif is_flush(event) and p.get("level") == "L0_REPLAN":
                    # FlushEvent records the new epoch and often omits seg_id.
                    old = p.get("old_epoch", epoch)
                    key = (old, seg_id if seg_id is not None else last_bind.get(old))
                    paired = key in failed_binds
                    failed_binds.discard(key)
            if kind == "started" and event.get("stream") == "inference":
                turns += 1
            if observe(kind, p, paired=paired) and p.get("turn_idx", turns) <= 2:
                early = True
            if kind == "episode_end":
                exit_reason = exit_reason or p.get("exit_reason")
                goal = goal or p.get("goal_details", {})
            scene = p.get("s2_scene", scene)
            target = p.get("target_label") or target
            missing |= bool(p.get("missing_target"))
            seeded = p.get("seeded", seeded)
            if is_flush(event) and str(p.get("level", "")).startswith("L2"):
                attempts += 1
                pending = pending_subgoal = True
                recovery_epoch = p.get("new_epoch", epoch)
            name = p.get("name", p.get("primitive"))
            state = p.get("state", p.get("outcome"))
            if kind == "seg_lifecycle" and name == "grasp" and state == "failed":
                missed = True
            if kind == "settled" or (kind == "seg_lifecycle" and state == "done" and seg_id not in settled_ids):
                ok = state not in ("failed", "purged") and p.get("success", True)
                current = recovery_epoch is None or epoch is None or epoch >= recovery_epoch
                if ok and current and p.get("tier") != "T0_READONLY" and name not in _READONLY:
                    if pending:
                        recovered += 1
                        pending = False
                    if pending_subgoal and _subgoal_met(name, p):
                        subgoals += 1
                        pending_subgoal = False
                if name == "grasp":
                    missed |= not ok or p.get("holding") is False
                    grasp |= ok and p.get("holding") is not False
                if name in ("place", "release", "insert") and grasp and ok:
                    placed = True
        if data.get("l2_attempts"):
            attempts = data["l2_attempts"]
            recovered = data.get("l2_recovered", recovered)
        recovery = dict(
            l2_attempts=attempts,
            l2_recovered=recovered,
            l2_actuation_resumed=data.get("l2_actuation_resumed", recovered),
            l2_subgoal_recovered=data.get("l2_subgoal_recovered", min(subgoals, recovered)),
        )
        if data.get("success"):
            return dict(primary=None, secondary=[], **recovery)
        # Historical recordings have no scene snapshot. Absence alone is not evidence of a miss.
        if scene is not None:
            missing |= not scene or bool(target and str(target).lower() not in str(scene).lower())
        timeout = (
            goal.get("over")
            or exit_reason == "timeout"
            or (data.get("max_steps") and data.get("steps", 0) >= data["max_steps"])
        )
        rules = (
            counts["exception"] or counts["hal_error"] or counts["http5"] or exit_reason == "infra_error",
            counts["L3_HARD_ESTOP"] or exit_reason == "estop_latched",
            seeded is False or (early and missing),
            counts["parse_error"] or counts["invalid_plan"],
            counts["reject"] >= 2,
            attempts > 0 and (recovered < attempts or counts["retry_budget_exceeded"]),
            exit_reason in ("done_settled", "done"),
            missed or counts["grasp_failed"] or counts["commit_need_holding"],
            counts["ref_ambiguous"] >= 2 or counts["target_moving"] >= 2,
            placed,
            timeout,
            True,
        )
        primary = next(name for name, hit in zip(cls.causes, rules) if hit)
        secondary = (
            ["done_while_holding"] if primary == "premature_done" and counts["done_guard_rejected"] else []
        )
        return dict(primary=primary, secondary=secondary, **recovery)


def attribute_episode(row, timeline_path=None):
    if not isinstance(row, dict):
        row = row.to_dict()
    path = timeline_path or resolve_record(row)
    events = read_events(path) if path and Path(path).is_file() else []
    return dict(
        episode_id=row.get("episode_id"),
        task_id=row.get("task_id"),
        seed=row.get("seed", 0),
        attempt=row.get("attempt", 0),
        **FailureTaxonomy.classify(row, events),
    )


def attribute_run(results, records_dir=None):
    if isinstance(results, (str, Path)):
        path = Path(results)
        if path.suffix == ".json":
            import json

            results = json.loads(path.read_text(encoding="utf8"))
        else:
            results = read_jsonl(path)
    if isinstance(results, dict):
        results = results.get("results", [results])
    episodes = []
    for row in results:
        if not isinstance(row, dict):
            row = row.to_dict()
        episodes.append(attribute_episode(row, resolve_record(row, records_dir)))
    counts = Counter(r["primary"] for r in episodes if r["primary"])
    return dict(
        episodes=episodes, histogram=dict(sorted(counts.items(), key=lambda pair: (-pair[1], pair[0])))
    )
