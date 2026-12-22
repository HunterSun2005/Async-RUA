"""Score offline Action-Line predictions, audit splits and evaluate G1-G3 rollouts.

G0 JSONL is one turn per row: ground_truth, prediction, output_tokens (or
--tokenizer), optional objects/geometry. G1-G3 consume TaskEvalResult.to_dict().
G3 additionally requires details.l2_attempts, l2_recovered, stale_commands,
ghosts and l3_false_triggers from the fault-injection evaluator.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path

from async_rua.contracts.mocks import MockRobotHAL
from async_rua.contracts.types import TaskEvalResult
from async_rua.contracts.types_v3 import PlanSegment
from async_rua.scheduler.action_line_parser import ActionLineParseError, parse_action_lines
from async_rua.scheduler.streaming_engine import BindingError, LateBinder
from async_rua.tools import EVAL_SUITES, estimate_tokens, read_jsonl, scene_objects, task_identity

G0_LIMITS = {"parse_valid_rate": (">=", .995), "output_tokens_p50": ("<=", 35),
             "first_primitive_acc": (">=", .92), "ref_acc": (">=", .95),
             "geom_err_median_cm": ("<=", 1.), "geom_err_p90_cm": ("<=", 2.5),
             "keep_append_f1": (">=", .85), "py_escape_rate": ("<=", .05)}


def _rows(source):
    return read_jsonl(source) if isinstance(source, (str, Path)) else iter(source)


def audit_train_eval_leakage(train, evaluation):
    def identities(source, training):
        hashes, tasks = set(), set()
        for row in _rows(source):
            if training and (row.get("split", "train") != "train" or row["suite"].lower() in EVAL_SUITES):
                raise ValueError("held-out data in training input")
            if not training and row.get("split") == "train":
                raise ValueError("training data in evaluation input")
            digest = row["init_state_sha256"].lower()
            if not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError("invalid init state digest")
            hashes.add(digest)
            tasks.add(task_identity(row))
        if not hashes:
            raise ValueError("empty leakage audit input")
        return hashes, tasks

    h1, t1 = identities(train, True)
    h2, t2 = identities(evaluation, False)
    return dict(passed=not (h1 & h2 or t1 & t2), overlapping_hashes=sorted(h1 & h2),
                overlapping_tasks=sorted(t1 & t2))


def _gate(gate, metrics, thresholds):
    checks = {k: math.isfinite(metrics[k]) and (metrics[k] >= v if op == ">=" else metrics[k] <= v)
              for k, (op, v) in thresholds.items()}
    return dict(gate=gate, passed=all(checks.values()), metrics=metrics, checks=checks)


def _p90(values):
    return sorted(values)[math.ceil(.9*len(values))-1]


def _identity(ref):
    if ref is None:
        return None
    if ref.kind in ("anchor", "offset"):
        return ref.obj_id, ref.anchor
    return "absolute" if ref.kind == "absolute" else ref


def _position(action, row):
    """Resolve terminal XYZ in mm, or relative offsets for equal symbolic references."""
    ref, args = action.ref, action.args
    if ref is None:
        point = [0., 0., 0.]
    elif ref.kind == "absolute":
        point = list(ref.xyz_mm)
    elif ref.kind == "here" and "eef_pose" in row:
        point = [1000*x for x in row["eef_pose"][:3]]
    elif row.get("objects") or row.get("scene_objects") or row.get("geometry"):
        binder = LateBinder(scene_objects(row), geometry=row.get("geometry"), clock_ns=lambda: 0)
        seg = PlanSegment("s", "p", 1, 0, "move", "T1_BLENDABLE", ref)
        state = MockRobotHAL().get_state()
        if "eef_pose" in row:
            state = replace(state, eef_pose=row["eef_pose"])
        point = [1000*x for x in binder.bind(seg, state).xyz_m]
    else:
        point = list(ref.offset_mm)
    point[2] += args.get("dz", {"approach": 80, "carry": 100, "place": 10, "lift": 120}.get(action.name, 0))
    point[2] -= args.get("depth", 0)
    return [x+d for x, d in zip(point, args.get("off", args.get("dxyz", (0, 0, 0))))]


def _geom_error(a, b, row):
    # Missing predictions must count in the tail, not disappear from the denominator.
    if b is None or (a.ref is not None) != (b.ref is not None):
        return 1e6
    if not any(row.get(key) for key in ("objects", "scene_objects", "geometry")):
        if _identity(a.ref) != _identity(b.ref) or (a.ref and b.ref and a.ref.frame != b.ref.frame):
            return 1e6
    try:
        return math.dist(_position(a, row), _position(b, row)) / 10
    except BindingError:
        return 1e6 if a.ref != b.ref else _geom_error(a, b, {})


def _f1(pairs):
    scores = []
    for label in {a for a, _ in pairs} | {b for _, b in pairs if b is not None}:
        tp = sum(a == b == label for a, b in pairs)
        scores.append(2*tp / sum(int(a == label)+int(b == label) for a, b in pairs))
    return statistics.mean(scores)


def _bound_position(action, row):
    """Resolve a comparable endpoint in metres only when its geometry is available."""
    if not action:
        return None
    state = MockRobotHAL().get_state()
    if "eef_pose" in row:
        state = replace(state, eef_pose=row["eef_pose"])
    if action.name == "lift":
        if "eef_pose" not in row:
            return None
        return (*state.eef_pose[:2], state.eef_pose[2]+action.args.get("dz", 120)/1000)
    ref = action.ref
    if not ref or (ref.kind == "here" and "eef_pose" not in row):
        return None
    binder = LateBinder(scene_objects(row), geometry=row.get("geometry"), clock_ns=lambda: 0)
    seg = PlanSegment("s", "g0", 1, 0, "move", "T1_BLENDABLE", ref, action.args)
    seg.requirements.min_id_conf = .30
    try:
        point = list(binder.bind(seg, state).xyz_m)
    except BindingError:
        return None
    dz = action.args.get("dz", {"approach": 80, "carry": 100, "place": 10}.get(action.name, 0))
    point[2] += (dz-action.args.get("depth", 0))/1000
    return tuple(x+d/1000 for x, d in zip(point, action.args.get("dxyz", (0, 0, 0))))


def evaluate_g0(source, *, tokenizer=None):
    valid = correct = references = matched = escapes = primitives = estimates = 0
    ref_obj_total = ref_obj_correct = 0
    done_pairs = []
    bound_errors = []
    contact_errors, hover_errors = [], []
    tokens, errors, decisions = [], [], []
    for row in _rows(source):
        if row.get("split") == "train":
            raise ValueError("G0 requires held-out data")
        truth = parse_action_lines(row["ground_truth"])
        prediction = row["prediction"] or ""
        try:
            predicted = parse_action_lines(prediction)
            valid += 1
        except ActionLineParseError:
            predicted = []
        if tokenizer is not None:
            count = len(tokenizer.encode(prediction, add_special_tokens=False).ids)
        elif "output_tokens" in row:
            count = row["output_tokens"]
        else:
            estimates += 1
            count = estimate_tokens(prediction)
        if type(count) is not int or count < 0:
            raise ValueError("invalid completion token count")
        tokens.append(count)
        correct += bool(predicted and predicted[0].name == truth[0].name)
        decisions.append((truth[0].name == "keep", predicted[0].name == "keep" if predicted else None))
        done_pairs.append((any(a.name == "done" for a in truth),
                           any(a.name == "done" for a in predicted)))
        escapes += sum(a.name == "py" for a in predicted)
        primitives += len(predicted)
        for j, expected in enumerate(truth):
            actual = predicted[j] if j < len(predicted) else None
            if expected.ref:
                references += 1
                matched += bool(actual and _identity(expected.ref) == _identity(actual.ref))
                if expected.ref.obj_id:
                    ref_obj_total += 1
                    ref_obj_correct += bool(actual and actual.ref and actual.ref.obj_id == expected.ref.obj_id)
            if expected.ref or expected.name == "lift":
                err = _geom_error(expected, actual, row)
                errors.append(err)
                if expected.name in ("grasp", "place", "insert", "push_pull", "arc"):
                    contact_errors.append(err)
                elif expected.name in ("approach", "lift", "carry", "move"):
                    hover_errors.append(err)
                if any(k in row for k in ("objects", "scene_objects", "geometry", "eef_pose")):
                    a, b = _bound_position(expected, row), _bound_position(actual, row)
                    if a is not None and b is not None:
                        bound_errors.append(100*math.dist(a, b))
    n = len(tokens)
    if not n:
        raise ValueError("no held-out predictions")
    done_tp = sum(a and b for a, b in done_pairs)
    done_f1 = 2 * done_tp / max(sum(a for a, _ in done_pairs) + sum(b for _, b in done_pairs), 1)
    metrics = dict(parse_valid_rate=valid/n, output_tokens_p50=statistics.median(tokens),
                   first_primitive_acc=correct/n, ref_acc=matched/references if references else 0.,
                   geom_err_median_cm=statistics.median(errors) if errors else 1e6,
                   geom_err_p90_cm=_p90(errors) if errors else 1e6, keep_append_f1=_f1(decisions),
                   py_escape_rate=escapes/max(primitives, 1),
                   ref_obj_acc=ref_obj_correct/ref_obj_total if ref_obj_total else 0.,
                   done_f1=done_f1,
                   geom_err_contact_median_cm=statistics.median(contact_errors) if contact_errors else None,
                   geom_err_hover_median_cm=statistics.median(hover_errors) if hover_errors else None,
                   geom_err_bound_p90_cm=_p90(bound_errors) if bound_errors else None,
                   geom_bound_pairs=len(bound_errors))
    return dict(**_gate("G0", metrics, G0_LIMITS), turns=n, estimated_token_counts=estimates)


def _rollouts(results, clock=None):
    # async_rua.runner prints a JSON array. Also accept streamed result JSONL.
    if isinstance(results, (str, Path)):
        with Path(results).open(encoding="utf-8") as stream:
            first = next((line.lstrip() for line in stream if line.strip()), "")
            if first.startswith("["):
                stream.seek(0)
                results = json.load(stream)
    rows = [r.to_dict() if isinstance(r, TaskEvalResult) else r for r in _rows(results)]
    if not rows:
        raise ValueError("no task results")
    for row in rows:
        details = row.get("details", {})
        mode = details.get("libero_clock_mode", details.get("clock_mode", row.get("clock_mode")))
        if mode is None and row.get("mode") in ("wallclock_realtime", "eval_pause_idle"):
            mode = row["mode"]
        if clock and mode and mode != clock:
            raise ValueError(f"expected {clock} results")
        if not isinstance(row["success"], bool):
            raise ValueError("expected boolean success")
    return rows


def evaluate_g1(results, teacher):
    rows = _rollouts(results, "eval_pause_idle")
    if isinstance(teacher, (int, float)):
        baseline = float(teacher)
    else:
        reference = _rollouts(teacher, "eval_pause_idle")

        def trials(records):
            return Counter((r["task_id"], r.get("seed", r.get("details", {}).get("seed"))) for r in records)

        if trials(rows) != trials(reference):
            raise ValueError("G1 requires matched teacher and student tasks and seeds")
        baseline = statistics.mean(r["success"] for r in reference)
    if not 0 <= baseline <= 1:
        raise ValueError("teacher success rate must be a fraction")
    return _gate("G1", dict(success=statistics.mean(r["success"] for r in rows), teacher_success=baseline),
                 {"success": (">=", round(baseline-.03, 12))})


def evaluate_g2(results):
    rows = _rollouts(results, "wallclock_realtime")
    details = [r["details"] for r in rows]
    if all("consumed_infer_wall_s" in d and "idle_gap_s" in d for d in details):
        if not all(math.isfinite(d[k]) and d[k] >= 0 for d in details
                   for k in ("consumed_infer_wall_s", "idle_gap_s")):
            raise ValueError("invalid realtime telemetry")
        total = sum(d["consumed_infer_wall_s"] for d in details)
        overlap = 1-sum(d["idle_gap_s"] for d in details)/total if total else 0.
    else:
        if not all(math.isfinite(d["overlap"]) and d["overlap"] <= 1 for d in details):
            raise ValueError("invalid realtime telemetry")
        overlap = statistics.mean(d["overlap"] for d in details)
    ttfa = [float(d["ttfa_s"]) if d.get("ttfa_s") is not None else 1e6 for d in details]
    if not all(math.isfinite(t) and t >= 0 for t in ttfa) or overlap > 1:
        raise ValueError("invalid realtime telemetry")
    return _gate("G2", dict(success=statistics.mean(r["success"] for r in rows),
                            overlap=overlap, ttfa_p90_s=_p90(ttfa)),
                 {"success": (">=", .75), "overlap": (">=", .65), "ttfa_p90_s": ("<=", 1.3)})


def evaluate_g3(results):
    counters = dict.fromkeys(("l2_attempts", "l2_recovered", "stale_commands", "ghosts", "l3_false_triggers"), 0)
    for row in _rollouts(results):
        d = row["details"]
        for key in counters:
            if type(d.get(key)) is not int or d[key] < 0:
                raise ValueError(f"missing or invalid safety telemetry: {key}")
            counters[key] += d[key]
        if d["l2_recovered"] > d["l2_attempts"]:
            raise ValueError("too many recoveries")
    counters["l2_recovery"] = counters["l2_recovered"]/max(counters["l2_attempts"], 1)
    return _gate("G3", counters, {"l2_recovery": (">=", .8), "stale_commands": ("<=", 0),
                                   "ghosts": ("<=", 0), "l3_false_triggers": ("<=", 0)})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gate", choices=["audit", "g0", "g1", "g2", "g3"])
    p.add_argument("--input", required=True)
    p.add_argument("--train")
    p.add_argument("--teacher", help="teacher TaskEvalResult JSONL")
    p.add_argument("--tokenizer", type=Path)
    args = p.parse_args(argv)
    if args.gate == "audit":
        if not args.train:
            p.error("audit requires --train")
        report = audit_train_eval_leakage(args.train, args.input)
    elif args.gate == "g0":
        tokenizer = None
        if args.tokenizer:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(args.tokenizer))
        report = evaluate_g0(args.input, tokenizer=tokenizer)
    elif args.gate == "g1":
        if not args.teacher:
            p.error("g1 requires --teacher")
        report = evaluate_g1(args.input, args.teacher)
    else:
        report = (evaluate_g2 if args.gate == "g2" else evaluate_g3)(args.input)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
