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
from async_rua.contracts.types_v3 import PlanSegment, RefSpec
from async_rua.scheduler.action_line_parser import ActionLineParseError, parse_action_lines
from async_rua.scheduler.streaming_engine import BindingError, LateBinder
from async_rua.tools import EVAL_SUITES, estimate_tokens, read_jsonl, scene_objects, task_identity

G0_LIMITS = {"parse_valid_rate": (">=", .995), "output_tokens_p50": ("<=", 35),
             "first_primitive_acc": (">=", .92), "ref_acc": (">=", .95),
             "geom_err_median_cm": ("<=", 1.), "geom_err_p90_cm": ("<=", 2.5),
             "keep_append_f1": (">=", .85), "py_escape_rate": ("<=", .05)}

G0_LIMITS_V26 = {
    "parse_valid_rate": (">=", 0.995),
    "output_tokens_p50": ("<=", 38),
    "first_primitive_acc": (">=", 0.90),
    "ref_obj_acc": (">=", 0.90),
    "ref_acc": (">=", 0.82),
    "done_f1": (">=", 0.90),
    "geom_bound_coverage": (">=", 0.90),
    "sentinel_rate": ("<=", 0.12),
    "geom_err_bound_contact_median_cm": ("<=", 1.5),
    "geom_err_bound_p90_cm": ("<=", 4.5),
    "py_escape_rate": ("<=", 0.02),
}

_DEFAULT_DZ = {"approach": 80, "carry": 100, "place": 10, "lift": 120}
_G0_PROFILES = ("legacy", "v26", "v27_strict")
_PIXEL_TOLERANCE = 5
_CAMERA_RIMS = ("rim_front", "rim_back", "rim_left", "rim_right")
_CARDINAL_RIMS = ("rim_north", "rim_south", "rim_east", "rim_west")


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
    checks = {k: metrics[k] is not None and math.isfinite(metrics[k])
              and (metrics[k] >= v if op == ">=" else metrics[k] <= v)
              for k, (op, v) in thresholds.items()}
    return dict(gate=gate, passed=all(checks.values()), metrics=metrics, checks=checks)


def _p90(values):
    return sorted(values)[math.ceil(.9*len(values))-1]


def _identity(ref, *, rim_equiv=False):
    if ref is None:
        return None
    if ref.kind in ("anchor", "offset"):
        anchor = "rim" if rim_equiv and ref.anchor.startswith("rim_") else ref.anchor
        return ref.obj_id, anchor
    return "absolute" if ref.kind == "absolute" else ref


def _position(action, row):
    """Resolve terminal XYZ in mm, or relative offsets for equal symbolic references."""
    ref, args = action.ref, action.args
    if ref is None:
        point = [0., 0., 0.]
    elif ref.kind == "absolute":
        point = list(ref.xyz_mm)
    elif ref.kind == "here" and row.get("eef_pose") is not None:
        point = [1000*x for x in row["eef_pose"][:3]]
    elif row.get("objects") or row.get("scene_objects") or row.get("geometry"):
        binder = LateBinder(scene_objects(row), geometry=row.get("geometry"), clock_ns=lambda: 0)
        seg = PlanSegment("s", "p", 1, 0, "move", "T1_BLENDABLE", ref)
        state = MockRobotHAL().get_state()
        if row.get("eef_pose") is not None:
            state = replace(state, eef_pose=row["eef_pose"])
        point = [1000*x for x in binder.bind(seg, state).xyz_m]
    else:
        point = list(ref.offset_mm)
    point[2] += args.get("dz", _DEFAULT_DZ.get(action.name, 0))
    point[2] -= args.get("depth", 0)
    return [x+d for x, d in zip(point, args.get("off", args.get("dxyz", (0, 0, 0))))]


def _relative_error(a, b, row):
    # Missing predictions must count in the tail, not disappear from the denominator.
    if b is None or (a.ref is not None) != (b.ref is not None):
        return 1e6
    if not any(row.get(key) for key in ("objects", "scene_objects", "geometry")):
        if _identity(a.ref) != _identity(b.ref) or (a.ref and b.ref and a.ref.frame != b.ref.frame):
            return 1e6
    try:
        return math.dist(_position(a, row), _position(b, row)) / 10
    except BindingError:
        return 1e6 if a.ref != b.ref else _relative_error(a, b, {})


def _geometry_pair(a, b, row, *, strict=False):
    """Return the scoring error and the bound-only error from one binding pass."""
    if b and any(row.get(k) is not None for k in ("objects", "scene_objects", "geometry", "eef_pose", "pixel_hits")):
        left, right = (_bound_position(action, row, strict=strict) for action in (a, b))
        if left is not None and right is not None:
            error = 100 * math.dist(left, right)
            if math.isfinite(error):
                return error, error
        if a.name == "lift" and b.name != "lift" and not b.ref:
            return 1e6, None
    return _relative_error(a, b, row), None


def _geom_error(a, b, row):
    return _geometry_pair(a, b, row)[0]


def _f1(pairs):
    scores = []
    for label in {a for a, _ in pairs} | {b for _, b in pairs if b is not None}:
        tp = sum(a == b == label for a, b in pairs)
        scores.append(2*tp / sum(int(a == label)+int(b == label) for a, b in pairs))
    return statistics.mean(scores)


def _camera(cam):
    return "agentview" if cam == "agent" else cam


def _pixel_hit(ref, hits, *, strict=False):
    """Use a cached back-projection from the same camera, preferring an exact pixel."""
    cam = _camera(ref.cam)
    hit = hits.get(f"{ref.cam}:{ref.u}:{ref.v}")
    if hit is None:
        nearest = math.inf
        for key, value in hits.items():
            parts = key.split(":")
            if len(parts) != 3 or _camera(parts[0]) != cam:
                continue
            try:
                distance = math.hypot(int(parts[1])-ref.u, int(parts[2])-ref.v)
            except ValueError:
                continue
            if distance < nearest:
                nearest, hit = distance, value
        if strict and nearest > _PIXEL_TOLERANCE:
            return None
    if isinstance(hit, dict):
        return hit.get("bp_xyz", hit.get("xyz_m"))
    return hit


def _bound_position(action, row, *, strict=False):
    """Resolve a comparable endpoint in metres only when its geometry is available."""
    if not action:
        return None
    ref = RefSpec("here") if action.name == "lift" else action.ref
    if not ref or (ref.kind == "here" and row.get("eef_pose") is None):
        return None
    state = replace(MockRobotHAL().get_state(), is_holding_object=bool(row.get("holding", False)))
    if row.get("eef_pose") is not None:
        state = replace(state, eef_pose=row["eef_pose"])
    geometry = row.get("geometry")
    if ref.kind == "pixel":
        hit = _pixel_hit(ref, row.get("pixel_hits") or {}, strict=strict)
        if hit is None:
            return None
        geometry = {"hit": hit}
        ref = RefSpec("geom", geom_id="hit")
    objects = scene_objects(row)
    # Explicit sides bind by name. For camera-only scenes, resolve a generic
    # rim from actual camera anchors without assuming a camera-to-world rotation.
    if ref.anchor in ("rim", "rim_nearest"):
        for obj in objects:
            if ref.obj_id in (obj.short_id, obj.obj_id) and not any(k in obj.anchors for k in _CARDINAL_RIMS):
                sides = [k for k in _CAMERA_RIMS if k in obj.anchors]
                if sides:
                    nearest = min(sides, key=lambda k: math.dist(obj.anchors[k], state.eef_pose[:3]))
                    ref = replace(ref, anchor=nearest)
                break
    binder = LateBinder(objects, geometry=geometry, frame_sizes=row.get("frame_sizes"),
                        clock_ns=lambda: 0, place_frame=row.get("place_frame", "obj"))
    # Historical endpoints predate the runtime container clearance adjustment.
    if not strict and hasattr(binder, "enable_container_clearance_guard"):
        binder.enable_container_clearance_guard = False
    if row.get("held_delta_xy") is not None:
        binder.held_delta_xy = tuple(float(v) for v in row["held_delta_xy"])
    seg = PlanSegment("s", "g0", 1, 0, action.name, "T1_BLENDABLE", ref, action.args)
    seg.requirements.min_id_conf = .30
    try:
        target = binder.bind(seg, state)
    except BindingError:
        return None
    if target is None:
        return None
    # LateBinder has already applied move's off and the held-object compensation.
    point = list(target.xyz_m)
    dz = action.args.get("dz", _DEFAULT_DZ.get(action.name, 0))
    point[2] += (dz-action.args.get("depth", 0))/1000
    endpoint = tuple(x+d/1000 for x, d in zip(point, action.args.get("dxyz", (0, 0, 0))))
    return endpoint if all(map(math.isfinite, endpoint)) else None


def evaluate_g0(source, *, tokenizer=None, profile="legacy"):
    """Report comparable gate scores plus same-camera pixel and label diagnostics.

    The strict profile scores directional references exactly and limits cached
    pixel reuse to five pixels. Its checks use the v26 thresholds for comparison.
    """
    if profile not in _G0_PROFILES:
        raise ValueError(f"expected one of {_G0_PROFILES}")
    valid = correct = references = matched = escapes = primitives = estimates = 0
    rim_matched = nontrivial = nontrivial_correct = 0
    ref_obj_total = ref_obj_correct = 0
    pixel_distances = []
    unique, duplicate = [], []
    done_pairs = []
    bound_errors, bound_contact, bound_hover = [], [], []
    contact_errors, hover_errors = [], []
    tokens, errors, decisions = [], [], []
    for row in _rows(source):
        if row.get("split") == "train":
            raise ValueError("G0 requires held-out data")
        truth = parse_action_lines(row["ground_truth"])
        prediction = row.get("prediction") or ""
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
        first_correct = bool(predicted and predicted[0].name == truth[0].name)
        correct += first_correct
        if truth[0].name not in ("keep", "wait", "look"):
            nontrivial += 1
            nontrivial_correct += first_correct
        decisions.append((truth[0].name == "keep", predicted[0].name == "keep" if predicted else None))
        done_pairs.append((any(a.name == "done" for a in truth),
                           any(a.name == "done" for a in predicted)))
        escapes += sum(a.name == "py" for a in predicted)
        primitives += len(predicted)
        labels = {}
        counts = Counter()
        objects = scene_objects(row) if row.get("objects") or row.get("scene_objects") else []
        for obj in objects:
            label = (obj.label or "").strip().casefold()
            if label:
                labels[obj.short_id] = labels[obj.obj_id] = label
                counts[label] += 1
        for j, expected in enumerate(truth):
            actual = predicted[j] if j < len(predicted) else None
            if expected.ref:
                references += 1
                matched += bool(actual and _identity(expected.ref) == _identity(actual.ref))
                rim_matched += bool(actual and _identity(expected.ref, rim_equiv=True)
                                    == _identity(actual.ref, rim_equiv=True))
                if expected.ref.obj_id:
                    ref_obj_total += 1
                    hit = bool(actual and actual.ref and actual.ref.obj_id == expected.ref.obj_id)
                    ref_obj_correct += hit
                    label = labels.get(expected.ref.obj_id)
                    if label:
                        (duplicate if counts[label] > 1 else unique).append(hit)
                elif (expected.ref.kind == "pixel" and actual and actual.ref and actual.ref.kind == "pixel"
                      and _camera(expected.ref.cam) == _camera(actual.ref.cam)):
                    pixel_distances.append(math.hypot(expected.ref.u - actual.ref.u, expected.ref.v - actual.ref.v))
            if expected.ref or expected.name == "lift":
                err, bound = _geometry_pair(expected, actual, row, strict=profile == "v27_strict")
                errors.append(err)
                if bound is not None:
                    bound_errors.append(bound)
                if expected.name in ("grasp", "place", "insert", "push_pull", "arc"):
                    contact_errors.append(err)
                    if bound is not None:
                        bound_contact.append(bound)
                elif expected.name in ("approach", "lift", "carry", "move"):
                    hover_errors.append(err)
                    if bound is not None:
                        bound_hover.append(bound)
    n = len(tokens)
    if not n:
        raise ValueError("no held-out predictions")
    done_tp = sum(a and b for a, b in done_pairs)
    done_f1 = 2 * done_tp / max(sum(a for a, _ in done_pairs) + sum(b for _, b in done_pairs), 1)
    finite = [e for e in errors if e < 1e5]
    strict_acc, rim_acc = matched/max(1, references), rim_matched/max(1, references)
    metrics = dict(parse_valid_rate=valid/n, output_tokens_p50=statistics.median(tokens),
                   first_primitive_acc=correct/n, first_primitive_acc_nontrivial=nontrivial_correct/max(1, nontrivial),
                   ref_acc=rim_acc if profile == "v26" else strict_acc,
                   ref_acc_strict=strict_acc, ref_acc_rim_equiv=rim_acc,
                   geom_err_median_cm=statistics.median(errors) if errors else 1e6,
                   geom_err_p90_cm=_p90(errors) if errors else 1e6, keep_append_f1=_f1(decisions),
                   py_escape_rate=escapes/max(primitives, 1),
                   ref_obj_acc=ref_obj_correct/ref_obj_total if ref_obj_total else 0.,
                   done_f1=done_f1,
                   geom_err_contact_median_cm=statistics.median(contact_errors) if contact_errors else None,
                   geom_err_hover_median_cm=statistics.median(hover_errors) if hover_errors else None,
                   sentinel_rate=sum(e >= 1e5 for e in errors)/max(1, len(errors)),
                   geom_err_finite_median_cm=statistics.median(finite) if finite else None,
                   geom_err_finite_p90_cm=_p90(finite) if finite else None,
                   geom_err_bound_median_cm=statistics.median(bound_errors) if bound_errors else None,
                   geom_err_bound_p90_cm=_p90(bound_errors) if bound_errors else None,
                   geom_err_bound_contact_median_cm=statistics.median(bound_contact) if bound_contact else None,
                   geom_err_bound_contact_p90_cm=_p90(bound_contact) if bound_contact else None,
                   geom_err_bound_hover_median_cm=statistics.median(bound_hover) if bound_hover else None,
                   geom_bound_pairs=len(bound_errors), geom_target_pairs=len(errors),
                   geom_bound_coverage=len(bound_errors)/max(1, len(errors)))
    diagnostics = dict(
        pixel_dist_px_p50=statistics.median(pixel_distances) if pixel_distances else None,
        pixel_dist_px_p90=_p90(pixel_distances) if pixel_distances else None,
        pixel_exact_hit_rate=statistics.mean(d <= _PIXEL_TOLERANCE for d in pixel_distances)
        if pixel_distances else None,
        pixel_pairs=len(pixel_distances),
        ref_obj_acc_unique=statistics.mean(unique) if unique else None,
        ref_obj_acc_duplicate=statistics.mean(duplicate) if duplicate else None,
        done_support_pos=sum(a for a, _ in done_pairs),
        keep_support_pos=sum(a for a, _ in decisions),
    )
    metrics.update(diagnostics)
    limits = G0_LIMITS if profile == "legacy" else G0_LIMITS_V26
    return dict(**_gate("G0", metrics, limits), turns=n, estimated_token_counts=estimates,
                v27_strict=diagnostics)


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
        details = row.get("details") or {}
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


def _overlap(details):
    def number(d, key, low=0., high=math.inf):
        value = d.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"invalid realtime telemetry: {key}")
        return value

    # Preserve the historical ratio of totals, including negative idle-gap estimates.
    if all("consumed_infer_wall_s" in d and "idle_gap_s" in d and d.get("overlap_v2") is None
           and d.get("overlapped_infer_s") is None for d in details):
        total = sum(number(d, "consumed_infer_wall_s") for d in details)
        idle = sum(number(d, "idle_gap_s") for d in details)
        return 1-idle/total if total else 0.

    fractions, spans = [], []
    for d in details:
        ratio = number(d, "overlap_v2", high=1.) if d.get("overlap_v2") is not None else None
        if d.get("consumed_infer_span_s") is not None and (ratio is not None or d.get("overlapped_infer_s") is not None):
            span = number(d, "consumed_infer_span_s")
            covered = (number(d, "overlapped_infer_s", high=span)
                       if d.get("overlapped_infer_s") is not None else ratio*span)
            spans.append((covered, span))
            ratio = covered/span if span else 0.
        elif ratio is None and "overlap" in d:
            ratio = number(d, "overlap", low=-math.inf, high=1.)
        elif ratio is None:
            wall = number(d, "consumed_infer_wall_s")
            idle = number(d, "idle_gap_s")
            ratio = 1-idle/wall if wall else 0.
        fractions.append(ratio)
    if len(spans) == len(details):
        total = sum(span for _, span in spans)
        return sum(covered for covered, _ in spans)/total if total else 0.
    # Ratio-only historical records have no duration for weighting a mixed batch.
    return statistics.mean(fractions)


def evaluate_g2(results):
    rows = _rollouts(results, "wallclock_realtime")
    details = [r["details"] for r in rows]
    overlap = _overlap(details)
    times = [d.get("policy_ttfa_s", d.get("ttfa_s")) for d in details]
    ttfa = [float(t) if t is not None else 1e6 for t in times]
    if not all(math.isfinite(t) and t >= 0 for t in ttfa):
        raise ValueError("invalid realtime telemetry")
    report = _gate("G2", dict(success=statistics.mean(r["success"] for r in rows),
                              overlap=overlap, ttfa_p90_s=_p90(ttfa)),
                   {"success": (">=", .75), "overlap": (">=", .65), "ttfa_p90_s": ("<=", 1.3)})
    report["ttfa_source"] = "policy" if all("policy_ttfa_s" in d for d in details) else "legacy_e2e"
    return report


def evaluate_g3(results, *, require_l2_faults: bool = True):
    counters = dict.fromkeys(("l2_attempts", "l2_recovered", "stale_commands", "ghosts", "l3_false_triggers"), 0)
    for row in _rollouts(results):
        d = row.get("details") or {}
        for key in counters:
            if type(d.get(key)) is not int or d[key] < 0:
                raise ValueError(f"missing or invalid safety telemetry: {key}")
            counters[key] += d[key]
        if d["l2_recovered"] > d["l2_attempts"]:
            raise ValueError("too many recoveries")
    attempts = counters["l2_attempts"]
    counters["l2_recovery"] = 1. if not attempts and not require_l2_faults else counters["l2_recovered"]/max(attempts, 1)
    return _gate("G3", counters, {"l2_recovery": (">=", .8), "stale_commands": ("<=", 0),
                                   "ghosts": ("<=", 0), "l3_false_triggers": ("<=", 0)})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gate", choices=["audit", "g0", "g1", "g2", "g3"])
    p.add_argument("--input", required=True)
    p.add_argument("--train")
    p.add_argument("--teacher", help="teacher TaskEvalResult JSONL")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--profile", choices=_G0_PROFILES, default="legacy")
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
        report = evaluate_g0(args.input, tokenizer=tokenizer, profile=args.profile)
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
