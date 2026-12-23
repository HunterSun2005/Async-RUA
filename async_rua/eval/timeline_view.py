"""Offline timeline inspection for v3.1 and sparse v2.5.1 recordings."""

import json
from collections import Counter
from pathlib import Path

from .store import read_jsonl


def read_events(path):
    path = Path(path)
    if path.suffix == ".json":
        obj = json.loads(path.read_text())
        events = obj if isinstance(obj, list) else obj["events"]
    else:
        events = read_jsonl(path)
    return sorted(events, key=lambda e: e.get("monotonic_ns", 0))


def is_flush(event):
    return event.get("event_type") in ("flush_triggered", "flush") or (
        event.get("stream") == "flush" and not event.get("event_type")
    )


def format_timeline_turns(timeline_path):
    events = read_events(timeline_path)
    scene = next((e["payload"]["s2_scene"] for e in events if "s2_scene" in e.get("payload", {})), None)
    lines = ["Initial S2 scene " + json.dumps(scene, ensure_ascii=False)]
    turns = {}
    for event in events:
        stream, kind, p = event["stream"], event["event_type"], event["payload"]
        if stream == "inference":
            request = p.get("request_id", p.get("plan_id"))
            if kind == "started":
                turns[request] = p.get("turn_idx", len(turns))
                lines.append(
                    f"turn_idx={turns[request]} vision_tier={p.get('vision_tier')} "
                    f"n_images={p.get('n_images')} delta_text={p.get('delta_text','')}"
                )
            elif kind in ("finished", "aborted"):
                tokens = {k: v for k, v in p.items() if k.endswith("tokens")}
                lines.append(
                    f"turn_idx={turns.get(request,'?')} {kind} raw_text={p.get('raw_text','')} "
                    f"latency_ms={p.get('latency_ms')} tokens={tokens}"
                )
        elif (
            is_flush(event)
            or stream == "execution"
            or kind in ("bind_failed", "done_guard_rejected", "seg_lifecycle")
        ):
            lines.append(f"{stream}/{kind} {json.dumps(p,ensure_ascii=False)}")
    return "\n".join(lines)


def _union(spans):
    merged = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if merged and merged[-1][1] >= a:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def compute_timeline_metrics(timeline_path):
    events = read_events(timeline_path)
    requests, active, finished = {}, {}, []
    excluded, motions = set(), []
    reasons = Counter()
    ready = first = None
    l2 = ghosts = epoch = 0
    # v3.1 emits both event families for the same command.
    explicit = {
        e["payload"].get("seg_id")
        for e in events
        if e["stream"] == "execution" and e["event_type"] == "dispatched"
    }
    for event in events:
        stream, kind, p, t = (event[k] for k in ("stream", "event_type", "payload", "monotonic_ns"))
        request = p.get("request_id", p.get("plan_id"))
        if kind == "loop_ready":
            ready = t
        if kind in ("spec_miss", "aborted") or p.get("consumed") is False:
            excluded.add(request)
        if stream == "inference":
            if kind == "started":
                requests[request] = t
                if ready is None:
                    ready = t
            elif kind == "finished" and request in requests:
                finished.append((requests.pop(request), t, request))
        if is_flush(event):
            reasons[p.get("reason", "unknown")] += 1
            l2 += str(p.get("level", "")).startswith("L2")
            epoch = max(epoch, p.get("new_epoch", event.get("epoch_id", 0)))
            if p.get("level") != "L0_REPLAN":
                motions.extend((start, t) for start in active.values())
                active.clear()
        seg = p.get("seg_id", p.get("cmd_id"))
        if kind == "seg_lifecycle" and seg not in explicit:
            state = p["state"]
        elif stream == "execution":
            state = kind
        else:
            continue
        if state in ("active", "dispatched", "started"):
            if str(p.get("status", "")).startswith(("rejected", "failed", "error", "noop")):
                continue
            guard = p.get("guard_epoch", max(epoch, event.get("epoch_id", 0)))
            ghosts += any(
                v != guard
                for v in (
                    event.get("epoch_id", guard),
                    p.get("cmd_epoch", guard),
                    p.get("result_epoch", guard),
                )
            )
            if p.get("name") in ("keep", "done", "wait") or str(p.get("tier", "")).startswith("T0"):
                continue
            active[seg] = t
            if first is None:
                first = t
        elif state in ("done", "settled", "completed", "failed", "purged", "aborted") and seg in active:
            motions.append((active.pop(seg), t))
    if events:
        motions.extend((a, events[-1]["monotonic_ns"]) for a in active.values())
    spans = _union((a, b) for a, b, key in finished if key not in excluded)
    motion = _union(motions)
    duration = sum(b - a for a, b in spans)
    covered = i = j = 0
    while i < len(spans) and j < len(motion):
        a, b = spans[i]
        c, d = motion[j]
        covered += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return dict(
        overlap_v2=covered / duration if duration else 0.0,
        consumed_infer_span_s=duration / 1e9,
        overlapped_infer_s=covered / 1e9,
        policy_ttfa_s=(
            (first - ready) / 1e9 if ready is not None and first is not None and first >= ready else None
        ),
        n_flushes=sum(reasons.values()),
        flush_reasons=dict(reasons),
        l2_attempts=l2,
        ghosts_offline=ghosts,
    )
