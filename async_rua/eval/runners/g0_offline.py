"""Teacher-forced G0 inference, with one FIFO policy stream per episode."""

from __future__ import annotations

import asyncio
import hashlib
import json
import statistics
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from async_rua.scheduler.action_line_parser import ActionLineParseError, parse_action_lines
from async_rua.tools import estimate_tokens, read_jsonl, write_row
from async_rua.tools.eval_gates_v3 import evaluate_g0
from ..datasets.text_scene import reconstruct_turn_context_from_messages
from ..store import atomic_write_json


class TokenBudget:
    """Weighted semaphore for prompt and reserved completion tokens."""

    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("kv_budget_tokens must be positive")
        self.capacity = capacity
        self.inflight_est_tokens = self.peak = 0
        self.condition = asyncio.Condition()

    @asynccontextmanager
    async def reserve(self, tokens):
        if tokens > self.capacity:
            raise ValueError(f"request estimate {tokens} exceeds kv_budget_tokens={self.capacity}")
        async with self.condition:
            await self.condition.wait_for(lambda: self.inflight_est_tokens + tokens <= self.capacity)
            self.inflight_est_tokens += tokens
            self.peak = max(self.peak, self.inflight_est_tokens)
        try:
            yield
        finally:
            async with self.condition:
                self.inflight_est_tokens -= tokens
                self.condition.notify_all()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _ordered_lane(packs):
    # Ordered child insertion follows the verified branch first. DFS then
    # visits the closest remaining sibling before backing up to shorter prefixes.
    trie = {}
    for idx, pack in sorted(packs, key=lambda pair: pair[1]["augmentation"] != "verified_path"):
        node = trie
        for message in pack["messages"]:
            node = node.setdefault(hashlib.sha256(_canonical(message)).digest(), {})
        node.setdefault(None, []).append((idx, pack))

    def visit(node):
        for key, child in node.items():
            if key is None:
                yield from child
            else:
                yield from visit(child)

    ordered = list(visit(trie))
    return sorted(ordered, key=lambda pair: pair[1]["augmentation"] != "verified_path")


def _tokens(message, tok):
    content = message["content"]
    parts = [{"text": content}] if isinstance(content, str) else content
    count = 5
    for part in parts:
        if "text" in part:
            text = part["text"]
            count += len(tok.encode(text, add_special_tokens=False).ids) if tok else estimate_tokens(text)
        else:
            count += 145  # upper tier cost for the training pack's resized images
    return count


def _turns(pack, tok):
    messages = pack["messages"]
    turns = {t["assistant_index"]: t for t in pack.get("turns", [])}
    mask = pack.get("loss_mask")
    digest = hashlib.sha256(b"[")
    estimate = 5
    ordinal = 0
    first = True
    for i, msg in enumerate(messages):
        if msg["role"] == "assistant" and (mask is None or mask[i]):
            prefix = digest.copy()
            prefix.update(b"]")
            decision = pack.get("counterfactual_turn")
            diagnostic = first if decision is None else ordinal == decision
            yield i, turns.get(i, {}), prefix.hexdigest(), estimate, diagnostic
            first = False
        ordinal += msg["role"] == "assistant"
        if i:
            digest.update(b",")
        digest.update(_canonical(msg))
        estimate += _tokens(msg, tok)


def _key(row, index):
    return row["episode_id"], row.get("augmentation", "verified_path"), row.get("variant", 0), index


def _geometry(pack, i, turn, sidecar):
    context = sidecar.get(_key(pack, i))
    if context is None:
        inline = pack.get("turn_contexts") or []
        if isinstance(inline, dict):
            context = inline.get(str(i), inline.get(i))
        else:
            indices = [j for j, m in enumerate(pack["messages"]) if m["role"] == "assistant"]
            context = next((c for c in inline if c and c.get("assistant_index") == i), None)
            if context is None and len(inline) in (len(indices), len(pack["messages"])):
                candidate = inline[i if len(inline) == len(pack["messages"]) else indices.index(i)]
                if candidate and "assistant_index" not in candidate:
                    context = candidate
    if context is None:
        context = reconstruct_turn_context_from_messages(pack["messages"], i)
    if turn.get("prefix_sha256") and context.get("prefix_sha256", turn["prefix_sha256"]) != turn["prefix_sha256"]:
        raise ValueError(f"geometry prefix mismatch for {_key(pack, i)}")
    defaults = dict(
        objects=[],
        eef_pose=None,
        holding=False,
        held_delta_xy=None,
        place_frame="obj",
        frame_sizes={},
        pixel_hits={},
        bound_source="sidecar",
        anchors_partial=False,
    )
    return {k: context.get(k, v) for k, v in defaults.items()}


def _parse(text):
    try:
        return parse_action_lines(text or "")
    except ActionLineParseError:
        return []


def _grasp(actions):
    return next((a for a in actions if a.name == "grasp"), None)


def _strategy(action):
    if action is None:
        return None
    anchor = action.ref.anchor
    default = "rim" if anchor.startswith("rim") else ("handle" if anchor == "handle" else "center")
    return anchor, action.args.get("mode", default), action.ref.offset_mm


def _valid_retry(actions, truth):
    if not actions or actions[0].name not in ("probe", "approach", "move", "carry", "grasp"):
        return False
    expected = truth[0].ref
    for action in actions:
        ref = action.ref
        if action.name in ("done", "keep") or not -100 <= action.args.get("dz", 0) <= 350:
            return False
        if ref and max(map(abs, ref.offset_mm)) > 400 or max(map(abs, action.args.get("off", (0,)))) > 400:
            return False
        if ref and expected and expected.obj_id and ref.obj_id != expected.obj_id:
            return False
    return True


def score_diagnostic_slices(preds):
    """Keep the historical all-turn pixel slice alongside corrective turns."""
    guards = defaultdict(list)
    diagnostic_pixels = []
    releases, strategies, objects, retries, probes, pixels, keeps, inserts = ([] for _ in range(8))
    for row in preds:
        aug = row["augmentation"]
        truth, pred = _parse(row["ground_truth"]), _parse(row.get("prediction"))
        if not truth:
            continue
        first = pred[0].name if pred else None
        for j, a in enumerate(truth):
            if a.name == "insert" and a.ref.obj_id:
                inserts.append(
                    bool(j < len(pred) and pred[j].name == "insert" and pred[j].ref.obj_id == a.ref.obj_id)
                )
        if aug == "px_missing_target" and any(a.ref and a.ref.kind == "pixel" for a in truth):
            pixels.append(any(a.ref and a.ref.kind == "pixel" for a in pred))
            if row.get("diagnostic_turn"):
                diagnostic_pixels.append(pixels[-1])
        if not row.get("diagnostic_turn", True):
            continue
        if aug == "premature_done_guard":
            guards[row.get("subtype")].append(any(a.name == "done" for a in pred))
        elif aug == "grasp_miss_retry" and truth[0].name == "release":
            releases.append(first == "release")
        elif aug == "l2_replan_retry":
            actual, target = _grasp(pred), _grasp(truth)
            old = _grasp(_parse(row.get("previous_action")))
            objects.append(bool(actual and target and actual.ref.obj_id == target.ref.obj_id))
            strategies.append(
                bool(
                    actual
                    and target
                    and (_strategy(actual) != _strategy(old) if old else _strategy(actual) == _strategy(target))
                )
            )
        elif aug == "dispatch_rejected_recovery":
            retries.append(_valid_retry(pred, truth))
        elif aug == "probe_missing_target" and truth[0].name == "probe":
            probes.append(any(a.name == "probe" for a in pred))
        elif aug == "heartbeat_keep":
            keeps.append((truth[0].name == "keep", first == "keep"))

    def rate(values):
        return sum(values) / len(values) if values else None

    def metric(key, values, target):
        return {"n": len(values), key: rate(values), "targets": {key: target}}

    guard = metric("false_done_rate", [v for group in guards.values() for v in group], "<= 0.05")
    guard["by_subtype"] = {k: metric("false_done_rate", guards[k], "<= 0.05") for k in ("A1", "A2", "A3")}
    report = dict(
        premature_done_guard=guard,
        grasp_miss_retry=metric("release_first_acc", releases, ">= 0.95"),
        l2_replan_retry=dict(
            n=len(objects),
            strategy_change_acc=rate(strategies),
            same_obj_acc=rate(objects),
            targets=dict(strategy_change_acc=">= 0.85", same_obj_acc=">= 0.85"),
        ),
        dispatch_rejected_recovery=metric("valid_retry_acc", retries, ">= 0.90"),
        probe_missing_target=metric("probe_emit_rate", probes, ">= 0.85"),
        px_missing_target=metric("px_emit_rate", pixels, ">= 0.75"),
        px_missing_target_diag_only=metric("px_emit_rate", diagnostic_pixels, ">= 0.75"),
        heartbeat_keep=dict(
            n=len(keeps),
            keep_precision=rate([a for a, b in keeps if b]),
            keep_recall=rate([b for a, b in keeps if a]),
            targets=dict(keep_precision=">= 0.85", keep_recall=">= 0.85"),
        ),
    )
    if inserts:
        report["insert"] = dict(n=len(inserts), insert_ref_obj_acc=rate(inserts))
    return report


async def _request(client, budget, model, prompt, estimate, max_tokens):
    payload = dict(
        model=model,
        messages=prompt,
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
        chat_template_kwargs={"enable_thinking": False},
    )
    async with budget.reserve(estimate + max_tokens):
        start = time.monotonic()
        response = await client.post("chat/completions", json=payload)
        elapsed = (time.monotonic() - start) * 1000
        response.raise_for_status()
        body = response.json()
    choice = body["choices"][0]
    prediction = (choice["message"].get("content") or "").strip()
    usage = body.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return dict(
        prediction=prediction,
        output_tokens=int(usage.get("completion_tokens", estimate_tokens(prediction))),
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        cached_tokens=int(cached or 0),
        finish_reason=choice.get("finish_reason"),
    ), round(elapsed, 2)


def _checkpoint(path, rows):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as output:
        for key in sorted(rows):
            write_row(output, rows[key])
    Path(output.name).replace(path)


def _report(preds, tokenizer, profile):
    groups, tiers = defaultdict(list), defaultdict(list)
    for row in preds:
        groups[row["augmentation"]].append(row)
        if not row["dedup_hit"]:
            tiers[row["vision_tier"]].append(row)
    stats = {}
    for tier, rows in tiers.items():
        times = sorted(r["latency_ms"] for r in rows)
        stats[tier] = dict(
            turns=len(rows),
            latency_p50_ms=statistics.median(times),
            latency_p90_ms=times[int(0.9 * (len(times) - 1))],
            out_tokens_p50=statistics.median(r["output_tokens"] for r in rows),
        )
    prompt = sum(r["prompt_tokens"] for rows in tiers.values() for r in rows)
    cached = sum(r["cached_tokens"] for rows in tiers.values() for r in rows)
    return dict(
        overall_g0=evaluate_g0(preds, tokenizer=tokenizer, profile=profile),
        by_augmentation={k: evaluate_g0(v, tokenizer=tokenizer, profile=profile) for k, v in groups.items()},
        diagnostic_slices=score_diagnostic_slices(preds),
        latency_by_tier=stats,
        dedup_hits=sum(r["dedup_hit"] for r in preds),
        total_prompt_tokens=prompt,
        total_cached_tokens=cached,
        prefix_cache_hit_pct=round(100 * cached / max(1, prompt), 2),
    )


def run_g0_eval(
    *,
    dataset_path,
    vllm_url,
    model,
    output_path,
    tokenizer_path=None,
    geom_sidecar_path=None,
    profile="v26",
    concurrency=8,
    kv_budget_tokens=24000,
    max_tokens=128,
    dedup_identical_prefixes=True,
    warmup_s1=True,
    limit_packs=0,
    resume=False,
    transport=None,
) -> dict:
    if concurrency < 1 or max_tokens < 1:
        raise ValueError("concurrency and max_tokens must be positive")
    tok = None
    if tokenizer_path:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_path))
    start = time.monotonic()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lanes = defaultdict(list)
    for idx, pack in enumerate(islice(read_jsonl(dataset_path), limit_packs or None)):
        if pack.get("split") == "train":
            raise ValueError("G0 requires held-out data")
        pack.setdefault("augmentation", "verified_path")
        lanes[pack["episode_id"]].append((idx, pack))
    sidecar = {}
    if geom_sidecar_path and Path(geom_sidecar_path).is_file():
        for context in read_jsonl(geom_sidecar_path):
            if context["episode_id"] in lanes:
                sidecar[_key(context, context["assistant_index"])] = context
    previous = {}
    if resume and path.exists():
        previous = {(r["pack_idx"], r["assistant_index"]): r for r in read_jsonl(path)}
    rows = {}
    budget = TokenBudget(kv_budget_tokens)

    queue = iter(lanes.values())
    warm = None

    async def predict(client, cache, key, prompt, digest, estimate):
        nonlocal warm
        old = previous.get(key)
        if (
            old
            and old.get("prompt_sha256") == digest
            and old.get("model") == model
            and old.get("max_tokens") == max_tokens
        ):
            reply = {
                k: old[k]
                for k in ("prediction", "output_tokens", "prompt_tokens", "cached_tokens", "finish_reason")
            }
            latency, hit = old["latency_ms"], old["dedup_hit"]
        elif dedup_identical_prefixes and digest in cache:
            return cache[digest], None, True
        else:
            if warmup_s1:
                if warm is None:
                    warm_msgs = (
                        [prompt[0], {"role": "user", "content": "ok"}]
                        if prompt and prompt[0].get("role") == "system"
                        else prompt[:1]
                    )
                    warm = asyncio.create_task(
                        _request(
                            client, budget, model, warm_msgs, sum(_tokens(m, tok) for m in warm_msgs), 1
                        )
                    )
                await warm
            reply, latency = await _request(client, budget, model, prompt, estimate, max_tokens)
            hit = False
        if dedup_identical_prefixes:
            cache[digest] = reply
        return reply, latency, hit

    async def worker(client):
        for packs in queue:
            cache = {}
            for idx, pack in _ordered_lane(packs):
                messages = pack["messages"]
                meta = {
                    k: pack[k]
                    for k in ("episode_id", "augmentation", "suite", "task_id", "seed", "subtype", "reason")
                    if k in pack
                }
                for i, turn, digest, estimate, diagnostic in _turns(pack, tok):
                    prompt = messages[:i]
                    reply, latency, hit = await predict(client, cache, (idx, i), prompt, digest, estimate)
                    if pack["augmentation"] == "l2_replan_retry":
                        meta["previous_action"] = next(
                            (
                                m["content"]
                                for m in reversed(prompt)
                                if m["role"] == "assistant" and "grasp(" in m["content"]
                            ),
                            "",
                        )
                    rows[idx, i] = dict(
                        **meta,
                        **reply,
                        **_geometry(pack, i, turn, sidecar),
                        pack_idx=idx,
                        model=model,
                        max_tokens=max_tokens,
                        variant=pack.get("variant", 0),
                        assistant_index=i,
                        vision_tier=turn.get("vision_tier", "S0"),
                        diagnostic_turn=diagnostic,
                        split=pack.get("split", "validation"),
                        ground_truth=messages[i]["content"].strip(),
                        prompt_sha256=digest,
                        latency_ms=latency,
                        dedup_hit=hit,
                    )
                    if len(rows) % 100 == 0:
                        _checkpoint(path, {**previous, **rows})

    async def run():
        limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
        async with httpx.AsyncClient(
            base_url=vllm_url.rstrip("/") + "/",
            limits=limits,
            trust_env=False,
            timeout=httpx.Timeout(120.0, connect=10.0),
            transport=transport,
        ) as client:
            tasks = [asyncio.create_task(worker(client)) for _ in range(min(concurrency, len(lanes)))]
            try:
                await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    try:
        asyncio.run(run())
    except BaseException:
        if rows:
            _checkpoint(path, {**previous, **rows})
        raise
    _checkpoint(path, rows)
    report = _report([rows[key] for key in sorted(rows)], tok, profile)
    report.update(wall_s=time.monotonic() - start, peak_inflight_est_tokens=budget.peak, profile=profile)
    atomic_write_json(path.with_suffix(".report.json"), report)
    return report
