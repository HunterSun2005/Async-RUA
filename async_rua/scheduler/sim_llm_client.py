"""Realistic local preemptable LLM simulator conforming to `InferenceClient`.

Provides:
1. KV-cache-aware latency simulation (matching Section 1 static prefix SHA-256
   against previous call: fast prefill on prefix cache hit vs slow prefill on
   cache miss, plus chunked streaming decode that cancels within < 15 ms on
   `abort_request()` / `abort_all()`).
2. Deterministic stall injection (`extra_stall_ms` / `inject_stall()`) for
   `test_llm_stall` and preemption testing.
3. Genuine perception-driven closed-loop manipulation policy (ZERO ground-truth
   peeking): consumes ONLY `WorldSnapshot` (`scene_objects`, `eef_pose`,
   `gripper_width`, `is_holding_object`, `in_flight_cmd`), `task_instruction`,
   and `ABORTED_BY_FLUSH` / `trigger=` cues from `messages`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re
import time
from typing import Any, Callable, Optional

from async_rua.contracts.types import (
    ActionCommand,
    InferenceResponse,
    SceneObject,
    WorldSnapshot,
    make_id,
)

_OBSTACLE_KEYWORDS = ("divider", "wall", "barrier", "obstacle")
_KNOWN_LABELS = (
    "red_cube",
    "green_cube",
    "blue_cube",
    "yellow_cube",
    "orange_block",
    "red_block",
    "green_block",
    "blue_block",
    "green_cylinder",
    "red_cylinder",
    "blue_cylinder",
    "blue_zone",
    "red_zone",
    "green_zone",
    "yellow_tray",
    "purple_pad",
    "blue_pad",
    "target_zone",
)
_TRIGGER_RE = re.compile(r"\btrigger=([a-zA-Z0-9_]+)")
_FLUSH_LINE_RE = re.compile(
    r"ABORTED_BY_FLUSH\([^)]*level=([A-Z0-9_]+)[^)]*reason=([^,)]+)"
)


def _extract_system_text(messages: list[dict[str, Any]]) -> str:
    if not messages:
        return ""
    msg0 = messages[0]
    if msg0.get("role") != "system":
        return ""
    content = msg0.get("content", "")
    return content if isinstance(content, str) else json.dumps(content, sort_keys=True)


def _extract_rcr_text(messages: list[dict[str, Any]]) -> str:
    if len(messages) < 2:
        return ""

    # 1. `multi_turn_tool` layout: RCR history lives in append-only `tool` messages.
    tool_chunks = [
        str(m.get("content", ""))
        for m in messages
        if m.get("role") == "tool" and isinstance(m.get("content"), str)
    ]
    if tool_chunks:
        return "\n".join(tool_chunks)

    # 2. `system_user` layout: `[RCR_HISTORY]` is block 0 or top section of the `user` turn.
    for msg in messages[1:]:
        content = msg.get("content", "")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    txt = str(block.get("text", ""))
                    if "[RCR_HISTORY]" in txt:
                        return txt.split("[DYNAMIC_STATE]", 1)[0].strip()
        elif isinstance(content, str) and "[RCR_HISTORY]" in content:
            return content.split("[DYNAMIC_STATE]", 1)[0].strip()

    # 3. Fallback for legacy 3-message layout (`messages[1]` assistant string).
    content = messages[1].get("content", "")
    return content if isinstance(content, str) else ""


def _extract_tail_text(messages: list[dict[str, Any]]) -> str:
    if not messages:
        return ""
    content = messages[-1].get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(parts)
    return str(content)


def _estimate_tokens(messages: list[dict[str, Any]]) -> tuple[int, int]:
    """Return approximate (total_prompt_tokens, static_prefix_tokens)."""
    total_chars = 0
    prefix_chars = 0
    for idx, msg in enumerate(messages):
        content = msg.get("content", "")
        if isinstance(content, str):
            n = len(content)
        elif isinstance(content, list):
            n = 0
            for block in content:
                if isinstance(block, dict) and block.get("type") == "image_url":
                    n += 256  # ~64 visual tokens equivalent
                elif isinstance(block, dict) and block.get("type") == "text":
                    n += len(str(block.get("text", "")))
                else:
                    n += len(str(block))
        else:
            n = len(str(content))
        total_chars += n
        if idx == 0:
            prefix_chars = n
    return max(1, total_chars // 4), max(0, prefix_chars // 4)


def _is_obstacle_label(label: str) -> bool:
    low = label.lower()
    return any(kw in low for kw in _OBSTACLE_KEYWORDS)


def _norm_label(label: str) -> str:
    return re.sub(r"[\s\-]+", "_", label.strip().lower())


def _extract_task_instruction(messages: list[dict[str, Any]], explicit: str) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    sys_text = _extract_system_text(messages)
    marker = "=== IMMUTABLE TASK GOAL ==="
    if marker in sys_text:
        return sys_text.split(marker, 1)[1].strip()
    return sys_text


def _find_scene_object(
    scene_objects: list[SceneObject], target_label: str
) -> Optional[SceneObject]:
    norm = _norm_label(target_label)
    # 1. Exact normalized label match (prefer tracked over occluded/stale, highest conf).
    exact = [o for o in scene_objects if _norm_label(o.label) == norm]
    if exact:
        exact.sort(key=lambda o: (0 if o.status == "tracked" else 1, -o.conf))
        return exact[0]

    # 2. Color + category alias fallback (e.g., red_block <-> red_cube).
    parts = norm.split("_")
    if len(parts) >= 2:
        color, noun = parts[0], parts[-1]
        block_aliases = {"cube", "block", "box"}
        zone_aliases = {"zone", "pad", "tray", "target", "mat"}
        for o in scene_objects:
            oparts = _norm_label(o.label).split("_")
            if len(oparts) >= 2 and oparts[0] == color:
                if (noun in block_aliases and oparts[-1] in block_aliases) or (
                    noun in zone_aliases and oparts[-1] in zone_aliases
                ):
                    return o
    return None


def _parse_task_pairs(
    task_instruction: str, scene_objects: list[SceneObject]
) -> list[tuple[str, Optional[str]]]:
    """Parse ordered (pick_label, place_label) pairs from natural language instruction."""
    text = task_instruction.lower().replace("-", "_")
    # Build candidate labels from perceived scene_objects plus canonical benchmark labels.
    candidates: list[str] = []
    seen: set[str] = set()
    for obj in scene_objects:
        nl = _norm_label(obj.label)
        if nl and nl not in seen and not _is_obstacle_label(nl):
            seen.add(nl)
            candidates.append(nl)
    for lbl in _KNOWN_LABELS:
        if lbl not in seen and not _is_obstacle_label(lbl):
            seen.add(lbl)
            candidates.append(lbl)

    # Sort longer labels first to prevent partial overlap, then locate occurrences in text.
    candidates.sort(key=len, reverse=True)
    hits: list[tuple[int, int, str]] = []
    occupied: list[tuple[int, int]] = []

    for lbl in candidates:
        pattern = r"\b" + re.escape(lbl).replace("_", r"[\s_]+") + r"\b"
        for m in re.finditer(pattern, text):
            span = (m.start(), m.end())
            if any(not (span[1] <= a or span[0] >= b) for a, b in occupied):
                continue
            occupied.append(span)
            hits.append((span[0], span[1], lbl))

    hits.sort(key=lambda item: item[0])
    ordered_labels = [lbl for _, _, lbl in hits]

    if len(ordered_labels) >= 2:
        pairs: list[tuple[str, Optional[str]]] = []
        i = 0
        while i + 1 < len(ordered_labels):
            pick_lbl = ordered_labels[i]
            place_lbl = ordered_labels[i + 1]
            if pick_lbl != place_lbl:
                pairs.append((pick_lbl, place_lbl))
            i += 2
        if pairs:
            return pairs

    if len(ordered_labels) == 1:
        return [(ordered_labels[0], None)]

    # Fallback for terse task ids like "sort_two_blocks": match manipulable objects to same-color zones.
    if "sort" in text:
        blocks = [
            _norm_label(o.label)
            for o in scene_objects
            if any(k in o.label.lower() for k in ("cube", "block", "cylinder"))
        ]
        zones = [
            _norm_label(o.label)
            for o in scene_objects
            if any(k in o.label.lower() for k in ("zone", "tray", "pad"))
        ]
        pairs = []
        for blk in sorted(set(blocks)):
            color = blk.split("_")[0]
            match_zone = next((z for z in zones if z.startswith(color + "_")), None)
            if match_zone:
                pairs.append((blk, match_zone))
        if pairs:
            return pairs

    # Final fallback: first non-obstacle object in scene_objects.
    non_obs = [o for o in scene_objects if not _is_obstacle_label(o.label)]
    if non_obs:
        return [(_norm_label(non_obs[0].label), None)]
    return []


def _segment_crosses_obstacle(
    p0: tuple[float, float],
    p1: tuple[float, float],
    obs: SceneObject,
    margin_m: float = 0.045,
) -> bool:
    ox, oy, _ = obs.pos_xyz
    hx = obs.bbox_xyz[0] * 0.5 + margin_m
    hy = obs.bbox_xyz[1] * 0.5 + margin_m
    steps = 20
    for i in range(steps + 1):
        t = i / steps
        x = p0[0] + (p1[0] - p0[0]) * t
        y = p0[1] + (p1[1] - p0[1]) * t
        if abs(x - ox) <= hx and abs(y - oy) <= hy:
            return True
    return False


def _is_pair_satisfied(
    pick_obj: Optional[SceneObject],
    place_obj: Optional[SceneObject],
    holding: bool,
    eef_xyz: tuple[float, float, float],
) -> bool:
    if pick_obj is None or place_obj is None:
        return False
    if pick_obj.status != "tracked" or place_obj.status != "tracked":
        return False
    if holding:
        # Check if robot is holding THIS specific object.
        if math.dist(eef_xyz, pick_obj.pos_xyz) < 0.08:
            return False

    px, py, pz = pick_obj.pos_xyz
    tx, ty, tz = place_obj.pos_xyz
    d_xy = math.hypot(px - tx, py - ty)
    xy_tol = max(0.055, 0.5 * max(place_obj.bbox_xyz[0], place_obj.bbox_xyz[1]) + 0.015)
    if d_xy > xy_tol:
        return False

    place_h = place_obj.bbox_xyz[2]
    pick_h = pick_obj.bbox_xyz[2]
    if place_h > 0.025:
        # Stacking (e.g., red_cube on blue_cube): pick object must rest above target object.
        return pz >= tz + place_h * 0.40 and pz <= tz + place_h * 0.5 + pick_h + 0.06
    # Flat zone / tray / pad.
    return pz >= tz - 0.025 and pz <= tz + place_h * 0.5 + pick_h + 0.06


def _action_line(cmd: ActionCommand) -> str:
    """Encode the perception-driven simulator policy in the same wire units as vLLM."""
    args = cmd.args
    if cmd.name in ("move_to", "grasp"):
        xyz = ",".join(str(round(x * 1000)) for x in args["target_xyz"])
        name = "move" if cmd.name == "move_to" else "grasp"
        return f"{name}(xyz({xyz}))"
    if cmd.name == "lift":
        return f"lift(dz={round(args['delta_z'] * 1000)})"
    if cmd.name == "wait":
        return f"wait({round(args['duration_s'] * 1000)})"
    return {"keep_going": "keep()", "done": "done()", "release": "release()"}[cmd.name]


class SimulatedPreemptableLLMClient:
    """Realistic local preemptable LLM simulator conforming to `InferenceClient`."""

    def __init__(
        self,
        *,
        prefill_hit_ms: float = 80.0,
        prefill_miss_ms: float = 220.0,
        decode_ms: float = 210.0,
        jitter_ms: float = 20.0,
        chunk_interval_ms: float = 10.0,
        ema_alpha: float = 0.3,
        default_latency_ms: float = 350.0,
        extra_stall_ms: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.prefill_hit_ms = float(prefill_hit_ms)
        self.prefill_miss_ms = float(prefill_miss_ms)
        self.decode_ms = float(decode_ms)
        self.jitter_ms = float(jitter_ms)
        self.chunk_interval_ms = max(1.0, float(chunk_interval_ms))
        self.ema_alpha = float(ema_alpha)
        self.extra_stall_ms = float(extra_stall_ms)

        self._rng = random.Random(seed)
        self._ema_latency_ms: float = float(default_latency_ms)
        self._last_static_prefix_hash: Optional[str] = None

        self._cancel_events: dict[str, asyncio.Event] = {}
        self._abort_reasons: dict[str, str] = {}
        self._injected_stalls: list[float] = []
        self._recovered_flush_epochs: set[int] = set()
        self._occluded_waits: dict[str, int] = {}
        self._episode_prefix_hash: Optional[str] = None

    def inject_stall(self, duration_ms: float, *, count: int = 1) -> None:
        """Deterministically inject extra stall latency (ms) into the next `count` calls."""
        if count <= 0:
            self.extra_stall_ms = float(duration_ms)
        else:
            for _ in range(count):
                self._injected_stalls.append(float(duration_ms))

    async def generate(
        self,
        messages: list[dict[str, Any]],
        epoch_id: int,
        request_id: str,
        *,
        snapshot: Optional[WorldSnapshot] = None,
        task_instruction: str = "",
        on_text_chunk: Optional[Callable[[str], None]] = None,
    ) -> InferenceResponse:
        """Simulate KV-cache-aware prefill + chunked streaming decode with <15ms abort."""
        start_t = time.monotonic()
        cancel_event = asyncio.Event()

        if request_id in self._abort_reasons:
            reason = self._abort_reasons.pop(request_id)
            return InferenceResponse(
                request_id=request_id,
                epoch_id=epoch_id,
                commands=[],
                raw_text="",
                latency_ms=0.0,
                aborted=True,
                abort_reason=reason,
            )

        self._cancel_events[request_id] = cancel_event
        try:
            # 1. Compute real Section 1 static prefix hash for KV cache hit/miss.
            sys_text = _extract_system_text(messages)
            prefix_hash = hashlib.sha256(sys_text.encode("utf-8")).hexdigest() if sys_text else ""
            cache_hit = bool(prefix_hash) and (prefix_hash == self._last_static_prefix_hash)
            if prefix_hash and prefix_hash != self._episode_prefix_hash:
                self._episode_prefix_hash = prefix_hash
                self._occluded_waits.clear()
                self._recovered_flush_epochs.clear()

            prompt_tokens, prefix_tokens = _estimate_tokens(messages)
            cached_tokens = prefix_tokens if cache_hit else 0

            stall_ms = self.extra_stall_ms
            if self._injected_stalls:
                stall_ms += self._injected_stalls.pop(0)

            base_prefill = self.prefill_hit_ms if cache_hit else self.prefill_miss_ms
            jitter = self._rng.uniform(-self.jitter_ms, self.jitter_ms) if self.jitter_ms > 0 else 0.0
            prefill_total_ms = max(1.0, base_prefill + stall_ms)
            decode_total_ms = max(1.0, self.decode_ms + jitter)

            # 2. Plan perception-driven action strictly from snapshot & messages (zero GT peeking).
            resolved_instruction = _extract_task_instruction(messages, task_instruction)
            cmd = self._plan_action(
                messages=messages,
                snapshot=snapshot,
                epoch_id=epoch_id,
                task_instruction=resolved_instruction,
            )
            payload_json = (_action_line(cmd) + "\n") if on_text_chunk else json.dumps(
                {
                    "name": cmd.name,
                    "args": cmd.args,
                    "tier": cmd.tier,
                    "blend_radius_m": round(cmd.blend_radius_m, 4),
                    "stop_on_force_n": round(cmd.stop_on_force_n, 2),
                    "rationale": cmd.rationale,
                },
                separators=(",", ":"),
            )

            # 3. Simulated prefill phase (interruptible immediately via cancel_event).
            if await self._sleep_interruptible(prefill_total_ms, cancel_event):
                return self._aborted_response(
                    request_id, epoch_id, "", start_t, 0.0, prompt_tokens, cached_tokens, 0
                )

            # Prefix KV is now populated after prefill completes.
            if prefix_hash:
                self._last_static_prefix_hash = prefix_hash
            ttft_ms = (time.monotonic() - start_t) * 1000.0

            # 4. Simulated chunk-by-chunk streaming decode (checks cancel_event every chunk_interval_ms).
            num_chunks = max(1, int(math.ceil(decode_total_ms / self.chunk_interval_ms)))
            chunk_len = max(1, int(math.ceil(len(payload_json) / num_chunks)))
            step_ms = decode_total_ms / num_chunks
            emitted_parts: list[str] = []

            # Pace the whole decode against one monotonic clock. Sleeping a full
            # interval after every wakeup accumulates event-loop jitter across
            # chunks, changing the configured latency and the overlap benchmark.
            decode_start = time.monotonic()
            for i in range(num_chunks):
                remaining_ms = (i + 1) * step_ms - (time.monotonic() - decode_start) * 1000
                if await self._sleep_interruptible(max(0., remaining_ms), cancel_event):
                    partial = "".join(emitted_parts)
                    return self._aborted_response(
                        request_id,
                        epoch_id,
                        partial,
                        start_t,
                        ttft_ms,
                        prompt_tokens,
                        cached_tokens,
                        max(0, len(partial) // 4),
                    )
                piece = payload_json[i * chunk_len : (i + 1) * chunk_len]
                if piece:
                    emitted_parts.append(piece)
                    if on_text_chunk:
                        on_text_chunk(piece)

            if cancel_event.is_set():
                partial = "".join(emitted_parts)
                return self._aborted_response(
                    request_id,
                    epoch_id,
                    partial,
                    start_t,
                    ttft_ms,
                    prompt_tokens,
                    cached_tokens,
                    max(0, len(partial) // 4),
                )

            raw_text = "".join(emitted_parts) or payload_json
            elapsed_ms = (time.monotonic() - start_t) * 1000.0
            self._ema_latency_ms = (
                self.ema_alpha * elapsed_ms + (1.0 - self.ema_alpha) * self._ema_latency_ms
            )

            return InferenceResponse(
                request_id=request_id,
                epoch_id=epoch_id,
                commands=[cmd],
                raw_text=raw_text,
                latency_ms=elapsed_ms,
                ttft_ms=ttft_ms,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=max(1, len(raw_text) // 4),
                aborted=False,
                abort_reason=None,
            )
        finally:
            self._cancel_events.pop(request_id, None)
            self._abort_reasons.pop(request_id, None)

    async def _sleep_interruptible(
        self, duration_ms: float, cancel_event: asyncio.Event
    ) -> bool:
        """Sleep up to duration_ms in chunk_interval_ms slices; returns True if cancelled."""
        remaining_s = max(0.0, duration_ms / 1000.0)
        step_s = self.chunk_interval_ms / 1000.0
        while remaining_s > 0.0:
            if cancel_event.is_set():
                return True
            wait_s = min(step_s, remaining_s)
            t0 = time.monotonic()
            try:
                await asyncio.wait_for(cancel_event.wait(), timeout=wait_s)
                return True
            except asyncio.TimeoutError:
                pass
            remaining_s -= time.monotonic() - t0
        return cancel_event.is_set()

    def _aborted_response(
        self,
        request_id: str,
        epoch_id: int,
        partial_text: str,
        start_t: float,
        ttft_ms: float,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
    ) -> InferenceResponse:
        elapsed_ms = (time.monotonic() - start_t) * 1000.0
        return InferenceResponse(
            request_id=request_id,
            epoch_id=epoch_id,
            commands=[],
            raw_text=partial_text,
            latency_ms=elapsed_ms,
            ttft_ms=ttft_ms,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            aborted=True,
            abort_reason=self._abort_reasons.get(request_id, "aborted"),
        )

    async def abort_request(self, request_id: str, reason: str = "epoch_changed") -> bool:
        """Signal immediate cancellation for an in-flight inference (< 15 ms)."""
        ev = self._cancel_events.get(request_id)
        if ev is None:
            return False
        self._abort_reasons[request_id] = reason
        ev.set()
        return True

    async def abort_all(self, reason: str = "epoch_changed") -> int:
        """Cancel all active simulated inferences."""
        active_ids = list(self._cancel_events.keys())
        count = 0
        for rid in active_ids:
            if await self.abort_request(rid, reason=reason):
                count += 1
        return count

    def get_ema_latency_ms(self) -> float:
        return round(self._ema_latency_ms, 2)

    # ------------------------------------------------------------------
    # Perception-driven closed-loop manipulation policy (zero GT peeking)
    # ------------------------------------------------------------------

    def _plan_action(
        self,
        *,
        messages: list[dict[str, Any]],
        snapshot: Optional[WorldSnapshot],
        epoch_id: int,
        task_instruction: str,
    ) -> ActionCommand:
        if snapshot is None:
            return ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=epoch_id,
                tier="T0_READONLY",
                name="keep_going",
                rationale="no_snapshot_provided",
            )

        tail_text = _extract_tail_text(messages)
        rcr_text = _extract_rcr_text(messages)
        m_trig = _TRIGGER_RE.search(tail_text)
        trigger_reason = m_trig.group(1) if m_trig else "lookahead"
        if trigger_reason == "initial":
            self._occluded_waits.clear()
            self._recovered_flush_epochs.clear()

        # Check latest RCR line for recent flush cues.
        rcr_lines = [ln.strip() for ln in rcr_text.splitlines() if ln.strip()]
        last_rcr = rcr_lines[-1] if rcr_lines else ""
        flush_match = _FLUSH_LINE_RE.search(last_rcr)
        recent_flush_level = flush_match.group(1) if flush_match else None
        recent_flush_reason = flush_match.group(2).strip() if flush_match else ""
        dropped_mid_transport = "object_dropped_mid_transport" in recent_flush_reason
        if dropped_mid_transport and trigger_reason in ("interrupt_flush", "recovery"):
            self._occluded_waits.clear()

        scene_objects = list(snapshot.scene_objects)
        obstacles = [o for o in scene_objects if _is_obstacle_label(o.label) and o.status == "tracked"]
        pairs = _parse_task_pairs(task_instruction, scene_objects)

        eef_x, eef_y, eef_z = (
            float(snapshot.eef_pose[0]),
            float(snapshot.eef_pose[1]),
            float(snapshot.eef_pose[2]),
        )
        eef_xyz = (eef_x, eef_y, eef_z)
        holding = bool(snapshot.is_holding_object)
        inflight = snapshot.in_flight_cmd

        # Lookahead overlap on tail of Tier 2 barriers (`grasp` / `release` / `place_on`).
        # Explicitly set `holding` from active T2 barrier intent so duplicate `release`/`grasp`
        # commands are never emitted while the first barrier is executing.
        speculative_post_grasp = False
        speculative_post_release = False
        if inflight is not None and inflight.epoch_id == epoch_id and inflight.tier == "T2_BARRIER":
            if inflight.name in ("release", "place_on"):
                holding = False
                if trigger_reason in ("lookahead", "motion_complete", "recovery"):
                    nearly_done = inflight.progress >= 0.20 or inflight.remaining_time_ms <= 360.0
                    if trigger_reason != "lookahead" or nearly_done:
                        speculative_post_release = True
                    else:
                        return ActionCommand(
                            cmd_id=make_id("cmd"),
                            epoch_id=epoch_id,
                            tier="T0_READONLY",
                            name="keep_going",
                            rationale="t2_barrier_in_flight",
                        )
                else:
                    return ActionCommand(
                        cmd_id=make_id("cmd"),
                        epoch_id=epoch_id,
                        tier="T0_READONLY",
                        name="keep_going",
                        rationale="t2_barrier_in_flight",
                    )
            elif inflight.name == "grasp":
                nearly_done = inflight.progress >= 0.20 or inflight.remaining_time_ms <= 360.0
                if (trigger_reason == "lookahead" and nearly_done) or trigger_reason == "motion_complete":
                    speculative_post_grasp = True
                    holding = True
                else:
                    return ActionCommand(
                        cmd_id=make_id("cmd"),
                        epoch_id=epoch_id,
                        tier="T0_READONLY",
                        name="keep_going",
                        rationale="t2_barrier_in_flight",
                    )
            else:
                return ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=epoch_id,
                    tier="T0_READONLY",
                    name="keep_going",
                    rationale="t2_barrier_in_flight",
                )

        if not pairs:
            return ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=epoch_id,
                tier="T0_READONLY",
                name="wait",
                args={"duration_s": 0.15, "duration_ms": 150, "reason": "no_task_objects"},
                rationale="no_parseable_objects",
            )

        # Select the first incomplete (pick_label, place_label) pair.
        satisfied_count = 0
        active_pair: Optional[tuple[str, Optional[str], Optional[SceneObject], Optional[SceneObject]]] = None
        for pick_lbl, place_lbl in pairs:
            p_obj = _find_scene_object(scene_objects, pick_lbl)
            t_obj = _find_scene_object(scene_objects, place_lbl) if place_lbl else None
            if place_lbl is not None and _is_pair_satisfied(p_obj, t_obj, holding, eef_xyz):
                satisfied_count += 1
                continue
            if (
                speculative_post_release
                and t_obj is not None
                and math.hypot(eef_x - t_obj.pos_xyz[0], eef_y - t_obj.pos_xyz[1]) <= 0.08
            ):
                # Pair whose placement zone we are actively releasing over is treated as complete.
                satisfied_count += 1
                continue
            active_pair = (pick_lbl, place_lbl, p_obj, t_obj)
            break

        if active_pair is None:
            if not holding:
                return ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=epoch_id,
                    tier="T0_READONLY",
                    name="done",
                    args={"summary": "all_targets_placed"},
                    rationale="goal_achieved_from_perception",
                )
            # Holding something even though targets look done -> release safely.
            return ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=epoch_id,
                tier="T2_BARRIER",
                name="release",
                args={"width_m": 0.08},
                blend_radius_m=0.0,
                rationale="release_final_object",
            )

        pick_lbl, place_lbl, pick_obj, place_obj = active_pair

        # Compute safe divider clearance height if any obstacle is tracked (or mentioned in task).
        safe_transit_z = 0.18
        for obs in obstacles:
            obs_top = obs.pos_xyz[2] + obs.bbox_xyz[2] * 0.5
            safe_transit_z = max(safe_transit_z, obs_top + 0.09, 0.24)
        if not obstacles and any(kw in task_instruction.lower() for kw in _OBSTACLE_KEYWORDS):
            safe_transit_z = max(safe_transit_z, 0.24)

        # Heartbeat check: if a valid in-flight motion is progressing toward an unchanged target, keep going.
        if (
            trigger_reason == "heartbeat"
            and inflight is not None
            and inflight.epoch_id == epoch_id
            and inflight.remaining_time_ms > 40.0
        ):
            target_obj = place_obj if holding else pick_obj
            target_ok = target_obj is not None and target_obj.status == "tracked"
            if target_ok and target_obj is not None:
                end_xy = (float(inflight.planned_end_pose[0]), float(inflight.planned_end_pose[1]))
                cur_xy = (target_obj.pos_xyz[0], target_obj.pos_xyz[1])
                moving_to_target = (
                    math.hypot(end_xy[0] - cur_xy[0], end_xy[1] - cur_xy[1]) <= 0.05
                    or inflight.name == "lift"
                    or float(inflight.planned_end_pose[2]) >= safe_transit_z - 0.02
                )
                if moving_to_target:
                    return ActionCommand(
                        cmd_id=make_id("cmd"),
                        epoch_id=epoch_id,
                        tier="T0_READONLY",
                        name="keep_going",
                        rationale="heartbeat_motion_nominal",
                    )

        # Occlusion safety + self-occlusion recovery:
        # - Turns 1-2 occluded: wait safely (protects against external transient occlusion).
        # - Immediately after release of an earlier pair in multi-pair tasks, or >= 3 consecutive
        #   occluded turns when arm is in camera line of sight: move clear to restore visibility.
        if not holding:
            if pick_obj is None or pick_obj.status != "tracked":
                status = pick_obj.status if pick_obj is not None else "missing"
                # Post-release in multi-pair task (e.g. sort_two_blocks): retract clear immediately.
                if (
                    (speculative_post_release or (len(pairs) > 1 and satisfied_count > 0 and eef_z < 0.14))
                    and math.dist(eef_xyz, (0.32, 0.0, 0.22)) > 0.05
                ):
                    self._occluded_waits.pop(pick_lbl, None)
                    return ActionCommand(
                        cmd_id=make_id("cmd"),
                        epoch_id=epoch_id,
                        tier="T1_BLENDABLE",
                        name="move_to",
                        args={"target_xyz": [0.32, 0.0, 0.22]},
                        blend_radius_m=0.035,
                        stop_on_force_n=8.0,
                        rationale=f"retract_clear_camera_for_{pick_lbl}",
                    )

                wait_count = self._occluded_waits.get(pick_lbl, 0) + 1
                self._occluded_waits[pick_lbl] = wait_count
                if (
                    wait_count >= 3
                    and (eef_z >= 0.12 or eef_x > 0.42)
                    and math.dist(eef_xyz, (0.30, 0.0, 0.28)) > 0.045
                ):
                    self._occluded_waits[pick_lbl] = 0
                    return ActionCommand(
                        cmd_id=make_id("cmd"),
                        epoch_id=epoch_id,
                        tier="T1_BLENDABLE",
                        name="move_to",
                        args={"target_xyz": [0.30, 0.0, 0.28]},
                        blend_radius_m=0.035,
                        stop_on_force_n=8.0,
                        rationale=f"clear_self_occlusion_for_{pick_lbl}",
                    )
                return ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=epoch_id,
                    tier="T0_READONLY",
                    name="wait",
                    args={"duration_s": 0.15, "duration_ms": 150, "reason": f"{pick_lbl}_{status}"},
                    rationale=f"wait_for_{pick_lbl}_{status}",
                )
            self._occluded_waits.pop(pick_lbl, None)
        elif place_lbl is not None:
            if place_obj is None or place_obj.status != "tracked":
                status = place_obj.status if place_obj is not None else "missing"
                wait_count = self._occluded_waits.get(place_lbl, 0) + 1
                self._occluded_waits[place_lbl] = wait_count
                if (
                    wait_count >= 3
                    and (eef_z >= 0.12 or eef_x > 0.42)
                    and math.dist(eef_xyz, (0.30, 0.0, 0.28)) > 0.045
                ):
                    self._occluded_waits[place_lbl] = 0
                    return ActionCommand(
                        cmd_id=make_id("cmd"),
                        epoch_id=epoch_id,
                        tier="T1_BLENDABLE",
                        name="move_to",
                        args={"target_xyz": [0.30, 0.0, 0.28]},
                        blend_radius_m=0.035,
                        stop_on_force_n=8.0,
                        rationale=f"clear_self_occlusion_for_{place_lbl}",
                    )
                return ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=epoch_id,
                    tier="T0_READONLY",
                    name="wait",
                    args={"duration_s": 0.15, "duration_ms": 150, "reason": f"{place_lbl}_{status}"},
                    rationale=f"wait_for_{place_lbl}_{status}",
                )
            self._occluded_waits.pop(place_lbl, None)

        # L2/L3 collision flush recovery: retract upward to a safe clearance before re-approaching.
        if (
            recent_flush_level in ("L2_COMPLIANT_ABORT", "L3_HARD_ESTOP")
            and epoch_id not in self._recovered_flush_epochs
            and eef_z < max(0.20, safe_transit_z) - 0.02
        ):
            self._recovered_flush_epochs.add(epoch_id)
            rec_z = round(max(0.22, safe_transit_z), 4)
            return ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=epoch_id,
                tier="T1_BLENDABLE",
                name="move_to",
                args={"target_xyz": [round(eef_x, 4), round(eef_y, 4), rec_z]},
                blend_radius_m=0.035,
                stop_on_force_n=8.0,
                rationale=f"recover_from_{recent_flush_level}_{recent_flush_reason}",
            )

        # Determine reference pose: use planned_end_pose during nominal lookahead, else actual eef_pose.
        ref_x, ref_y, ref_z = eef_x, eef_y, eef_z
        if (
            trigger_reason == "lookahead"
            and inflight is not None
            and inflight.epoch_id == epoch_id
            and len(inflight.planned_end_pose) >= 3
        ):
            ref_x = float(inflight.planned_end_pose[0])
            ref_y = float(inflight.planned_end_pose[1])
            ref_z = float(inflight.planned_end_pose[2])

        # ------------------------------------------------------------------
        # Macro-state A: Not holding -> approach & grasp `pick_obj`
        # ------------------------------------------------------------------
        if not holding:
            # Re-open closed empty fingers (e.g., after mid-air object drop or missed grasp)
            # before approaching/descending so fingers never collide top-down with the object.
            if (
                float(snapshot.gripper_width) < 0.068
                and not speculative_post_release
                and not (inflight is not None and inflight.name in ("release", "place_on"))
            ):
                return ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=epoch_id,
                    tier="T2_BARRIER",
                    name="release",
                    args={"width_m": 0.08},
                    blend_radius_m=0.0,
                    stop_on_force_n=8.0,
                    rationale="reopen_closed_gripper_before_pick",
                )

            assert pick_obj is not None
            px, py, pz = pick_obj.pos_xyz
            pick_h = float(pick_obj.bbox_xyz[2])
            # Safe grasp height: clamp against vertical perception noise on tall/narrow cylinders.
            grasp_z = max(0.024, min(float(pz), max(0.024, pick_h * 0.5)))
            hover_z = max(pz + pick_h * 0.5 + 0.10, 0.16)

            d_xy = math.hypot(ref_x - px, ref_y - py)
            d_z_grasp = abs(ref_z - grasp_z)

            # 1. Positioned at grasp pose -> execute T2_BARRIER grasp.
            if d_xy <= 0.025 and d_z_grasp <= 0.025:
                return ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=epoch_id,
                    tier="T2_BARRIER",
                    name="grasp",
                    args={
                        "obj_id": pick_obj.obj_id,
                        "label": pick_obj.label,
                        "object_label": pick_obj.label,
                        "width_m": 0.0,
                        "target_xyz": [round(px, 4), round(py, 4), round(grasp_z, 4)],
                    },
                    blend_radius_m=0.0,
                    stop_on_force_n=10.0,
                    rationale=f"grasp_{pick_obj.label}",
                )

            # 2. Directly hovering above pick_obj -> descend to pre-grasp/grasp pose.
            if d_xy <= 0.03 and ref_z > grasp_z + 0.025:
                rat_prefix = "redescend_dropped" if dropped_mid_transport else "descend_to"
                return ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=epoch_id,
                    tier="T1_BLENDABLE",
                    name="move_to",
                    args={"target_xyz": [round(px, 4), round(py, 4), round(grasp_z, 4)]},
                    blend_radius_m=0.015,
                    stop_on_force_n=8.0,
                    rationale=f"{rat_prefix}_{pick_obj.label}",
                )

            # 3. Check obstacle crossing before horizontal travel.
            blocking_obs = next(
                (obs for obs in obstacles if _segment_crosses_obstacle((ref_x, ref_y), (px, py), obs)),
                None,
            )
            if blocking_obs is not None and ref_z < safe_transit_z - 0.02:
                return ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=epoch_id,
                    tier="T1_BLENDABLE",
                    name="move_to",
                    args={"target_xyz": [round(ref_x, 4), round(ref_y, 4), round(safe_transit_z, 4)]},
                    blend_radius_m=0.035,
                    stop_on_force_n=8.0,
                    rationale=f"clear_{blocking_obs.label}_before_approach",
                )

            # 4. After releasing an earlier block in multi-pair tasks, lift & move away from the
            # placed zone (never stall straight above placed zone blocking agentview!).
            if ref_z < 0.11 and d_xy > 0.08:
                if len(pairs) > 1 and satisfied_count > 0:
                    # Next pick_obj is tracked -> go straight to elevated hover above it (clears placed block + camera ray).
                    return ActionCommand(
                        cmd_id=make_id("cmd"),
                        epoch_id=epoch_id,
                        tier="T1_BLENDABLE",
                        name="move_to",
                        args={"target_xyz": [round(px, 4), round(py, 4), round(max(hover_z, 0.20), 4)]},
                        blend_radius_m=0.035,
                        stop_on_force_n=8.0,
                        rationale=f"hover_above_{pick_obj.label}_post_release",
                    )
                return ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=epoch_id,
                    tier="T1_BLENDABLE",
                    name="move_to",
                    args={"target_xyz": [0.32, 0.0, 0.22]},
                    blend_radius_m=0.035,
                    stop_on_force_n=8.0,
                    rationale="lift_clear_before_transit",
                )

            # 5. Move to hover above pick_obj (re-approaches new pos cleanly after L1 teleport or drop!).
            target_hover_z = max(hover_z, safe_transit_z) if blocking_obs is not None else hover_z
            rat_prefix = "reapproach_dropped" if dropped_mid_transport else "hover_above"
            return ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=epoch_id,
                tier="T1_BLENDABLE",
                name="move_to",
                args={"target_xyz": [round(px, 4), round(py, 4), round(target_hover_z, 4)]},
                blend_radius_m=0.035,
                stop_on_force_n=8.0,
                rationale=f"{rat_prefix}_{pick_obj.label}",
            )

        # ------------------------------------------------------------------
        # Macro-state B: Holding object -> lift, clear obstacles, & place
        # ------------------------------------------------------------------
        if place_obj is None:
            # Pick-only task: lift then complete.
            target_lift_z = max(0.20, safe_transit_z)
            if ref_z < target_lift_z - 0.02 or speculative_post_grasp:
                dz = max(0.005, min(0.40, target_lift_z - ref_z))
                return ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=epoch_id,
                    tier="T1_BLENDABLE",
                    name="lift",
                    args={
                        "delta_z": round(dz, 4),
                        "target_z": round(target_lift_z, 4),
                        "target_xyz": [round(ref_x, 4), round(ref_y, 4), round(target_lift_z, 4)],
                    },
                    blend_radius_m=0.035,
                    stop_on_force_n=8.0,
                    rationale="lift_picked_object",
                )
            return ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=epoch_id,
                tier="T0_READONLY",
                name="done",
                args={"summary": "object_lifted"},
                rationale="pick_only_complete",
            )

        tx, ty, tz = place_obj.pos_xyz
        # Clamp carried block height and flat zone height against aerial perception noise so
        # placement descends deterministically in ONE clean motion (never double-descending).
        raw_held_h = float(pick_obj.bbox_xyz[2]) if pick_obj is not None else 0.048
        held_h = min(max(0.044, raw_held_h), 0.056)
        place_top_z = float(tz) + float(place_obj.bbox_xyz[2]) * 0.5
        if any(kw in place_obj.label.lower() for kw in ("zone", "pad", "tray", "mat")):
            place_top_z = min(max(0.004, place_top_z), 0.012)
        place_z = round(place_top_z + held_h * 0.5 + 0.01, 4)
        place_hover_z = round(max(place_z + 0.10, safe_transit_z if obstacles else 0.18), 4)

        d_xy_place = math.hypot(ref_x - tx, ref_y - ty)
        d_z_place = abs(ref_z - place_z)

        # 1. At placement pose -> T2_BARRIER release.
        if d_xy_place <= 0.03 and d_z_place <= 0.03 and not speculative_post_grasp:
            return ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=epoch_id,
                tier="T2_BARRIER",
                name="release",
                args={
                    "width_m": 0.08,
                    "target_label": place_obj.label,
                    "target_xyz": [round(tx, 4), round(ty, 4), place_z],
                },
                blend_radius_m=0.0,
                stop_on_force_n=8.0,
                rationale=f"release_on_{place_obj.label}",
            )

        # 2. Hovering above place target -> descend to place pose.
        if d_xy_place <= 0.035 and ref_z > place_z + 0.03 and not speculative_post_grasp:
            return ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=epoch_id,
                tier="T1_BLENDABLE",
                name="move_to",
                args={"target_xyz": [round(tx, 4), round(ty, 4), place_z]},
                blend_radius_m=0.015,
                stop_on_force_n=8.0,
                rationale=f"descend_to_{place_obj.label}",
            )

        # 3. Low right after grasp -> lift vertically to safe clearance height first.
        lift_target_z = max(place_hover_z, safe_transit_z)
        if (ref_z < lift_target_z - 0.03 and d_xy_place > 0.04) or speculative_post_grasp:
            dz = max(0.005, min(0.40, lift_target_z - ref_z))
            return ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=epoch_id,
                tier="T1_BLENDABLE",
                name="lift",
                args={
                    "delta_z": round(dz, 4),
                    "target_z": round(lift_target_z, 4),
                    "target_xyz": [round(ref_x, 4), round(ref_y, 4), round(lift_target_z, 4)],
                },
                blend_radius_m=0.035,
                stop_on_force_n=8.0,
                rationale="lift_to_safe_transit_height",
            )

        # 4. Obstacle crossing transit: if already lifted to safe_transit_z clearing obstacle top,
        # fly directly to (tx, ty, safe_transit_z) in ONE move_to without an extra stop over obs.x!
        blocking_obs = next(
            (obs for obs in obstacles if _segment_crosses_obstacle((ref_x, ref_y), (tx, ty), obs)),
            None,
        )
        if blocking_obs is not None:
            obs_top = blocking_obs.pos_xyz[2] + blocking_obs.bbox_xyz[2] * 0.5
            direct_transit_z = round(max(place_hover_z, safe_transit_z, obs_top + 0.08), 4)
            if ref_z >= safe_transit_z - 0.03 and obs_top + 0.06 <= direct_transit_z:
                return ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=epoch_id,
                    tier="T1_BLENDABLE",
                    name="move_to",
                    args={"target_xyz": [round(tx, 4), round(ty, 4), direct_transit_z]},
                    blend_radius_m=0.035,
                    stop_on_force_n=8.0,
                    rationale=f"transit_over_{blocking_obs.label}_to_{place_obj.label}",
                )
            ox, oy, _ = blocking_obs.pos_xyz
            mid_x = ox if blocking_obs.bbox_xyz[0] <= blocking_obs.bbox_xyz[1] else (ref_x + tx) * 0.5
            mid_y = (ref_y + ty) * 0.5 if blocking_obs.bbox_xyz[0] <= blocking_obs.bbox_xyz[1] else oy
            if math.hypot(ref_x - mid_x, ref_y - mid_y) > 0.045:
                d_ref_target = math.hypot(ref_x - tx, ref_y - ty)
                d_mid_target = math.hypot(mid_x - tx, mid_y - ty)
                if d_ref_target > d_mid_target + 0.02:
                    return ActionCommand(
                        cmd_id=make_id("cmd"),
                        epoch_id=epoch_id,
                        tier="T1_BLENDABLE",
                        name="move_to",
                        args={"target_xyz": [round(mid_x, 4), round(mid_y, 4), direct_transit_z]},
                        blend_radius_m=0.035,
                        stop_on_force_n=8.0,
                        rationale=f"transit_over_{blocking_obs.label}",
                    )

        # 5. Move to hover above place target.
        return ActionCommand(
            cmd_id=make_id("cmd"),
            epoch_id=epoch_id,
            tier="T1_BLENDABLE",
            name="move_to",
            args={"target_xyz": [round(tx, 4), round(ty, 4), place_hover_z]},
            blend_radius_m=0.035,
            stop_on_force_n=8.0,
            rationale=f"hover_above_{place_obj.label}",
        )
