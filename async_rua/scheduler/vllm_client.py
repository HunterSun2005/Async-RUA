"""Preemptable OpenAI-compatible vLLM / SGLang async SSE client for Async-RUA v1.0.

Defaults match Fast-RUA's non-thinking vLLM serving setup (`serving/serve_vllm.sh`):
- `base_url="http://127.0.0.1:18080/v1"`
- `model="fast-rua-qwen27b"`
- `enable_thinking=False` via `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`
- `stream=True`, `stream_options={"include_usage": True}`

Supports immediate mid-flight SSE cancellation (`abort_request` / `abort_all`)
by cancelling the active HTTP streaming task (closing the TCP connection so
vLLM aborts server-side generation) plus optional best-effort `/abort` POST.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Optional

import httpx

from async_rua.contracts.types import (
    ActionCommand,
    CommandTier,
    InferenceResponse,
    WorldSnapshot,
    make_id,
)

_VALID_TIERS: set[str] = {"T0_READONLY", "T1_BLENDABLE", "T2_BARRIER"}
_T0_PRIMITIVES: set[str] = {"keep_going", "wait", "done", "observe", "noop"}
_T2_PRIMITIVES: set[str] = {
    "grasp",
    "release",
    "place_on",
    "compliant_insert",
    "open_gripper",
    "close_gripper",
    "insert",
}
_META_KEYS: set[str] = {
    "cmd_id",
    "epoch_id",
    "tier",
    "name",
    "args",
    "arguments",
    "blend_radius_m",
    "stop_on_force_n",
    "rationale",
    "thought",
    "reason",
}
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def infer_command_tier(name: str, explicit_tier: Optional[str] = None) -> CommandTier:
    """Resolve CommandTier from explicit field or primitive name defaults."""
    if explicit_tier in _VALID_TIERS:
        return explicit_tier  # type: ignore[return-value]
    norm = name.strip().lower()
    if norm in _T0_PRIMITIVES:
        return "T0_READONLY"
    if norm in _T2_PRIMITIVES:
        return "T2_BARRIER"
    return "T1_BLENDABLE"


def _command_from_obj(obj: dict[str, Any], epoch_id: int) -> Optional[ActionCommand]:
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()

    raw_args = obj.get("args")
    if raw_args is None:
        raw_args = obj.get("arguments")

    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            args: dict[str, Any] = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            args = {}
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        args = {}

    # Collect flat extra fields into args if not nested under "args"/"arguments".
    for k, v in obj.items():
        if k not in _META_KEYS and k not in args:
            args[k] = v

    # Meta fields may occasionally be packed inside tool arguments.
    tier_raw = obj.get("tier") or args.pop("tier", None)
    tier = infer_command_tier(name, str(tier_raw) if tier_raw is not None else None)

    blend_raw = obj.get("blend_radius_m")
    if blend_raw is None and "blend_radius_m" in args:
        blend_raw = args.pop("blend_radius_m")
    if blend_raw is None:
        blend_radius_m = 0.025 if tier == "T1_BLENDABLE" else 0.0
    else:
        blend_radius_m = float(blend_raw)

    force_raw = obj.get("stop_on_force_n")
    if force_raw is None and "stop_on_force_n" in args:
        force_raw = args.pop("stop_on_force_n")
    stop_on_force_n = 8.0 if force_raw is None else float(force_raw)

    rationale = str(obj.get("rationale") or obj.get("thought") or "")

    return ActionCommand(
        cmd_id=str(obj.get("cmd_id") or make_id("cmd")),
        epoch_id=int(epoch_id),
        tier=tier,
        name=name,
        args=args,
        blend_radius_m=blend_radius_m,
        stop_on_force_n=stop_on_force_n,
        rationale=rationale,
    )


def _extract_json_candidates(text: str) -> list[Any]:
    """Extract JSON objects/arrays from raw text, fences, or Qwen XML tool tags."""
    candidates: list[Any] = []
    stripped = text.strip()
    if not stripped:
        return candidates

    # 1. Qwen3 XML <tool_call>{...}</tool_call> tags.
    xml_matches = _TOOL_CALL_RE.findall(stripped)
    if xml_matches:
        for block in xml_matches:
            try:
                candidates.append(json.loads(block))
            except ValueError:
                pass
        if candidates:
            return candidates

    # 2. Markdown code fences.
    fence_matches = _CODE_FENCE_RE.findall(stripped)
    for block in fence_matches:
        try:
            candidates.append(json.loads(block))
        except ValueError:
            pass
    if candidates:
        return candidates

    # 3. Whole text as JSON.
    try:
        candidates.append(json.loads(stripped))
        return candidates
    except ValueError:
        pass

    # 4. Balanced JSON object/array extraction from prose.
    decoder = json.JSONDecoder()
    idx = 0
    n = len(stripped)
    while idx < n:
        ch = stripped[idx]
        if ch in "{[":
            try:
                parsed, end_idx = decoder.raw_decode(stripped, idx)
                candidates.append(parsed)
                idx = end_idx
                continue
            except ValueError:
                pass
        idx += 1
    return candidates


def parse_action_commands(
    raw_text: str,
    tool_calls: Optional[list[dict[str, Any]]],
    epoch_id: int,
) -> list[ActionCommand]:
    """Parse OpenAI tool calls or concise JSON primitive output into ActionCommands."""
    commands: list[ActionCommand] = []

    if tool_calls:
        for call in tool_calls:
            fn = call.get("function") or {}
            name = fn.get("name")
            if not name:
                continue
            raw_args = fn.get("arguments", "{}")
            args_obj: dict[str, Any] = {}
            if isinstance(raw_args, dict):
                args_obj = dict(raw_args)
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        args_obj = loaded
                except ValueError:
                    args_obj = {}
            cmd = _command_from_obj({"name": name, "args": args_obj}, epoch_id=epoch_id)
            if cmd is not None:
                commands.append(cmd)
        if commands:
            return commands

    for cand in _extract_json_candidates(raw_text):
        if isinstance(cand, dict):
            if isinstance(cand.get("commands"), list):
                for item in cand["commands"]:
                    if isinstance(item, dict):
                        cmd = _command_from_obj(item, epoch_id=epoch_id)
                        if cmd is not None:
                            commands.append(cmd)
            else:
                cmd = _command_from_obj(cand, epoch_id=epoch_id)
                if cmd is not None:
                    commands.append(cmd)
        elif isinstance(cand, list):
            for item in cand:
                if isinstance(item, dict):
                    cmd = _command_from_obj(item, epoch_id=epoch_id)
                    if cmd is not None:
                        commands.append(cmd)
    return commands


class _StreamAccumulator:
    """Assembles OpenAI streaming SSE deltas (content, tool_calls, usage, TTFT)."""

    def __init__(self, start_t: float) -> None:
        self.start_t = start_t
        self.text_parts: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.ttft_ms: float = 0.0
        self.has_first_token: bool = False
        self.prompt_tokens: int = 0
        self.cached_tokens: int = 0
        self.completion_tokens: int = 0
        self.finish_reason: Optional[str] = None

    def add_chunk(self, chunk: dict[str, Any]) -> None:
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self.prompt_tokens = int(usage.get("prompt_tokens") or self.prompt_tokens)
            self.completion_tokens = int(usage.get("completion_tokens") or self.completion_tokens)
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict) and details.get("cached_tokens") is not None:
                self.cached_tokens = int(details["cached_tokens"])
            elif usage.get("cached_tokens") is not None:
                self.cached_tokens = int(usage["cached_tokens"])

        for choice in chunk.get("choices") or []:
            if (choice.get("index") or 0) != 0:
                continue
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str) and content:
                if not self.has_first_token:
                    self.has_first_token = True
                    self.ttft_ms = (time.monotonic() - self.start_t) * 1000.0
                self.text_parts.append(content)

            for piece in delta.get("tool_calls") or []:
                if not self.has_first_token:
                    self.has_first_token = True
                    self.ttft_ms = (time.monotonic() - self.start_t) * 1000.0
                self._merge_tool_call(piece)

            if choice.get("finish_reason"):
                self.finish_reason = str(choice["finish_reason"])

    def _merge_tool_call(self, piece: dict[str, Any]) -> None:
        idx = piece.get("index")
        if not isinstance(idx, int):
            seen = [
                i
                for i, c in self.tool_calls.items()
                if c.get("id") and c["id"] == piece.get("id")
            ]
            idx = (
                seen[0]
                if seen
                else (
                    len(self.tool_calls)
                    if piece.get("id") or not self.tool_calls
                    else max(self.tool_calls)
                )
            )
        call = self.tool_calls.setdefault(
            idx,
            {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
        )
        if piece.get("id"):
            call["id"] = piece["id"]
        if piece.get("type"):
            call["type"] = piece["type"]
        fn = piece.get("function") or {}
        if fn.get("name") and not call["function"]["name"]:
            call["function"]["name"] = fn["name"]
        if isinstance(fn.get("arguments"), str):
            call["function"]["arguments"] += fn["arguments"]

    @property
    def raw_text(self) -> str:
        return "".join(self.text_parts)

    @property
    def ordered_tool_calls(self) -> list[dict[str, Any]]:
        return [self.tool_calls[i] for i in sorted(self.tool_calls)]


class PreemptableVLLMClient:
    """Async OpenAI-compatible vLLM/SGLang streaming client conforming to `InferenceClient`."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:18080/v1",
        model: str = "fast-rua-qwen27b",
        api_key: str = "EMPTY",
        enable_thinking: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 256,
        timeout_s: float = 15.0,
        ema_alpha: float = 0.3,
        default_latency_ms: float = 350.0,
        send_abort_endpoint: bool = False,
        extra_body: Optional[dict[str, Any]] = None,
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._completions_url = f"{self.base_url}/chat/completions"
        self._abort_url = f"{self.base_url}/abort"
        self.model = model
        self.api_key = api_key
        self.enable_thinking = bool(enable_thinking)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.ema_alpha = float(ema_alpha)
        self.send_abort_endpoint = bool(send_abort_endpoint)
        self.tools = tools

        self.extra_body: dict[str, Any] = {
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking}
        }
        if extra_body:
            for k, v in extra_body.items():
                if k == "chat_template_kwargs" and isinstance(v, dict):
                    merged = dict(self.extra_body["chat_template_kwargs"])
                    merged.update(v)
                    self.extra_body["chat_template_kwargs"] = merged
                else:
                    self.extra_body[k] = v

        self._ema_latency_ms: float = float(default_latency_ms)
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._abort_reasons: dict[str, str] = {}
        self._http: Optional[httpx.AsyncClient] = None

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._http = httpx.AsyncClient(
                headers=headers,
                timeout=httpx.Timeout(self.timeout_s, connect=5.0),
                trust_env=False,
            )
        return self._http

    async def aclose(self) -> None:
        """Abort all active streams and close the underlying AsyncClient."""
        await self.abort_all(reason="client_closed")
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()

    async def close(self) -> None:
        """Alias for `aclose()` used by AsyncRUARunner cleanup."""
        await self.aclose()

    def build_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Build OpenAI chat completions streaming payload with Fast-RUA defaults."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.tools:
            payload["tools"] = self.tools
            payload["tool_choice"] = "auto"
        for k, v in self.extra_body.items():
            payload[k] = v
        return payload

    async def generate(
        self,
        messages: list[dict[str, Any]],
        epoch_id: int,
        request_id: str,
        *,
        snapshot: Optional[WorldSnapshot] = None,
        task_instruction: str = "",
    ) -> InferenceResponse:
        """Execute a streaming OpenAI chat completion that can be preempted mid-flight."""
        del snapshot, task_instruction  # Pure message-driven network inference.
        start_t = time.monotonic()
        cancel_event = asyncio.Event()
        acc = _StreamAccumulator(start_t)

        # Handle the case where abort_request arrived right before generate started.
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
        stream_task = asyncio.create_task(
            self._stream_request(messages, request_id, cancel_event, acc),
            name=f"vllm_stream_{request_id}",
        )
        self._active_tasks[request_id] = stream_task

        try:
            await stream_task
        except asyncio.CancelledError:
            elapsed_ms = (time.monotonic() - start_t) * 1000.0
            if request_id in self._abort_reasons or cancel_event.is_set():
                reason = self._abort_reasons.get(request_id, "aborted")
                return InferenceResponse(
                    request_id=request_id,
                    epoch_id=epoch_id,
                    commands=[],
                    raw_text=acc.raw_text,
                    latency_ms=elapsed_ms,
                    ttft_ms=acc.ttft_ms,
                    prompt_tokens=acc.prompt_tokens,
                    cached_tokens=acc.cached_tokens,
                    completion_tokens=acc.completion_tokens,
                    aborted=True,
                    abort_reason=reason,
                )
            # External cancellation of the caller itself: ensure stream task is cancelled and propagate.
            if not stream_task.done():
                stream_task.cancel()
            raise
        finally:
            self._active_tasks.pop(request_id, None)
            self._cancel_events.pop(request_id, None)
            self._abort_reasons.pop(request_id, None)

        elapsed_ms = (time.monotonic() - start_t) * 1000.0
        if cancel_event.is_set():
            return InferenceResponse(
                request_id=request_id,
                epoch_id=epoch_id,
                commands=[],
                raw_text=acc.raw_text,
                latency_ms=elapsed_ms,
                ttft_ms=acc.ttft_ms,
                prompt_tokens=acc.prompt_tokens,
                cached_tokens=acc.cached_tokens,
                completion_tokens=acc.completion_tokens,
                aborted=True,
                abort_reason=self._abort_reasons.get(request_id, "aborted"),
            )

        commands = parse_action_commands(acc.raw_text, acc.ordered_tool_calls, epoch_id=epoch_id)
        self._update_ema(elapsed_ms)

        return InferenceResponse(
            request_id=request_id,
            epoch_id=epoch_id,
            commands=commands,
            raw_text=acc.raw_text,
            latency_ms=elapsed_ms,
            ttft_ms=acc.ttft_ms,
            prompt_tokens=acc.prompt_tokens,
            cached_tokens=acc.cached_tokens,
            completion_tokens=acc.completion_tokens,
            aborted=False,
            abort_reason=None,
        )

    async def _stream_request(
        self,
        messages: list[dict[str, Any]],
        request_id: str,
        cancel_event: asyncio.Event,
        acc: _StreamAccumulator,
    ) -> None:
        client = self._get_http()
        payload = self.build_payload(messages)
        req_headers = {"X-Request-Id": request_id}

        async with client.stream(
            "POST",
            self._completions_url,
            json=payload,
            headers=req_headers,
        ) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")

            if "event-stream" not in content_type.lower():
                # Graceful fallback for non-streaming JSON endpoint.
                body = await response.aread()
                data = json.loads(body.decode("utf-8"))
                self._ingest_non_streaming(data, acc)
                return

            data_lines: list[str] = []
            async for line in response.aiter_lines():
                if cancel_event.is_set():
                    raise asyncio.CancelledError()
                if not line:
                    if data_lines:
                        done = self._process_sse_payload("\n".join(data_lines), acc)
                        data_lines.clear()
                        if done:
                            return
                    continue
                if line.startswith(":"):
                    continue
                field_name, _, value = line.partition(":")
                if field_name == "data":
                    data_lines.append(value[1:] if value.startswith(" ") else value)

            if data_lines:
                self._process_sse_payload("\n".join(data_lines), acc)

    @staticmethod
    def _process_sse_payload(payload_str: str, acc: _StreamAccumulator) -> bool:
        stripped = payload_str.strip()
        if not stripped:
            return False
        if stripped == "[DONE]":
            return True
        try:
            chunk = json.loads(stripped)
        except ValueError:
            return False
        if isinstance(chunk, dict):
            acc.add_chunk(chunk)
        return False

    @staticmethod
    def _ingest_non_streaming(data: dict[str, Any], acc: _StreamAccumulator) -> None:
        usage = data.get("usage")
        if isinstance(usage, dict):
            acc.prompt_tokens = int(usage.get("prompt_tokens") or 0)
            acc.completion_tokens = int(usage.get("completion_tokens") or 0)
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict) and details.get("cached_tokens") is not None:
                acc.cached_tokens = int(details["cached_tokens"])
            elif usage.get("cached_tokens") is not None:
                acc.cached_tokens = int(usage["cached_tokens"])
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, str) and content:
                acc.text_parts.append(content)
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                call = dict(tc)
                call.setdefault("index", idx)
                acc._merge_tool_call(call)
            acc.finish_reason = choices[0].get("finish_reason")
            acc.ttft_ms = (time.monotonic() - acc.start_t) * 1000.0

    async def abort_request(self, request_id: str, reason: str = "epoch_changed") -> bool:
        """Immediately cancel an in-flight SSE stream (and optionally notify /abort)."""
        task = self._active_tasks.get(request_id)
        event = self._cancel_events.get(request_id)
        if task is None and event is None:
            return False

        self._abort_reasons[request_id] = reason
        if event is not None:
            event.set()
        if task is not None and not task.done():
            task.cancel()

        if self.send_abort_endpoint:
            asyncio.create_task(self._post_abort_best_effort(request_id, reason))

        return True

    async def _post_abort_best_effort(self, request_id: str, reason: str) -> None:
        try:
            client = self._get_http()
            await client.post(
                self._abort_url,
                json={"request_id": request_id, "reason": reason},
                timeout=0.5,
            )
        except Exception:
            pass

    async def abort_all(self, reason: str = "epoch_changed") -> int:
        """Cancel all currently active inference requests."""
        request_ids = list(self._active_tasks.keys())
        aborted_count = 0
        for rid in request_ids:
            if await self.abort_request(rid, reason=reason):
                aborted_count += 1
        return aborted_count

    def _update_ema(self, latency_ms: float) -> None:
        self._ema_latency_ms = (
            self.ema_alpha * float(latency_ms) + (1.0 - self.ema_alpha) * self._ema_latency_ms
        )

    def get_ema_latency_ms(self) -> float:
        """Return exponential moving average of non-aborted inference latency in ms."""
        return round(self._ema_latency_ms, 2)
