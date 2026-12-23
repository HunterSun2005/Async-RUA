"""Preemptable Dual-Mode OpenAI-compatible vLLM / SGLang async SSE client (Async-RUA v1.3).

Defaults match Fast-RUA's non-thinking vLLM serving setup (`serving/serve_vllm.sh`):
- `base_url="http://127.0.0.1:18080/v1"`
- `model="fast-rua-qwen27b"`
- `enable_thinking=False` via `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`
- `max_tokens=4096`
- `stream=True`, `stream_options={"include_usage": True}`
- `send_abort_endpoint=False` (relies primarily on immediate TCP SSE stream closure
  + task cancellation without depending on non-existent upstream `POST /v1/abort`,
  with optional `abort_endpoint_path` for SGLang `/abort_request` or custom gateways)

Protocol modes (`protocol_mode`):
- `"native_json"` (default): Parses concise JSON primitive outputs, JSON `<tool_call>`,
  Qwen3 XML `<tool_call><function=...>`, and OpenAI SSE `delta.tool_calls`.
- `"fast_rua_python"` (Mode A): Auto-attaches `FAST_RUA_PYTHON_TOOLS` (`python(code)`
  and `finish(status, summary)`). For the v1.3 sandboxed Mode A runtime, call
  `generate_raw(...)` to obtain `RawInferenceReply` (`content`, `raw_tool_calls`,
  `finish_reason`, real token usage) without lossy AST lowering. Legacy `generate(...)`
  callers continue compiling via `python_compiler.compile_fast_rua_tool_call`.
- `"native_tools"` (Mode B): Auto-attaches `NATIVE_ASYNC_TOOLS` (all Tier 0/1/2
  primitives from `PRIMITIVE_REGISTRY`).
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Sequence

import httpx

from async_rua.contracts.types import (
    ActionCommand,
    CommandTier,
    InferenceResponse,
    SceneObject,
    WorldSnapshot,
    make_id,
)
from async_rua.perception_daemon.gpu_lease import GpuLease
from async_rua.scheduler.python_compiler import (
    FAST_RUA_PYTHON_TOOLS,
    NATIVE_ASYNC_TOOLS,
    compile_fast_rua_tool_call,
    compile_python_cell_to_commands,
)

ProtocolMode = Literal["native_json", "fast_rua_python", "native_tools", "action_line_v3"]

_VALID_PROTOCOL_MODES: frozenset[str] = frozenset(
    {"native_json", "fast_rua_python", "native_tools", "action_line_v3"}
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

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_QWEN_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)</function>", re.DOTALL)
_QWEN_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_PYTHON_FENCE_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_PROM_METRIC_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>\S+)(?:\s+\S+)?\s*$"
)
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')

_VLLM_PREFIX_HITS_METRICS: tuple[str, ...] = (
    "vllm:prefix_cache_hits_total",
    "vllm:gpu_prefix_cache_hits_total",
)
_VLLM_PREFIX_QUERIES_METRICS: tuple[str, ...] = (
    "vllm:prefix_cache_queries_total",
    "vllm:gpu_prefix_cache_queries_total",
)


def _derive_metrics_url(base_url: str) -> str:
    """Derive Prometheus ``{server_root}/metrics`` URL from an OpenAI ``base_url``."""
    stripped = base_url.rstrip("/")
    if stripped.endswith("/v1"):
        return f"{stripped[:-3]}/metrics"
    return f"{stripped}/metrics"


def _sum_prometheus_series(
    entries: Sequence[tuple[dict[str, str], float]],
    model_name: Optional[str],
) -> Optional[float]:
    if not entries:
        return None
    if model_name:
        matched = [val for labels, val in entries if labels.get("model_name") == model_name]
        if matched:
            return float(sum(matched))
    return float(sum(val for _, val in entries))


def parse_vllm_prefix_cache_metrics(
    metrics_text: str,
    *,
    model_name: Optional[str] = None,
) -> tuple[Optional[float], Optional[float]]:
    """Parse ``vllm:prefix_cache_hits_total`` and ``vllm:prefix_cache_queries_total`` from Prometheus text."""
    wanted = set(_VLLM_PREFIX_HITS_METRICS) | set(_VLLM_PREFIX_QUERIES_METRICS)
    series: dict[str, list[tuple[dict[str, str], float]]] = {name: [] for name in wanted}

    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_METRIC_LINE_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        if name not in series:
            continue
        try:
            val = float(m.group("value"))
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        labels_raw = m.group("labels") or ""
        labels = dict(_PROM_LABEL_RE.findall(labels_raw)) if labels_raw else {}
        series[name].append((labels, val))

    hits: Optional[float] = None
    for metric_name in _VLLM_PREFIX_HITS_METRICS:
        hits = _sum_prometheus_series(series[metric_name], model_name)
        if hits is not None:
            break

    queries: Optional[float] = None
    for metric_name in _VLLM_PREFIX_QUERIES_METRICS:
        queries = _sum_prometheus_series(series[metric_name], model_name)
        if queries is not None:
            break

    return hits, queries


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


def _unwrap_xml_param_value(raw: str) -> str:
    """Strip ONLY the single wrapper newline adjacent to `<parameter=...>` tags."""
    val = raw
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]
    return val


def _parse_xml_param_typed(fn_name: str, param_name: str, raw_val: str) -> Any:
    unwrapped = _unwrap_xml_param_value(raw_val)
    if fn_name.strip().lower() == "python" and param_name.strip().lower() == "code":
        return unwrapped
    stripped = unwrapped.strip()
    if not stripped:
        return ""
    try:
        return json.loads(stripped)
    except ValueError:
        return stripped


def extract_qwen_xml_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract tool calls from Qwen3/Qwen3.8 XML `<tool_call>` blocks (both XML and JSON forms).

    Supports:
    - Qwen3.8 XML format:
      `<tool_call><function=python><parameter=code>...</parameter></function></tool_call>`
    - Qwen3 JSON format:
      `<tool_call>{"name": "move_to", "arguments": {...}}</tool_call>`
    - Standalone `<function=...>...</function>` fallback if `<tool_call>` wrapper was stripped.
    """
    stripped = text.strip()
    if not stripped:
        return []

    calls: list[dict[str, Any]] = []
    blocks = _TOOL_CALL_BLOCK_RE.findall(stripped)
    if not blocks and "<function=" in stripped:
        blocks = [stripped]

    for block in blocks:
        inner = block.strip()
        if not inner:
            continue

        # 1. Qwen3.8 XML `<function=name><parameter=k>v</parameter></function>` format.
        func_matches = _QWEN_XML_FUNC_RE.findall(inner)
        if func_matches:
            for fn_name, fn_body in func_matches:
                fn_clean = fn_name.strip()
                if not fn_clean:
                    continue
                params: dict[str, Any] = {}
                for p_name, p_raw in _QWEN_XML_PARAM_RE.findall(fn_body):
                    params[p_name.strip()] = _parse_xml_param_typed(fn_clean, p_name, p_raw)
                calls.append(
                    {
                        "id": f"xml_call_{len(calls)}",
                        "type": "function",
                        "function": {
                            "name": fn_clean,
                            "arguments": json.dumps(params, ensure_ascii=False),
                        },
                    }
                )
            continue

        # 2. JSON `<tool_call>{"name": ..., "arguments": ...}</tool_call>` format.
        try:
            obj = json.loads(inner)
        except ValueError:
            continue

        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            if not isinstance(item, dict):
                continue
            fn_name = item.get("name")
            if not isinstance(fn_name, str) or not fn_name.strip():
                continue
            raw_args = item.get("arguments")
            if raw_args is None:
                raw_args = item.get("args")
            if isinstance(raw_args, dict):
                args_dict = dict(raw_args)
            elif isinstance(raw_args, str):
                try:
                    loaded = json.loads(raw_args)
                    args_dict = loaded if isinstance(loaded, dict) else {}
                except ValueError:
                    args_dict = {}
            else:
                args_dict = {
                    k: v
                    for k, v in item.items()
                    if k not in ("name", "arguments", "args")
                }
            # Preserve meta fields (tier, blend_radius_m, stop_on_force_n, rationale) if present.
            for meta_key in ("tier", "blend_radius_m", "stop_on_force_n", "rationale", "cmd_id"):
                if meta_key in item and meta_key not in args_dict:
                    args_dict[meta_key] = item[meta_key]
            calls.append(
                {
                    "id": f"json_call_{len(calls)}",
                    "type": "function",
                    "function": {
                        "name": fn_name.strip(),
                        "arguments": json.dumps(args_dict, ensure_ascii=False),
                    },
                }
            )

    return calls


def strip_qwen_xml_tool_calls(text: str) -> str:
    """Remove Qwen3/Qwen3.8 XML `<tool_call>` blocks from prose content."""
    if not text:
        return ""
    cleaned = _TOOL_CALL_BLOCK_RE.sub("", text)
    if cleaned == text and "<function=" in text:
        cleaned = _QWEN_XML_FUNC_RE.sub("", text)
    return cleaned.strip()


def _normalize_raw_tool_calls(
    calls: Sequence[dict[str, Any]],
    request_id: str,
) -> list[dict[str, Any]]:
    """Return OpenAI-compliant tool_call dicts with non-empty ids and JSON string arguments."""
    out: list[dict[str, Any]] = []
    for idx, call in enumerate(calls):
        fn = call.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            args_str = raw_args
        elif raw_args is None:
            args_str = "{}"
        else:
            args_str = json.dumps(raw_args, ensure_ascii=False)
        raw_id = call.get("id")
        if isinstance(raw_id, str) and raw_id.strip() and not raw_id.startswith(("xml_call_", "json_call_")):
            call_id = raw_id.strip()
        else:
            call_id = f"call_{request_id}_{idx}"
        out.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    return out


@dataclass(slots=True)
class RawInferenceReply:
    """Raw streaming/non-streaming LLM completion for multi-turn sandbox Mode A sessions."""

    request_id: str
    epoch_id: int
    content: str
    raw_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: Optional[str] = None
    raw_text: str = ""
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    aborted: bool = False
    abort_reason: Optional[str] = None
    reasoning: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "epoch_id": int(self.epoch_id),
            "content": self.content,
            "raw_text": self.raw_text,
            "raw_tool_calls": list(self.raw_tool_calls),
            "finish_reason": self.finish_reason,
            "latency_ms": round(float(self.latency_ms), 2),
            "ttft_ms": round(float(self.ttft_ms), 2),
            "prompt_tokens": int(self.prompt_tokens),
            "cached_tokens": int(self.cached_tokens),
            "completion_tokens": int(self.completion_tokens),
            "aborted": bool(self.aborted),
            "abort_reason": self.abort_reason,
            "reasoning": self.reasoning,
        }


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

    rationale = str(obj.get("rationale") or obj.get("thought") or args.pop("rationale", "") or "")
    cmd_id = str(obj.get("cmd_id") or args.pop("cmd_id", "") or make_id("cmd"))

    return ActionCommand(
        cmd_id=cmd_id,
        epoch_id=int(epoch_id),
        tier=tier,
        name=name,
        args=args,
        blend_radius_m=blend_radius_m,
        stop_on_force_n=stop_on_force_n,
        rationale=rationale,
    )


def _extract_json_candidates(text: str) -> list[Any]:
    """Extract JSON objects/arrays from raw text or markdown code fences."""
    candidates: list[Any] = []
    stripped = text.strip()
    if not stripped:
        return candidates

    # 1. Markdown code fences.
    fence_matches = _CODE_FENCE_RE.findall(stripped)
    for block in fence_matches:
        try:
            candidates.append(json.loads(block))
        except ValueError:
            pass
    if candidates:
        return candidates

    # 2. Whole text as JSON.
    try:
        candidates.append(json.loads(stripped))
        return candidates
    except ValueError:
        pass

    # 3. Balanced JSON object/array extraction from prose.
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


def _decode_tool_call_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            loaded = json.loads(raw_args)
            if isinstance(loaded, dict):
                return loaded
        except ValueError:
            return {}
    return {}


def parse_action_commands(
    raw_text: str,
    tool_calls: Optional[list[dict[str, Any]]],
    epoch_id: int,
    *,
    protocol_mode: ProtocolMode = "native_json",
    scene_objects: Sequence[SceneObject] = (),
    default_blend_radius_m: float = 0.03,
) -> list[ActionCommand]:
    """Parse OpenAI tool calls, Qwen3.8 XML tool calls, Fast-RUA `python(code)`, or JSON into ActionCommands."""
    if protocol_mode == "action_line_v3":
        # Late binding and dispatch belong exclusively to StreamingEngineV3.
        return []
    commands: list[ActionCommand] = []

    effective_tool_calls: list[dict[str, Any]] = list(tool_calls or [])
    if not effective_tool_calls and raw_text:
        effective_tool_calls = extract_qwen_xml_tool_calls(raw_text)

    if effective_tool_calls:
        for call in effective_tool_calls:
            fn = call.get("function") or {}
            name = fn.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            norm_name = name.strip().lower()
            args_obj = _decode_tool_call_args(fn.get("arguments", "{}"))

            if protocol_mode == "fast_rua_python" or norm_name in ("python", "finish"):
                compiled = compile_fast_rua_tool_call(
                    name,
                    args_obj,
                    epoch_id=epoch_id,
                    scene_objects=scene_objects,
                    default_blend_radius_m=default_blend_radius_m,
                )
                if compiled:
                    commands.extend(compiled)
                    continue
                if norm_name in ("python", "finish"):
                    continue

            cmd = _command_from_obj({"name": name.strip(), "args": args_obj}, epoch_id=epoch_id)
            if cmd is not None:
                commands.append(cmd)
        return commands

    # Mode A fallback: raw ```python ... ``` cell without XML/JSON tool wrapper.
    if protocol_mode == "fast_rua_python" and raw_text:
        py_fences = _PYTHON_FENCE_RE.findall(raw_text)
        if py_fences:
            for block in py_fences:
                commands.extend(
                    compile_python_cell_to_commands(
                        block,
                        epoch_id=epoch_id,
                        scene_objects=scene_objects,
                        default_blend_radius_m=default_blend_radius_m,
                    )
                )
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
        self.reply: RawInferenceReply | InferenceResponse | None = None
        self.on_text_chunk: Optional[Callable[[str], None]] = None
        self.on_first_token: Optional[Callable[[], None]] = None
        self.text_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.ttft_ms: float = 0.0
        self.has_first_token: bool = False
        self.prompt_tokens: int = 0
        self.cached_tokens: int = 0
        self.has_explicit_cached_tokens: bool = False
        self.completion_tokens: int = 0
        self.finish_reason: Optional[str] = None

    def _ingest_usage(self, usage: dict[str, Any]) -> None:
        if usage.get("prompt_tokens") is not None:
            self.prompt_tokens = int(usage["prompt_tokens"])
        if usage.get("completion_tokens") is not None:
            self.completion_tokens = int(usage["completion_tokens"])
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            self.cached_tokens = int(details["cached_tokens"])
            self.has_explicit_cached_tokens = True
        elif usage.get("cached_tokens") is not None:
            self.cached_tokens = int(usage["cached_tokens"])
            self.has_explicit_cached_tokens = True
        elif usage.get("prompt_cache_hit_tokens") is not None:
            self.cached_tokens = int(usage["prompt_cache_hit_tokens"])
            self.has_explicit_cached_tokens = True

    def first_token(self) -> None:
        if not self.has_first_token:
            self.has_first_token = True
            self.ttft_ms = (time.monotonic() - self.start_t) * 1000.0
            if self.on_first_token:
                self.on_first_token()

    def add_chunk(self, chunk: dict[str, Any]) -> None:
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self._ingest_usage(usage)

        for choice in chunk.get("choices") or []:
            if (choice.get("index") or 0) != 0:
                continue
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content")
            if not isinstance(reasoning, str) or not reasoning:
                reasoning = delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                self.first_token()
                self.reasoning_parts.append(reasoning)

            content = delta.get("content")
            if isinstance(content, str) and content:
                self.first_token()
                self.text_parts.append(content)
                if self.on_text_chunk:
                    self.on_text_chunk(content)

            for piece in delta.get("tool_calls") or []:
                self.first_token()
                self._merge_tool_call(piece)

            if choice.get("finish_reason") is not None:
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
    def reasoning_text(self) -> Optional[str]:
        joined = "".join(self.reasoning_parts)
        return joined if joined else None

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
        max_tokens: int = 4096,
        timeout_s: float = 15.0,
        ema_alpha: float = 0.3,
        default_latency_ms: float = 350.0,
        send_abort_endpoint: bool = False,
        abort_endpoint_path: str = "/abort",
        protocol_mode: ProtocolMode = "native_json",
        default_blend_radius_m: float = 0.03,
        extra_body: Optional[dict[str, Any]] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        scrape_metrics_prefix_cache: bool = True,
        gpu_lease: Optional[GpuLease] = None,
        on_text_chunk: Optional[Callable[[str], None]] = None,
    ) -> None:
        if protocol_mode not in _VALID_PROTOCOL_MODES:
            raise ValueError(
                f"Invalid protocol_mode={protocol_mode!r}; expected one of {sorted(_VALID_PROTOCOL_MODES)}"
            )
        self.base_url = base_url.rstrip("/")
        self._completions_url = f"{self.base_url}/chat/completions"
        self.gpu_lease = gpu_lease
        self.on_text_chunk = on_text_chunk
        self._metrics_task: Optional[asyncio.Task[None]] = None
        self._metrics_url = _derive_metrics_url(self.base_url)
        self.scrape_metrics_prefix_cache = bool(scrape_metrics_prefix_cache)
        self.abort_endpoint_path = str(abort_endpoint_path)
        if self.abort_endpoint_path.startswith(("http://", "https://")):
            self._abort_url = self.abort_endpoint_path
        else:
            self._abort_url = f"{self.base_url}/{self.abort_endpoint_path.lstrip('/')}"
        self.model = model
        self.api_key = api_key
        self.enable_thinking = bool(enable_thinking)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.ema_alpha = float(ema_alpha)
        self.send_abort_endpoint = bool(send_abort_endpoint)
        self.protocol_mode: ProtocolMode = protocol_mode
        self.default_blend_radius_m = float(default_blend_radius_m)

        if tools is not None:
            self.tools: Optional[list[dict[str, Any]]] = list(tools)
        elif self.protocol_mode == "fast_rua_python":
            self.tools = list(FAST_RUA_PYTHON_TOOLS)
        elif self.protocol_mode == "native_tools":
            self.tools = list(NATIVE_ASYNC_TOOLS)
        else:
            self.tools = None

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
        self._abort_start_ts: dict[str, float] = {}
        self._last_abort_latency_ms: float = 0.0
        self._abort_latencies_ms: list[float] = []
        self._last_finish_reason: Optional[str] = None
        self._last_metrics_prefix_hits: Optional[float] = None
        self._last_metrics_prefix_queries: Optional[float] = None
        self._http: Optional[httpx.AsyncClient] = None

    @property
    def last_finish_reason(self) -> Optional[str]:
        """Finish reason reported by the server for the most recent request."""
        return self._last_finish_reason

    @property
    def abort_latency_ms(self) -> float:
        """Most recent measured abort latency (ms) from abort call to TCP stream close."""
        return self._last_abort_latency_ms

    @property
    def last_abort_latency_ms(self) -> float:
        """Alias for `abort_latency_ms`."""
        return self._last_abort_latency_ms

    def get_abort_latencies_ms(self) -> list[float]:
        """Return all recorded real abort latencies (ms)."""
        return list(self._abort_latencies_ms)

    def get_mean_abort_latency_ms(self) -> float:
        """Return mean recorded real abort latency (ms), or 0.0 if none."""
        if not self._abort_latencies_ms:
            return 0.0
        return round(sum(self._abort_latencies_ms) / len(self._abort_latencies_ms), 3)

    def _finalize_abort_latency(self, request_id: str) -> None:
        t0 = self._abort_start_ts.pop(request_id, None)
        if t0 is not None:
            ms = round(max(0.0, (time.monotonic() - t0) * 1000.0), 3)
            self._last_abort_latency_ms = ms
            self._abort_latencies_ms.append(ms)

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
        if self._metrics_task and not self._metrics_task.done():
            try:
                await asyncio.wait_for(
                    asyncio.gather(self._metrics_task, return_exceptions=True), timeout=0.05
                )
            except asyncio.TimeoutError:
                pass  # wait_for cancels the outstanding scrape on timeout.
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()

    async def close(self) -> None:
        """Alias for `aclose()` used by AsyncRUARunner cleanup."""
        await self.aclose()

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        """Build OpenAI chat completions streaming payload with Fast-RUA defaults."""
        effective_tools = self.tools if tools is None else tools
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if effective_tools:
            payload["tools"] = effective_tools
            payload["tool_choice"] = "auto"
        for k, v in self.extra_body.items():
            payload[k] = v
        return payload

    async def _execute_stream(
        self,
        messages: list[dict[str, Any]],
        request_id: str,
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        on_text_chunk: Optional[Callable[[str], None]] = None,
    ) -> tuple[_StreamAccumulator, float, bool, Optional[str]]:
        """Run one preemptable HTTP SSE stream and return `(acc, elapsed_ms, aborted, abort_reason)`."""
        start_t = time.monotonic()
        cancel_event = asyncio.Event()
        acc = _StreamAccumulator(start_t)

        # Handle the case where abort_request arrived right before generation started.
        if request_id in self._abort_reasons:
            reason = self._abort_reasons.pop(request_id)
            self._finalize_abort_latency(request_id)
            return acc, 0.0, True, reason

        lease = self.gpu_lease
        acc.on_text_chunk = on_text_chunk or self.on_text_chunk
        if lease:
            lease.set_phase("PREFILL", request_id)
            acc.on_first_token = lambda: lease.set_phase("DECODE", request_id)
        self._cancel_events[request_id] = cancel_event
        stream_task = asyncio.create_task(
            self._stream_request(
                messages,
                request_id,
                cancel_event,
                acc,
                tools=tools,
                max_tokens=max_tokens,
            ),
            name=f"vllm_stream_{request_id}",
        )
        self._active_tasks[request_id] = stream_task

        try:
            await stream_task
        except asyncio.CancelledError:
            elapsed_ms = (time.monotonic() - start_t) * 1000.0
            if request_id in self._abort_reasons or cancel_event.is_set():
                reason = self._abort_reasons.get(request_id, "aborted")
                self._finalize_abort_latency(request_id)
                return acc, elapsed_ms, True, reason
            if not stream_task.done():
                stream_task.cancel()
            raise
        except httpx.HTTPError:
            if request_id in self._abort_reasons or cancel_event.is_set():
                elapsed_ms = (time.monotonic() - start_t) * 1000.0
                reason = self._abort_reasons.get(request_id, "aborted")
                self._finalize_abort_latency(request_id)
                return acc, elapsed_ms, True, reason
            raise
        finally:
            if lease:
                lease.set_phase("IDLE", request_id)
            self._active_tasks.pop(request_id, None)
            self._cancel_events.pop(request_id, None)
            self._abort_reasons.pop(request_id, None)
            self._abort_start_ts.pop(request_id, None)

        elapsed_ms = (time.monotonic() - start_t) * 1000.0
        if cancel_event.is_set():
            self._finalize_abort_latency(request_id)
            return acc, elapsed_ms, True, self._abort_reasons.get(request_id, "aborted")

        self._last_finish_reason = acc.finish_reason
        self._update_ema(elapsed_ms)
        if (self.scrape_metrics_prefix_cache and acc.prompt_tokens > 0
                and not acc.has_explicit_cached_tokens
                and (self._metrics_task is None or self._metrics_task.done())):
            # At most one scrape outstanding. Never wait on metrics in the action loop.
            self._metrics_task = asyncio.create_task(self._maybe_populate_cached_tokens_from_metrics(acc))
            if self.protocol_mode != "action_line_v3" and acc.on_text_chunk is None:
                # Legacy callers read local Prometheus counters immediately on return.
                await asyncio.wait({self._metrics_task}, timeout=.01)
        return acc, elapsed_ms, False, None

    async def _maybe_populate_cached_tokens_from_metrics(
        self, acc: _StreamAccumulator
    ) -> None:
        """Best-effort ``GET {server_root}/metrics`` fallback when vLLM omits ``prompt_tokens_details``."""
        if (
            not self.scrape_metrics_prefix_cache
            or acc.prompt_tokens <= 0
            or acc.cached_tokens > 0
            or acc.has_explicit_cached_tokens
        ):
            return

        try:
            client = self._get_http()
            resp = await client.get(
                self._metrics_url,
                timeout=0.25,
                headers={"Accept": "text/plain"},
            )
            if resp.status_code != 200:
                return
            hits, queries = parse_vllm_prefix_cache_metrics(
                resp.text, model_name=self.model
            )
        except Exception:
            return

        if hits is None:
            return

        prev_hits = self._last_metrics_prefix_hits
        prev_queries = self._last_metrics_prefix_queries
        self._last_metrics_prefix_hits = hits
        if queries is not None:
            self._last_metrics_prefix_queries = queries

        prompt_tokens = int(acc.prompt_tokens)
        if prev_hits is None:
            if queries is not None:
                if queries <= prompt_tokens * 1.15 and 0.0 <= hits <= queries + 1e-6:
                    delta_hits = hits
                    delta_queries: Optional[float] = queries
                else:
                    return
            elif 0.0 <= hits <= prompt_tokens:
                delta_hits = hits
                delta_queries = None
            else:
                return
        else:
            delta_hits = hits - prev_hits
            delta_queries = (
                (queries - prev_queries)
                if (queries is not None and prev_queries is not None)
                else None
            )
            if delta_hits < 0.0 or (delta_queries is not None and delta_queries < 0.0):
                if (
                    queries is not None
                    and queries <= prompt_tokens * 1.15
                    and 0.0 <= hits <= queries + 1e-6
                ):
                    delta_hits = hits
                    delta_queries = queries
                else:
                    return

        if delta_hits <= 0.0:
            return

        if (
            delta_queries is not None
            and delta_queries > 0.0
            and delta_queries > prompt_tokens * 1.15
        ):
            hit_ratio = min(1.0, max(0.0, delta_hits / delta_queries))
            estimated = int(round(hit_ratio * prompt_tokens))
        else:
            estimated = int(round(delta_hits))

        acc.cached_tokens = max(0, min(prompt_tokens, estimated))
        if acc.reply is not None:
            acc.reply.cached_tokens = acc.cached_tokens

    async def stream_action_lines(
        self, messages: list[dict[str, Any]], *, epoch_id: int, request_id: str,
        on_text_chunk: Optional[Callable[[str], None]] = None,
    ) -> RawInferenceReply:
        """Pass unbuffered text deltas to the engine, leaving newline framing to its parser."""
        return await self.generate_raw(messages, epoch_id=epoch_id, request_id=request_id,
                                       tools=[], on_text_chunk=on_text_chunk)

    async def generate_raw(
        self,
        messages: list[dict[str, Any]],
        *,
        epoch_id: int,
        request_id: str,
        tools: Optional[list[dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        on_text_chunk: Optional[Callable[[str], None]] = None,
    ) -> RawInferenceReply:
        """Execute a preemptable streaming request returning raw content, tool calls, and finish_reason."""
        acc, elapsed_ms, aborted, abort_reason = await self._execute_stream(
            messages,
            request_id,
            on_text_chunk=on_text_chunk,
            tools=tools,
            max_tokens=max_tokens,
        )
        if aborted:
            return RawInferenceReply(
                request_id=request_id,
                epoch_id=epoch_id,
                content=acc.raw_text,
                raw_text=acc.raw_text,
                raw_tool_calls=[],
                finish_reason=acc.finish_reason,
                latency_ms=elapsed_ms,
                ttft_ms=acc.ttft_ms,
                prompt_tokens=acc.prompt_tokens,
                cached_tokens=acc.cached_tokens,
                completion_tokens=acc.completion_tokens,
                aborted=True,
                abort_reason=abort_reason,
                reasoning=acc.reasoning_text,
            )

        raw_text = acc.raw_text
        if acc.ordered_tool_calls:
            raw_tool_calls = _normalize_raw_tool_calls(acc.ordered_tool_calls, request_id)
            content = raw_text
        else:
            extracted = extract_qwen_xml_tool_calls(raw_text) if raw_text else []
            if extracted:
                raw_tool_calls = _normalize_raw_tool_calls(extracted, request_id)
                content = strip_qwen_xml_tool_calls(raw_text)
            else:
                raw_tool_calls = []
                content = raw_text

        acc.reply = RawInferenceReply(
            request_id=request_id,
            epoch_id=epoch_id,
            content=content,
            raw_text=raw_text,
            raw_tool_calls=raw_tool_calls,
            finish_reason=acc.finish_reason,
            latency_ms=elapsed_ms,
            ttft_ms=acc.ttft_ms,
            prompt_tokens=acc.prompt_tokens,
            cached_tokens=acc.cached_tokens,
            completion_tokens=acc.completion_tokens,
            aborted=False,
            abort_reason=None,
            reasoning=acc.reasoning_text,
        )
        return acc.reply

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
        """Execute a streaming OpenAI chat completion that can be preempted mid-flight."""
        del task_instruction
        scene_objects: Sequence[SceneObject] = (
            snapshot.scene_objects if snapshot is not None else ()
        )
        acc, elapsed_ms, aborted, abort_reason = await self._execute_stream(
            messages,
            request_id,
            on_text_chunk=on_text_chunk,
        )
        if aborted:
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
                abort_reason=abort_reason,
            )

        commands = parse_action_commands(
            acc.raw_text,
            acc.ordered_tool_calls,
            epoch_id=epoch_id,
            protocol_mode=self.protocol_mode,
            scene_objects=scene_objects,
            default_blend_radius_m=self.default_blend_radius_m,
        )

        acc.reply = InferenceResponse(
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
        return acc.reply

    async def _stream_request(
        self,
        messages: list[dict[str, Any]],
        request_id: str,
        cancel_event: asyncio.Event,
        acc: _StreamAccumulator,
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        client = self._get_http()
        payload = self.build_payload(messages, tools=tools, max_tokens=max_tokens)
        req_headers = {"X-Request-Id": request_id}

        async with client.stream(
            "POST",
            self._completions_url,
            json=payload,
            headers=req_headers,
        ) as response:
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            if response.status_code == 400:
                # Keep the validation error available after the SSE stream closes.
                await response.aread()
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")

            if "event-stream" not in content_type.lower():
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
            acc._ingest_usage(usage)
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            reasoning = msg.get("reasoning_content")
            if not isinstance(reasoning, str) or not reasoning:
                reasoning = msg.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                acc.reasoning_parts.append(reasoning)
            content = msg.get("content")
            if isinstance(content, str) and content:
                acc.first_token()
                acc.text_parts.append(content)
                if acc.on_text_chunk:
                    acc.on_text_chunk(content)
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                call = dict(tc)
                call.setdefault("index", idx)
                acc._merge_tool_call(call)
            fr = choices[0].get("finish_reason")
            acc.finish_reason = str(fr) if fr is not None else None
            acc.ttft_ms = (time.monotonic() - acc.start_t) * 1000.0

    async def abort_request(self, request_id: str, reason: str = "epoch_changed") -> bool:
        """Immediately cancel an in-flight SSE TCP stream and measure real abort latency."""
        task = self._active_tasks.get(request_id)
        event = self._cancel_events.get(request_id)
        if task is None and event is None:
            return False

        self._abort_reasons[request_id] = reason
        self._abort_start_ts[request_id] = time.monotonic()
        if event is not None:
            event.set()
        if task is not None and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.05)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass

        self._finalize_abort_latency(request_id)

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
