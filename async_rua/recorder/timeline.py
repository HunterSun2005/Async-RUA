"""Unified monotonic_ns multi-stream timeline recorder & offline deterministic replayer.

Implements `TimelineRecorder` (conforming to `async_rua.contracts.interfaces.EventRecorder`)
with streaming JSONL persistence + self-describing MCAP-style JSON envelope export, and
`TimelineReplayer` for schema/monotonicity validation, parallel stream reconstruction,
quantitative analytics (including inter-command idle gaps), ASCII Gantt visualization,
and deterministic step-by-step callback replay.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, TextIO, Union

from async_rua.contracts.types import RecordEvent, RecordStream, make_id, now_ns

CORE_STREAMS: tuple[RecordStream, ...] = (
    "perception",
    "inference",
    "flush",
    "execution",
)

ALL_STREAMS: tuple[RecordStream, ...] = (
    "perception",
    "inference",
    "flush",
    "execution",
    "snapshot",
    "scheduler",
    "fault",
)

VALID_STREAMS_SET: frozenset[str] = frozenset(ALL_STREAMS)

MCAP_SCHEMA_VERSION = "async_rua.mcap.v1"

STREAM_CHANNELS: dict[RecordStream, dict[str, Any]] = {
    "perception": {
        "channel_id": 1,
        "topic": "/async_rua/perception",
        "stream": "perception",
        "message_encoding": "json",
        "schema_id": 1,
        "description": "10-30 Hz 3D perception tracking, Re-ID, and target displacement events",
    },
    "inference": {
        "channel_id": 2,
        "topic": "/async_rua/inference",
        "stream": "inference",
        "message_encoding": "json",
        "schema_id": 1,
        "description": "Preemptable LLM inference lifecycle (request, TTFT, completion, abort)",
    },
    "flush": {
        "channel_id": 3,
        "topic": "/async_rua/flush",
        "stream": "flush",
        "message_encoding": "json",
        "schema_id": 1,
        "description": "Atomic epoch transitions, L1/L2/L3 safety flushes, and Tier 2 barrier checks",
    },
    "execution": {
        "channel_id": 4,
        "topic": "/async_rua/execution",
        "stream": "execution",
        "message_encoding": "json",
        "schema_id": 1,
        "description": "Low-level motion primitive dispatch, Tier 1 blending, completion, and aborts",
    },
    "snapshot": {
        "channel_id": 5,
        "topic": "/async_rua/snapshot",
        "stream": "snapshot",
        "message_encoding": "json",
        "schema_id": 1,
        "description": "Time-aligned atomic WorldSnapshot assembly and multi-modal clock skew",
    },
    "scheduler": {
        "channel_id": 6,
        "topic": "/async_rua/scheduler",
        "stream": "scheduler",
        "message_encoding": "json",
        "schema_id": 1,
        "description": "Asynchronous lookahead trigger scheduler and pipeline coordination",
    },
    "fault": {
        "channel_id": 7,
        "topic": "/async_rua/fault",
        "stream": "fault",
        "message_encoding": "json",
        "schema_id": 1,
        "description": "Injected faults, watchdog errors, and recovery diagnostics",
    },
}

RECORD_EVENT_JSON_SCHEMA: dict[str, Any] = {
    "schema_id": 1,
    "name": "async_rua.RecordEvent",
    "encoding": "jsonschema",
    "data": {
        "type": "object",
        "required": ["monotonic_ns", "stream", "event_type", "epoch_id", "payload"],
        "properties": {
            "monotonic_ns": {"type": "integer", "minimum": 0},
            "stream": {"type": "string", "enum": list(ALL_STREAMS)},
            "event_type": {"type": "string", "minLength": 1},
            "epoch_id": {"type": "integer", "minimum": 0},
            "payload": {"type": "object"},
        },
    },
}

_EXEC_START_TYPES: frozenset[str] = frozenset(
    {
        "cmd_started",
        "command_started",
        "dispatched",
        "dispatch",
        "cmd_dispatched",
        "command_dispatched",
        "motion_started",
        "blended",
        "cmd_blended",
        "start",
    }
)

_EXEC_END_TYPES: frozenset[str] = frozenset(
    {
        "cmd_completed",
        "command_completed",
        "completed",
        "cmd_settled",
        "command_settled",
        "settled",
        "seg_settled",
        "motion_completed",
        "cmd_finished",
        "finished",
        "cmd_aborted",
        "command_aborted",
        "aborted",
        "end",
    }
)

_EXEC_IGNORED_STATUSES: frozenset[str] = frozenset(
    {"noop", "rejected_stale_epoch", "rejected_barrier"}
)

_EXEC_IGNORED_TYPES: frozenset[str] = frozenset(
    {
        "keep_going",
        "wait",
        "done",
        "done_signaled",
        "noop",
        "rejected",
        "rejected_stale_epoch",
        "rejected_barrier",
    }
)

_INF_START_TYPES: frozenset[str] = frozenset(
    {
        "started",
        "request_started",
        "inference_started",
        "generate_started",
        "start",
        "dispatched",
    }
)

_INF_END_TYPES: frozenset[str] = frozenset(
    {
        "finished",
        "completed",
        "request_completed",
        "request_finished",
        "inference_completed",
        "inference_finished",
        "request_aborted",
        "inference_aborted",
        "aborted",
        "end",
    }
)


@dataclass(slots=True)
class _ExecutionSpan:
    cmd_key: str
    start_ns: int
    end_ns: int
    started_by_blend: bool = False
    ended_by_blend: bool = False


@dataclass(slots=True)
class _InferenceSpan:
    req_key: str
    start_ns: int
    end_ns: int
    aborted: bool = False


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or contiguous [start_ns, end_ns] intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda p: (p[0], p[1]))
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _sanitize_for_json(value: Any) -> Any:
    """Convert arbitrary Python/NumPy objects into JSON-safe immutable copies."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize_for_json(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return f"<bytes len={len(value)}>"
    if isinstance(value, Path):
        return str(value)
    # Handle dataclasses/contracts with to_dict() and numpy scalars/arrays without importing numpy.
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _sanitize_for_json(to_dict())
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _sanitize_for_json(tolist())
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _sanitize_for_json(item())
        except Exception:
            pass
    return str(value)


class TimelineRecorder:
    """Thread-safe multi-stream monotonic_ns timeline recorder.

    Conforms to `async_rua.contracts.interfaces.EventRecorder`.
    Writes streaming JSONL to disk with buffered flushing and supports self-describing
    MCAP-style JSON envelope export (`.mcap.json`).
    """

    def __init__(
        self,
        output_path: Optional[Union[str, Path]] = None,
        *,
        episode_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        flush_every: int = 32,
        keep_in_memory: bool = True,
        max_memory_events: Optional[int] = 100_000,
        mcap_export_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if flush_every < 1:
            raise ValueError("flush_every must be >= 1")
        if max_memory_events is not None and max_memory_events < 1:
            raise ValueError("max_memory_events must be >= 1 or None")

        self._lock = threading.RLock()
        self._output_path: Optional[Path] = Path(output_path) if output_path is not None else None
        self._mcap_export_path: Optional[Path] = (
            Path(mcap_export_path) if mcap_export_path is not None else None
        )
        self._episode_id: str = episode_id or make_id("ep")
        self._metadata: dict[str, Any] = _sanitize_for_json(dict(metadata or {}))
        self._flush_every: int = int(flush_every)
        self._keep_in_memory: bool = bool(keep_in_memory)
        self._max_memory_events: Optional[int] = (
            int(max_memory_events) if max_memory_events is not None else None
        )

        self._events: deque[RecordEvent] = deque(maxlen=self._max_memory_events)
        self._buffer: list[str] = []
        self._event_count: int = 0
        self._last_auto_ns: int = 0
        self._created_ns: int = now_ns()
        self._closed: bool = False
        self._fh: Optional[TextIO] = None

        if self._output_path is not None:
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self._output_path.open("w", encoding="utf-8")

    # ------------------------------------------------------------------
    # Context manager & properties
    # ------------------------------------------------------------------

    def __enter__(self) -> "TimelineRecorder":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def output_path(self) -> Optional[Path]:
        return self._output_path

    @property
    def episode_id(self) -> str:
        return self._episode_id

    @property
    def event_count(self) -> int:
        with self._lock:
            return self._event_count

    @property
    def max_memory_events(self) -> Optional[int]:
        return self._max_memory_events

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    # ------------------------------------------------------------------
    # EventRecorder Protocol implementation
    # ------------------------------------------------------------------

    def record(
        self,
        stream: RecordStream,
        event_type: str,
        epoch_id: int,
        payload: dict[str, Any],
        monotonic_ns: Optional[int] = None,
    ) -> RecordEvent:
        """Thread-safely append a timestamped RecordEvent to memory and buffered JSONL."""
        if stream not in VALID_STREAMS_SET:
            raise ValueError(f"Unknown RecordStream: {stream!r}")
        if not event_type:
            raise ValueError("event_type must be a non-empty string")

        clean_payload = _sanitize_for_json(dict(payload or {}))

        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot record to a closed TimelineRecorder")

            if monotonic_ns is None:
                ts = now_ns()
                if ts < self._last_auto_ns:
                    ts = self._last_auto_ns
                self._last_auto_ns = ts
            else:
                ts = int(monotonic_ns)
                if ts < 0:
                    raise ValueError(f"monotonic_ns must be non-negative, got {ts}")

            evt = RecordEvent(
                monotonic_ns=ts,
                stream=stream,
                event_type=str(event_type),
                epoch_id=int(epoch_id),
                payload=clean_payload,
            )

            self._event_count += 1
            if self._keep_in_memory:
                self._events.append(evt)

            if self._fh is not None:
                line = json.dumps(evt.to_dict(), ensure_ascii=False, separators=(",", ":"))
                self._buffer.append(line + "\n")
                if len(self._buffer) >= self._flush_every:
                    self._flush_locked()

            return evt

    def flush(self) -> None:
        """Flush buffered JSONL records to disk."""
        with self._lock:
            if self._closed:
                return
            self._flush_locked()

    def close(self) -> None:
        """Flush all pending records, close output JSONL file, and optionally write MCAP JSON."""
        mcap_path: Optional[Path] = None
        with self._lock:
            if self._closed:
                return
            self._flush_locked()
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            mcap_path = self._mcap_export_path
            self._closed = True

        if mcap_path is not None:
            self.export_mcap_json(mcap_path)

    def get_events(self, stream: Optional[RecordStream] = None) -> list[RecordEvent]:
        """Return in-memory events recorded so far (optionally filtered by stream)."""
        with self._lock:
            if stream is None:
                return list(self._events)
            return [evt for evt in self._events if evt.stream == stream]

    # ------------------------------------------------------------------
    # MCAP-style self-describing JSON envelope export
    # ------------------------------------------------------------------

    def export_mcap_json(
        self, path: Optional[Union[str, Path]] = None
    ) -> dict[str, Any]:
        """Build (and optionally write to `.mcap.json`) a self-describing MCAP-style envelope.

        If `keep_in_memory=False` was used and `output_path` exists on disk, events are read
        back from the JSONL file so the export is always complete.
        """
        with self._lock:
            if not self._closed:
                self._flush_locked()
            memory_complete = self._keep_in_memory and len(self._events) == self._event_count
            if memory_complete:
                events = list(self._events)
            elif self._output_path is not None and self._output_path.exists():
                events = TimelineReplayer.from_jsonl(self._output_path).raw_events
            else:
                events = list(self._events)
            episode_id = self._episode_id
            metadata = dict(self._metadata)
            created_ns = self._created_ns

        ordered = sorted(events, key=lambda e: e.monotonic_ns)
        t0_ns = ordered[0].monotonic_ns if ordered else 0
        t_end_ns = ordered[-1].monotonic_ns if ordered else 0
        duration_s = (t_end_ns - t0_ns) / 1e9 if len(ordered) >= 2 else 0.0

        stream_counts: dict[str, int] = {s: 0 for s in CORE_STREAMS}
        channel_counts: dict[str, int] = {}
        epoch_set: set[int] = set()
        messages: list[dict[str, Any]] = []

        for seq, evt in enumerate(ordered):
            ch = STREAM_CHANNELS[evt.stream]
            ch_id = ch["channel_id"]
            stream_counts[evt.stream] = stream_counts.get(evt.stream, 0) + 1
            channel_counts[str(ch_id)] = channel_counts.get(str(ch_id), 0) + 1
            epoch_set.add(evt.epoch_id)
            messages.append(
                {
                    "channel_id": ch_id,
                    "sequence": seq,
                    "log_time_ns": int(evt.monotonic_ns),
                    "publish_time_ns": int(evt.monotonic_ns),
                    "stream": evt.stream,
                    "epoch_id": int(evt.epoch_id),
                    "event_type": evt.event_type,
                    "data": evt.payload,
                }
            )

        envelope: dict[str, Any] = {
            "format": "mcap-json-envelope",
            "schema_version": MCAP_SCHEMA_VERSION,
            "episode_id": episode_id,
            "created_monotonic_ns": created_ns,
            "metadata": metadata,
            "schemas": [RECORD_EVENT_JSON_SCHEMA],
            "channels": [dict(STREAM_CHANNELS[s]) for s in ALL_STREAMS],
            "statistics": {
                "message_count": len(messages),
                "t0_ns": t0_ns,
                "t_end_ns": t_end_ns,
                "duration_s": round(duration_s, 6),
                "stream_counts": stream_counts,
                "channel_message_counts": channel_counts,
                "epoch_ids": sorted(epoch_set),
            },
            "messages": messages,
        }

        if path is not None:
            out = Path(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(envelope, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        return envelope

    def _flush_locked(self) -> None:
        if self._fh is not None and self._buffer:
            self._fh.writelines(self._buffer)
            self._buffer.clear()
            self._fh.flush()


@dataclass(slots=True)
class TimelineValidationResult:
    """Result of validating schema compliance and monotonic_ns ordering."""

    is_valid: bool
    total_events: int
    is_monotonic: bool
    is_per_stream_monotonic: bool
    out_of_order_indices: list[int] = field(default_factory=list)
    schema_errors: list[str] = field(default_factory=list)
    streams_present: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TimelineAnalytics:
    """Quantitative analytics computed from a multi-stream timeline recording."""

    total_events: int
    t0_ns: int
    t_end_ns: int
    duration_s: float
    stream_counts: dict[str, int]
    epoch_ids: list[int]
    epoch_transitions: list[dict[str, Any]]
    flush_count: int
    flush_events: list[dict[str, Any]]
    aborted_request_count: int
    aborted_requests: list[dict[str, Any]]
    idle_gaps_ms: list[float]
    mean_idle_gap_ms: float
    max_idle_gap_ms: float
    inference_overlapped_with_execution_count: int = 0
    total_overlap_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TimelineReplayer:
    """Offline loader, validator, analyzer, visualizer, and deterministic replayer."""

    def __init__(
        self,
        source: Union[str, Path, Sequence[RecordEvent]],
        *,
        strict: bool = True,
    ) -> None:
        self._schema_errors: list[str] = []
        self._metadata: dict[str, Any] = {}
        self._source_path: Optional[Path] = None

        if isinstance(source, (str, Path)):
            path = Path(source)
            self._source_path = path
            raw_events, errors, metadata = self._load_path(path, strict=strict)
            self._raw_events = raw_events
            self._schema_errors.extend(errors)
            self._metadata = metadata
        else:
            self._raw_events = list(source)
            self._schema_errors.extend(self._validate_event_objects(self._raw_events))

        # Stable sort preserves original sequence for identical monotonic_ns timestamps.
        self._sorted_events: list[RecordEvent] = sorted(
            self._raw_events, key=lambda e: e.monotonic_ns
        )

    @classmethod
    def from_jsonl(
        cls, path: Union[str, Path], *, strict: bool = True
    ) -> "TimelineReplayer":
        """Load a recorded `.jsonl` timeline from disk."""
        return cls(Path(path), strict=strict)

    @classmethod
    def from_mcap_json(
        cls, path: Union[str, Path], *, strict: bool = True
    ) -> "TimelineReplayer":
        """Load an exported `.mcap.json` self-describing envelope from disk."""
        return cls(Path(path), strict=strict)

    @classmethod
    def from_events(cls, events: Sequence[RecordEvent]) -> "TimelineReplayer":
        """Construct a TimelineReplayer directly from in-memory RecordEvents."""
        return cls(list(events))

    # ------------------------------------------------------------------
    # Properties & stream reconstruction
    # ------------------------------------------------------------------

    @property
    def raw_events(self) -> list[RecordEvent]:
        """Events in exact disk/input order."""
        return list(self._raw_events)

    @property
    def events(self) -> list[RecordEvent]:
        """Events stably sorted by monotonic_ns."""
        return list(self._sorted_events)

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    @property
    def t0_ns(self) -> int:
        return self._sorted_events[0].monotonic_ns if self._sorted_events else 0

    @property
    def t_end_ns(self) -> int:
        return self._sorted_events[-1].monotonic_ns if self._sorted_events else 0

    @property
    def duration_s(self) -> float:
        if len(self._sorted_events) < 2:
            return 0.0
        return (self.t_end_ns - self.t0_ns) / 1e9

    def get_stream(self, stream: RecordStream) -> list[RecordEvent]:
        """Return monotonically ordered events for a single stream."""
        return [e for e in self._sorted_events if e.stream == stream]

    def get_parallel_timelines(
        self, *, include_empty_core: bool = True
    ) -> dict[str, list[RecordEvent]]:
        """Reconstruct parallel timelines for the 4+ concurrent streams."""
        timelines: dict[str, list[RecordEvent]] = {}
        if include_empty_core:
            for s in CORE_STREAMS:
                timelines[s] = []
        for evt in self._sorted_events:
            timelines.setdefault(evt.stream, []).append(evt)
        return timelines

    def reconstruct_four_timelines(self) -> dict[str, list[RecordEvent]]:
        """Reconstruct the 4 core concurrent timelines sorted by monotonic_ns.

        Always returns keys `"perception"`, `"inference"`, `"flush"`, and `"execution"`.
        """
        timelines: dict[str, list[RecordEvent]] = {s: [] for s in CORE_STREAMS}
        for evt in self._sorted_events:
            if evt.stream in timelines:
                timelines[evt.stream].append(evt)
        return timelines

    @property
    def streams(self) -> dict[str, list[RecordEvent]]:
        """Convenience property returning reconstructed parallel timelines."""
        return self.get_parallel_timelines()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> TimelineValidationResult:
        """Validate schema compliance and monotonic timestamp ordering."""
        schema_errors = list(self._schema_errors)
        schema_errors.extend(self._validate_event_objects(self._raw_events))
        # Deduplicate while preserving order.
        schema_errors = list(dict.fromkeys(schema_errors))

        out_of_order: list[int] = []
        prev_ns: Optional[int] = None
        last_stream_ns: dict[str, int] = {}
        per_stream_ok = True
        streams_seen: set[str] = set()

        for idx, evt in enumerate(self._raw_events):
            streams_seen.add(evt.stream)
            if prev_ns is not None and evt.monotonic_ns < prev_ns:
                out_of_order.append(idx)
            prev_ns = evt.monotonic_ns

            s_prev = last_stream_ns.get(evt.stream)
            if s_prev is not None and evt.monotonic_ns < s_prev:
                per_stream_ok = False
            last_stream_ns[evt.stream] = evt.monotonic_ns

        is_monotonic = len(out_of_order) == 0
        is_valid = len(schema_errors) == 0 and is_monotonic
        return TimelineValidationResult(
            is_valid=is_valid,
            total_events=len(self._raw_events),
            is_monotonic=is_monotonic,
            is_per_stream_monotonic=per_stream_ok,
            out_of_order_indices=out_of_order,
            schema_errors=schema_errors,
            streams_present=sorted(streams_seen),
        )

    # ------------------------------------------------------------------
    # Quantitative analytics
    # ------------------------------------------------------------------

    def get_flush_events(self) -> list[RecordEvent]:
        """Return all flush trigger events on the `"flush"` stream."""
        flushes: list[RecordEvent] = []
        for evt in self._sorted_events:
            if evt.stream != "flush":
                continue
            if evt.event_type in ("flush_triggered", "flush") or (
                "old_epoch" in evt.payload and "new_epoch" in evt.payload
            ):
                flushes.append(evt)
        return flushes

    def get_aborted_requests(self) -> list[RecordEvent]:
        """Return all aborted inference request events on the `"inference"` stream."""
        aborted: list[RecordEvent] = []
        for evt in self._sorted_events:
            if evt.stream != "inference":
                continue
            etype = evt.event_type.lower()
            if (
                "abort" in etype
                or evt.payload.get("aborted") is True
                or evt.payload.get("status") == "aborted"
            ):
                aborted.append(evt)
        return aborted

    def get_epoch_transitions(self) -> list[dict[str, Any]]:
        """Extract all epoch transitions (explicit flush events + any implicit epoch jumps)."""
        t0 = self.t0_ns
        transitions: list[dict[str, Any]] = []
        seen_pairs: set[tuple[int, int]] = set()

        for evt in self.get_flush_events():
            old_ep = int(evt.payload.get("old_epoch", max(0, evt.epoch_id - 1)))
            new_ep = int(evt.payload.get("new_epoch", evt.epoch_id))
            seen_pairs.add((old_ep, new_ep))
            transitions.append(
                {
                    "monotonic_ns": evt.monotonic_ns,
                    "rel_ms": round((evt.monotonic_ns - t0) / 1e6, 3),
                    "old_epoch": old_ep,
                    "new_epoch": new_ep,
                    "level": evt.payload.get("level"),
                    "reason": evt.payload.get("reason", ""),
                    "stream": evt.stream,
                }
            )

        max_epoch: Optional[int] = None
        for evt in self._sorted_events:
            if max_epoch is None:
                max_epoch = evt.epoch_id
                continue
            if evt.epoch_id > max_epoch:
                pair = (max_epoch, evt.epoch_id)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    transitions.append(
                        {
                            "monotonic_ns": evt.monotonic_ns,
                            "rel_ms": round((evt.monotonic_ns - t0) / 1e6, 3),
                            "old_epoch": max_epoch,
                            "new_epoch": evt.epoch_id,
                            "level": evt.payload.get("level"),
                            "reason": evt.payload.get("reason", evt.event_type),
                            "stream": evt.stream,
                        }
                    )
                max_epoch = evt.epoch_id

        transitions.sort(key=lambda item: (item["monotonic_ns"], item["new_epoch"]))
        return transitions

    def _extract_execution_spans(self) -> list[_ExecutionSpan]:
        """Extract ordered physical motion execution spans from the `"execution"` stream."""
        exec_events = self.get_stream("execution")
        if not exec_events:
            return []

        # Map cmd_key -> [start_ns, end_ns, started_by_blend, ended_by_blend]
        spans_by_cmd: dict[str, list[Any]] = {}
        order_keys: list[str] = []

        for idx, evt in enumerate(exec_events):
            payload = evt.payload
            status = str(payload.get("status", "")).lower()
            cmd_name = str(payload.get("name", payload.get("cmd_name", ""))).lower()
            etype = evt.event_type.lower()

            if (
                status in _EXEC_IGNORED_STATUSES
                or status.startswith("rejected")
                or payload.get("tier") == "T0_READONLY"
                or etype in _EXEC_IGNORED_TYPES
                or cmd_name in ("keep_going", "wait", "done")
                or "rejected" in etype
                or "noop" in etype
            ):
                continue

            raw_cmd_id = payload.get("cmd_id") or payload.get("seg_id")
            cmd_key = str(raw_cmd_id) if raw_cmd_id else f"__anon_{idx}"
            if cmd_key not in spans_by_cmd:
                spans_by_cmd[cmd_key] = [None, None, False, False]
                order_keys.append(cmd_key)

            rec = spans_by_cmd[cmd_key]
            ts = evt.monotonic_ns
            dur_ms = float(payload.get("duration_ms", 0.0) or 0.0)
            dur_ns = int(round(dur_ms * 1_000_000.0)) if dur_ms > 0.0 else 0

            is_blended = "blend" in etype or status == "blended" or payload.get("blended") is True
            is_start = etype in _EXEC_START_TYPES or status in ("accepted", "started")
            is_end = etype in _EXEC_END_TYPES or (not is_start and status in ("completed", "aborted"))

            if is_blended:
                if rec[0] is None:
                    rec[0] = ts
                    rec[2] = True
                    if dur_ns > 0:
                        rec[1] = ts + dur_ns
                else:
                    if rec[1] is None or ts > rec[1]:
                        rec[1] = ts
                    rec[3] = True
            elif is_start and not is_end:
                if rec[0] is None or ts < rec[0]:
                    rec[0] = ts
                if dur_ns > 0 and (rec[1] is None or ts + dur_ns > rec[1]):
                    rec[1] = ts + dur_ns
            elif is_end:
                if rec[1] is None or ts > rec[1]:
                    rec[1] = ts
                if rec[0] is None and dur_ns > 0:
                    rec[0] = max(0, ts - dur_ns)
                elif rec[0] is None:
                    rec[0] = ts
            else:
                if rec[0] is None:
                    rec[0] = ts
                if rec[1] is None or ts + dur_ns > rec[1]:
                    rec[1] = ts + dur_ns

        spans: list[_ExecutionSpan] = []
        for cmd_key in order_keys:
            start_ns, end_ns, started_blend, ended_blend = spans_by_cmd[cmd_key]
            if start_ns is None and end_ns is None:
                continue
            s = start_ns if start_ns is not None else end_ns
            e = end_ns if end_ns is not None else start_ns
            assert s is not None and e is not None
            if e < s:
                e = s
            spans.append(
                _ExecutionSpan(
                    cmd_key=cmd_key,
                    start_ns=s,
                    end_ns=e,
                    started_by_blend=bool(started_blend),
                    ended_by_blend=bool(ended_blend),
                )
            )

        spans.sort(key=lambda sp: (sp.start_ns, sp.end_ns))
        return spans

    def _extract_inference_spans(self) -> list[_InferenceSpan]:
        """Extract ordered inference generation spans from the `"inference"` stream."""
        inf_events = self.get_stream("inference")
        if not inf_events:
            return []

        # Map req_key -> [start_ns, end_ns, aborted]
        spans_by_req: dict[str, list[Any]] = {}
        order_keys: list[str] = []

        for idx, evt in enumerate(inf_events):
            payload = evt.payload
            etype = evt.event_type.lower()
            raw_req_id = payload.get("request_id")
            req_key = str(raw_req_id) if raw_req_id else f"__inf_{idx}"
            if req_key not in spans_by_req:
                spans_by_req[req_key] = [None, None, False]
                order_keys.append(req_key)

            rec = spans_by_req[req_key]
            ts = evt.monotonic_ns
            lat_ms = float(payload.get("latency_ms", 0.0) or 0.0)
            lat_ns = int(round(lat_ms * 1_000_000.0)) if lat_ms > 0.0 else 0

            is_aborted = (
                "abort" in etype
                or payload.get("aborted") is True
                or str(payload.get("status", "")).lower() == "aborted"
            )
            if is_aborted:
                rec[2] = True

            is_start = etype in _INF_START_TYPES
            is_end = (
                etype in _INF_END_TYPES
                or "abort" in etype
                or "finish" in etype
                or "complete" in etype
            )

            if is_start and not is_end:
                if rec[0] is None or ts < rec[0]:
                    rec[0] = ts
                if lat_ns > 0 and (rec[1] is None or ts + lat_ns > rec[1]):
                    rec[1] = ts + lat_ns
            elif is_end:
                if rec[1] is None or ts > rec[1]:
                    rec[1] = ts
                if rec[0] is None and lat_ns > 0:
                    rec[0] = max(0, ts - lat_ns)
                elif rec[0] is None:
                    rec[0] = ts
            else:
                if rec[0] is None:
                    rec[0] = ts
                if rec[1] is None or ts > rec[1]:
                    rec[1] = ts

        spans: list[_InferenceSpan] = []
        for req_key in order_keys:
            start_ns, end_ns, aborted = spans_by_req[req_key]
            if start_ns is None and end_ns is None:
                continue
            s = start_ns if start_ns is not None else end_ns
            e = end_ns if end_ns is not None else start_ns
            assert s is not None and e is not None
            if e < s:
                e = s
            spans.append(
                _InferenceSpan(
                    req_key=req_key,
                    start_ns=s,
                    end_ns=e,
                    aborted=bool(aborted),
                )
            )

        spans.sort(key=lambda sp: (sp.start_ns, sp.end_ns))
        return spans

    def compute_idle_gaps_ms(self) -> list[float]:
        """Compute inter-command execution idle gaps (ms) strictly from monotonic_ns timestamps.

        Supports paired start/end events per `cmd_id` and single summary events with `duration_ms`.
        Genuine overlapping blends (`next_start_ns <= prev_end_ns`) naturally yield `0.0` ms,
        while any real delay between consecutive commands is reported honestly regardless of
        `"blended"` status tags.
        """
        spans = self._extract_execution_spans()
        if len(spans) < 2:
            return []

        gaps: list[float] = []
        for idx in range(len(spans) - 1):
            prev_span = spans[idx]
            next_span = spans[idx + 1]
            gap_ms = max(0.0, (next_span.start_ns - prev_span.end_ns) / 1e6)
            gaps.append(round(gap_ms, 3))
        return gaps

    def compute_parallel_overlap_metrics(self) -> dict[str, Any]:
        """Compute Skydive parallel overlap metrics between `"inference"` and `"execution"` spans."""
        exec_spans = self._extract_execution_spans()
        inf_spans = self._extract_inference_spans()
        merged_exec = _merge_intervals([(sp.start_ns, sp.end_ns) for sp in exec_spans])

        overlapped_req_ids: list[str] = []
        overlap_segments: list[tuple[int, int]] = []

        for inf in inf_spans:
            has_overlap = False
            for es, ee in merged_exec:
                if ee < inf.start_ns:
                    continue
                if es > inf.end_ns:
                    break
                if inf.end_ns > inf.start_ns and ee > es:
                    ov_s = max(inf.start_ns, es)
                    ov_e = min(inf.end_ns, ee)
                    if ov_e > ov_s:
                        has_overlap = True
                        overlap_segments.append((ov_s, ov_e))
                elif inf.end_ns == inf.start_ns and ee > es and es <= inf.start_ns <= ee:
                    has_overlap = True
            if has_overlap:
                overlapped_req_ids.append(inf.req_key)

        merged_overlaps = _merge_intervals(overlap_segments)
        total_overlap_ms = sum((e - s) / 1e6 for s, e in merged_overlaps)
        ratio = (
            len(overlapped_req_ids) / len(inf_spans)
            if inf_spans
            else 0.0
        )

        return {
            "total_inference_spans": len(inf_spans),
            "total_execution_spans": len(exec_spans),
            "inference_overlapped_with_execution_count": len(overlapped_req_ids),
            "overlapped_request_ids": overlapped_req_ids,
            "total_overlap_ms": round(total_overlap_ms, 3),
            "inference_overlap_ratio": round(ratio, 4),
        }

    def verify_replay_completeness(
        self,
        *,
        jsonl_path: Optional[Union[str, Path]] = None,
        mcap_path: Optional[Union[str, Path]] = None,
    ) -> dict[str, Any]:
        """Verify monotonic timestamps, JSONL/MCAP round-trip fidelity, 4-stream integrity, and overlap metrics."""
        validation = self.validate()
        all_non_negative = all(
            isinstance(evt.monotonic_ns, int) and evt.monotonic_ns >= 0
            for evt in self._raw_events
        )

        # Verify lossless JSONL round-trip of all recorded events.
        jsonl_roundtrip_ok = True
        try:
            for evt in self._sorted_events:
                encoded = json.dumps(evt.to_dict(), ensure_ascii=False, separators=(",", ":"))
                decoded = RecordEvent.from_dict(json.loads(encoded))
                if decoded.to_dict() != evt.to_dict():
                    jsonl_roundtrip_ok = False
                    break
        except Exception:
            jsonl_roundtrip_ok = False

        # Verify lossless MCAP-style JSON envelope round-trip of all recorded events.
        mcap_roundtrip_ok = True
        try:
            temp_rec = TimelineRecorder(output_path=None)
            for evt in self._sorted_events:
                temp_rec.record(
                    evt.stream,
                    evt.event_type,
                    evt.epoch_id,
                    evt.payload,
                    monotonic_ns=evt.monotonic_ns,
                )
            envelope = temp_rec.export_mcap_json()
            temp_rec.close()
            msgs = envelope.get("messages", [])
            if len(msgs) != len(self._sorted_events):
                mcap_roundtrip_ok = False
            else:
                for evt, msg in zip(self._sorted_events, msgs):
                    rebuilt = RecordEvent(
                        monotonic_ns=int(msg["log_time_ns"]),
                        stream=msg["stream"],
                        event_type=str(msg["event_type"]),
                        epoch_id=int(msg["epoch_id"]),
                        payload=dict(msg.get("data") or {}),
                    )
                    if rebuilt.to_dict() != evt.to_dict():
                        mcap_roundtrip_ok = False
                        break
        except Exception:
            mcap_roundtrip_ok = False

        # Check on-disk JSONL / MCAP parity when paths are provided or discoverable.
        resolved_jsonl = Path(jsonl_path) if jsonl_path is not None else (
            self._source_path
            if (self._source_path is not None and self._source_path.suffix == ".jsonl")
            else None
        )
        resolved_mcap: Optional[Path] = Path(mcap_path) if mcap_path is not None else None
        if resolved_mcap is None and self._source_path is not None:
            if self._source_path.name.endswith(".mcap.json"):
                resolved_mcap = self._source_path
            elif self._source_path.suffix == ".jsonl":
                candidate_mcap = self._source_path.with_suffix(".mcap.json")
                if candidate_mcap.exists():
                    resolved_mcap = candidate_mcap

        disk_jsonl_parity_ok: Optional[bool] = None
        if resolved_jsonl is not None and resolved_jsonl.exists():
            reloaded_jsonl = TimelineReplayer.from_jsonl(resolved_jsonl)
            disk_jsonl_parity_ok = [e.to_dict() for e in reloaded_jsonl.events] == [
                e.to_dict() for e in self._sorted_events
            ]

        disk_mcap_parity_ok: Optional[bool] = None
        if resolved_mcap is not None and resolved_mcap.exists():
            reloaded_mcap = TimelineReplayer.from_mcap_json(resolved_mcap)
            disk_mcap_parity_ok = [e.to_dict() for e in reloaded_mcap.events] == [
                e.to_dict() for e in self._sorted_events
            ]

        four_streams = self.reconstruct_four_timelines()
        four_stream_counts = {s: len(four_streams[s]) for s in CORE_STREAMS}
        overlap = self.compute_parallel_overlap_metrics()
        idle_gaps = self.compute_idle_gaps_ms()
        mean_gap = round(sum(idle_gaps) / len(idle_gaps), 3) if idle_gaps else 0.0
        max_gap = round(max(idle_gaps), 3) if idle_gaps else 0.0

        disk_ok = (disk_jsonl_parity_ok is not False) and (disk_mcap_parity_ok is not False)
        complete = (
            validation.is_valid
            and all_non_negative
            and jsonl_roundtrip_ok
            and mcap_roundtrip_ok
            and disk_ok
        )

        return {
            "complete": complete,
            "total_events": len(self._sorted_events),
            "is_valid": validation.is_valid,
            "is_monotonic": validation.is_monotonic,
            "is_per_stream_monotonic": validation.is_per_stream_monotonic,
            "all_timestamps_non_negative": all_non_negative,
            "schema_errors": list(validation.schema_errors),
            "jsonl_roundtrip_ok": jsonl_roundtrip_ok,
            "mcap_roundtrip_ok": mcap_roundtrip_ok,
            "disk_jsonl_parity_ok": disk_jsonl_parity_ok,
            "disk_mcap_parity_ok": disk_mcap_parity_ok,
            "four_stream_counts": four_stream_counts,
            "streams_present": list(validation.streams_present),
            "idle_gaps_ms": idle_gaps,
            "mean_idle_gap_ms": mean_gap,
            "max_idle_gap_ms": max_gap,
            **overlap,
        }

    def compute_analytics(self) -> TimelineAnalytics:
        """Compute full quantitative analytics across all concurrent streams."""
        timelines = self.get_parallel_timelines(include_empty_core=True)
        stream_counts = {name: len(evts) for name, evts in timelines.items()}
        epoch_ids = sorted({evt.epoch_id for evt in self._sorted_events})
        epoch_transitions = self.get_epoch_transitions()
        flush_evts = self.get_flush_events()
        aborted_evts = self.get_aborted_requests()
        idle_gaps = self.compute_idle_gaps_ms()
        mean_gap = round(sum(idle_gaps) / len(idle_gaps), 3) if idle_gaps else 0.0
        max_gap = round(max(idle_gaps), 3) if idle_gaps else 0.0
        overlap = self.compute_parallel_overlap_metrics()

        return TimelineAnalytics(
            total_events=len(self._sorted_events),
            t0_ns=self.t0_ns,
            t_end_ns=self.t_end_ns,
            duration_s=round(self.duration_s, 6),
            stream_counts=stream_counts,
            epoch_ids=epoch_ids,
            epoch_transitions=epoch_transitions,
            flush_count=len(flush_evts),
            flush_events=[e.to_dict() for e in flush_evts],
            aborted_request_count=len(aborted_evts),
            aborted_requests=[e.to_dict() for e in aborted_evts],
            idle_gaps_ms=idle_gaps,
            mean_idle_gap_ms=mean_gap,
            max_idle_gap_ms=max_gap,
            inference_overlapped_with_execution_count=int(
                overlap["inference_overlapped_with_execution_count"]
            ),
            total_overlap_ms=float(overlap["total_overlap_ms"]),
        )

    # ------------------------------------------------------------------
    # ASCII Gantt timeline visualization
    # ------------------------------------------------------------------

    def render_timeline_summary(
        self, *, width: int = 60, max_event_lines: int = 40
    ) -> str:
        """Render a text/ASCII Gantt-style summary of overlapping concurrent streams."""
        width = max(16, int(width))
        analytics = self.compute_analytics()
        lines: list[str] = []
        lines.append("=== Async-RUA Multi-Stream Timeline Summary ===")
        lines.append(
            f"Events: {analytics.total_events} | "
            f"Duration: {analytics.duration_s * 1000.0:.1f} ms ({analytics.duration_s:.3f} s) | "
            f"Epochs: {analytics.epoch_ids} | "
            f"Flushes: {analytics.flush_count} | "
            f"Aborted Inf: {analytics.aborted_request_count}"
        )
        lines.append(
            f"Idle Gaps (ms): count={len(analytics.idle_gaps_ms)}, "
            f"mean={analytics.mean_idle_gap_ms:.2f}, max={analytics.max_idle_gap_ms:.2f} | "
            f"Overlapped Inf: {analytics.inference_overlapped_with_execution_count} "
            f"({analytics.total_overlap_ms:.1f} ms)"
        )

        if not self._sorted_events:
            lines.append("(empty timeline)")
            return "\n".join(lines)

        t0 = self.t0_ns
        span_ns = max(1, self.t_end_ns - t0)
        timelines = self.get_parallel_timelines(include_empty_core=True)

        # Ordered list of streams: core 4 first, then any additional streams present.
        ordered_streams: list[str] = list(CORE_STREAMS)
        for s in sorted(timelines.keys()):
            if s not in ordered_streams:
                ordered_streams.append(s)

        lines.append("")
        lines.append(f"{'STREAM':<11} | {'0.0ms':<{width - 10}}{span_ns / 1e6:>10.1f}ms")
        lines.append(f"{'-' * 11}-+-{'-' * width}")

        for stream in ordered_streams:
            row = ["."] * width
            evts = timelines.get(stream, [])
            for evt in evts:
                pos = int(((evt.monotonic_ns - t0) / span_ns) * (width - 1))
                pos = max(0, min(width - 1, pos))
                marker = self._marker_for_event(evt)
                # Preserve high-priority markers (flush/abort/estop) over routine ticks.
                if row[pos] in (".", "p", "P", "*"):
                    row[pos] = marker
                elif marker in ("E", "F", "!", "X", "x"):
                    row[pos] = marker
            lines.append(f"{stream:<11} | {''.join(row)} ({len(evts)})")

        lines.append("")
        lines.append(
            "Legend: P=perception  I=inference  X=inf_abort  !=L1  F=L2  E=L3  "
            ">=exec_start  +=exec_done  x=exec_abort  *=other"
        )
        lines.append("")
        lines.append("Chronological Events (relative to t0_ns):")

        shown = self._sorted_events[:max_event_lines]
        for evt in shown:
            rel_ms = (evt.monotonic_ns - t0) / 1e6
            detail = self._brief_payload(evt)
            lines.append(
                f"  +{rel_ms:8.2f} ms | E{evt.epoch_id:<2d} | {evt.stream:<10s} | "
                f"{evt.event_type:<20s} | {detail}"
            )
        remaining = len(self._sorted_events) - len(shown)
        if remaining > 0:
            lines.append(f"  ... ({remaining} more events omitted)")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Deterministic offline step-by-step replay
    # ------------------------------------------------------------------

    def replay(
        self,
        handlers: Union[
            Callable[[RecordEvent], None],
            Mapping[str, Callable[[RecordEvent], None]],
        ],
        speed: float = 0.0,
        *,
        streams: Optional[Sequence[RecordStream]] = None,
    ) -> int:
        """Deterministically replay recorded events in monotonic_ns order.

        Args:
            handlers: Either a single callback(event) invoked for every event, or a
                mapping `{stream_name: callback}` (optionally including `"*"` wildcard).
            speed: Playback speed multiplier. `0.0` (default) replays immediately with
                no wall-clock sleeping; `1.0` replays at real-time inter-event intervals;
                `10.0` replays 10x faster than real-time.
            streams: Optional subset of streams to replay.

        Returns:
            Total number of events dispatched to handlers.
        """
        stream_filter = set(streams) if streams is not None else None
        selected = [
            evt
            for evt in self._sorted_events
            if stream_filter is None or evt.stream in stream_filter
        ]

        dispatched = 0
        prev_ns: Optional[int] = None
        is_callable = callable(handlers)

        for evt in selected:
            if speed > 0.0 and prev_ns is not None:
                delta_s = (evt.monotonic_ns - prev_ns) / 1e9
                if delta_s > 0.0:
                    time.sleep(delta_s / speed)
            prev_ns = evt.monotonic_ns

            if is_callable:
                handlers(evt)  # type: ignore[operator]
                dispatched += 1
            else:
                mapping: Mapping[str, Callable[[RecordEvent], None]] = handlers  # type: ignore[assignment]
                fired = False
                stream_cb = mapping.get(evt.stream)
                if stream_cb is not None:
                    stream_cb(evt)
                    fired = True
                wildcard_cb = mapping.get("*")
                if wildcard_cb is not None:
                    wildcard_cb(evt)
                    fired = True
                if fired:
                    dispatched += 1

        return dispatched

    # ------------------------------------------------------------------
    # Internal parsing & formatting helpers
    # ------------------------------------------------------------------

    @classmethod
    def _load_path(
        cls, path: Path, *, strict: bool = True
    ) -> tuple[list[RecordEvent], list[str], dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(f"Timeline file not found: {path}")

        text = path.read_text(encoding="utf-8")
        stripped = text.lstrip()
        # Detect MCAP-style JSON envelope by extension or structure.
        if path.name.endswith(".mcap.json") or (
            stripped.startswith("{") and '"mcap-json-envelope"' in stripped[:512]
        ):
            data = json.loads(text)
            if not isinstance(data, dict) or "messages" not in data:
                raise ValueError(f"Invalid MCAP JSON envelope in {path}")
            events: list[RecordEvent] = []
            errors: list[str] = []
            ch_to_stream = {
                int(ch["channel_id"]): ch["stream"]
                for ch in data.get("channels", [])
                if "channel_id" in ch and "stream" in ch
            }
            for idx, msg in enumerate(data.get("messages", [])):
                try:
                    stream = msg.get("stream") or ch_to_stream.get(int(msg["channel_id"]))
                    rec_dict = {
                        "monotonic_ns": msg["log_time_ns"],
                        "stream": stream,
                        "event_type": msg["event_type"],
                        "epoch_id": msg["epoch_id"],
                        "payload": msg.get("data") or {},
                    }
                    err = cls._validate_raw_dict(rec_dict, f"message[{idx}]")
                    if err:
                        if strict:
                            raise ValueError("; ".join(err))
                        errors.extend(err)
                        continue
                    events.append(RecordEvent.from_dict(rec_dict))
                except Exception as exc:
                    if strict:
                        raise ValueError(f"Invalid MCAP message at index {idx}: {exc}") from exc
                    errors.append(f"message[{idx}]: {exc}")
            meta = dict(data.get("metadata") or {})
            if "episode_id" in data:
                meta.setdefault("episode_id", data["episode_id"])
            return events, errors, meta

        # Standard streaming JSONL file.
        events = []
        errors = []
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                msg = f"line {lineno}: invalid JSON ({exc})"
                if strict:
                    raise ValueError(msg) from exc
                errors.append(msg)
                continue

            err = cls._validate_raw_dict(obj, f"line {lineno}")
            if err:
                if strict:
                    raise ValueError("; ".join(err))
                errors.extend(err)
                continue
            events.append(RecordEvent.from_dict(obj))

        return events, errors, {}

    @staticmethod
    def _validate_raw_dict(obj: Any, loc: str) -> list[str]:
        errors: list[str] = []
        if not isinstance(obj, dict):
            return [f"{loc}: record must be a JSON object"]
        for key in ("monotonic_ns", "stream", "event_type", "epoch_id"):
            if key not in obj:
                errors.append(f"{loc}: missing required field {key!r}")
        if errors:
            return errors
        if not isinstance(obj["monotonic_ns"], int) or isinstance(obj["monotonic_ns"], bool) or obj["monotonic_ns"] < 0:
            errors.append(f"{loc}: monotonic_ns must be a non-negative int")
        if obj["stream"] not in VALID_STREAMS_SET:
            errors.append(f"{loc}: invalid stream {obj['stream']!r}")
        if not isinstance(obj["event_type"], str) or not obj["event_type"]:
            errors.append(f"{loc}: event_type must be a non-empty string")
        if not isinstance(obj["epoch_id"], int) or isinstance(obj["epoch_id"], bool) or obj["epoch_id"] < 0:
            errors.append(f"{loc}: epoch_id must be a non-negative int")
        payload = obj.get("payload", {})
        if payload is not None and not isinstance(payload, dict):
            errors.append(f"{loc}: payload must be a JSON object")
        return errors

    @staticmethod
    def _validate_event_objects(events: Sequence[RecordEvent]) -> list[str]:
        errors: list[str] = []
        for idx, evt in enumerate(events):
            if not isinstance(evt.monotonic_ns, int) or evt.monotonic_ns < 0:
                errors.append(f"event[{idx}]: invalid monotonic_ns={evt.monotonic_ns!r}")
            if evt.stream not in VALID_STREAMS_SET:
                errors.append(f"event[{idx}]: invalid stream={evt.stream!r}")
            if not isinstance(evt.event_type, str) or not evt.event_type:
                errors.append(f"event[{idx}]: invalid event_type={evt.event_type!r}")
            if not isinstance(evt.epoch_id, int) or evt.epoch_id < 0:
                errors.append(f"event[{idx}]: invalid epoch_id={evt.epoch_id!r}")
            if not isinstance(evt.payload, dict):
                errors.append(f"event[{idx}]: payload must be dict")
        return errors

    @staticmethod
    def _marker_for_event(evt: RecordEvent) -> str:
        etype = evt.event_type.lower()
        if evt.stream == "perception":
            return "P"
        if evt.stream == "inference":
            if "abort" in etype or evt.payload.get("aborted") is True:
                return "X"
            return "I"
        if evt.stream == "flush":
            level = str(evt.payload.get("level", ""))
            if level == "L3_HARD_ESTOP" or "estop" in etype:
                return "E"
            if level == "L2_COMPLIANT_ABORT":
                return "F"
            if level == "L1_SOFT_HOLD":
                return "!"
            return "f"
        if evt.stream == "execution":
            status = str(evt.payload.get("status", "")).lower()
            if "abort" in etype or status == "aborted":
                return "x"
            if etype in _EXEC_END_TYPES or status == "completed":
                return "+"
            if etype in _EXEC_START_TYPES or status in ("accepted", "blended"):
                return ">"
            return "#"
        return "*"

    @staticmethod
    def _brief_payload(evt: RecordEvent) -> str:
        p = evt.payload
        if not p:
            return "{}"
        keys_of_interest = (
            "level",
            "reason",
            "cmd_id",
            "name",
            "cmd_name",
            "status",
            "request_id",
            "aborted",
            "old_epoch",
            "new_epoch",
            "duration_ms",
            "latency_ms",
            "obj_id",
        )
        parts: list[str] = []
        for k in keys_of_interest:
            if k in p and p[k] is not None:
                parts.append(f"{k}={p[k]}")
        if not parts:
            for k, v in list(p.items())[:3]:
                parts.append(f"{k}={v}")
        return ", ".join(parts)[:80]
