"""Persistent 10-30 Hz 3D PerceptionDaemon conforming to `contracts.PerceptionSource`.

Operates strictly on rendered/captured `RGBDFrame`s from `RobotHAL.get_rgbd_frames()`
(never simulator ground truth), runs pluggable 2D mask segmentation (`ColorDepthSegmenter`
or `Sam3Segmenter`), back-projects & fuses multi-view 3D point clouds, tracks persistent
`SceneObject`s via `ObjectRegistry` with anti-occlusion Re-ID, and assembles <= 30 ms
monotonic-clock-aligned `WorldSnapshot`s from ring buffers.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator, Literal, Optional, Sequence

import cv2
import numpy as np

from async_rua.contracts.interfaces import EventRecorder, RobotHAL
from async_rua.contracts.types import (
    RGBDFrame,
    RobotState,
    SceneObject,
    WorldSnapshot,
    now_ns,
)

from .frame_buffer import (
    DropOldestFrameBuffer,
    encode_rgb_jpeg,
    inspect_frame_blackout,
)
from .geometry_3d import (
    HIGH_Q,
    LOW_Q,
    _fast_quantile_bounds,
    FusedObservation3D,
    ViewDetection3D,
    back_project_mask,
    build_held_object_mask,
    estimate_surrounding_ring_z,
    fuse_multiview_detections,
    is_flat_scene_object,
    labels_compatible,
)
from .gpu_lease import GpuLease
from .fast_tracker import FastMaskTracker3D
from .object_registry import ObjectRegistry
from .segmenters import (
    DEFAULT_SAM3_TIMEOUT_S,
    DEFAULT_SAM3_URL,
    ON_ROBOT,
    ColorDepthSegmenter,
    Detection2D,
    MaskSegmenter,
    Sam3Segmenter,
    expand_seed_query_labels,
    extract_query_labels_from_instruction,
    is_distractor_label,
)

logger = logging.getLogger(__name__)

SegmenterBackend = Literal["color_depth", "sam3"]
_CameraDetections = dict[str, tuple[RGBDFrame, list[Detection2D]]]


@dataclass(slots=True)
class PerceptionConfig:
    """Configuration for `PerceptionDaemon`."""

    rate_hz: float = 20.0
    capture_rate_hz: Optional[float] = None
    segmenter_backend: SegmenterBackend = "color_depth"
    sam3_url: str = DEFAULT_SAM3_URL
    sam3_request_timeout_s: float = DEFAULT_SAM3_TIMEOUT_S
    sam3_max_prompts_per_tick: Optional[int] = None
    sam3_prompt_fallback: bool = False
    parallel_cameras: Optional[bool] = None
    task_instruction: Optional[str] = None
    table_z: float = 0.0
    stale_timeout_ms: int = 2000
    target_moved_threshold_m: float = 0.02
    max_skew_tolerance_ms: float = 30.0
    ring_buffer_size: int = 64
    depth_noise_std_m: float = 0.0
    simulated_delay_ms: float = 0.0
    drop_frame_prob: float = 0.0
    seed: Optional[int] = None
    # v1.5 Slow-Detect / Fast-Track hybrid: when the SAM3 backend is active, SAM3 runs as slow
    # (asynchronous) keyframes every `keyframe_interval_s` while the pure-CPU `FastMaskTracker3D`
    # tracks masks on every 20 Hz tick in between.
    hybrid_tracking: bool = True
    keyframe_interval_s: float = 0.5
    # v1.5 held-object occlusion masking (pixels of what the gripper holds never feed other objects)
    held_object_masking: bool = True
    held_radius_m: float = 0.085
    held_depth_margin_m: float = 0.09
    lazy_jpeg: bool = False
    workspace_bounds: Optional[dict[str, tuple[float, float]]] = None
    seed_agentview_only: bool = True
    seed_distractor_prompts: bool = False
    seed_max_distractors: int = 4


def _encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    return encode_rgb_jpeg(rgb, quality=quality)


class PerceptionDaemon:
    """Background 10-30 Hz 3D perception daemon satisfying `contracts.PerceptionSource`."""

    def __init__(
        self,
        hal: RobotHAL,
        *,
        config: Optional[PerceptionConfig] = None,
        rate_hz: Optional[float] = None,
        capture_rate_hz: Optional[float] = None,
        segmenter: Optional[MaskSegmenter] = None,
        segmenter_backend: Optional[SegmenterBackend] = None,
        sam3_url: Optional[str] = None,
        sam3_request_timeout_s: Optional[float] = None,
        sam3_max_prompts_per_tick: Optional[int] = None,
        parallel_cameras: Optional[bool] = None,
        expected_labels: Optional[Sequence[str]] = None,
        task_instruction: Optional[str] = None,
        recorder: Optional[EventRecorder] = None,
        epoch_provider: Optional[Callable[[], int]] = None,
        table_z: Optional[float] = None,
        stale_timeout_ms: Optional[int] = None,
        target_moved_threshold_m: Optional[float] = None,
        max_skew_tolerance_ms: Optional[float] = None,
        ring_buffer_size: Optional[int] = None,
        depth_noise_std_m: Optional[float] = None,
        simulated_delay_ms: Optional[float] = None,
        drop_frame_prob: Optional[float] = None,
        seed: Optional[int] = None,
        hybrid_tracking: Optional[bool] = None,
        keyframe_interval_s: Optional[float] = None,
        seed_distractor_prompts: Optional[bool] = None,
        seed_max_distractors: Optional[int] = None,
        gpu_lease: Optional[GpuLease] = None,
    ) -> None:
        cfg = copy.copy(config) if config is not None else PerceptionConfig()
        if hybrid_tracking is not None:
            cfg.hybrid_tracking = bool(hybrid_tracking)
        if keyframe_interval_s is not None:
            cfg.keyframe_interval_s = max(0.0, float(keyframe_interval_s))
        if seed_distractor_prompts is not None:
            cfg.seed_distractor_prompts = bool(seed_distractor_prompts)
        if seed_max_distractors is not None:
            cfg.seed_max_distractors = max(0, int(seed_max_distractors))
        if rate_hz is not None:
            cfg.rate_hz = float(rate_hz)
        if capture_rate_hz is not None:
            cfg.capture_rate_hz = float(capture_rate_hz)
        if segmenter_backend is not None:
            cfg.segmenter_backend = segmenter_backend
        if sam3_url is not None:
            cfg.sam3_url = str(sam3_url)
        if sam3_request_timeout_s is not None:
            cfg.sam3_request_timeout_s = float(sam3_request_timeout_s)
        if sam3_max_prompts_per_tick is not None:
            cfg.sam3_max_prompts_per_tick = int(sam3_max_prompts_per_tick)
        if parallel_cameras is not None:
            cfg.parallel_cameras = bool(parallel_cameras)
        if task_instruction is not None:
            cfg.task_instruction = str(task_instruction)
        if table_z is not None:
            cfg.table_z = float(table_z)
        if stale_timeout_ms is not None:
            cfg.stale_timeout_ms = int(stale_timeout_ms)
        if target_moved_threshold_m is not None:
            cfg.target_moved_threshold_m = float(target_moved_threshold_m)
        if max_skew_tolerance_ms is not None:
            cfg.max_skew_tolerance_ms = float(max_skew_tolerance_ms)
        if ring_buffer_size is not None:
            cfg.ring_buffer_size = max(4, int(ring_buffer_size))
        if depth_noise_std_m is not None:
            cfg.depth_noise_std_m = max(0.0, float(depth_noise_std_m))
        if simulated_delay_ms is not None:
            cfg.simulated_delay_ms = max(0.0, float(simulated_delay_ms))
        if drop_frame_prob is not None:
            cfg.drop_frame_prob = min(1.0, max(0.0, float(drop_frame_prob)))
        if seed is not None:
            cfg.seed = int(seed)

        if cfg.rate_hz <= 0.0:
            raise ValueError(f"rate_hz must be positive, got {cfg.rate_hz}")

        self._hal = hal
        self._gpu_lease = gpu_lease
        self._seeded = threading.Event()
        self.config = cfg
        self._recorder = recorder
        self._epoch_provider: Callable[[], int] = (
            epoch_provider if epoch_provider is not None else (lambda: 0)
        )
        self._task_instruction: Optional[str] = cfg.task_instruction
        explicit_labels: Optional[list[str]] = (
            list(expected_labels) if expected_labels is not None else None
        )
        if explicit_labels is not None:
            self._expected_labels: Optional[list[str]] = explicit_labels
            registry_expected_labels: Optional[list[str]] = explicit_labels
        elif self._task_instruction:
            derived = extract_query_labels_from_instruction(self._task_instruction)
            self._expected_labels = derived if derived else None
            # Natural-language instruction prompts may refer to multi-instance categories
            # (e.g. multiple "black bowl" instances in LIBERO), so do not hard-cap multiplicity.
            registry_expected_labels = None
        else:
            self._expected_labels = None
            registry_expected_labels = None
        self._latched_distractor_labels: list[str] = []

        self._owns_segmenter = segmenter is None
        if segmenter is not None:
            self._segmenter: MaskSegmenter = segmenter
        elif cfg.segmenter_backend == "sam3":
            self._segmenter = Sam3Segmenter(
                url=cfg.sam3_url,
                default_prompts=self._expected_labels,
                request_timeout_s=cfg.sam3_request_timeout_s,
                max_prompts_per_tick=cfg.sam3_max_prompts_per_tick,
                prompt_fallback=cfg.sam3_prompt_fallback,
            )
        elif cfg.segmenter_backend == "color_depth":
            self._segmenter = ColorDepthSegmenter(table_z=cfg.table_z)
        else:
            raise ValueError(f"Unsupported segmenter_backend: {cfg.segmenter_backend!r}")

        self._segmenter_is_thread_safe: bool = isinstance(
            self._segmenter, (Sam3Segmenter, ColorDepthSegmenter)
        ) or bool(getattr(self._segmenter, "thread_safe", False))
        # A custom backend may be shared by probes, synchronous scans and the
        # worker. Serialize its calls independently of the fast tracking lock.
        self._segmenter_guard = nullcontext() if self._segmenter_is_thread_safe else threading.Lock()
        if cfg.parallel_cameras is not None:
            self._parallel_cameras: bool = bool(cfg.parallel_cameras)
        elif segmenter is not None:
            self._parallel_cameras = self._segmenter_is_thread_safe
        else:
            self._parallel_cameras = bool(
                cfg.segmenter_backend == "sam3" or self._segmenter_is_thread_safe
            )

        self.registry = ObjectRegistry(
            stale_timeout_ms=cfg.stale_timeout_ms,
            target_moved_threshold_m=cfg.target_moved_threshold_m,
            expected_labels=registry_expected_labels,
            table_z=cfg.table_z,
        )
        self.frame_buffer = DropOldestFrameBuffer(preextract_jpeg=not cfg.lazy_jpeg)

        self._rng = np.random.default_rng(cfg.seed)
        self._lock = threading.RLock()
        self._tick_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._paused = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._capture_thread: Optional[threading.Thread] = None
        self._camera_executor: Optional[ThreadPoolExecutor] = None
        self._camera_executor_workers: int = 0
        self._segmenter_closed: bool = False

        # Ring buffers for strict monotonic_ns multi-modal alignment
        self._frame_buffers: dict[str, deque[tuple[int, RGBDFrame]]] = {}
        self._state_buffer: deque[tuple[int, RobotState]] = deque(
            maxlen=max(32, cfg.ring_buffer_size * 4)
        )
        self._perception_buffer: deque[tuple[int, list[SceneObject]]] = deque(
            maxlen=cfg.ring_buffer_size
        )

        self._latest_objects: list[SceneObject] = []
        self._latest_perception_ns: int = 0

        # Fault / occlusion injection & live blackout detection state
        self._occlude_until_ns: dict[str, int] = {}
        self._active_blackout_cams: set[str] = set()
        self._occluded_jpeg_cache: dict[tuple[int, int], bytes] = {}

        # Target-moved interrupt subscribers
        self._callbacks: list[Callable[[SceneObject, float], None]] = []

        # Lightweight runtime metrics
        self._stats: dict[str, Any] = {
            "ticks": 0,
            "paused_skipped_ticks": 0,
            "dropped_frames": 0,
            "occluded_frames": 0,
            "occlusion_events": 0,
            "target_moved_events": 0,
            "last_tick_ms": 0.0,
            "errors": 0,
            "fast_track_ticks": 0,
            "slow_keyframe_ticks": 0,
            "mean_fast_track_ms": 0.0,
            "last_fast_track_ms": 0.0,
            "mean_tracker_ms": 0.0,
            "keyframe_requests": 0,
            "held_mask_ticks": 0,
        }
        self._fast_track_ms_total: float = 0.0
        self._tracker_ms_total: float = 0.0

        # v1.5 Slow-Detect (SAM3 keyframes) / Fast-Track (pure-CPU tracker) hybrid state
        self._hybrid_active: bool = bool(cfg.hybrid_tracking and cfg.segmenter_backend == "sam3")
        self._fast_tracker: Optional[FastMaskTracker3D] = (
            FastMaskTracker3D() if self._hybrid_active else None
        )
        self._keyframe_requested = threading.Event()
        self._keyframe_condition = threading.Condition(self._lock)
        self._keyframe_seq = 0
        self._requested_after_seq: Optional[int] = None
        self._keyframe_inputs: Optional[tuple[dict[str, RGBDFrame], RobotState]] = None
        self._keyframe_executor: Optional[ThreadPoolExecutor] = None
        self._keyframe_future: Optional[Any] = None
        self._keyframe_generation: int = 0
        self._episode_generation = 0
        self._last_keyframe_submit_mono: float = 0.0
        self._last_holding: Optional[bool] = None
        self._latched_held_label: Optional[str] = None

    # ------------------------------------------------------------------
    # Lifecycle (PerceptionSource protocol)
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        t = self._thread
        c = self._capture_thread
        return bool((t is not None and t.is_alive()) or (c is not None and c.is_alive()))

    @property
    def is_paused(self) -> bool:
        """Whether background capture & perception polling loops are currently paused."""
        return bool(self._paused.is_set())

    def pause(self) -> None:
        """Pause background capture & perception loops without blocking on-demand queries."""
        self._paused.set()

    def resume(self) -> None:
        """Resume background capture & perception loops."""
        self._paused.clear()

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Context manager that pauses background perception on enter and resumes on exit."""
        was_paused = self._paused.is_set()
        self.pause()
        try:
            yield
        finally:
            if not was_paused:
                self.resume()

    @property
    def dropped_frames_count(self) -> int:
        """Total frames dropped (drop-oldest staging overwrites + simulated frame drops)."""
        with self._lock:
            return int(self.frame_buffer.dropped_frames_count + self._stats["dropped_frames"])

    @property
    def query_labels(self) -> Optional[list[str]]:
        """Current semantic query labels (explicit or derived from `task_instruction`)."""
        with self._lock:
            return list(self._expected_labels) if self._expected_labels is not None else None

    @property
    def task_instruction(self) -> Optional[str]:
        with self._lock:
            return self._task_instruction

    @property
    def parallel_cameras(self) -> bool:
        return bool(self._parallel_cameras)

    @property
    def hybrid_tracking_active(self) -> bool:
        """Whether the Slow-Detect (SAM3 keyframes) / Fast-Track (CPU tracker) hybrid is active."""
        return bool(self._hybrid_active)

    @property
    def fast_tracker(self) -> Optional[FastMaskTracker3D]:
        return self._fast_tracker

    def request_keyframe(self) -> None:
        """Queue a fresh SAM3 pass without waiting for HTTP or the tracking tick."""
        with self._lock:
            self._stats["keyframe_requests"] += 1
            if self.config.segmenter_backend != "sam3" or self._stop_event.is_set():
                return
            self._requested_after_seq = self._keyframe_seq
            self._keyframe_requested.set()
            if self._seeded.is_set() and self._keyframe_inputs is not None:
                frames, state = self._keyframe_inputs
                self._maybe_submit_keyframe(frames, self._expected_labels, False, state, urgent=True)

    @property
    def keyframe_seq(self) -> int:
        with self._lock:
            return self._keyframe_seq

    def wait_for_keyframe(self, after_seq: int | None = None, timeout_s: float = 1.2) -> bool:
        """Wait for publication after a sequence, or the most recent explicit request."""
        with self._keyframe_condition:
            use_request = after_seq is None
            if use_request:
                after_seq = self._requested_after_seq
            if after_seq is None:
                after_seq = self._keyframe_seq
            self._keyframe_condition.wait_for(
                lambda: self._keyframe_seq > after_seq or self._stop_event.is_set(),
                timeout=max(0., timeout_s),
            )
            fresh = self._keyframe_seq > after_seq
            if fresh and use_request and self._requested_after_seq == after_seq:
                self._requested_after_seq = None
            return fresh

    def _publish_keyframe(self) -> None:
        # The caller has committed both registry and snapshot under self._lock.
        self._stats["slow_keyframe_ticks"] += 1
        self._keyframe_seq += 1
        self._keyframe_condition.notify_all()

    def _invalidate_pending_keyframe(self) -> None:
        with self._lock:
            self._keyframe_generation += 1
            fut = self._keyframe_future
            self._keyframe_future = None
        if fut is not None:
            try:
                fut.cancel()
            except Exception:
                pass

    def _get_camera_executor(self, num_cameras: int) -> ThreadPoolExecutor:
        needed = max(2, int(num_cameras))
        with self._lock:
            if self._camera_executor is None or self._camera_executor_workers < needed:
                old = self._camera_executor
                self._camera_executor = ThreadPoolExecutor(
                    max_workers=needed,
                    thread_name_prefix="async-rua-cam-seg",
                )
                self._camera_executor_workers = needed
                if old is not None:
                    old.shutdown(wait=False)
            return self._camera_executor

    def start(self) -> None:
        """Start the decoupled capture-staging and 3D perception daemon threads."""
        with self._lock:
            if self.is_running:
                return
            self._stop_event.clear()
            if hasattr(self._segmenter, "reset_cancel"):
                try:
                    self._segmenter.reset_cancel()  # type: ignore[attr-defined]
                except Exception:
                    pass
            self.frame_buffer.reopen()
            self._capture_thread = threading.Thread(
                target=self._capture_loop,
                name="async-rua-perception-capture",
                daemon=True,
            )
            self._thread = threading.Thread(
                target=self._run_loop,
                name="async-rua-perception",
                daemon=True,
            )
            self._capture_thread.start()
            self._thread.start()

    def stop(self) -> None:
        """Stop capture and perception threads cleanly; cancels in-flight SAM3 calls promptly."""
        self._stop_event.set()
        with self._keyframe_condition:
            self._keyframe_condition.notify_all()
        if hasattr(self._segmenter, "cancel"):
            try:
                self._segmenter.cancel()  # type: ignore[attr-defined]
            except Exception:
                pass
        self.frame_buffer.close()
        with self._lock:
            cap = self._capture_thread
            t = self._thread
        cur = threading.current_thread()
        if cap is not None and cap is not cur and cap.is_alive():
            cap.join(timeout=3.0)
        if t is not None and t is not cur and t.is_alive():
            t.join(timeout=3.0)
        self._invalidate_pending_keyframe()
        with self._lock:
            if self._capture_thread is cap:
                self._capture_thread = None
            if self._thread is t:
                self._thread = None

    def close(self) -> None:
        """Idempotently stop daemon threads, shut down camera executor, and close segmenter."""
        self.stop()
        with self._lock:
            executor = self._camera_executor
            self._camera_executor = None
            self._camera_executor_workers = 0
            kf_executor = self._keyframe_executor
            self._keyframe_executor = None
        if kf_executor is not None:
            try:
                kf_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        if executor is not None:
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        should_close_seg = False
        with self._lock:
            if not self._segmenter_closed:
                self._segmenter_closed = True
                should_close_seg = True
        if should_close_seg and hasattr(self._segmenter, "close"):
            try:
                self._segmenter.close()  # type: ignore[attr-defined]
            except Exception:
                pass

    def __enter__(self) -> "PerceptionDaemon":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def set_epoch_provider(self, provider: Callable[[], int]) -> None:
        """Register live epoch_id provider used for 'perception' recorder events."""
        with self._lock:
            self._epoch_provider = provider

    def _current_epoch_id(self) -> int:
        with self._lock:
            provider = self._epoch_provider
        try:
            return int(provider())
        except Exception:
            return 0

    def reset(
        self,
        expected_labels: Optional[Sequence[str]] = None,
        *,
        task_instruction: Optional[str] = None,
    ) -> None:
        """Reset tracked objects, ring buffers, and occlusion timers for a new episode."""
        with self._tick_lock, self._lock:
            self._invalidate_pending_keyframe()
            self._episode_generation += 1
            self._keyframe_inputs = None
            self._requested_after_seq = None
            self._keyframe_requested.clear()
            self._last_keyframe_submit_mono = 0.
            if self._fast_tracker is not None:
                self._fast_tracker.reset()
            if hasattr(self._segmenter, "reset_episode_cache"):
                self._segmenter.reset_episode_cache()
            if expected_labels is not None:
                self._expected_labels = list(expected_labels)
                self.registry.set_expected_labels(self._expected_labels)
                if isinstance(self._segmenter, Sam3Segmenter) and self._expected_labels:
                    self._segmenter.default_prompts = list(self._expected_labels)
            elif task_instruction is not None:
                self._task_instruction = str(task_instruction)
                derived = extract_query_labels_from_instruction(self._task_instruction)
                self._expected_labels = derived if derived else None
                self.registry.set_expected_labels(None)
                if isinstance(self._segmenter, Sam3Segmenter) and self._expected_labels:
                    self._segmenter.default_prompts = list(self._expected_labels)
            self.registry.reset()
            self._seeded.clear()
            self.frame_buffer.clear(reset_counters=True)
            self._frame_buffers.clear()
            self._state_buffer.clear()
            self._perception_buffer.clear()
            self._latest_objects = []
            self._latest_perception_ns = 0
            self._occlude_until_ns.clear()
            self._active_blackout_cams.clear()
            self._last_holding = None
            self._latched_held_label = None
            self._latched_distractor_labels.clear()

    def set_expected_labels(self, expected_labels: Optional[Sequence[str]]) -> None:
        """Update task-instruction object label hints (analogous to SAM3 text prompts)."""
        with self._lock:
            self._expected_labels = list(expected_labels) if expected_labels is not None else None
            self._latched_distractor_labels.clear()
            self.registry.set_expected_labels(self._expected_labels)
            if isinstance(self._segmenter, Sam3Segmenter) and self._expected_labels:
                self._segmenter.default_prompts = list(self._expected_labels)

    def set_task_instruction(self, task_instruction: Optional[str]) -> list[str]:
        """Derive semantic query labels purely from a natural-language task instruction."""
        derived = (
            extract_query_labels_from_instruction(task_instruction)
            if task_instruction
            else []
        )
        with self._lock:
            self._task_instruction = str(task_instruction) if task_instruction is not None else None
            self._expected_labels = list(derived) if derived else None
            self._latched_distractor_labels.clear()
            self.registry.set_expected_labels(None)
            if isinstance(self._segmenter, Sam3Segmenter) and self._expected_labels:
                self._segmenter.default_prompts = list(self._expected_labels)
        return derived

    # ------------------------------------------------------------------
    # Noise, latency, and occlusion injection controls
    # ------------------------------------------------------------------

    def set_noise_profile(
        self,
        *,
        depth_noise_std_m: Optional[float] = None,
        simulated_delay_ms: Optional[float] = None,
        drop_frame_prob: Optional[float] = None,
    ) -> None:
        """Update sensor noise, delay, or frame-drop injection at runtime."""
        with self._lock:
            if depth_noise_std_m is not None:
                self.config.depth_noise_std_m = max(0.0, float(depth_noise_std_m))
            if simulated_delay_ms is not None:
                self.config.simulated_delay_ms = max(0.0, float(simulated_delay_ms))
            if drop_frame_prob is not None:
                self.config.drop_frame_prob = min(1.0, max(0.0, float(drop_frame_prob)))

    def occlude_camera(self, cam_name: str, duration_ms: float) -> None:
        """Temporarily occlude ``cam_name`` (or ``'all'``) for ``duration_ms`` milliseconds."""
        until_ns = now_ns() + max(0, int(float(duration_ms) * 1_000_000))
        with self._lock:
            self._occlude_until_ns[cam_name] = until_ns

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            stats = dict(self._stats)
            buf_drops = self.frame_buffer.dropped_frames_count
            stats["buffer_dropped_frames"] = buf_drops
            stats["dropped_frames_count"] = int(buf_drops + stats["dropped_frames"])
            stats["keyframe_seq"] = self._keyframe_seq
            stats["hybrid_tracking"] = bool(self._hybrid_active)
            stats["keyframe_in_flight"] = bool(
                self._keyframe_future is not None and not self._keyframe_future.done()
            )
            return stats

    # ------------------------------------------------------------------
    # PerceptionSource protocol methods
    # ------------------------------------------------------------------

    def register_target_moved_callback(
        self, callback: Callable[[SceneObject, float], None]
    ) -> None:
        """Register callback(obj, displacement_m) invoked on unexpected object jumps."""
        with self._lock:
            self._callbacks.append(callback)

    async def wait_until_seeded(self, timeout_s: float = 0.8) -> bool:
        """Wait for a nonempty scene without blocking the event loop."""
        deadline = time.monotonic() + timeout_s
        while not self._seeded.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self._stop_event.is_set():
                return False
            await asyncio.sleep(min(.005, remaining))
        return True

    def latest_frames(self) -> dict[str, RGBDFrame]:
        """Read-only frame references for wrist refinement and image-bound pixel refs."""
        with self._lock:
            return self._select_aligned_frames()

    @property
    def latest_perception_ns(self) -> int:
        with self._lock:
            return self._latest_perception_ns

    def get_scene_objects(self) -> tuple[list[SceneObject], int]:
        """Return latest tracked 3D scene objects and the perception monotonic_ns timestamp."""
        with self._lock:
            if self._latest_perception_ns == 0:
                return list(self.registry.get_objects()), 0
            return copy.deepcopy(self._latest_objects), int(self._latest_perception_ns)

    def probe_3d(
        self,
        *,
        text: Optional[str] = None,
        point_uv: Optional[tuple[float, float]] = None,
        cam_name: str = "agentview",
        frame: Optional[RGBDFrame] = None,
        label: Optional[str] = None,
    ) -> list[SceneObject]:
        """Segment one RGB-D frame, refresh the scene and return the measured tracks."""
        if cam_name == "agent":
            cam_name = "agentview"
        if frame is None:
            frames = self.latest_frames()
            frame = frames.get(cam_name) or next(iter(frames.values()), None)
        if frame is None:
            return []

        generation = self._episode_generation
        state = self._hal.get_state()
        ts_ns = int(frame.monotonic_ns)
        segmenter = self._segmenter
        lease = self._gpu_lease if self.config.segmenter_backend == "sam3" else None
        if lease and not lease.may_submit(urgent=True, reserve=True, allow_during_prefill=True):
            return []
        try:
            with self._segmenter_guard:
                if point_uv is not None and hasattr(segmenter, "segment_prompt"):
                    dets = segmenter.segment_prompt(frame, points=[point_uv], labels=[1])
                    point_label = label or text
                    if point_label:
                        dets = [replace(det, label=point_label) for det in dets]
                elif text and hasattr(segmenter, "segment_prompt"):
                    dets = segmenter.segment_prompt(frame, text=text)
                    if not dets and getattr(segmenter, "prompt_fallback", False):
                        dets = segmenter.segment(frame, expected_labels=[text])
                else:
                    dets = segmenter.segment(frame, expected_labels=[text] if text else self.query_labels)
        finally:
            if lease:
                lease.release()
        with self._tick_lock:
            if generation != self._episode_generation or self._stop_event.is_set():
                return []
            fused, _ = self._fuse_masks({frame.cam_name: (frame, dets)}, state)
            updated = self.registry.upsert_observations(fused, ts_ns, robot_state=state)

            with self._lock:
                if text:
                    if self._expected_labels is None:
                        self._expected_labels = []
                    if text not in self._expected_labels:
                        self._expected_labels.append(text)
                    if isinstance(segmenter, Sam3Segmenter) and text not in segmenter.default_prompts:
                        segmenter.default_prompts.append(text)
                self._latest_objects = list(self.registry.get_objects(now_ts_ns=ts_ns))
                self._latest_perception_ns = max(self._latest_perception_ns + 1, ts_ns)
                self._perception_buffer.append(
                    (self._latest_perception_ns, copy.deepcopy(self._latest_objects))
                )
                if self._latest_objects:
                    if self._keyframe_inputs is None and frame.cam_name == "agentview":
                        self._keyframe_inputs = ({frame.cam_name: frame}, state)
                    self._seeded.set()
                if self._recorder is not None:
                    try:
                        self._recorder.record(
                            "perception", "probe_3d", self._current_epoch_id(),
                            {
                                "capture_monotonic_ns": ts_ns,
                                "camera": frame.cam_name,
                                "frame_seq": frame.frame_seq,
                                "text": text,
                                "point_uv": point_uv,
                                "label": label,
                                "obj_ids": [obj.obj_id for obj in updated],
                            },
                        )
                    except Exception:
                        logger.exception("Failed to record 3D probe")
            return updated

    def get_snapshot(self, epoch_id: int) -> WorldSnapshot:
        """Assemble a <= 30 ms monotonic-clock-aligned atomic `WorldSnapshot`."""
        live_state = self._hal.get_state()
        with self._lock:
            self._state_buffer.append((int(live_state.monotonic_ns), live_state))
            has_frames = any(len(buf) > 0 for buf in self._frame_buffers.values())

        if not has_frames:
            # Daemon has not completed its first tick yet (or wasn't started): sample once immediately
            self._process_tick(inject_delay=False)

        with self._lock:
            selected_frames = self._select_aligned_frames()
            if not selected_frames:
                # Fallback if all frames were dropped on the very first tick
                ts = int(live_state.monotonic_ns)
                return WorldSnapshot(
                    monotonic_ns=ts,
                    epoch_id=int(epoch_id),
                    rgb_frames={},
                    scene_objects=copy.deepcopy(self._latest_objects),
                    eef_pose=list(live_state.eef_pose),
                    gripper_width=float(live_state.gripper_width),
                    wrench_6d=list(live_state.wrench_6d),
                    in_flight_cmd=live_state.in_flight_cmd,
                    frame_timestamps_ns={},
                    max_skew_ms=0.0,
                    eef_speed_mps=float(live_state.eef_speed_mps),
                    is_holding_object=bool(live_state.is_holding_object),
                )

            frame_ts_map = {cam: int(f.monotonic_ns) for cam, f in selected_frames.items()}
            cam_ts_list = sorted(frame_ts_map.values())
            ref_ns = cam_ts_list[len(cam_ts_list) // 2]

            # Align scene_objects to ref_ns using perception ring buffer
            aligned_objects: list[SceneObject]
            perc_ts_ns: int = 0
            if self._perception_buffer:
                perc_ts_ns, objs = min(
                    reversed(self._perception_buffer), key=lambda item: abs(item[0] - ref_ns)
                )
                aligned_objects = copy.deepcopy(objs)
            else:
                aligned_objects = copy.deepcopy(self._latest_objects)
                perc_ts_ns = self._latest_perception_ns

            # Align proprioceptive RobotState: prefer live_state if within skew budget,
            # otherwise pick the ring-buffered state closest to ref_ns.
            tol_ns = int(self.config.max_skew_tolerance_ms * 0.9 * 1_000_000)
            base_ts = list(frame_ts_map.values())
            if perc_ts_ns > 0:
                base_ts.append(perc_ts_ns)

            aligned_state = live_state
            live_ts_all = base_ts + [int(live_state.monotonic_ns)]
            if (max(live_ts_all) - min(live_ts_all)) > tol_ns and self._state_buffer:
                _, aligned_state = min(
                    self._state_buffer, key=lambda item: abs(item[0] - ref_ns)
                )

            all_ts = base_ts + [int(aligned_state.monotonic_ns)]
            max_skew_ms = float(max(all_ts) - min(all_ts)) / 1_000_000.0

            rgb_frames: dict[str, bytes] = {}
            for cam, frame in selected_frames.items():
                if frame.rgb_jpeg:
                    rgb_frames[cam] = frame.rgb_jpeg
                else:
                    rgb_frames[cam] = _encode_jpeg(frame.rgb)

            snapshot = WorldSnapshot(
                monotonic_ns=int(ref_ns),
                epoch_id=int(epoch_id),
                rgb_frames=rgb_frames,
                scene_objects=aligned_objects,
                eef_pose=list(aligned_state.eef_pose),
                gripper_width=float(aligned_state.gripper_width),
                wrench_6d=list(aligned_state.wrench_6d),
                in_flight_cmd=aligned_state.in_flight_cmd,
                frame_timestamps_ns=frame_ts_map,
                max_skew_ms=max_skew_ms,
                eef_speed_mps=float(aligned_state.eef_speed_mps),
                is_holding_object=bool(aligned_state.is_holding_object),
            )

        if self._recorder is not None:
            try:
                self._recorder.record(
                    "snapshot",
                    "snapshot_built",
                    int(epoch_id),
                    {
                        "snapshot_monotonic_ns": int(snapshot.monotonic_ns),
                        "max_skew_ms": round(snapshot.max_skew_ms, 2),
                        "num_objects": len(snapshot.scene_objects),
                        "cameras": sorted(snapshot.rgb_frames.keys()),
                    },
                )
            except Exception:
                pass

        return snapshot

    # ------------------------------------------------------------------
    # Synchronous one-shot helper (ONLY for Sync Fast-RUA baseline)
    # ------------------------------------------------------------------

    def measure_once(
        self,
        *,
        simulated_roundtrip_ms: float = 0.0,
        expected_labels: Optional[Sequence[str]] = None,
    ) -> tuple[list[SceneObject], int]:
        """Synchronous on-demand 3D measurement (used ONLY by Sync Fast-RUA baseline)."""
        if simulated_roundtrip_ms > 0.0:
            time.sleep(float(simulated_roundtrip_ms) / 1000.0)
        labels_override = list(expected_labels) if expected_labels is not None else None
        self._process_tick(inject_delay=False, expected_labels_override=labels_override)
        return self.get_scene_objects()

    # ------------------------------------------------------------------
    # Internal decoupled capture & 3D processing loops
    # ------------------------------------------------------------------

    def _capture_loop(self) -> None:
        cap_hz = self.config.capture_rate_hz if self.config.capture_rate_hz is not None else self.config.rate_hz
        period_s = 1.0 / max(1.0, float(cap_hz))
        while not self._stop_event.is_set():
            if self._paused.is_set():
                self._stop_event.wait(0.05)
                continue
            t0 = time.monotonic()
            try:
                raw_frames = self._hal.get_rgbd_frames()
                robot_state = self._hal.get_state()
                if raw_frames:
                    # Pre-extract JPEG when robot_mask is set so DropOldestFrameBuffer
                    # never reconstructs RGBDFrame without robot_mask.
                    staged_frames: dict[str, RGBDFrame] = {}
                    for cam_name, fr in raw_frames.items():
                        if not self.config.lazy_jpeg and not fr.rgb_jpeg and fr.robot_mask is not None:
                            staged_frames[cam_name] = RGBDFrame(
                                cam_name=fr.cam_name,
                                monotonic_ns=int(fr.monotonic_ns),
                                rgb=fr.rgb,
                                depth=fr.depth,
                                rgb_jpeg=_encode_jpeg(fr.rgb),
                                calibration=fr.calibration,
                                frame_seq=fr.frame_seq,
                                robot_mask=fr.robot_mask,
                            )
                        else:
                            staged_frames[cam_name] = fr
                    self.frame_buffer.put_batch(staged_frames, robot_state=robot_state)
            except Exception as exc:
                with self._lock:
                    self._stats["errors"] += 1
                logger.warning("PerceptionDaemon capture error: %s", exc)
            elapsed_s = time.monotonic() - t0
            sleep_s = period_s - elapsed_s
            if sleep_s > 0.0:
                self._stop_event.wait(sleep_s)

    def _run_loop(self) -> None:
        period_s = 1.0 / self.config.rate_hz
        while not self._stop_event.is_set():
            if self._paused.is_set():
                with self._lock:
                    self._stats["paused_skipped_ticks"] += 1
                self._stop_event.wait(0.05)
                continue
            staged_frames, staged_state = self.frame_buffer.get_latest(
                timeout_s=min(0.1, period_s)
            )
            if self._stop_event.is_set():
                break
            if self._paused.is_set():
                with self._lock:
                    self._stats["paused_skipped_ticks"] += 1
                self._stop_event.wait(0.05)
                continue
            if not staged_frames:
                continue
            try:
                self._process_frames(
                    staged_frames,
                    staged_state if staged_state is not None else self._hal.get_state(),
                    inject_delay=True,
                    check_paused=True,
                    allow_fast=True,
                )
            except Exception as exc:
                with self._lock:
                    self._stats["errors"] += 1
                logger.warning("PerceptionDaemon tick error: %s", exc)

    def _is_camera_occluded(self, cam_name: str, ts_ns: int) -> bool:
        with self._lock:
            until_all = self._occlude_until_ns.get("all", 0)
            until_cam = self._occlude_until_ns.get(cam_name, 0)
        return ts_ns < max(until_all, until_cam)

    def _make_occluded_frame(self, frame: RGBDFrame) -> RGBDFrame:
        rgb = np.asarray(frame.rgb, dtype=np.uint8)
        h, w = rgb.shape[:2]
        dark_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        zero_depth = np.zeros((h, w), dtype=np.float32)
        with self._lock:
            jpeg = self._occluded_jpeg_cache.get((h, w))
            if jpeg is None:
                jpeg = _encode_jpeg(dark_rgb, quality=60)
                self._occluded_jpeg_cache[(h, w)] = jpeg
        return RGBDFrame(
            cam_name=frame.cam_name,
            monotonic_ns=int(frame.monotonic_ns),
            rgb=dark_rgb,
            depth=zero_depth,
            rgb_jpeg=jpeg,
            calibration=frame.calibration,
            frame_seq=frame.frame_seq,
        )

    def _apply_depth_noise(self, frame: RGBDFrame, noise_std_m: float) -> RGBDFrame:
        if noise_std_m <= 0.0:
            return frame
        depth = np.asarray(frame.depth, dtype=np.float32).copy()
        valid = np.isfinite(depth) & (depth > 0.02) & (depth < 8.0)
        if np.any(valid):
            noise = self._rng.normal(0.0, noise_std_m, size=int(np.count_nonzero(valid))).astype(
                np.float32
            )
            depth[valid] = np.clip(depth[valid] + noise, 0.021, 7.99)
        return RGBDFrame(
            cam_name=frame.cam_name,
            monotonic_ns=int(frame.monotonic_ns),
            rgb=frame.rgb,
            depth=depth,
            rgb_jpeg=frame.rgb_jpeg,
            calibration=frame.calibration,
            frame_seq=frame.frame_seq,
            robot_mask=frame.robot_mask,
        )

    def _process_tick(
        self,
        *,
        inject_delay: bool = True,
        expected_labels_override: Optional[list[str]] = None,
    ) -> None:
        raw_frames = self._hal.get_rgbd_frames()
        robot_state = self._hal.get_state()
        self._process_frames(
            raw_frames,
            robot_state,
            inject_delay=inject_delay,
            expected_labels_override=expected_labels_override,
        )

    def _process_frames(
        self,
        raw_frames: dict[str, RGBDFrame],
        robot_state: RobotState,
        *,
        inject_delay: bool = True,
        expected_labels_override: Optional[list[str]] = None,
        check_paused: bool = False,
        allow_fast: bool = False,
    ) -> None:
        t0 = time.monotonic()

        with self._lock:
            delay_ms = self.config.simulated_delay_ms if inject_delay else 0.0
            drop_prob = self.config.drop_frame_prob
            noise_std_m = self.config.depth_noise_std_m
            expected_labels = (
                expected_labels_override
                if expected_labels_override is not None
                else (list(self._expected_labels) if self._expected_labels is not None else None)
            )
            if (self.config.segmenter_backend == "sam3" and self.config.seed_distractor_prompts
                    and self._seeded.is_set() and expected_labels is not None
                    and self._latched_distractor_labels):
                expected_labels = list(dict.fromkeys(
                    list(expected_labels) + self._latched_distractor_labels
                ))
            seed_scan = bool(
                self.config.segmenter_backend == "sam3"
                and self.config.seed_distractor_prompts
                and not self._seeded.is_set()
                and expected_labels is not None
            )
            initial_seed_labels = (
                expand_seed_query_labels(
                    expected_labels,
                    enable_distractors=self.config.seed_distractor_prompts,
                    max_distractors=self.config.seed_max_distractors,
                )
                if (self.config.segmenter_backend == "sam3" and not self._seeded.is_set() and expected_labels is not None)
                else expected_labels
            )

        if delay_ms > 0.0:
            if self._stop_event.wait(delay_ms / 1000.0):
                return

        if check_paused and self._paused.is_set():
            with self._lock:
                self._stats["paused_skipped_ticks"] += 1
            return

        # Protect frame preparation and registry commits, leaving HTTP outside the tick lock.
        with self._tick_lock:
            if check_paused and self._paused.is_set():
                with self._lock:
                    self._stats["paused_skipped_ticks"] += 1
                return
            tick_now_ns = now_ns()
            active_frames: dict[str, RGBDFrame] = {}
            segmentable_frames: dict[str, RGBDFrame] = {}
            dropped_count = 0
            occluded_count = 0
            newly_blacked_out: list[tuple[str, float, float, int]] = []

            for cam_name, frame in raw_frames.items():
                if drop_prob > 0.0 and float(self._rng.random()) < drop_prob:
                    dropped_count += 1
                    continue
                if self._is_camera_occluded(cam_name, tick_now_ns):
                    frame = self._make_occluded_frame(frame)
                blackout, mean_brightness, invalid_depth_ratio = inspect_frame_blackout(frame)
                if blackout:
                    occluded_count += 1
                    active_frames[cam_name] = frame
                    with self._lock:
                        if cam_name not in self._active_blackout_cams:
                            self._active_blackout_cams.add(cam_name)
                            self._stats["occlusion_events"] += 1
                            newly_blacked_out.append(
                                (cam_name, mean_brightness, invalid_depth_ratio, int(frame.monotonic_ns))
                            )
                    continue
                with self._lock:
                    self._active_blackout_cams.discard(cam_name)
                noisy_frame = self._apply_depth_noise(frame, noise_std_m)
                active_frames[cam_name] = noisy_frame
                segmentable_frames[cam_name] = noisy_frame

            epoch_id = self._current_epoch_id()

            if self._recorder is not None:
                for cam_name, brightness, invalid_ratio, cam_ts_ns in newly_blacked_out:
                    try:
                        self._recorder.record(
                            "perception",
                            "occlusion_detected",
                            epoch_id,
                            {
                                "frame_monotonic_ns": int(cam_ts_ns),
                                "camera": cam_name,
                                "mean_brightness": round(brightness, 2),
                                "invalid_depth_ratio": round(invalid_ratio, 3),
                            },
                        )
                    except Exception:
                        pass

            # Determine capture timestamp for this perception cycle
            if active_frames:
                ts_values = sorted(int(f.monotonic_ns) for f in active_frames.values())
                capture_ts_ns = ts_values[len(ts_values) // 2]
            else:
                capture_ts_ns = int(robot_state.monotonic_ns)

            sam3 = self.config.segmenter_backend == "sam3"
            tracker = self._fast_tracker
            seeded = self._seeded.is_set()
            episode = self._episode_generation
            with self._lock:
                if sam3 and self.config.seed_agentview_only:
                    segmentable_frames = {k: v for k, v in segmentable_frames.items() if k == "agentview"}
                if sam3:
                    self._keyframe_inputs = (segmentable_frames, robot_state)
                holding = bool(robot_state.is_holding_object)
                release = self._last_holding is True and not holding
                self._last_holding = holding
                urgent = self._keyframe_requested.is_set() or release
                # Explicit synchronous measurements retain their full scan. Once
                # seeded, background ticks and flushes never wait on SAM3.
                in_flight = self._keyframe_future is not None and not self._keyframe_future.done()
                fast_mode = sam3 and seeded and (allow_fast or urgent or in_flight)
                if fast_mode:
                    self._maybe_submit_keyframe(
                        segmentable_frames, expected_labels, check_paused, robot_state, urgent=urgent,
                    )
                elif sam3:
                    self._keyframe_requested.clear()

        detections: _CameraDetections = {}
        if not fast_mode:
            lease = self._gpu_lease if sam3 else None
            if lease and not lease.may_submit(urgent=not seeded, reserve=True, allow_during_prefill=not seeded):
                return
            try:
                result = self._segment_frames(segmentable_frames, initial_seed_labels, check_paused)
                if result is None:
                    return
                detections = result
            finally:
                if lease:
                    lease.release()

        with self._tick_lock:
            if (episode != self._episode_generation or self._stop_event.is_set()
                    or (check_paused and self._paused.is_set())):
                return
            fast_t0 = time.perf_counter()
            tracker_ms_accum = 0.0
            if fast_mode and tracker is not None:
                for cam_name, frame in segmentable_frames.items():
                    dets = tracker.track_frame(cam_name, frame, robot_mask=frame.robot_mask)
                    detections[cam_name] = (frame, dets)
                tracker_ms_accum = (time.perf_counter() - fast_t0) * 1000.0

            # Without a CPU tracker, only completed SAM3 scans provide evidence of absence.
            if seed_scan and detections:
                with self._lock:
                    task_labels = expected_labels or []
                    for _, dets in detections.values():
                        for det in dets:
                            label = str(det.label).strip()
                            if (label and is_distractor_label(label, task_labels)
                                    and label.lower() not in {
                                        item.lower() for item in self._latched_distractor_labels
                                    }):
                                self._latched_distractor_labels.append(label)
            moved_events = []
            masked = False
            if not fast_mode or tracker is not None:
                fused_obs, masked = self._fuse_masks(detections, robot_state)
                moved_events = self.registry.update(fused_obs, capture_ts_ns, robot_state=robot_state)
            scene_objects = self.registry.get_objects(now_ts_ns=capture_ts_ns)
            if tracker is not None and not fast_mode:
                for cam_name, (frame, dets) in detections.items():
                    tracker.update_from_keyframe(cam_name, frame, dets, world_objects=scene_objects)

            elapsed_ms = (time.monotonic() - t0) * 1000.0

            # Commit ring buffers atomically under lock
            with self._lock:
                self._state_buffer.append((int(robot_state.monotonic_ns), robot_state))
                for cam_name, frame in active_frames.items():
                    buf = self._frame_buffers.get(cam_name)
                    if buf is None:
                        buf = deque(maxlen=self.config.ring_buffer_size)
                        self._frame_buffers[cam_name] = buf
                    buf.append((int(frame.monotonic_ns), frame))
                # These are fresh registry snapshots. Readers copy them on export.
                self._perception_buffer.append((int(capture_ts_ns), scene_objects))
                self._latest_objects = scene_objects
                if scene_objects:
                    self._seeded.set()
                self._latest_perception_ns = int(capture_ts_ns)
                if sam3 and not fast_mode and detections:
                    self._last_keyframe_submit_mono = time.monotonic()
                    self._publish_keyframe()
                self._stats["ticks"] += 1
                self._stats["dropped_frames"] += dropped_count
                self._stats["occluded_frames"] += occluded_count
                self._stats["target_moved_events"] += len(moved_events)
                self._stats["last_tick_ms"] = elapsed_ms
                if masked:
                    self._stats["held_mask_ticks"] += 1
                if fast_mode and tracker is not None:
                    fast_ms = (time.perf_counter() - fast_t0) * 1000.0
                    self._stats["fast_track_ticks"] += 1
                    self._fast_track_ms_total += fast_ms
                    self._tracker_ms_total += tracker_ms_accum
                    n_fast = self._stats["fast_track_ticks"]
                    self._stats["last_fast_track_ms"] = fast_ms
                    self._stats["mean_fast_track_ms"] = self._fast_track_ms_total / n_fast
                    self._stats["mean_tracker_ms"] = self._tracker_ms_total / n_fast
                callbacks_snapshot = list(self._callbacks)

            epoch_id = self._current_epoch_id()

            if self._recorder is not None:
                try:
                    self._recorder.record(
                        "perception",
                        "scene_update",
                        epoch_id,
                        {
                            "capture_monotonic_ns": int(capture_ts_ns),
                            "num_objects": len(scene_objects),
                            "tracked": sum(1 for o in scene_objects if o.status == "tracked"),
                            "occluded": sum(1 for o in scene_objects if o.status == "occluded"),
                            "tick_ms": round(elapsed_ms, 2),
                        },
                    )
                except Exception:
                    pass

            for obj, disp_m in moved_events:
                if self._recorder is not None:
                    try:
                        self._recorder.record(
                            "perception",
                            "target_moved",
                            epoch_id,
                            {
                                "capture_monotonic_ns": int(capture_ts_ns),
                                "obj_id": obj.obj_id,
                                "label": obj.label,
                                "displacement_m": round(float(disp_m), 4),
                                "pos_xyz": [round(v, 4) for v in obj.pos_xyz],
                            },
                        )
                    except Exception:
                        pass

        self._notify_moved(moved_events, callbacks_snapshot)

    @staticmethod
    def _notify_moved(
        moved_events: Sequence[tuple[SceneObject, float]],
        callbacks_snapshot: Sequence[Callable[[SceneObject, float], None]],
    ) -> None:
        # Callbacks may call get_snapshot(), so fire them outside the locks.
        for obj, disp_m in moved_events:
            for cb in callbacks_snapshot:
                try:
                    cb(obj, disp_m)
                except Exception as exc:
                    logger.warning("target_moved callback raised %s", exc)

    # ------------------------------------------------------------------
    # v1.5 Slow-Detect keyframes, held-object masking helpers
    # ------------------------------------------------------------------

    def _maybe_submit_keyframe(
        self,
        frames: dict[str, RGBDFrame],
        expected_labels: Optional[list[str]],
        check_paused: bool,
        state: Optional[RobotState] = None,
        *,
        urgent: bool = False,
    ) -> None:
        """Submit at most one pending refresh. A flush supersedes an older capture."""
        with self._lock:
            if urgent:
                self._keyframe_requested.set()
            if not frames or self._stop_event.is_set():
                return
            now = time.monotonic()
            if urgent:
                self._invalidate_pending_keyframe()
            else:
                if self._keyframe_future is not None and not self._keyframe_future.done():
                    return
                if self._hybrid_active and now - self._last_keyframe_submit_mono < self.config.keyframe_interval_s:
                    return
                if self._gpu_lease and not self._gpu_lease.may_submit():
                    return
            if self._keyframe_executor is None:
                self._keyframe_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="async-rua-keyframe"
                )
            labels = list(expected_labels) if expected_labels is not None else None
            self._keyframe_future = self._keyframe_executor.submit(
                self._run_keyframe, self._keyframe_generation, dict(frames), labels,
                check_paused, state, urgent,
            )
            self._last_keyframe_submit_mono = now
            self._keyframe_requested.clear()

    def _run_keyframe(
        self, generation: int, frames: dict[str, RGBDFrame], labels: Optional[list[str]],
        check_paused: bool, state: Optional[RobotState], urgent: bool,
    ) -> None:
        lease = self._gpu_lease
        try:
            if lease and not lease.may_submit(urgent=urgent, reserve=True, timeout_s=.25):
                with self._lock:
                    if urgent and generation == self._keyframe_generation:
                        self._keyframe_requested.set()
                return
            try:
                if generation != self._keyframe_generation:
                    return
                result = self._segment_frames(frames, labels, check_paused)
            finally:
                if lease:
                    lease.release()
            if result is not None:
                self._harvest_keyframe(generation, result, state or self._hal.get_state(), check_paused)
        except Exception:
            with self._lock:
                self._stats["errors"] += 1
            logger.exception("PerceptionDaemon keyframe error")

    def _segment_frames(
        self,
        frames: dict[str, RGBDFrame],
        expected_labels: Optional[list[str]],
        check_paused: bool,
    ) -> Optional[_CameraDetections]:
        def _halted() -> bool:
            return self._stop_event.is_set() or (check_paused and self._paused.is_set())

        def _seg(frame: RGBDFrame) -> Optional[list[Detection2D]]:
            with self._segmenter_guard:
                if _halted():
                    return None
                return list(self._segmenter.segment(
                    frame, expected_labels=expected_labels, robot_mask=frame.robot_mask
                ))

        if _halted():
            return None
        out: _CameraDetections = {}
        if self._parallel_cameras and len(frames) > 1:
            try:
                executor = self._get_camera_executor(len(frames))
                futs = {cam: executor.submit(_seg, fr) for cam, fr in frames.items()}
            except RuntimeError:
                return None
            for cam, f in futs.items():
                dets = f.result()
                if dets is None:
                    return None
                out[cam] = (frames[cam], dets)
        else:
            for cam, fr in frames.items():
                dets = _seg(fr)
                if dets is None:
                    return None
                out[cam] = (fr, dets)
        if _halted():
            return None
        return out

    def _fuse_masks(
        self, per_cam: _CameraDetections, state: RobotState,
    ) -> tuple[list[FusedObservation3D], bool]:
        """Apply identical held-object and workspace filters to every measurement path."""
        table_z = self.config.table_z
        frames = {cam: frame for cam, (frame, _) in per_cam.items()}
        held_label = self._held_object_label(state, table_z=table_z)
        held_masks = self._held_masks(frames, state, table_z)
        views = []
        for cam, (frame, dets) in per_cam.items():
            views.extend(self._lift_detections(cam, frame, dets, held_masks.get(cam), held_label))
        fused = fuse_multiview_detections(
            views, table_z=table_z, robot_state=state, existing_objects=self.registry.get_objects(),
            workspace_bounds=self.config.workspace_bounds,
        )
        return fused, bool(held_masks)

    def _harvest_keyframe(
        self, generation: int, per_cam: _CameraDetections,
        state: RobotState, check_paused: bool,
    ) -> None:
        """Publish SAM3 geometry immediately, even when no subsequent tracking tick arrives."""
        with self._tick_lock:
            if (generation != self._keyframe_generation or self._stop_event.is_set()
                    or (check_paused and self._paused.is_set())):
                return
            fused, _ = self._fuse_masks(per_cam, state)
            with self._lock:
                if generation != self._keyframe_generation or self._stop_event.is_set():
                    return
                # Fast ticks may have advanced while SAM3 was running.
                ts = max(self._latest_perception_ns, max(int(f.monotonic_ns) for f, _ in per_cam.values()))
                moved = self.registry.update(fused, ts, robot_state=state)
                objects = self.registry.get_objects(now_ts_ns=ts)
                if self._fast_tracker is not None:
                    for cam, (frame, dets) in per_cam.items():
                        self._fast_tracker.update_from_keyframe(cam, frame, dets, world_objects=objects)
                self._latest_objects = objects
                self._latest_perception_ns = ts
                self._perception_buffer.append((ts, objects))
                if objects:
                    self._seeded.set()
                self._stats["target_moved_events"] += len(moved)
                callbacks = list(self._callbacks)
                self._publish_keyframe()
        self._notify_moved(moved, callbacks)

    def _held_masks(
        self, segmentable_frames: dict[str, RGBDFrame], robot_state: RobotState, table_z: float
    ) -> dict[str, Optional[np.ndarray]]:
        held_masks: dict[str, Optional[np.ndarray]] = {}
        if self.config.held_object_masking and robot_state.is_holding_object:
            for cam_name, frame in segmentable_frames.items():
                try:
                    held_masks[cam_name] = build_held_object_mask(
                        frame,
                        robot_state,
                        held_radius_m=self.config.held_radius_m,
                        depth_margin_m=self.config.held_depth_margin_m,
                        table_z=table_z,
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    logger.debug("held mask failed for %s: %s", cam_name, exc)
                    held_masks[cam_name] = None
        return held_masks

    def _lift_detections(
        self,
        cam_name: str,
        frame: RGBDFrame,
        dets_2d: Sequence[Detection2D],
        held: Optional[np.ndarray],
        held_label: Optional[str],
    ) -> list[ViewDetection3D]:
        """Back-project a single camera's masks for both tracking ticks and targeted probes."""
        rm = frame.robot_mask
        held_sel = held
        if held is not None and rm is not None:
            held_sel = held & ~np.asarray(rm, dtype=bool)
        held_idx = self._select_held_detection(dets_2d, held_sel, held_label)
        if held_idx is not None and self._latched_held_label is None:
            self._latched_held_label = dets_2d[held_idx].label
        held_excl = held
        if held_excl is not None and held_idx is not None:
            det_mask = np.asarray(dets_2d[held_idx].mask, dtype=bool)
            if det_mask.shape == held_excl.shape and np.any(det_mask):
                det_dilated = cv2.dilate(
                    det_mask.astype(np.uint8), np.ones((3, 3), np.uint8)
                ).astype(bool)
                held_excl = held_excl & det_dilated
        eff_mask = rm
        if held_excl is not None and np.any(held_excl):
            eff_mask = held_excl if rm is None else (np.asarray(rm, dtype=bool) | held_excl)
        cam_origin = np.asarray(frame.calibration.extrinsic_c2w, dtype=np.float64)[:3, 3]
        cam_dets: list[ViewDetection3D] = []
        for i, det in enumerate(dets_2d):
            # The held object itself is measured with the robot mask only; everything else
            # (plates / tables beneath it) excludes the held object's pixels as well.
            excl = rm if i == held_idx else eff_mask
            pts = back_project_mask(det.mask, frame.depth, frame.calibration, robot_mask=excl)
            if len(pts) == 0:
                continue
            ring_z = estimate_surrounding_ring_z(
                det.mask, frame.depth, frame.calibration, robot_mask=eff_mask,
                obj_z_bounds=_fast_quantile_bounds(pts[:, 2], LOW_Q, HIGH_Q),
            )
            cam_dets.append(
                ViewDetection3D(
                    cam_name=cam_name,
                    label=det.label,
                    score=det.score,
                    color_rgb=det.color_rgb,
                    points_world=pts,
                    camera_origin=cam_origin,
                    ring_z=ring_z,
                    area_px=det.area,
                )
            )
        return cam_dets

    def _held_object_label(
        self, robot_state: RobotState, *, table_z: float = 0.0
    ) -> Optional[str]:
        """Label of the held object, latched across a carry so long moves don't misidentify pads."""
        if not bool(robot_state.is_holding_object):
            self._latched_held_label = None
            return None
        if self._latched_held_label is not None:
            return self._latched_held_label
        if robot_state.eef_pose is None or len(robot_state.eef_pose) < 3:
            return None
        eef = np.asarray(robot_state.eef_pose[:3], dtype=np.float64)
        best_label: Optional[str] = None
        best_d = 0.15
        for obj in self.registry.get_objects():
            if is_flat_scene_object(obj, table_z=table_z):
                continue
            d = float(np.linalg.norm(np.asarray(obj.pos_xyz, dtype=np.float64) - eef))
            if d < best_d:
                best_d = d
                best_label = obj.label
        if best_label is not None:
            self._latched_held_label = best_label
        return best_label

    @staticmethod
    def _select_held_detection(
        dets_2d: Sequence[Detection2D],
        held: Optional[np.ndarray],
        held_label: Optional[str],
    ) -> Optional[int]:
        """Index of the detection that IS the held object (mostly inside ``held`` & best IoU)."""
        if held is None or not np.any(held):
            return None
        held_area = int(np.count_nonzero(held))
        best_i: Optional[int] = None
        best_iou = 0.0
        for i, det in enumerate(dets_2d):
            m = np.asarray(det.mask, dtype=bool)
            if m.shape != held.shape:
                continue
            area = int(np.count_nonzero(m))
            if area == 0:
                continue
            inter = int(np.count_nonzero(m & held))
            if inter < ON_ROBOT * area:
                continue
            if held_label is not None and not labels_compatible(det.label, held_label):
                continue
            iou = inter / float(area + held_area - inter)
            if iou > best_iou:
                best_iou = iou
                best_i = i
        return best_i

    def _select_aligned_frames(self) -> dict[str, RGBDFrame]:
        """Pick the freshest multi-camera frame set aligned within `max_skew_tolerance_ms`."""
        non_empty = {cam: buf for cam, buf in self._frame_buffers.items() if len(buf) > 0}
        if not non_empty:
            return {}
        if len(non_empty) == 1:
            cam, buf = next(iter(non_empty.items()))
            return {cam: buf[-1][1]}

        # Identify the freshest camera and search backwards over recent candidates for an
        # aligned tuple across all cameras that have reported within the last 500 ms.
        newest_cam = max(non_empty.keys(), key=lambda c: non_empty[c][-1][0])
        newest_ts = non_empty[newest_cam][-1][0]
        recency_cutoff_ns = newest_ts - 500_000_000
        active_cams = [c for c, buf in non_empty.items() if buf[-1][0] >= recency_cutoff_ns]
        if not active_cams:
            active_cams = list(non_empty.keys())

        tol_ns = int(self.config.max_skew_tolerance_ms * 1_000_000)
        search_window_ns = max(150_000_000, int(3.0 / self.config.rate_hz * 1e9))

        best_tuple: Optional[dict[str, RGBDFrame]] = None
        best_skew_ns = 1 << 62

        for cand_ts, cand_frame in reversed(non_empty[newest_cam]):
            if newest_ts - cand_ts > search_window_ns:
                break
            chosen: dict[str, RGBDFrame] = {newest_cam: cand_frame}
            min_t = cand_ts
            max_t = cand_ts
            for cam in active_cams:
                if cam == newest_cam:
                    continue
                t_best, f_best = min(non_empty[cam], key=lambda item: abs(item[0] - cand_ts))
                chosen[cam] = f_best
                if t_best < min_t:
                    min_t = t_best
                if t_best > max_t:
                    max_t = t_best
            skew_ns = max_t - min_t
            if skew_ns <= tol_ns:
                return chosen
            if skew_ns < best_skew_ns:
                best_skew_ns = skew_ns
                best_tuple = chosen

        if best_tuple is not None:
            return best_tuple
        return {cam: non_empty[cam][-1][1] for cam in active_cams}
