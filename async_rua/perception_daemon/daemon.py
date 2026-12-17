"""Persistent 10-30 Hz 3D PerceptionDaemon conforming to `contracts.PerceptionSource`.

Operates strictly on rendered/captured `RGBDFrame`s from `RobotHAL.get_rgbd_frames()`
(never simulator ground truth), runs pluggable 2D mask segmentation (`ColorDepthSegmenter`
or `Sam3Segmenter`), back-projects & fuses multi-view 3D point clouds, tracks persistent
`SceneObject`s via `ObjectRegistry` with anti-occlusion Re-ID, and assembles <= 30 ms
monotonic-clock-aligned `WorldSnapshot`s from ring buffers.
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Literal, Optional, Sequence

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
    FusedObservation3D,
    ViewDetection3D,
    back_project_mask,
    estimate_surrounding_ring_z,
    fuse_multiview_detections,
)
from .object_registry import ObjectRegistry
from .segmenters import (
    DEFAULT_SAM3_TIMEOUT_S,
    DEFAULT_SAM3_URL,
    ColorDepthSegmenter,
    MaskSegmenter,
    Sam3Segmenter,
    extract_query_labels_from_instruction,
)

logger = logging.getLogger(__name__)

SegmenterBackend = Literal["color_depth", "sam3"]


@dataclass(slots=True)
class PerceptionConfig:
    """Configuration for `PerceptionDaemon`."""

    rate_hz: float = 20.0
    capture_rate_hz: Optional[float] = None
    segmenter_backend: SegmenterBackend = "color_depth"
    sam3_url: str = DEFAULT_SAM3_URL
    sam3_request_timeout_s: float = DEFAULT_SAM3_TIMEOUT_S
    sam3_max_prompts_per_tick: Optional[int] = None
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
    ) -> None:
        cfg = copy.copy(config) if config is not None else PerceptionConfig()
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

        self._owns_segmenter = segmenter is None
        if segmenter is not None:
            self._segmenter: MaskSegmenter = segmenter
        elif cfg.segmenter_backend == "sam3":
            self._segmenter = Sam3Segmenter(
                url=cfg.sam3_url,
                default_prompts=self._expected_labels,
                request_timeout_s=cfg.sam3_request_timeout_s,
                max_prompts_per_tick=cfg.sam3_max_prompts_per_tick,
            )
        elif cfg.segmenter_backend == "color_depth":
            self._segmenter = ColorDepthSegmenter(table_z=cfg.table_z)
        else:
            raise ValueError(f"Unsupported segmenter_backend: {cfg.segmenter_backend!r}")

        self._segmenter_is_thread_safe: bool = isinstance(
            self._segmenter, (Sam3Segmenter, ColorDepthSegmenter)
        ) or bool(getattr(self._segmenter, "thread_safe", False))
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
        )
        self.frame_buffer = DropOldestFrameBuffer(preextract_jpeg=True)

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
        }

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
        with self._lock:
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
            self.frame_buffer.clear(reset_counters=True)
            self._frame_buffers.clear()
            self._state_buffer.clear()
            self._perception_buffer.clear()
            self._latest_objects = []
            self._latest_perception_ns = 0
            self._occlude_until_ns.clear()
            self._active_blackout_cams.clear()

    def set_expected_labels(self, expected_labels: Optional[Sequence[str]]) -> None:
        """Update task-instruction object label hints (analogous to SAM3 text prompts)."""
        with self._lock:
            self._expected_labels = list(expected_labels) if expected_labels is not None else None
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

    def get_scene_objects(self) -> tuple[list[SceneObject], int]:
        """Return latest tracked 3D scene objects and the perception monotonic_ns timestamp."""
        with self._lock:
            if self._latest_perception_ns == 0:
                return list(self.registry.get_objects()), 0
            return copy.deepcopy(self._latest_objects), int(self._latest_perception_ns)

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
                    self._perception_buffer, key=lambda item: abs(item[0] - ref_ns)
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
                        if not fr.rgb_jpeg and fr.robot_mask is not None:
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
            table_z = self.config.table_z

        if delay_ms > 0.0:
            if self._stop_event.wait(delay_ms / 1000.0):
                return

        if check_paused and self._paused.is_set():
            with self._lock:
                self._stats["paused_skipped_ticks"] += 1
            return

        # Serialize all access to self._rng, self._segmenter, and self.registry so
        # concurrent get_snapshot() / measure_once() / _run_loop() calls never race.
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

            # Segment and back-project each visible (non-blacked-out) camera view
            def _segment_camera_view(
                cam_name: str, frame: RGBDFrame
            ) -> list[ViewDetection3D]:
                if self._stop_event.is_set() or (check_paused and self._paused.is_set()):
                    return []
                rm = frame.robot_mask
                dets_2d = self._segmenter.segment(
                    frame,
                    expected_labels=expected_labels,
                    robot_mask=rm,
                )
                if self._stop_event.is_set() or (check_paused and self._paused.is_set()):
                    return []
                cam_origin = np.asarray(frame.calibration.extrinsic_c2w, dtype=np.float64)[:3, 3]
                cam_dets: list[ViewDetection3D] = []
                for det in dets_2d:
                    pts = back_project_mask(
                        det.mask, frame.depth, frame.calibration, robot_mask=rm
                    )
                    if len(pts) == 0:
                        continue
                    ring_z = estimate_surrounding_ring_z(
                        det.mask, frame.depth, frame.calibration, robot_mask=rm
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

            view_detections: list[ViewDetection3D] = []
            if self._parallel_cameras and len(segmentable_frames) > 1:
                executor = self._get_camera_executor(len(segmentable_frames))
                futures = [
                    executor.submit(_segment_camera_view, cam_name, frame)
                    for cam_name, frame in segmentable_frames.items()
                ]
                for fut in futures:
                    while True:
                        if self._stop_event.is_set():
                            for f in futures:
                                f.cancel()
                            return
                        try:
                            cam_dets = fut.result(timeout=0.05)
                            break
                        except FuturesTimeoutError:
                            continue
                        except Exception:
                            if self._stop_event.is_set():
                                for f in futures:
                                    f.cancel()
                                return
                            for f in futures:
                                f.cancel()
                            raise
                    view_detections.extend(cam_dets)
            else:
                for cam_name, frame in segmentable_frames.items():
                    if self._stop_event.is_set() or (check_paused and self._paused.is_set()):
                        return
                    view_detections.extend(_segment_camera_view(cam_name, frame))

            if self._stop_event.is_set() or (check_paused and self._paused.is_set()):
                return

            existing_objects = self.registry.get_objects()
            fused_obs: list[FusedObservation3D] = fuse_multiview_detections(
                view_detections,
                table_z=table_z,
                robot_state=robot_state,
                existing_objects=existing_objects,
            )

            # Update persistent ObjectRegistry (handles anti-occlusion Re-ID & displacement detection)
            moved_events = self.registry.update(
                fused_obs,
                capture_ts_ns,
                robot_state=robot_state,
            )
            scene_objects = self.registry.get_objects(now_ts_ns=capture_ts_ns)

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
                self._perception_buffer.append((int(capture_ts_ns), copy.deepcopy(scene_objects)))
                self._latest_objects = scene_objects
                self._latest_perception_ns = int(capture_ts_ns)
                self._stats["ticks"] += 1
                self._stats["dropped_frames"] += dropped_count
                self._stats["occluded_frames"] += occluded_count
                self._stats["target_moved_events"] += len(moved_events)
                self._stats["last_tick_ms"] = elapsed_ms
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

        # Fire target_moved callbacks OUTSIDE locks to avoid any deadlock if callbacks call get_snapshot()
        for obj, disp_m in moved_events:
            for cb in callbacks_snapshot:
                try:
                    cb(obj, disp_m)
                except Exception as exc:
                    logger.warning("target_moved callback raised %s", exc)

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
