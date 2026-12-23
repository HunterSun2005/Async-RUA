"""Drop-oldest capacity-1 per-camera frame staging buffer for Async-RUA perception.

Decouples asynchronous HAL frame fetch and JPEG pre-extraction (producer thread) from
3D segmentation + back-projection + tracking (consumer thread) so slow vision ticks or
injected latency NEVER build up a stale frame queue.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

from async_rua.contracts.types import RGBDFrame, RobotState

from .geometry_3d import valid_depth_mask


def encode_rgb_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    """Encode an ``(H, W, 3)`` uint8 RGB image into JPEG bytes."""
    bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return b""
    return bytes(buf.tobytes())


def inspect_frame_blackout(
    frame: RGBDFrame,
    *,
    min_mean_brightness: float = 3.0,
    max_invalid_depth_ratio: float = 0.95,
) -> tuple[bool, float, float]:
    """Inspect whether an RGB-D frame is blacked out / fully occluded.

    Returns ``(is_blackout, mean_brightness, invalid_depth_ratio)``.
    A frame is classified as blacked out when ``mean_brightness < min_mean_brightness``
    (default 3.0 / 255) OR ``invalid_depth_ratio > max_invalid_depth_ratio`` (default 0.95).
    """
    rgb = np.asarray(frame.rgb)
    mean_brightness = float(np.mean(rgb)) if rgb.size > 0 else 0.0
    depth = np.asarray(frame.depth)
    if depth.size == 0:
        invalid_ratio = 1.0
    else:
        valid_ratio = float(np.count_nonzero(valid_depth_mask(depth))) / float(depth.size)
        invalid_ratio = 1.0 - valid_ratio
    is_blackout = (mean_brightness < min_mean_brightness) or (invalid_ratio > max_invalid_depth_ratio)
    return is_blackout, mean_brightness, invalid_ratio


def is_frame_blacked_out(
    frame: RGBDFrame,
    *,
    min_mean_brightness: float = 3.0,
    max_invalid_depth_ratio: float = 0.95,
) -> bool:
    """Return True if ``frame`` has mean brightness < 3 or invalid depth > 95%."""
    blackout, _, _ = inspect_frame_blackout(
        frame,
        min_mean_brightness=min_mean_brightness,
        max_invalid_depth_ratio=max_invalid_depth_ratio,
    )
    return blackout


class DropOldestFrameBuffer:
    """Thread-safe capacity-1-per-camera drop-oldest frame buffer with JPEG pre-extraction.

    When the producer stages a new frame for a camera whose previous frame has not yet
    been consumed by the 3D perception worker, the older frame is immediately overwritten
    and ``dropped_frames_count`` is incremented — preventing stale queue accumulation.
    """

    def __init__(
        self,
        *,
        preextract_jpeg: bool = True,
        jpeg_quality: int = 85,
    ) -> None:
        self._preextract_jpeg = bool(preextract_jpeg)
        self._jpeg_quality = int(jpeg_quality)
        self._cond = threading.Condition(threading.Lock())
        self._slots: dict[str, RGBDFrame] = {}
        self._unconsumed_cams: set[str] = set()
        self._latest_state: Optional[RobotState] = None
        self._dropped_frames_count: int = 0
        self._produced_frames_count: int = 0
        self._consumed_batches_count: int = 0
        self._closed: bool = False

    def _prepare_frame(self, frame: RGBDFrame) -> RGBDFrame:
        if self._preextract_jpeg and not frame.rgb_jpeg:
            jpeg = encode_rgb_jpeg(frame.rgb, quality=self._jpeg_quality)
            return RGBDFrame(
                cam_name=frame.cam_name,
                monotonic_ns=int(frame.monotonic_ns),
                rgb=frame.rgb,
                depth=frame.depth,
                rgb_jpeg=jpeg,
                calibration=frame.calibration,
                frame_seq=frame.frame_seq,
                robot_mask=frame.robot_mask,
            )
        return frame

    def put(
        self,
        cam_name: str,
        frame: RGBDFrame,
        *,
        robot_state: Optional[RobotState] = None,
    ) -> bool:
        """Stage a single camera frame (capacity 1, drop-oldest).

        Returns ``True`` if an unconsumed older frame for ``cam_name`` was dropped.
        """
        prepared = self._prepare_frame(frame)
        with self._cond:
            if self._closed:
                return False
            dropped = cam_name in self._unconsumed_cams
            if dropped:
                self._dropped_frames_count += 1
            self._slots[cam_name] = prepared
            self._unconsumed_cams.add(cam_name)
            self._produced_frames_count += 1
            if robot_state is not None:
                self._latest_state = robot_state
            self._cond.notify_all()
            return dropped

    def put_batch(
        self,
        frames: dict[str, RGBDFrame],
        *,
        robot_state: Optional[RobotState] = None,
    ) -> int:
        """Atomically stage a multi-camera capture bundle (capacity 1 per camera, drop-oldest).

        Returns the number of unconsumed older frames dropped by this batch.
        """
        if not frames:
            return 0
        prepared = {cam: self._prepare_frame(fr) for cam, fr in frames.items()}
        with self._cond:
            if self._closed:
                return 0
            dropped_now = 0
            for cam, fr in prepared.items():
                if cam in self._unconsumed_cams:
                    self._dropped_frames_count += 1
                    dropped_now += 1
                self._slots[cam] = fr
                self._unconsumed_cams.add(cam)
                self._produced_frames_count += 1
            if robot_state is not None:
                self._latest_state = robot_state
            self._cond.notify_all()
            return dropped_now

    def get_latest(
        self,
        timeout_s: Optional[float] = None,
    ) -> tuple[dict[str, RGBDFrame], Optional[RobotState]]:
        """Consume the freshest staged frames across cameras (blocks until new data or timeout)."""
        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))
        with self._cond:
            while not self._unconsumed_cams and not self._closed:
                if deadline is None:
                    self._cond.wait()
                else:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return {}, None
                    self._cond.wait(rem)
            if not self._unconsumed_cams:
                return {}, None
            out = dict(self._slots)
            state = self._latest_state
            self._unconsumed_cams.clear()
            self._consumed_batches_count += 1
            return out, state

    def peek_latest(self) -> tuple[dict[str, RGBDFrame], Optional[RobotState]]:
        """Non-blocking snapshot of the latest staged frames without consuming."""
        with self._cond:
            return dict(self._slots), self._latest_state

    @property
    def dropped_frames_count(self) -> int:
        with self._cond:
            return int(self._dropped_frames_count)

    @property
    def produced_frames_count(self) -> int:
        with self._cond:
            return int(self._produced_frames_count)

    @property
    def consumed_batches_count(self) -> int:
        with self._cond:
            return int(self._consumed_batches_count)

    @property
    def pending_count(self) -> int:
        with self._cond:
            return len(self._unconsumed_cams)

    def clear(self, *, reset_counters: bool = False) -> None:
        with self._cond:
            self._slots.clear()
            self._unconsumed_cams.clear()
            self._latest_state = None
            if reset_counters:
                self._dropped_frames_count = 0
                self._produced_frames_count = 0
                self._consumed_batches_count = 0

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def reopen(self) -> None:
        with self._cond:
            self._closed = False
