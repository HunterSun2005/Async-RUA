"""Post-episode triplet video export from RAM or FR3 JPEG recordings."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

Triplet = tuple[int, np.ndarray, np.ndarray, np.ndarray | None]
FrameSource = Iterable[Triplet] | str | Path


@lru_cache(maxsize=1)
def probe_nvenc() -> bool:
    """Check that ffmpeg can actually open the encoder and encode frames."""
    try:
        probe = subprocess.run(
            ["ffmpeg", "-f", "lavfi", "-i", "nullsrc=s=640x480", "-t", "0.1",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def resolve_video_codec(preferred: str = "auto") -> tuple[str, list[str]]:
    preferred = preferred.lower()
    if preferred not in ("auto", "nvenc", "h264_nvenc", "libx264", "x264", "cpu"):
        raise ValueError(f"Unknown video codec {preferred!r}")
    if preferred in ("auto", "nvenc", "h264_nvenc") and probe_nvenc():
        return "h264_nvenc", [
            "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-b:v", "0",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        ]
    return "libx264", [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-threads", "4",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ]


def _read_jpeg(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Missing or unreadable recording frame {path}")
    return frame


def _jpeg_triplets(directory: Path) -> Iterable[Triplet]:
    # OpenCV decodes into BGR. Keep this ordering all the way through the pipe.
    paths = directory.glob("step_*_agentview.jpg")
    for agent in sorted(paths, key=lambda p: int(p.name.split("_")[1])):
        prefix = agent.name.removesuffix("agentview.jpg")
        right = directory / f"{prefix}right_wrist.jpg"
        yield (int(prefix.split("_")[1]), _read_jpeg(agent),
               _read_jpeg(directory / f"{prefix}wrist.jpg"),
               _read_jpeg(right) if right.exists() else None)


def export_triplet_frames_to_mp4(
    frames: FrameSource,
    out_mp4: str | Path,
    *,
    fps: int = 20,
    stage_steps: dict[str, int] | None = None,
    codec: str = "auto",
) -> dict:
    """Stream three 720px square views and a stage banner to ffmpeg.

    Stage steps are inclusive start steps. An absent right wrist leaves a black panel.
    """
    start = time.perf_counter()
    if fps <= 0:
        raise ValueError("fps must be positive")
    directory = isinstance(frames, (str, Path))
    source = _jpeg_triplets(Path(frames)) if directory else frames
    stages = sorted((stage_steps or {}).items(), key=lambda item: item[1], reverse=True)
    path = Path(out_mp4)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoder, flags = resolve_video_codec(codec)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24" if directory else "rgb24",
        "-s:v", "2160x756", "-r", str(fps), "-i", "pipe:0", "-an", *flags,
    ]
    canvas = np.empty((756, 2160, 3), dtype=np.uint8)
    panels = [canvas[36:, x:x + 720] for x in (0, 720, 1440)]
    count = 0
    # Publish only a complete MP4. Keep stderr off the bounded pipe so even a
    # long encoder error cannot block the producer while it writes frame data.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp, tempfile.TemporaryFile() as errors:
        output = Path(tmp) / "video.mp4"
        with subprocess.Popen([*cmd, str(output)], stdin=subprocess.PIPE, stderr=errors) as proc:
            assert proc.stdin is not None
            try:
                with proc.stdin:
                    for step, ag, wr, rw in source:
                        for panel, image in zip(panels, (ag, wr, rw)):
                            if image is None:
                                panel.fill(0)
                            elif image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                                raise ValueError(f"Expected a uint8 three-channel image at step {step}")
                            elif image.shape[:2] == (720, 720):
                                panel[:] = image
                            else:
                                cv2.resize(image, (720, 720), dst=panel, interpolation=cv2.INTER_LINEAR)
                        canvas[:36] = 24
                        stage = next((name for name, first in stages if first <= step), "")
                        cv2.putText(canvas, f"Step {step}    {stage}", (14, 26),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2, cv2.LINE_AA)
                        proc.stdin.write(memoryview(canvas).cast("B"))
                        count += 1
            except BrokenPipeError:
                # Report the encoder diagnostic below.
                pass
        if proc.returncode:
            errors.seek(0)
            raise RuntimeError(f"ffmpeg {encoder} failed: {errors.read().decode(errors='replace')}")
        if not count:
            raise ValueError("No recorded frames to export")
        output.replace(path)
    return {"video_path": str(path), "codec": encoder, "frames": count,
            "wall_s": time.perf_counter() - start, "fps": fps}


def _lower_worker_priority() -> None:
    # On Linux niceness is per-thread and inherited by the ffmpeg child.
    if sys.platform.startswith("linux"):
        try:
            os.nice(10)
        except OSError:
            pass


class DeferredVideoQueue:
    """Submit after the realtime window, then drain before the next one.

    A single low-priority worker serializes exports. RAM submissions snapshot
    the sequence of frame references so callers may clear their recording list.
    """

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video",
                                        initializer=_lower_worker_priority)
        self._jobs: list[Future] = []

    def submit(self, frames: FrameSource, out_mp4: str | Path, **kwargs) -> Future:
        if not isinstance(frames, (str, Path)):
            frames = tuple(frames)
        job = self._pool.submit(export_triplet_frames_to_mp4, frames, out_mp4, **kwargs)
        self._jobs.append(job)
        return job

    def drain(self) -> list[dict]:
        jobs, self._jobs = self._jobs, []
        wait(jobs)
        return [job.result() for job in jobs]

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self.drain()

    def __enter__(self) -> DeferredVideoQueue:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
