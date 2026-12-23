"""Cooperative GPU scheduling windows on a single host."""

import fcntl
from pathlib import Path
import shutil
import subprocess

from .schema import HardwareClass

GPU_FIELDS = "index,name,memory.total,memory.used,memory.free,utilization.gpu"
DEFAULT_LOCK = "/tmp/async_rua_eval_gpu.lock"


class GpuWindowLock:
    def __init__(self, lock_path, mode: HardwareClass, blocking=True):
        if mode not in ("throughput", "realtime_exclusive"):
            raise ValueError(mode)
        self.path = Path(lock_path)
        self.flags = fcntl.LOCK_SH if mode == "throughput" else fcntl.LOCK_EX
        if not blocking:
            self.flags |= fcntl.LOCK_NB

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a")
        try:
            fcntl.flock(self.file, self.flags)
        except BlockingIOError as exc:
            self.file.close()
            raise RuntimeError(f"GPU window busy at {self.path}") from exc
        except BaseException:
            self.file.close()
            raise
        return self

    def __exit__(self, *exc):
        self.file.close()


class GpuMonitor:
    def __init__(self, csv_path, enabled=True):
        self.path = Path(csv_path)
        self.enabled = enabled
        self.process = self.file = None

    def __enter__(self):
        if self.enabled and shutil.which("nvidia-smi"):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.file = self.path.open("a")
            try:
                self.process = subprocess.Popen(
                    [
                        "nvidia-smi",
                        f"--query-gpu=timestamp,{GPU_FIELDS}",
                        "--format=csv,noheader,nounits",
                        "-lms",
                        "500",
                    ],
                    stdout=self.file,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                self.file.close()
        return self

    def __exit__(self, *exc):
        try:
            if self.process:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            if self.file:
                self.file.close()
