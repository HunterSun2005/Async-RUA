"""Launch the optional staged workcell exclusively in child interpreters."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from ..store import append_result, atomic_write_json

_MODULE = "async_rua.tests.experimental_staged_3w.staged_3w_runner"
_ROOT = Path(__file__).resolve().parents[3]


def run_staged_3w_trials(
    *,
    vllm_url,
    model,
    sam3_url,
    output_dir,
    trials=3,
    clock_mode="eval_pause_idle",
    max_sim_steps=4000,
    timeout_s=180.0,
    export_video=False,
    python_bin=None,
    workcell_dir=None,
) -> dict:
    script = _ROOT.joinpath(*_MODULE.split(".")).with_suffix(".py")
    if not script.is_file():
        raise FileNotFoundError(f"Optional staged 3W runner is absent from this checkout: {script}")
    folder = Path(output_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.jsonl").write_text("")
    rows = []
    for index in range(trials):
        trial = folder / f"trial_{index:03d}"
        trial.mkdir(exist_ok=True)
        cmd = [
            str(python_bin or sys.executable),
            "-m",
            _MODULE,
            "--vllm-url",
            vllm_url,
            "--model",
            model,
            "--sam3-url",
            sam3_url,
            "--out-dir",
            str(trial),
            "--clock-mode",
            clock_mode,
            "--max-sim-steps",
            str(max_sim_steps),
            "--timeout-s",
            str(timeout_s),
        ]
        if workcell_dir:
            cmd.extend(["--workcell-dir", str(Path(workcell_dir).resolve())])
        if export_video:
            cmd.extend(["--record-frame-stride", "1"])
        data, error = {}, None
        source = trial / "summary.json"
        previous = source.stat().st_mtime_ns if source.exists() else None
        try:
            proc = subprocess.run(
                cmd,
                cwd=_ROOT,
                capture_output=True,
                text=True,
                check=False,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                timeout=timeout_s + 60,
            )
            if proc.returncode:
                error = f"exit {proc.returncode}: {(proc.stderr or '')[-1000:]}"
            if not source.exists() or source.stat().st_mtime_ns == previous:
                error = error or "staged 3W runner produced no new summary.json"
            else:
                data = json.loads(source.read_text())
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            error = str(exc)
        progress = data.get("progress") or {}
        row = dict(
            trial_idx=index,
            seal_success=bool(data.get("seal_success")),
            stage_idx=data.get("stage_idx", progress.get("stage_idx", 0)),
            groove_max_error_m=data.get("groove_max_error_m", progress.get("groove_max_error_m")),
            cover_home_err_mm=data.get("cover_home_err_mm"),
            phase2a=data.get("phase2a"),
            phase2b=data.get("phase2b"),
            video_path=data.get("video_path"),
            error=data.get("error") or error,
        )
        if export_video and (trial / "frames").is_dir():
            try:
                from ..video import export_triplet_frames_to_mp4

                video = export_triplet_frames_to_mp4(trial / "frames", trial / "video.mp4", codec="auto")
                row["video_path"] = video["video_path"]
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                row["video_error"] = str(exc)
        rows.append(row)
        append_result(folder, row)
    summary = dict(
        trials=rows,
        seal_successes=sum(r["seal_success"] for r in rows),
        errors=sum(bool(r["error"]) for r in rows),
    )
    atomic_write_json(folder / "summary.json", summary)
    return summary
