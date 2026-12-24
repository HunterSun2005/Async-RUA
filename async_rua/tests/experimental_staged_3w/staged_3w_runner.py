"""Run one uninterrupted Mode A 3W episode with two live streaming policy tasks."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import sysconfig
from contextlib import AsyncExitStack
from dataclasses import asdict
from datetime import datetime
from importlib import import_module, metadata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from async_rua.contracts import TaskSpec
from async_rua.perception_daemon import (
    FusedObservation3D,
    ObjectRegistry,
    PerceptionConfig,
    PerceptionDaemon,
    labels_compatible,
)
from async_rua.sim_wallclock.fr3_workcell_adapter import DEFAULT_HARNESS_SRC, DEFAULT_WORKCELL_DIR

from .sam3_bimanual_seal import XYZ, locate_workcell_objects, measure_cover_world, run_stage1_to_4_seal_on_fixture
from .staged_3w_hal import Experimental3WMultiArmHAL, NoResetArmView

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[2]
LOCAL_WORKCELL_DIR = REPO_ROOT / "examples/mujoco"
LOCAL_HARNESS_SRC = REPO_ROOT / "harness/src"
FIXTURE_ID = "track_fixture_1"
START_ID = "track_start_spot_1"
PRESS = "pick up the white cover, press it onto the fixture and keep holding it under pressure"
RETURN = "lift the white cover and place it on the start spot"


def _prepare_workcell(workcell_dir: Path | None = None, harness_src: Path | None = None) -> tuple[Path, Path]:
    # Import the workcell harness before runner.py loads the local kernel bridge.
    sys.dont_write_bytecode = True
    os.environ.setdefault("MUJOCO_GL", "egl")
    wc_dir = (workcell_dir or (LOCAL_WORKCELL_DIR if LOCAL_WORKCELL_DIR.is_dir() else DEFAULT_WORKCELL_DIR)).resolve()
    hs_dir = (harness_src or DEFAULT_HARNESS_SRC).resolve()
    sys.path[:0] = [str(hs_dir), str(wc_dir)]
    harness = import_module("rua_harness")
    if not Path(harness.__file__).resolve().is_relative_to(hs_dir):
        raise ImportError(f"Unexpected rua_harness location {harness.__file__} (expected under {hs_dir})")

    # The LIBERO venv inherits MuJoCo 3.3.0, which cannot compile the 3W
    # fixture. Its base Python provides 3.7.0. Scope the lookup to MuJoCo.
    base = Path(sysconfig.get_path("platlib", vars={"platbase": sys.base_prefix}))
    if metadata.version("mujoco") == "3.3.0" and (base / "mujoco").is_dir():
        sys.path.insert(0, str(base))
        try:
            import_module("mujoco")
        finally:
            sys.path.remove(str(base))
    return wc_dir, hs_dir


class _AnchoredMemoryRegistry(ObjectRegistry):
    """Carry a remembered t=0 SAM3 static anchor alongside live SAM3 tracks."""

    def __init__(
        self,
        *,
        anchor_id: str,
        label: str,
        pos_xyz: XYZ,
        bbox_xyz: XYZ,
        cfg: PerceptionConfig,
    ) -> None:
        super().__init__(
            stale_timeout_ms=cfg.stale_timeout_ms,
            table_z=cfg.table_z,
            target_moved_threshold_m=cfg.target_moved_threshold_m,
        )
        self._anchor_id = anchor_id
        self._anchor_label = label
        obs = FusedObservation3D(
            label=label,
            pos_xyz=tuple(pos_xyz),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=tuple(bbox_xyz),
            conf=1.0,
            color_rgb=(0.6, 0.6, 0.6),
            num_points=0,
        )
        # Zero timestamp marks static episodic geometry to LateBinder across paused inference.
        self.upsert_observations([obs], timestamp_ns=0)

    def _mark_missing(self, tr, timestamp_ns):
        if tr.obj_id != self._anchor_id:
            super()._mark_missing(tr, timestamp_ns)

    def _apply_observations(self, observations, timestamp_ns, robot_state, *, full_frame):
        if self.get_object(self._anchor_id) is not None:
            observations = [o for o in observations if not labels_compatible(o.label, self._anchor_label)]
        return super()._apply_observations(observations, timestamp_ns, robot_state, full_frame=full_frame)


def inject_start_spot(perception: PerceptionDaemon, cover_home_left_base_xyz: XYZ) -> None:
    """Install the remembered start spot at the cover's seated tabletop pose so Stage 2B sets down at ~25 mm."""
    if perception.is_running or len(perception.registry):
        raise ValueError("Seed the start spot on a fresh Stage 2B daemon")
    perception.registry = _AnchoredMemoryRegistry(
        anchor_id=START_ID,
        label="start spot",
        pos_xyz=tuple(float(v) for v in cover_home_left_base_xyz),
        bbox_xyz=(0.044, 0.054, 0.024),
        cfg=perception.config,
    )


def inject_fixture_memory(perception: PerceptionDaemon, fixture_left_base_xyz: XYZ, fixture_top_z: float) -> None:
    """Preserve the unobscured t=0 SAM3 fixture track after the green ring occludes its top rim."""
    if perception.is_running or len(perception.registry):
        raise ValueError("Seed the fixture anchor on a fresh Stage 2A daemon")
    center_z = float(fixture_top_z) * 0.5
    perception.registry = _AnchoredMemoryRegistry(
        anchor_id=FIXTURE_ID,
        label="fixture",
        pos_xyz=(float(fixture_left_base_xyz[0]), float(fixture_left_base_xyz[1]), center_z),
        bbox_xyz=(0.044, 0.068, float(fixture_top_z)),
        cfg=perception.config,
    )


async def _run_v3_stage(
    cfg,
    view: NoResetArmView,
    *,
    task_id: str,
    instruction: str,
    seed_fn,
    reserve_ids: dict[str, str] | None = None,
    require_holding: bool = False,
):
    from async_rua.flush_guard.epoch_guard_v3 import EpochFlushGuardV3
    from async_rua.perception_daemon.gpu_lease import GpuLease
    from async_rua.recorder import TimelineRecorder
    from async_rua.scheduler import PreemptableVLLMClient
    from async_rua.scheduler.episode_v3 import StreamingEpisode

    task = TaskSpec(task_id, instruction, [], {}, timeout_s=cfg.timeout_s)
    state = view.reset(task)
    if require_holding and not state.is_holding_object:
        raise RuntimeError(f"{task_id} requires the pressed cover to remain in the left gripper")
    async with AsyncExitStack() as stack:
        recorder = TimelineRecorder(output_path=Path(cfg.record_dir) / f"{task_id}.jsonl")
        stack.callback(recorder.close)
        guard = EpochFlushGuardV3(view, recorder, **view.guard_overrides)
        lease = GpuLease()
        perception = PerceptionDaemon(
            view,
            gpu_lease=lease,
            task_instruction=task.instruction,
            recorder=recorder,
            epoch_provider=lambda: guard.epoch_id,
            config=PerceptionConfig(
                rate_hz=cfg.perception_rate_hz,
                segmenter_backend="sam3",
                sam3_url=cfg.sam3_url,
                sam3_prompt_fallback=True,
                stale_timeout_ms=6000,
                lazy_jpeg=True,
            ),
        )
        stack.callback(perception.close)
        if seed_fn is not None:
            seed_fn(perception)
        client = PreemptableVLLMClient(
            base_url=cfg.vllm_url,
            model=cfg.vllm_model,
            api_key=cfg.vllm_api_key,
            max_tokens=cfg.vllm_max_tokens,
            protocol_mode="action_line_v3",
            gpu_lease=lease,
        )
        stack.push_async_callback(client.aclose)
        episode = StreamingEpisode(view, guard, perception, client, recorder, task, cfg)
        if reserve_ids:
            episode.ids.update(reserve_ids)
        return await episode.run(cfg.mode)


async def _return_cover(cfg, view: NoResetArmView, home: XYZ):
    return await _run_v3_stage(
        cfg,
        view,
        task_id="stage2b",
        instruction=RETURN,
        seed_fn=lambda p: inject_start_spot(p, home),
        reserve_ids={START_ID: "o1"},
        require_holding=True,
    )


def _save_agentview(hal, path: Path) -> None:
    Image.fromarray(hal.current_agentview().rgb).save(path, quality=95)


def _phases(args, hal: Experimental3WMultiArmHAL, out: Path, summary: dict) -> None:
    from async_rua.runner import AsyncRUARunner, RunnerConfig

    hal.start()  # The workcell constructor initializes the home keyframe.
    objects = locate_workcell_objects(hal, args.sam3_url)
    summary["objects"] = asdict(objects)
    phase1 = run_stage1_to_4_seal_on_fixture(hal, objects)
    summary["phase1"] = phase1
    _save_agentview(hal, out / "stage4_after_seal.jpg")
    if not phase1["success"]:
        raise RuntimeError("Seal did not reach on_fixture with both arms released and parked")

    cfg = RunnerConfig(
        mode="async_m2",
        engine_version="v3",
        hal_backend="mujoco",
        llm_backend="vllm",
        llm_protocol_mode="action_line_v3",
        vllm_url=args.vllm_url,
        vllm_model=args.model,
        vllm_max_tokens=256,
        perception_backend="sam3",
        sam3_url=args.sam3_url,
        perception_rate_hz=5.0,
        include_images_in_prompt=True,
        max_steps=20,
        timeout_s=args.timeout_s,
        record_dir=str(out),
    )
    view = NoResetArmView(
        hal,
        "left",
        owns_parent=False,
        frame="arm_base",
        guard_overrides_override={"default_l2_force_limit_n": 150.0},
    )
    offset_lb, axes_lb = hal._frame_transform("world", "left_base")
    fix_lb = tuple((offset_lb + axes_lb @ np.asarray(objects.fixture_top_xyz, dtype=float)).tolist())
    hal.set_stage_goal_fn(
        lambda m: bool(
            m.get("cover_in_fixture")
            and m.get("seal_in_groove")
            and m.get("cover_held")
            and float(m.get("press_force_n", 0.0)) >= 5.0
        )
    )
    pressed = asyncio.run(
        _run_v3_stage(
            cfg,
            view,
            task_id="stage2a",
            instruction=PRESS,
            seed_fn=lambda p: inject_fixture_memory(p, fix_lb, objects.fixture_top_z),
        )
    )
    held = hal.soft_hold_arm("left", "pressed_hold")
    summary["phase2a"] = dict(pressed.to_dict(), progress=hal.progress, held=held.is_holding_object)
    _save_agentview(hal, out / "stage7_after_pressed.jpg")
    if not pressed.success or hal.progress["stage_idx"] < 7 or not held.is_holding_object:
        raise RuntimeError("Stage 2A ended without an official pressed milestone and closed grasp")

    # X: pressed TCP + pure t=0 SAM3 (cover - fixture) cancels press-fit jaw slip along the non-clamped axis.
    # Y: proprioceptive grasp TCP (parallel jaws self-center along Y to <0.5 mm). Zero god coordinates.
    pressed_tcp_lb = view.get_state().eef_pose[:2]
    return_x = float(pressed_tcp_lb[0] + (objects.cover_home_left_base_xyz[0] - fix_lb[0]))
    return_y = float(
        hal.cover_grasp_tcp_left_base[1]
        if hal.cover_grasp_tcp_left_base is not None
        else objects.cover_home_left_base_xyz[1]
    )
    return_home_lb = (return_x, return_y, float(objects.cover_home_left_base_xyz[2]))
    hal.set_stage_goal_fn(lambda m: hal.is_seal_success() or (bool(m.get("returned")) and bool(m.get("released"))))
    returned = asyncio.run(_return_cover(cfg, view, return_home_lb))
    summary["phase2b"] = {"episode": returned.to_dict(), "before_dwell": hal.progress}
    hal.set_stage_goal_fn(None)
    hal.advance_dwell_steps(10)
    summary["phase2b"].update(success=hal.is_seal_success(), progress=hal.progress)


def export_video(out: Path, fps: int, stage_steps: dict[str, int]) -> Path:
    """Stream synchronized triplets from the HAL's flushed JPEG files into H.264."""
    frames = sorted((out / "frames").glob("step_*_agentview.jpg"), key=lambda f: int(f.stem.split("_")[1]))
    if not frames:
        raise RuntimeError("No camera frames recorded")
    path = out / "staged_3w.mp4"
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "2160x756",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in frames:
            step = int(frame.stem.split("_")[1])
            stage_idx, label = max(
                ((i, name) for i, (name, tick) in enumerate(stage_steps.items()) if tick <= step),
                default=(0, "reset"),
            )
            canvas = Image.new("RGB", (2160, 756), "#102334")
            banner = ImageDraw.Draw(canvas)
            banner.text(
                (16, 5),
                f"3W   |   STAGE {stage_idx}/9   {label.upper()}    ·    STEP {step}",
                font=font,
                fill="#79E8BA",
            )
            # The parent flushes the default (left) camera as *_wrist.jpg.
            for i, (file_tag, title) in enumerate(
                (("agentview", "AGENTVIEW"), ("wrist", "LEFT WRIST"), ("right_wrist", "RIGHT WRIST"))
            ):
                banner.text((720 * (i + 1) - 16, 18), title, font=font, fill="white", anchor="rm")
                with Image.open(frame.with_name(f"step_{step:04d}_{file_tag}.jpg")) as image:
                    canvas.paste(image.resize((720, 720), Image.Resampling.LANCZOS), (i * 720, 36))
            encoder.stdin.write(canvas.tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)
    return path


def run(args, out: Path, *, workcell_dir: Path | None = None, harness_src: Path | None = None) -> dict:
    from task_3w_seal import STAGES

    hal = Experimental3WMultiArmHAL(
        workcell_dir=workcell_dir or (LOCAL_WORKCELL_DIR if LOCAL_WORKCELL_DIR.is_dir() else DEFAULT_WORKCELL_DIR),
        harness_src=harness_src or DEFAULT_HARNESS_SRC,
        clock_mode=args.clock_mode,
        coordinate_frame="world",
        render_all_wrists=True,
        max_steps=args.max_sim_steps,
        min_inter_arm_dist_m=0.025,
        close_approach_dist_m=0.025,
        record_frames_dir=out / "frames",
        record_frame_stride=args.record_frame_stride,
    )
    summary = {
        "phase1": None,
        "phase2a": None,
        "phase2b": None,
        "cover_home_err_mm": None,
        "cover_home_err_source": "SAM3 agentview RGB-D",
    }
    try:
        try:
            _phases(args, hal, out, summary)
        finally:
            # stop joins the thread and flushes the single uninterrupted camera buffer.
            hal.stop()
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__} {exc}"
    if hal._thread_error is not None:
        summary["simulation_error"] = str(hal._thread_error)
    progress = hal.progress
    summary.update(
        progress=progress,
        seal_success=hal.is_seal_success(),
        groove_max_error_m=progress.get("groove_max_error_m"),
        stages=[
            {"index": i, "stage": stage, "first_step": hal.stage_steps.get(stage)}
            for i, stage in enumerate(STAGES)
            if i
        ],
    )
    final = hal.get_rgbd_frames().get("agentview")
    if final is not None:
        Image.fromarray(final.rgb).save(out / "final_agentview.jpg", quality=95)
        if "objects" in summary:
            try:
                cover = measure_cover_world(final, args.sam3_url)
                home = summary["objects"]["cover_world_xyz"]
                summary["cover_home_err_mm"] = float(np.linalg.norm(cover - home) * 1000)
            except Exception as exc:
                summary["cover_measurement_error"] = str(exc)
    if args.export_video:
        try:
            summary["video"] = export_video(out, args.video_fps, hal.stage_steps).name
        except Exception as exc:
            summary["video_error"] = str(exc)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="fast-rua-qwen27b")
    parser.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    parser.add_argument("--clock-mode", choices=["eval_pause_idle", "wallclock_realtime"], default="eval_pause_idle")
    parser.add_argument("--max-sim-steps", type=int, default=4000)
    parser.add_argument("--timeout-s", type=float, default=180.0, help="Time budget per streaming episode")
    parser.add_argument("--record-frame-stride", type=int, default=1)
    parser.add_argument("--export-video", action="store_true")
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--workcell-dir", type=Path, default=None, help="Path to examples/mujoco workcell directory")
    parser.add_argument("--out-dir", type=Path, help="Empty output directory (absolute or relative to this package)")
    args = parser.parse_args(argv)
    if min(args.max_sim_steps, args.timeout_s, args.record_frame_stride, args.video_fps) <= 0:
        parser.error("Step counts, timeouts, stride and FPS must be positive")
    if args.out_dir is None:
        out = (ROOT / datetime.now().strftime("runs/%Y%m%d-%H%M%S-%f")).resolve()
    elif args.out_dir.is_absolute():
        out = args.out_dir.resolve()
    else:
        out = (ROOT / args.out_dir).resolve()
    if out == ROOT or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        parser.error(f"Choose an empty output directory (got {out})")
    out.mkdir(parents=True, exist_ok=True)
    wc_dir, hs_dir = _prepare_workcell(workcell_dir=args.workcell_dir)
    summary = run(args, out, workcell_dir=wc_dir, harness_src=hs_dir)
    print(out / "summary.json")
    for key in ("seal_success", "error", "simulation_error", "cover_measurement_error", "video_error"):
        if key in summary:
            print(key, summary[key])
    return (
        0
        if summary["seal_success"] and not any(k in summary for k in ("error", "simulation_error", "video_error"))
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
