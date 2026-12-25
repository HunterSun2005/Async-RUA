"""Closed-loop v3 evaluation of left-arm lid capping."""

from __future__ import annotations

from pathlib import Path

from ..schema import EvalEpisodeRecord
from ..store import append_result, atomic_write_json


def run_fr3_single_arm(
    *,
    vllm_url,
    model,
    sam3_url,
    output_dir,
    trials=1,
    clock_mode="eval_pause_idle",
    instruction="pick up the white cover, press it onto the fixture and keep holding it under pressure",
    max_turns=20,
    max_sim_steps=350,
    timeout_s=120.0,
    export_video=False,
    som_mode="off",
    prompt_profile="v26",
    seed_distractor_prompts=False,
) -> dict:
    from async_rua.contracts import TaskSpec
    from async_rua.runner import AsyncRUARunner, RunnerConfig
    from async_rua.sim_wallclock.fr3_workcell_adapter import Fr3WorkcellWallClockHAL

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.jsonl").write_text("")
    rows = []
    for index in range(trials):
        trial = folder / f"trial_{index:03d}"
        trial.mkdir(exist_ok=True)
        cfg = RunnerConfig(
            engine_version="v3",
            mode="async_m2",
            hal_backend="mujoco",
            llm_backend="vllm",
            vllm_url=vllm_url,
            vllm_model=model,
            vllm_max_tokens=256,
            perception_backend="sam3",
            sam3_url=sam3_url,
            perception_rate_hz=2.0,
            max_steps=max_turns,
            timeout_s=timeout_s,
            record_dir=str(trial / "records"),
            seed=index,
            som_mode=som_mode,
            prompt_profile=prompt_profile,
            seed_distractor_prompts=False,
        )
        task = TaskSpec("fr3_3w_single_arm_lid_capping", instruction, [], {}, timeout_s=timeout_s, seed=index)
        hal = Fr3WorkcellWallClockHAL(
            clock_mode=clock_mode,
            max_steps=max_sim_steps,
            record_frames_dir=trial / "frames" if export_video else None,
            record_frame_stride=1,
        )
        video = {}
        try:
            result = AsyncRUARunner(cfg, hal=hal).run_task(task)
            strict, goal = hal.check_goal()
            if export_video and hasattr(hal, "export_recorded_frames_video"):
                try:
                    video = hal.export_recorded_frames_video(trial / "video.mp4", codec="auto", clear_after=True)
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    video = {"video_error": str(exc)}
        finally:
            hal.stop()
        row = EvalEpisodeRecord.from_task_eval_dict(
            result.to_dict(),
            suite="3w_single_arm",
            seed=index,
            instruction=instruction,
            clock_mode=clock_mode,
            success=bool(strict),
        ).to_dict()
        row.update(
            trial_idx=index,
            strict_success=bool(strict),
            goal_details=goal,
            relaxed_8mm_success=bool(goal.get("cover_on_fixture_relaxed_8mm")),
            video_path=video.get("video_path"),
            video_error=video.get("video_error"),
        )
        rows.append(row)
        append_result(folder, row)
        atomic_write_json(trial / "summary.json", row)
    summary = dict(
        model=model,
        clock_mode=clock_mode,
        trials=rows,
        strict_successes=sum(r["strict_success"] for r in rows),
        relaxed_8mm_successes=sum(r["relaxed_8mm_success"] for r in rows),
    )
    atomic_write_json(folder / "summary.json", summary)
    return summary
