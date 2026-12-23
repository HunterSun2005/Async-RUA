"""Runner contracts and live v3 fault-injection regression tests."""

import asyncio
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from async_rua.contracts import InferenceResponse
from async_rua.eval.faults.hal_audit import GhostAuditHAL
from async_rua.eval.faults.llm_proxy import StallingInferenceClient
from async_rua.eval.faults.recorder_tap import RecorderTap, Trigger
from async_rua.eval.faults.suite import SCENARIOS, run_g3_fault_suite
from async_rua.eval.runners import staged_3w
from async_rua.eval.runners.fr3_single_arm import run_fr3_single_arm
from async_rua.eval.runners.g0_offline import run_g0_eval, score_diagnostic_slices
from async_rua.eval.runners.libero_pool import resolve_workers, run_libero_pool
from async_rua.eval.runners.libero_serial import run_libero_serial
from async_rua.eval.store import read_jsonl
from async_rua.eval.suites import EpisodeSpec
from async_rua.flush_guard.epoch_guard_v3 import EpochFlushGuardV3
from async_rua.recorder import TimelineRecorder
from async_rua.tools.eval_gates_v3 import evaluate_g0

SERVICES = dict(vllm_url="http://localhost/v1", model="test", sam3_url="http://sam3")


def _pack(episode, aug):
    actions = ["grasp(o1.center)", "done()" if aug == "verified_path" else "release(w=80)"]
    scene = f"task {episode}\no1 cube (400,0,24) tracked id=0.99 center\ntcp=(300,0,80) holding=0 width=80"
    messages = [
        dict(role=role, content=text)
        for role, text in zip(
            ["system", "user", "assistant", "user", "assistant"], ["protocol", scene, actions[0], aug, actions[1]]
        )
    ]
    return dict(
        episode_id=episode,
        augmentation=aug,
        variant=0,
        messages=messages,
        turns=[dict(assistant_index=i, vision_tier="S0") for i in (2, 4)],
        loss_mask=[0, 0, 1, 0, 1],
    )


def test_g0_concurrency_parity_and_resume(tmp_path):
    packs = [_pack(i, aug) for aug in ("grasp_miss_retry", "verified_path") for i in range(4)]
    dataset = tmp_path / "packs.jsonl"
    dataset.write_text("".join(json.dumps(p) + "\n" for p in packs))
    sidecar = tmp_path / "geometry.jsonl"
    sidecar.write_text(
        json.dumps(
            dict(
                episode_id=1,
                augmentation="verified_path",
                variant=0,
                assistant_index=4,
                holding=True,
                held_delta_xy=[0.01, 0.0],
            )
        )
    )
    active = set()
    requests = []
    peak = 0

    async def handle(request):
        nonlocal peak
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert body["temperature"] == 0
        msgs = body["messages"]
        if body["max_tokens"] == 1:
            assert msgs == [{"role": "system", "content": "protocol"}, {"role": "user", "content": "ok"}] and not requests
            return httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})
        episode = msgs[1]["content"].splitlines()[0]
        assert episode not in active
        active.add(episode)
        requests.append(msgs[-1]["content"])
        peak = max(peak, len(active))
        await asyncio.sleep(0.002)
        active.remove(episode)
        answer = {"verified_path": "done()", "grasp_miss_retry": "release(w=80)"}.get(
            msgs[-1]["content"], "grasp(o1.center)"
        )
        return httpx.Response(
            200,
            json=dict(
                choices=[dict(message=dict(content=answer), finish_reason="stop")],
                usage=dict(prompt_tokens=88, completion_tokens=6, prompt_tokens_details=dict(cached_tokens=32)),
            ),
        )

    args = dict(
        dataset_path=dataset,
        vllm_url=SERVICES["vllm_url"],
        model="test",
        geom_sidecar_path=sidecar,
        transport=httpx.MockTransport(handle),
        kv_budget_tokens=500,
    )
    serial, parallel = tmp_path / "serial.jsonl", tmp_path / "parallel.jsonl"
    a = run_g0_eval(**args, output_path=serial, concurrency=1, dedup_identical_prefixes=False)
    assert peak == 1 and len(requests) == 16 and requests[1] == "verified_path"
    requests.clear()
    b = run_g0_eval(**args, output_path=parallel, concurrency=8)
    assert 1 < peak < 4 and len(requests) == 12
    rows = list(read_jsonl(parallel))
    assert [r["prediction"] for r in rows] == [r["prediction"] for r in read_jsonl(serial)]
    assert [(r["pack_idx"], r["assistant_index"]) for r in rows] == [(i, j) for i in range(8) for j in (2, 4)]
    assert b["dedup_hits"] == 4 and b["latency_by_tier"]["S0"]["turns"] == 12
    assert b["peak_inflight_est_tokens"] <= 500
    assert a["overall_g0"] == b["overall_g0"] == evaluate_g0(rows, profile="v26")
    assert b["overall_g0"]["passed"] and b["diagnostic_slices"] == score_diagnostic_slices(rows)
    assert rows[0]["bound_source"] == "text" and rows[0]["objects"][0]["short_id"] == "o1"
    assert rows[11]["bound_source"] == "sidecar" and rows[11]["holding"]
    requests.clear()
    run_g0_eval(**args, output_path=parallel, resume=True)
    assert not requests and list(read_jsonl(parallel)) == rows


def test_g0_interrupted_resume_uses_inline_context(tmp_path):
    pack = _pack(5, "verified_path")
    pack["turn_contexts"] = [{"assistant_index": 4, "holding": True, "place_frame": "tcp"}]
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps(pack))
    out = tmp_path / "out.jsonl"
    requests = []

    def handle(request):
        requests.append(len(json.loads(request.content)["messages"]))
        if len(requests) == 2:
            return httpx.Response(500)
        return httpx.Response(200, json={"choices": [{"message": {"content": "done()"}}]})

    options = dict(
        dataset_path=data,
        vllm_url=SERVICES["vllm_url"],
        model="test",
        output_path=out,
        warmup_s1=False,
        transport=httpx.MockTransport(handle),
    )
    with pytest.raises(httpx.HTTPStatusError):
        run_g0_eval(**options)
    assert len(list(read_jsonl(out))) == 1
    run_g0_eval(**options, resume=True)
    assert requests == [2, 4, 4]
    rows = list(read_jsonl(out))
    assert rows[1]["holding"] and rows[1]["place_frame"] == "tcp"


def test_diagnostic_decisions():
    rows = [
        ("premature_done_guard", "grasp(o1)", "done()"),
        ("grasp_miss_retry", "release()", "grasp(o2)"),
        ("l2_replan_retry", "grasp(o1.rim)", "grasp(o2.rim)"),
        ("dispatch_rejected_recovery", "approach(o1)", "approach(o1,dz=-900)"),
        ("probe_missing_target", "probe(o1)", "probe(o1)"),
        ("px_missing_target", "move(px(wrist,5,6))", "move(px(wrist,7,6))"),
        ("heartbeat_keep", "keep()", "keep()"),
        ("heartbeat_keep", "approach(o1)", "keep()"),
        ("insert_holdout", "insert(o2,depth=8)", "insert(o2,depth=7)"),
    ]
    d = score_diagnostic_slices(
        [dict(augmentation=k, subtype="A2", ground_truth=t, prediction=p) for k, t, p in rows]
    )
    assert d["premature_done_guard"]["by_subtype"]["A2"]["false_done_rate"] == 1
    assert d["grasp_miss_retry"]["release_first_acc"] == d["l2_replan_retry"]["same_obj_acc"] == 0
    assert d["dispatch_rejected_recovery"]["valid_retry_acc"] == 0
    assert d["probe_missing_target"]["probe_emit_rate"] == d["px_missing_target"]["px_emit_rate"] == 1
    assert d["heartbeat_keep"]["keep_precision"] == 0.5 and d["heartbeat_keep"]["keep_recall"] == 1
    assert d["insert"]["insert_ref_obj_acc"] == 1


def test_libero_realtime_guard_and_pool_cap(tmp_path):
    with pytest.raises(ValueError, match="wallclock_realtime requires workers=1"):
        run_libero_serial([], **SERVICES, output_dir=tmp_path, workers=2)
    assert resolve_workers(0, False) == 2 and resolve_workers(-1, True) == 4
    assert run_libero_pool([], **SERVICES, output_dir=tmp_path, sam3_has_batch=True)["workers"] == 4
    with pytest.raises(ValueError, match="eval_pause_idle"):
        run_libero_pool(
            [dict(suite="libero_10", task_id=0, seed=1, clock_mode="wallclock_realtime")],
            **SERVICES,
            output_dir=tmp_path,
        )


def _pool_probe(group, options):
    return [
        dict(
            success=True,
            task=group[0].family,
            seeds=[e.seed for e in group],
            method=multiprocessing.get_start_method(),
            env=[os.environ[k] for k in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "OMP_NUM_THREADS")],
        )
    ]


def test_pool_spawns_and_groups_nonconsecutive_tasks(monkeypatch, tmp_path):
    monkeypatch.setattr("async_rua.eval.runners.libero_pool._worker", _pool_probe)
    episodes = [EpisodeSpec("libero_10", tid, seed, "seen") for seed, tid in enumerate((0, 1, 0))]
    report = run_libero_pool(episodes, **SERVICES, output_dir=tmp_path)
    rows = sorted(report["results"], key=lambda r: r["task"])
    assert [r["seeds"] for r in rows] == [[0, 2], [1]]
    assert all(r["method"] == "spawn" and r["env"] == ["egl", "egl", "2"] for r in rows)


class _Runner:
    def __init__(self, cfg, *, hal):
        self.hal = hal

    def start(self):
        pass

    def run_task(self, task):
        return SimpleNamespace(
            to_dict=lambda: dict(task_id=task.task_id, success=True, details={"seed": task.seed})
        )


def test_serial_env_reuse_resume(monkeypatch, tmp_path):
    built, closed = [], []

    def build(suite, tid, *, seed, clock_mode, lazy_jpeg):
        built.append((tid, seed))
        assert lazy_jpeg and clock_mode == "wallclock_realtime"
        return SimpleNamespace(instruction="test", close=lambda: closed.append(tid))

    monkeypatch.setattr("async_rua.sim_wallclock.LiberoRuaHarnessAdapter.from_libero_task", build)
    monkeypatch.setattr("async_rua.runner.AsyncRUARunner", _Runner)
    specs = [EpisodeSpec("libero_10", i, seed, "seen") for i in (0, 1) for seed in (2, 3)]
    run_libero_serial(specs, **SERVICES, output_dir=tmp_path)
    report = run_libero_serial(specs, **SERVICES, output_dir=tmp_path, resume=True)
    assert built == [(0, 2), (1, 2)] and closed == [0, 1]
    assert len(report["results"]) == len(list(read_jsonl(tmp_path / "results.jsonl"))) == 4


def test_fr3_trials(monkeypatch, tmp_path):
    stopped = []

    class Hal:
        def __init__(self, **kwargs):
            pass

        def check_goal(self):
            return False, dict(cover_on_fixture_relaxed_8mm=True)

        def export_recorded_frames_video(self, path, **kwargs):
            return dict(video_path=str(path))

        def stop(self):
            stopped.append(1)

    monkeypatch.setattr("async_rua.sim_wallclock.fr3_workcell_adapter.Fr3WorkcellWallClockHAL", Hal)
    monkeypatch.setattr("async_rua.runner.AsyncRUARunner", _Runner)
    result = run_fr3_single_arm(**SERVICES, output_dir=tmp_path, trials=2, export_video=True)
    assert len(stopped) == 2 and result["relaxed_8mm_successes"] == 2 and result["strict_successes"] == 0
    assert all(r["video_path"] and not r["success"] for r in result["trials"])


def test_staged_is_subprocess_only(monkeypatch, tmp_path):
    before = set(sys.modules)
    monkeypatch.setattr(staged_3w, "_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="staged 3W"):
        staged_3w.run_staged_3w_trials(**SERVICES, output_dir=tmp_path)
    original = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: p.name == "staged_3w_runner.py" or original(p))

    def invoke(cmd, **kwargs):
        assert cmd[1:3] == ["-m", staged_3w._MODULE] and "--export-video" not in cmd
        assert cmd[cmd.index("--record-frame-stride") + 1] == "1"
        trial = Path(cmd[cmd.index("--out-dir") + 1])
        (trial / "summary.json").write_text(
            json.dumps(
                dict(
                    progress={"stage_idx": 9},
                    seal_success=True,
                    phase2a={"success": True},
                    phase2b={},
                    groove_max_error_m=0.002,
                    cover_home_err_mm=4,
                )
            )
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(staged_3w.subprocess, "run", invoke)
    result = staged_3w.run_staged_3w_trials(**SERVICES, output_dir=tmp_path, trials=2, export_video=True)
    assert result["seal_successes"] == 2 and result["trials"][1]["stage_idx"] == 9
    assert result["trials"][0]["cover_home_err_mm"] == 4
    assert list(read_jsonl(tmp_path / "results.jsonl")) == result["trials"]
    assert not any("experimental_staged_3w" in name for name in set(sys.modules) - before)


def test_audit_and_tap():
    guard = EpochFlushGuardV3()
    hal = GhostAuditHAL(SimpleNamespace(send_motion=lambda cmd: SimpleNamespace(status="accepted")), guard)
    hal.send_motion(SimpleNamespace(cmd_id="stale", epoch_id=guard.epoch_id - 1))
    assert hal.ghost_count == 1
    called = []
    tap = RecorderTap(TimelineRecorder(), [Trigger("scheduler", "test", lambda p: p["ok"], called.append)])
    for state in (False, True, True):
        tap.record("scheduler", "test", 1, dict(ok=state))
    assert called == [{"ok": True}] and len(tap.get_events("fault")) == 1
    tap.close()


def test_proxy_midstream_abort_and_http_error():
    async def exercise():
        async def stream(messages, *, request_id, epoch_id, on_text_chunk):
            on_text_chunk("done()")
            return InferenceResponse(request_id, epoch_id, [], "done()", 1.0)

        inner = SimpleNamespace(stream_action_lines=stream, abort_request=lambda rid: asyncio.sleep(0.5))
        proxy = StallingInferenceClient(inner, mid_stream_stall_s=1.5)
        text = []
        job = asyncio.create_task(
            proxy.stream_action_lines([], request_id="id", epoch_id=1, on_text_chunk=text.append)
        )
        await asyncio.sleep(0.01)
        start = time.monotonic()
        assert await proxy.abort_request("id")
        assert time.monotonic() - start < 0.05 and (await job).aborted and text == ["d"]
        proxy = StallingInferenceClient(inner, http_500=True)
        with pytest.raises(httpx.HTTPStatusError) as exc:
            await proxy.stream_action_lines([], request_id="id", epoch_id=1)
        assert exc.value.response.status_code == 500

    asyncio.run(exercise())


def test_proxy_abort_while_waiting_for_upstream():
    async def exercise():
        reading = asyncio.Event()

        async def blocked(*args, **kwargs):
            reading.set()
            await asyncio.Event().wait()

        inner = SimpleNamespace(stream_action_lines=blocked, abort_request=lambda rid: asyncio.sleep(0))
        proxy = StallingInferenceClient(inner, mid_stream_stall_s=1.5)
        job = asyncio.create_task(
            proxy.stream_action_lines([], request_id="pending", epoch_id=1, on_text_chunk=lambda text: None)
        )
        await asyncio.wait_for(reading.wait(), 1)
        assert await proxy.abort_request("pending")
        assert (await asyncio.wait_for(job, 0.05)).aborted
        await proxy.aclose()

    asyncio.run(exercise())


def test_live_g3_all_seven(tmp_path):
    report = run_g3_fault_suite(backend="sim", output_dir=tmp_path)
    results = report["results"]
    assert [row["scenario"] for row in results] == list(SCENARIOS)
    for i, row in enumerate(results):
        assert row["injection_fired"] == (i != 0)
        assert row["passed"], (row["scenario"], row["checks"], row["details"])
        assert row["details"]["audit"]
        assert all(row["details"][k] == 0 for k in ("ghosts", "stale_commands", "l3_false_triggers"))
    assert results[0]["success"] and results[3]["success"]
    assert results[2]["details"]["l2_attempts"] >= 1 and results[2]["details"]["l2_recovered"] >= 1
    assert results[4]["details"]["premature_done"] == 0
    assert results[5]["details"]["late_chunks_ignored"] > 0
    assert results[6]["details"]["l3_expected_triggers"] == 1 and results[6]["details"]["downgrades_rejected"]
    assert report["gate_report"]["passed"] is True
