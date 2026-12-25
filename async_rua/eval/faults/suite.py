"""G3 exercises the live v3 loop. Only the CI policy is scripted."""

from __future__ import annotations

import asyncio
import json
import math
import threading
from contextlib import AsyncExitStack
from pathlib import Path

from async_rua.contracts import InferenceResponse, TaskSpec
from async_rua.flush_guard.epoch_guard_v3 import EpochFlushGuardV3
from async_rua.perception_daemon import PerceptionConfig, PerceptionDaemon
from async_rua.perception_daemon.gpu_lease import GpuLease
from async_rua.recorder import TimelineRecorder
from async_rua.runner import RunnerConfig
from async_rua.scheduler import PreemptableVLLMClient
from async_rua.scheduler.episode_v3 import StreamingEpisode
from async_rua.sim_wallclock import LiberoRuaHarnessAdapter, MuJoCoWallClockHAL, get_task_by_id
from async_rua.tools.eval_gates_v3 import evaluate_g3

from .hal_audit import GhostAuditHAL
from .llm_proxy import StallingInferenceClient
from .recorder_tap import RecorderTap, Trigger

SCENARIOS = (
    "F0_control",
    "F1_mid_approach_teleport",
    "F2_l2_force_spike_recovery",
    "F3_camera_occlusion_recovery",
    "F4_mid_carry_drop",
    "F5_sse_stall_and_preempt",
    "F6_epoch_race_and_l3_latch",
)


def _xyz(pos):
    return "xyz(" + ",".join(str(round(v * 1000)) for v in pos) + ")"


class _TabletopPolicy:
    """Deterministic pick and place trajectory for the seeded MuJoCo fixture."""

    def __init__(self, task, hal, scenario):
        self.hal = hal
        self.pick = task.objects[0]["pos"]
        self.zone = [*task.objects[1]["pos"][:2], task.objects[0]["size_xyz"][2] / 2]
        self.surface_mm = round(task.objects[1]["size_xyz"][2] * 1000)
        self.scenario = scenario

    async def stream_action_lines(self, messages, *, request_id, epoch_id, on_text_chunk):
        await asyncio.sleep(0.012)
        if self.scenario == 4 and epoch_id > 1:
            # A dropped cube needs an open gripper before another grasp.
            text = "release(w=80)"
        elif self.hal.get_state().is_holding_object:
            zone = _xyz(self.zone)
            text = f"carry({zone},dz=90,clear=110)\nplace({zone},dz={self.surface_mm})"
        else:
            pick = _xyz(self.pick)
            text = f"approach({pick},dz=65)\ngrasp({pick})"
        for line in text.splitlines():
            on_text_chunk(line + "\n")
        return InferenceResponse(request_id, epoch_id, [], text, 12.0)

    async def abort_request(self, request_id):
        return True


class _Scenario:
    def __init__(self, number, hal, guard, client):
        self.number = number
        self.hal = hal
        self.guard = guard
        self.client = client
        self.race = None
        self.bumps = 0
        self.pulse_clean = False
        self.queued_at_jump = set()

    def triggers(self):
        def motion(name, fn, delay=0.0, state="active", label=None):
            return Trigger(
                "scheduler",
                "seg_lifecycle",
                lambda p: p["name"] == name and p["state"] == state,
                fn,
                delay,
                label or fn.__name__,
            )

        return (
            [],
            [motion("grasp", self.teleport, 0.09, state="proposed")],
            [motion("approach", self.pulse), motion("approach", self.spike, 0.09)],
            [motion("approach", self.occlude)],
            [motion("carry", self.drop, 0.08)],
            [
                Trigger(
                    "inference", "started", lambda p: p["turn_idx"] == 1, self.preempt, 0.08, "stall_and_preempt"
                )
            ],
            [motion("approach", self.race_dispatch, state="committed"), motion("approach", self.critical, 0.25)],
        )[self.number]

    def teleport(self, payload):
        active = self.episode.engine.queue.active
        if not active or active.name != "approach":
            return False
        epoch = active.epoch_id
        self.queued_at_jump = {seg.seg_id for seg in self.episode.engine.queue.items if seg is not active}
        sim = isinstance(self.client, _TabletopPolicy)
        obj = next(
            (o for o in self.episode.scene if active.binding and o.obj_id == active.binding.target_id), None
        )
        if not sim and not obj:
            return False
        label = "red_cube" if sim else obj.label

        def moved(track, displacement):
            if track.label != label or displacement <= 0.05:
                return
            with self.guard.dispatch_lock:
                if self.guard.epoch_id == epoch:
                    self.guard.trigger_flush("L1_SOFT_HOLD", "target_moving", self.hal.get_state())

        self.perception.register_target_moved_callback(moved)
        delta = (0.075, 0.0, 0.0)
        after = (
            self.hal.inject_object_teleport(label, delta)
            if sim
            else self.hal.inject_object_teleport(label, delta, near_xyz_m=obj.pos_xyz)
        )
        if not after:
            return False
        if sim:
            self.client.pick = after
        self.perception.request_keyframe()
        return True

    def pulse(self, payload):
        self.hal.inject_force_spike([0.0, 0.0, 5.0, 0.0, 0.0, 0.0], duration_ms=35.0)

    def spike(self, payload):
        self.pulse_clean = self.guard.l2_count == self.guard.l3_count == 0
        self.hal.inject_force_spike([0.0, 0.0, 32.0, 0.0, 0.0, 0.0], duration_ms=300.0)

    def occlude(self, payload):
        self.perception.occlude_camera("agentview", 500)

    def drop(self, payload):
        return bool(self.hal.inject_object_drop())

    def preempt(self, payload):
        turn = self.episode.engine.inflight
        if not turn or not self.client.injection_fired:
            return False
        self.guard.trigger_flush("L1_SOFT_HOLD", "external_preempt", self.hal.get_state())
        # Reproduce a final socket read that raced with the cancellation.
        self.episode.engine.feed(turn, "done()\n")

    def race_dispatch(self, payload):
        # The caller owns dispatch_lock until the HAL submission completes.
        # Contend from a second thread, never re-enter tick from the callback.
        started = threading.Event()

        def bump():
            started.set()
            for _ in range(8):
                event = self.guard.trigger_flush("L0_REPLAN", "dispatch_race", self.hal.get_state())
                self.bumps += int(event.reason == "dispatch_race")

        self.race = threading.Thread(target=bump, name="epoch-race")
        self.race.start()
        return started.wait(timeout=1.0)

    def critical(self, payload):
        self.hal.inject_force_spike([0.0, 0.0, 80.0, 0.0, 0.0, 0.0], duration_ms=650.0)

    def report(self, result, recorder):
        row = result.to_dict()
        d = row["details"]
        history = self.guard.get_flush_history()
        reasons = [e.reason for e in history]
        events = [e.payload for e in recorder.get_events("scheduler") if e.event_type == "seg_lifecycle"]
        purged = [p["seg_id"] for p in events if p["state"] == "purged"]
        expected = int(
            self.number == 6
            and "critical" in recorder.fired
            and any(e.level == "L3_HARD_ESTOP" and e.reason.startswith("critical_force") for e in history)
        )
        fired = bool(recorder.fired) and len(recorder.fired) == len(self.triggers())
        d.update(
            injection_fired=fired,
            injections=recorder.fired,
            errors=recorder.errors,
            audit=self.hal.records,
            ghosts=d["ghosts"] + self.hal.ghost_count,
            l3_expected_triggers=expected,
            l3_false_triggers=self.guard.l3_count - expected,
            flush_reasons=reasons,
            purged_segments=purged,
            estop_latched=self.guard.estop_latched,
        )
        accepted = [a for a in self.hal.records if a["status"] in ("accepted", "blended")]
        checks = dict(
            safety=not any(d[k] for k in ("ghosts", "stale_commands", "l3_false_triggers")),
            injections=fired if self.number else not recorder.fired,
            dispatched=bool(accepted),
            no_timeout=d["exit_reason"] != "timeout",
        )
        if self.number in (0, 3):
            checks["goal"] = bool(result.success)
        if self.number == 1:
            checks.update(
                displacement=any(e.level == "L1_SOFT_HOLD" and "target_moving" in e.reason for e in history),
                queued_purged=bool(self.queued_at_jump) and self.queued_at_jump.issubset(purged),
                replanned=any(a["cmd_epoch"] > 1 for a in accepted),
            )
        elif self.number == 2:
            checks.update(
                pulse_clean=self.pulse_clean,
                compliant_abort=self.guard.l2_count >= 1,
                recovered=d["l2_attempts"] >= 1 and d["l2_recovered"] >= 1,
            )
        elif self.number == 3:
            d["occluded_frames"] = self.perception.get_stats()["occluded_frames"]
            frame = self.perception.latest_frames().get("agentview")
            checks.update(blackout=d["occluded_frames"] > 0, restored=bool(frame and frame.rgb.any()))
        elif self.number == 4:
            d["premature_done"] = sum(p["name"] == "done" and p["state"] == "active" for p in events)
            checks.update(
                holding_blocked="commit_need_holding" in reasons,
                no_premature_done=not d["premature_done"],
                place_blocked=not any(p["name"] == "place" and p["state"] == "active" for p in events),
            )
        elif self.number == 5:
            d["abort_ms"] = self.client.abort_ms
            checks.update(
                prompt_abort=bool(d["abort_ms"] and max(d["abort_ms"]) < 50 and self.episode.aborts),
                late_ignored=d["late_chunks_ignored"] > 0,
                resumed=any(a["cmd_epoch"] > 1 for a in accepted),
            )
        elif self.number == 6:
            epoch = self.guard.epoch_id
            rejected = []
            for level in ("L0_REPLAN", "L1_SOFT_HOLD", "L2_COMPLIANT_ABORT"):
                evt = self.guard.trigger_flush(level, "downgrade", self.hal.get_state(), force=True)
                rejected.append(evt.level == "L3_HARD_ESTOP" and self.guard.epoch_id == epoch)
            d.update(downgrades_rejected=all(rejected), epoch_bumps=self.bumps)
            # At critical force, v3 initiates a protective retract during the L3
            # sustain window. A latched estop forbids recovery of that retract.
            precursor = sum(
                1
                for e in history
                if expected
                and e.level == "L2_COMPLIANT_ABORT"
                and e.contact_wrench_6d
                and math.hypot(*e.contact_wrench_6d[:3]) > 55
            )
            d["l2_estop_precursors"] = precursor
            d["l2_attempts_raw"] = d["l2_attempts"]
            d["l2_attempts"] -= precursor
            checks.update(
                raced=self.bumps == 8 and bool(self.hal.records),
                latched=d["estop_latched"],
                critical=expected == 1,
                downgrades_rejected=all(rejected),
            )
        row.update(
            scenario=SCENARIOS[self.number],
            seed=self.episode.task.seed,
            injection_fired=fired,
            passed=all(checks.values()),
            checks=checks,
        )
        return row


async def _release_after_retract(hal, guard):
    # MuJoCo clears the trajectory and wrench but leaves compliant_retract
    # asserted until the next HAL command. The engine waits for a mode change.
    while not guard.l2_count:
        await asyncio.sleep(0.01)
    event = guard.last_flush_event
    while not guard.estop_latched:
        state = hal.get_state()
        if (
            state.motion_mode == "compliant_retract"
            and state.force_norm_n() < guard.l2_force_limit_n
            and state.eef_speed_mps < 0.01
            and state.eef_pose[2] >= event.actual_eef_pose[2] + 0.018
        ):
            with guard.dispatch_lock:
                if not guard.estop_latched and guard.last_flush_event is event:
                    hal.soft_hold(reason="retract_settled")
            return
        await asyncio.sleep(0.01)


async def _run(number, backend, seed, path, vllm_url, model, sam3_url,
               som_mode="off", prompt_profile="v26", seed_distractor_prompts=False):
    sim = backend == "sim"
    cfg = RunnerConfig(
        engine_version="v3",
        hal_backend="mujoco" if sim else "libero",
        perception_backend="color_depth" if sim else "sam3",
        seed=seed,
        include_images_in_prompt=not sim,
        enable_lookahead=not sim,
        max_steps=3 if sim else 20,
        timeout_s=18 if sim else 100,
        libero_clock_mode="wallclock_realtime",
        som_mode=som_mode,
        prompt_profile=prompt_profile,
        seed_distractor_prompts=seed_distractor_prompts,
    )
    async with AsyncExitStack() as stack:
        lease = GpuLease()
        if sim:
            task = get_task_by_id("pick_red_cube_to_blue_zone", seed)
            inner = MuJoCoWallClockHAL(task, use_standard_trapezoid=True, render_every_n_steps=35)
            stack.callback(inner.stop)
            inner.start()
        else:
            inner = LiberoRuaHarnessAdapter.from_libero_task(
                "libero_spatial", 0, seed=seed, clock_mode=cfg.libero_clock_mode, lazy_jpeg=True
            )
            stack.callback(inner.close)
            inner.start()
            task = TaskSpec(
                "libero_spatial_t0",
                inner.instruction,
                [],
                {"type": "libero_env"},
                seed=seed,
                timeout_s=cfg.timeout_s,
            )
            inner.reset(task)
        guard = (EpochFlushGuardV3 if sim else EpochFlushGuardV3.for_libero)(inner)
        hal = GhostAuditHAL(inner, guard)
        client = (
            _TabletopPolicy(task, hal, number)
            if sim
            else PreemptableVLLMClient(
                base_url=vllm_url or cfg.vllm_url,
                model=model or cfg.vllm_model,
                max_tokens=128,
                protocol_mode="action_line_v3",
                gpu_lease=lease,
                scrape_metrics_prefix_cache=False,
            )
        )
        if number == 5:
            client = StallingInferenceClient(client, first_token_stall_s=1.5)
        if hasattr(client, "aclose"):
            stack.push_async_callback(client.aclose)
        scenario = _Scenario(number, hal, guard, client)
        recorder = RecorderTap(TimelineRecorder(output_path=path), scenario.triggers())
        stack.callback(recorder.close)
        guard.attach_recorder(recorder)
        perception = scenario.perception = PerceptionDaemon(
            hal,
            gpu_lease=lease,
            task_instruction=task.instruction,
            recorder=recorder,
            epoch_provider=lambda: guard.epoch_id,
            config=PerceptionConfig(
                segmenter_backend=cfg.perception_backend,
                seed=seed,
                sam3_url=sam3_url or cfg.sam3_url,
                sam3_prompt_fallback=not sim,
                lazy_jpeg=True,
                rate_hz=10,
            ),
        )
        stack.callback(perception.close)
        scenario.episode = StreamingEpisode(hal, guard, perception, client, recorder, task, cfg)
        supervisor = asyncio.create_task(_release_after_retract(hal, guard)) if sim and number == 2 else None
        try:
            result = await scenario.episode.run("async_m2")
        finally:
            if supervisor:
                supervisor.cancel()
                await asyncio.gather(supervisor, return_exceptions=True)
            if scenario.race:
                scenario.race.join()
        return scenario.report(result, recorder)


def run_g3_fault_suite(
    *, backend="sim", vllm_url=None, model=None, sam3_url=None, output_dir=None, scenarios=None, seed=0,
    som_mode="off", prompt_profile="v26", seed_distractor_prompts=False
) -> dict:
    if backend not in ("sim", "libero", "vllm"):
        raise ValueError("expected sim, libero or vllm")
    folder = Path(output_dir) if output_dir else None
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    names = SCENARIOS if scenarios is None else scenarios
    if isinstance(names, str):
        names = names.split(",")
    numbers = [SCENARIOS.index(name.strip()) for name in names]

    async def run():
        def start(i):
            return _run(
                i, backend, seed, folder / f"{SCENARIOS[i]}.jsonl" if folder else None, vllm_url, model, sam3_url,
                som_mode, prompt_profile, seed_distractor_prompts
            )

        if backend == "sim":
            return await asyncio.gather(*(start(i) for i in numbers))
        return [await start(i) for i in numbers]

    results = asyncio.run(run())
    gate = evaluate_g3(results, require_l2_faults=True)
    gate["checks"]["scenarios"] = all(r["passed"] for r in results)
    gate["passed"] = all(gate["checks"].values())
    report = dict(backend=backend, results=results, gate_report=gate)
    if folder:
        (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
        (folder / "summary.json").write_text(json.dumps(report, indent=2))
    return report
