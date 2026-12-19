"""Async episode driver for the single-stream, synchronous-tick v3 engine."""
from __future__ import annotations

import asyncio
import math
from dataclasses import replace
from typing import TYPE_CHECKING

from async_rua.context_manager.kv_prompt_v3 import AppendOnlyContextManagerV3
from async_rua.contracts import (
    ActionCommand, CommandResult, InferenceClient, RobotHAL, RobotState,
    TaskEvalResult, TaskSpec, WorldSnapshot, now_ns,
)
from async_rua.contracts.types_v3 import PlanSegment
from async_rua.flush_guard.epoch_guard_v3 import EpochFlushGuardV3
from async_rua.perception_daemon import PerceptionDaemon
from async_rua.perception_daemon.affordance import enrich_scene
from async_rua.perception_daemon.frame_buffer import encode_rgb_jpeg
from async_rua.perception_daemon.spatial_graph import annotate_relations
from async_rua.perception_daemon.wrist_refiner import WristRefiner
from async_rua.recorder import TimelineRecorder
from .action_line_parser import ActionLineParseError
from .sim_llm_client import SimulatedPreemptableLLMClient
from .streaming_engine import BindingError, LateBinder, StreamingEngineV3, StreamingTurn

if TYPE_CHECKING:
    from async_rua.runner import RunnerConfig, RunMode


class StreamingEpisode:
    def __init__(self, hal: RobotHAL, guard: EpochFlushGuardV3, perception: PerceptionDaemon,
                 client: InferenceClient, recorder: TimelineRecorder, task: TaskSpec, cfg: RunnerConfig):
        self.hal, self.guard, self.perception = hal, guard, perception
        self.client, self.recorder, self.task, self.cfg = client, recorder, task, cfg
        self.ids: dict[str, str] = {}
        self.frames = {}
        self.scene = []
        self.scene_ns = -1
        self.binder = LateBinder(frames=self.frames)
        self.refiner = WristRefiner()
        self.next_servo_ns = 0
        self.engine: StreamingEngineV3
        self.done = False
        self.vision = "S0"
        self.steps = self.aborts = 0
        self.replies = []

    def _refresh(self) -> RobotState:
        state = self.hal.get_state()
        if self.scene_ns != self.perception.latest_perception_ns:
            objects, self.scene_ns = self.perception.get_scene_objects()
            self.scene = annotate_relations(enrich_scene(objects, ids=self.ids, tcp_xyz=state.eef_pose[:3]))
            self.binder.registry = self.scene
        return state

    def _images(self, count: int) -> tuple[list[bytes], dict[str, int]]:
        if not count or not self.cfg.include_images_in_prompt:
            return [], {}
        frames = self.perception.latest_frames()
        images, seqs = [], {}
        for cam in sorted(frames, key=lambda c: c != "wrist")[:count]:
            frame = frames[cam]
            self.frames[cam, frame.frame_seq] = frame
            seqs[cam] = frame.frame_seq
            images.append(frame.rgb_jpeg or encode_rgb_jpeg(frame.rgb))
        # Keep a few turns of frame identities for queued, late-bound pixel references.
        while len(self.frames) > 8:
            del self.frames[next(iter(self.frames))]
        return images, seqs

    def _observe(self, seg: PlanSegment, cmd: ActionCommand) -> CommandResult:
        if seg.name == "probe":
            self.perception.request_keyframe()
        self.vision = "S1" if seg.args.get("cam") == "wrist" else "S2"
        return CommandResult(cmd.cmd_id, cmd.epoch_id, "completed")

    def _finish(self, seg: PlanSegment, cmd: ActionCommand) -> CommandResult:
        self.done = True
        return CommandResult(cmd.cmd_id, cmd.epoch_id, "completed")

    def _approach(self, seg: PlanSegment, cmd: ActionCommand) -> CommandResult:
        if seg.args.get("servo", 1) and hasattr(self.hal, "retarget"):
            args = dict(cmd.args)
            args["target_xyz"][2] += args.pop("z_offset_m")
            cmd = replace(cmd, name="move_to", args=args)
        return self.hal.send_motion(cmd)

    def _servo(self, state: RobotState) -> None:
        seg = self.engine.queue.active
        flight = state.in_flight_cmd
        if (not seg or seg.name != "approach" or not seg.binding or not seg.args.get("servo", 1)
                or not flight or flight.name != "move_to" or flight.cmd_id != seg.seg_id
                or seg.epoch_id != self.guard.epoch_id or now_ns() < self.next_servo_ns):
            return
        self.next_servo_ns = now_ns() + 50_000_000
        if not .02 < math.dist(state.eef_pose[:3], flight.planned_end_pose[:3]) <= .10:
            return
        obj = next((o for o in self.scene if o.obj_id == seg.binding.target_id), None)
        frame = self.perception.latest_frames().get("wrist")
        if (obj is None or frame is None or obj.status != "tracked"
                or obj.id_conf < seg.requirements.min_id_conf
                or now_ns() - frame.monotonic_ns > 150_000_000):
            return
        try:
            target = self.binder.bind(seg, state)
        except BindingError as exc:
            if str(exc) == "target_moving":
                self.guard.trigger_flush("L1_SOFT_HOLD", str(exc), state)
            return
        delta = self.refiner.refine(frame, obj)
        if target is None or delta.quality < .5:
            return
        xyz = tuple(x+d for x, d in zip(target.xyz_m, delta.dxyz_m))
        goal = (*xyz[:2], xyz[2] + seg.args.get("dz", 80)/1000)
        shift = math.dist(goal, flight.planned_end_pose[:3])
        if shift < .001:
            return
        if shift > .05:
            self.guard.trigger_flush("L1_SOFT_HOLD", "target_moving", state)
        elif self.hal.retarget(seg.seg_id, goal):
            seg.binding = replace(seg.binding, xyz_m=xyz)

    async def _infer(self, turn: StreamingTurn, snapshot: WorldSnapshot) -> None:
        def feed(text: str):
            self.engine.feed(turn, text)

        kwargs = dict(request_id=turn.plan_id, epoch_id=turn.epoch_id)
        self.recorder.record("inference", "started", turn.epoch_id, kwargs)
        try:
            stream = getattr(self.client, "stream_action_lines", None)
            if stream:
                reply = await stream(turn.messages, **kwargs, on_text_chunk=feed)
            else:
                simulated = isinstance(self.client, SimulatedPreemptableLLMClient)
                reply = await self.client.generate(
                    turn.messages, **kwargs, snapshot=snapshot, task_instruction=self.task.instruction,
                    **({"on_text_chunk": feed} if simulated else {}),
                )
                if not simulated and not reply.aborted:
                    feed(reply.raw_text)
            if reply.aborted:
                self.aborts += 1
                self.engine.abort_turn(turn)
                return
            self.engine.feed(turn, "", complete=True)
            self.replies.append(reply)
            self.recorder.record("inference", "finished", turn.epoch_id,
                                 {**kwargs, "latency_ms": reply.latency_ms, "ttft_ms": reply.ttft_ms})
        except (ActionLineParseError, OverflowError):
            # feed already invalidated the stream and recorded a recovery flush.
            return

    async def run(self, mode: RunMode) -> TaskEvalResult:
        start = now_ns()
        timeout = min(self.task.timeout_s, self.cfg.timeout_s)
        deadline = start + timeout * 1e9
        self.perception.start()
        seeded = await self.perception.wait_until_seeded(min(.8, timeout))
        self._refresh()
        images, initial_seqs = self._images(2)
        context = AppendOnlyContextManagerV3(self.task.instruction, self.scene, images)
        handlers = {"look": self._observe, "probe": self._observe, "done": self._finish,
                    "approach": self._approach}
        send_local = getattr(self.hal, "send_local_motion", None)
        if send_local:
            def dispatch_local(seg, cmd):
                return send_local(cmd, rim=seg.name == "grasp" and seg.args.get("mode") == "rim")

            handlers.update(dict.fromkeys(("arc", "push_pull", "grasp", "place", "insert"), dispatch_local))
        self.engine = engine = StreamingEngineV3(
            self.hal, guard=self.guard, context=context, binder=self.binder, recorder=self.recorder,
            handlers=handlers,
        )
        bootstrap_s = (now_ns() - start)/1e9
        self.guard.on_flush(lambda event: self.perception.request_keyframe())
        last_epoch = self.guard.epoch_id
        episode_over = getattr(self.hal, "is_episode_over", lambda: False)
        job = None
        try:
            while now_ns() < deadline and not self.guard.estop_latched:
                state = self._refresh()
                if self.hal.check_goal()[0] or episode_over() or self.done:
                    break
                self._servo(state)
                engine.tick()
                if job is not None:
                    if job.done():
                        await job
                        job = None
                    elif turn is not engine.inflight:
                        await self.client.abort_request(turn.plan_id)
                        job.cancel()
                        await asyncio.gather(job, return_exceptions=True)
                        self.aborts += 1
                        job = None
                if self.steps >= self.cfg.max_steps and not engine.queue and job is None:
                    break
                recovery = last_epoch != self.guard.epoch_id
                category = "recovery" if recovery else self.vision
                lookahead = self.cfg.enable_lookahead is not False and mode == "async_m2"
                if (job is None and self.steps < self.cfg.max_steps and not self.done
                        and (not engine.queue or (lookahead and len(engine.queue) == 1 and engine.queue.active))
                        and engine.should_lookahead(category)):
                    tier = engine.recovery_tier if recovery else category
                    images, seqs = self._images({"S0": 0, "S1": 1, "S2": 2}[tier])
                    if not self.steps:
                        seqs = initial_seqs
                    state = self._refresh()
                    snap = WorldSnapshot(state.monotonic_ns, self.guard.epoch_id, {}, self.scene,
                                         state.eef_pose, state.gripper_width, state.wrench_6d,
                                         state.in_flight_cmd, is_holding_object=state.is_holding_object,
                                         eef_speed_mps=state.eef_speed_mps)
                    tcp = tuple(round(x*1000) for x in state.eef_pose[:3])
                    delta = f"tcp={tcp} holding={int(state.is_holding_object)} width={round(state.gripper_width*1000)}"
                    turn = engine.begin_turn(category, objects=self.scene, delta_text=delta,
                                             images=images, frame_seqs=seqs)
                    self.vision = "S0"
                    last_epoch = turn.epoch_id
                    self.steps += 1
                    job = asyncio.create_task(self._infer(turn, snap))
                await asyncio.sleep(.005)
        finally:
            engine.finish_episode()
            if job is not None:
                if job.done():
                    await job
                else:
                    job.cancel()
                    self.aborts += 1
                    await asyncio.gather(job, return_exceptions=True)
        success, goal = self.hal.check_goal()
        m = engine.metrics
        gaps = m.idle_gaps_ms
        return TaskEvalResult(
            task_id=self.task.task_id, mode=mode, success=success, wall_time_s=(now_ns()-start)/1e9,
            mean_idle_gap_ms=sum(gaps)/max(1, len(gaps)), max_idle_gap_ms=max(gaps, default=0.),
            idle_gaps_ms=gaps, total_commands=len(gaps), blended_commands=m.blended_commands,
            flush_count=self.guard.flush_count, aborted_inferences=self.aborts,
            prefix_cache_hit_rate=sum(r.cached_tokens for r in self.replies) /
                                  max(1, sum(r.prompt_tokens for r in self.replies)),
            record_path=str(self.recorder.output_path) if self.recorder.output_path else None,
            details=dict(engine_version="v3", steps=self.steps, goal_details=goal, seeded=seeded,
                         overlap=m.overlap, spec_hit_rate=m.spec_hit_rate, spec_hits=m.spec_hits,
                         spec_discarded=m.spec_discarded, wasted_infer_ms=m.wasted_infer_ms,
                         stale_commands=m.stale_commands,
                         ttfa_s=bootstrap_s + m.ttfa_s if m.ttfa_s is not None else None,
                         idle_gap_s=m.idle_gap_s, consumed_infer_wall_s=m.consumed_infer_wall_s),
        )
