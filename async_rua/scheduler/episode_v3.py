"""Async episode driver for the single-stream, synchronous-tick v3 engine."""
from __future__ import annotations

import asyncio
import inspect
import io
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Sequence

from PIL import Image

from async_rua.context_manager.kv_prompt_v3 import AppendOnlyContextManagerV3
from async_rua.contracts import (
    ActionCommand, CommandResult, InferenceClient, RobotHAL, RobotState,
    TaskEvalResult, TaskSpec, WorldSnapshot, now_ns,
)
from async_rua.contracts.types_v3 import PlanSegment, SceneObjectV3
from async_rua.flush_guard.epoch_guard_v3 import EpochFlushGuardV3
from async_rua.perception_daemon import PerceptionDaemon
from async_rua.perception_daemon.affordance import enrich_scene
from async_rua.perception_daemon.spatial_graph import LIBERO_FRAME, annotate_relations, frame_from_calibration
from async_rua.perception_daemon.wrist_refiner import WristRefiner
from async_rua.perception_daemon.som_overlay import encode_frame_jpeg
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
        self.frame_sizes: dict[tuple[str, int], tuple[int, int]] = {}
        self._pinned_frames: set[tuple[str, int]] = set()
        self.scene = []
        self.scene_ns = -1
        self.binder = LateBinder(frames=self.frames, frame_sizes=self.frame_sizes)
        self.refiner = WristRefiner()
        self.next_servo_ns = 0
        self.engine: StreamingEngineV3
        self.done = False
        self._done_requested_ns: int | None = None
        self._done_settle_ns: int = 500_000_000
        self.vision = "S1"
        self._prompt_held_id: str | None = None
        self._verify_done_plan_id: str | None = None
        self.steps = self.aborts = 0
        self.replies = []
        self._seen_settled_barriers: set[str] = set()

    def _refresh(self) -> RobotState:
        state = self.hal.get_state()
        if self.scene_ns != self.perception.latest_perception_ns:
            objects, self.scene_ns = self.perception.get_scene_objects()
            frames = self.perception.latest_frames()
            primary = frames.get("agentview") or next(iter(frames.values()), None)
            s_frame = frame_from_calibration(primary.calibration) if primary is not None else LIBERO_FRAME
            self.scene = annotate_relations(
                enrich_scene(objects, ids=self.ids, tcp_xyz=state.eef_pose[:3], frame=primary),
                frame=s_frame,
            )
            self.binder.registry = self.scene
        return state

    def _prompt_scene(self, state: RobotState) -> tuple[list[SceneObjectV3], list[str]]:
        """Overlay proprioception without changing the registry used for binding."""
        held_id = self.engine.binder.held_track_id if state.is_holding_object else None
        previous = self._prompt_held_id
        self._prompt_held_id = held_id
        refresh = [o.short_id for o in self.scene
                   if previous != held_id and o.obj_id in (previous, held_id)]
        return [replace(o, status="held") if o.obj_id == held_id else o for o in self.scene], refresh

    async def _wait_for_recovery(self) -> None:
        wait = getattr(self.perception, "wait_for_keyframe", None)
        if callable(wait):
            if inspect.iscoroutinefunction(wait):
                await wait(timeout_s=1.2)
            else:
                await asyncio.to_thread(wait, timeout_s=1.2)
            return
        # Older perception sources can only signal an updated scene timestamp.
        until = now_ns() + 350_000_000
        while now_ns() < until and self.perception.latest_perception_ns == self.scene_ns:
            await asyncio.sleep(.02)

    @staticmethod
    def _encode_resized_jpeg(frame, size: int) -> bytes:
        img = Image.fromarray(frame.rgb).convert("RGB")
        if img.size != (size, size):
            img = img.resize((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        return buf.getvalue()

    def _images(self, tier: str, *, initial: bool = False,
                objects: Sequence[SceneObjectV3] | None = None
                ) -> tuple[list[bytes], dict[str, int]]:
        if not self.cfg.include_images_in_prompt or (not initial and tier == "S0"):
            return [], {}
        frames = self.perception.latest_frames()
        if not frames:
            return [], {}
        if initial:
            # Match training S2 task card: 1 agentview frame at 384x384 (fallback to first cam).
            cam_order = ["agentview"] if "agentview" in frames else sorted(frames)[:1]
            size = 384
        elif tier == "S1":
            cam_order = ["wrist"] if "wrist" in frames else sorted(frames)[:1]
            size = 256
        else:
            preferred = [c for c in ("wrist", "agentview") if c in frames]
            extras = [c for c in sorted(frames) if c not in preferred]
            cam_order = (preferred + extras)[:2]
            size = 384
        images, seqs = [], {}
        overlay_objects = self.scene if objects is None else objects
        for cam in cam_order:
            frame = frames[cam]
            key = (cam, frame.frame_seq)
            self.frames[key] = frame
            self.frame_sizes[key] = (size, size)
            if initial:
                self._pinned_frames.add(key)
            seqs[cam] = frame.frame_seq
            som_mode = getattr(self.cfg, "som_mode", "off")
            if som_mode != "off" and cam == "agentview":
                images.append(encode_frame_jpeg(
                    frame.rgb, size=size, objects=overlay_objects, cal=frame.calibration,
                    som_mode=som_mode, quality=82,
                ))
            else:
                images.append(self._encode_resized_jpeg(frame, size))
        # Keep several turns of frame identities for queued, late-bound pixel references,
        # without evicting the pinned initial task-card frame.
        while len(self.frames) > 24 + len(self._pinned_frames):
            evict = next((k for k in self.frames if k not in self._pinned_frames), None)
            if evict is None:
                break
            del self.frames[evict]
            self.frame_sizes.pop(evict, None)
        return images, seqs

    def _observe(self, seg: PlanSegment, cmd: ActionCommand) -> CommandResult:
        if seg.name == "probe":
            ref = seg.ref
            query = seg.args.get("q")
            if ref is not None and ref.kind == "pixel":
                cam = "agentview" if ref.cam == "agent" else ref.cam
                frame = self.frames.get((cam, ref.frame_seq))
                if frame is None:
                    frame = self.perception.latest_frames().get(cam)
                try:
                    if frame is None:
                        raise BindingError("ref_ambiguous")
                    point = self.binder.native_pixel(ref, frame)
                except BindingError:
                    self.perception.request_keyframe()
                else:
                    self.perception.probe_3d(point_uv=point, cam_name=cam, frame=frame, label=query)
            else:
                if not query and ref is not None and ref.obj_id:
                    obj = next((o for o in self.scene if ref.obj_id in (o.short_id, o.obj_id)), None)
                    if obj is not None:
                        query = obj.label
                if query:
                    self.perception.probe_3d(text=query, cam_name="agentview")
                else:
                    self.perception.request_keyframe()
            self._refresh()
        self.vision = "S1" if seg.args.get("cam") == "wrist" else "S2"
        return CommandResult(cmd.cmd_id, cmd.epoch_id, "completed")

    def _finish(self, seg: PlanSegment, cmd: ActionCommand) -> CommandResult:
        state = self.hal.get_state()
        inst = (self.task.instruction or "").lower()
        press_hold_task = any(k in inst for k in ("keep holding", "under pressure", "without releasing", "press-hold"))
        insert_settled = any(
            getattr(s, "name", "") == "insert" and getattr(s, "state", "") == "done"
            for s in getattr(self.engine, "_settled_history", ())
        ) or any(
            rcr.split()[1:] == ["insert", "done"]
            for rcr in (self.engine.context.get_rcr_lines() if getattr(self, "engine", None) and self.engine.context else ())
        )
        reason = None
        if state.is_holding_object:
            if not (press_hold_task and insert_settled):
                reason = "done_while_holding"
        elif seg.plan_id == self._verify_done_plan_id:
            # Only the prediction made before this barrier settled needs verification.
            self._verify_done_plan_id = None
            reason = "speculative_done_after_barrier"
        if reason:
            self.recorder.record("scheduler", "done_guard_rejected", seg.epoch_id,
                                 dict(seg_id=seg.seg_id, plan_id=seg.plan_id, reason=reason))
            self.guard.trigger_flush("L0_REPLAN", reason, state)
            return CommandResult(cmd.cmd_id, cmd.epoch_id, "noop")
        if self._done_requested_ns is None:
            self._done_requested_ns = now_ns()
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

    def _record_abort(self, turn: StreamingTurn, reason: str) -> None:
        self.aborts += 1
        self.recorder.record("inference", "aborted", turn.epoch_id,
                             dict(request_id=turn.plan_id, epoch_id=turn.epoch_id, reason=reason))

    async def _cancel_inference(self, job: asyncio.Task, turn: StreamingTurn, reason: str) -> None:
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)
        # abort_request may have already delivered an aborted reply to _infer.
        if job.cancelled():
            self._record_abort(turn, reason)

    async def _infer(self, turn: StreamingTurn, snapshot: WorldSnapshot) -> None:
        def feed(text: str):
            self.engine.feed(turn, text)

        kwargs = dict(request_id=turn.plan_id, epoch_id=turn.epoch_id)
        self.recorder.record("inference", "started", turn.epoch_id, dict(
            **kwargs, turn_idx=self.steps, category=turn.category, vision_tier=turn.vision_tier,
            speculative=turn.speculative, n_images=len(turn.images), frame_seqs=turn.frame_seqs,
            delta_text=turn.delta_text[:1500],
        ))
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
                self._record_abort(turn, getattr(reply, "abort_reason", None) or "aborted")
                self.engine.abort_turn(turn)
                return
            self.engine.feed(turn, "", complete=True)
            self.replies.append(reply)
            self.recorder.record("inference", "finished", kwargs["epoch_id"], dict(
                **kwargs, latency_ms=reply.latency_ms, ttft_ms=reply.ttft_ms, raw_text=reply.raw_text[:1024],
                prompt_tokens=reply.prompt_tokens, cached_tokens=reply.cached_tokens,
                completion_tokens=reply.completion_tokens, finish_reason=getattr(reply, "finish_reason", None),
            ))
        except (ActionLineParseError, OverflowError) as exc:
            # feed already invalidated the stream and recorded a recovery flush.
            self.recorder.record("scheduler", "parse_error", turn.epoch_id,
                                 dict(request_id=turn.plan_id, error=str(exc)[:1024]))

    def _record_bootstrap(self, context: AppendOnlyContextManagerV3, seeded: bool, seed_s: float) -> None:
        # S2 can be plain text or a multimodal message. Never serialize its image parts.
        content = context.build_messages()[1]["content"]
        s2_text = content if isinstance(content, str) else content[0]["text"]
        scene = [dict(id=o.short_id, label=o.label, pos_mm=[round(x * 1000) for x in o.pos_xyz],
                      status=o.status, conf=round(float(o.id_conf), 3)) for o in self.scene]
        default_clock = self.cfg.libero_clock_mode if self.cfg.hal_backend == "libero" else "wallclock_realtime"
        self.recorder.record("scheduler", "episode_start", self.guard.epoch_id, dict(
            task_id=self.task.task_id, instruction=self.task.instruction, seed=self.task.seed,
            clock_mode=getattr(self.hal, "clock_mode", default_clock),
            s2_scene=scene, s2_text=s2_text[:4096], timeline_schema="v3.1",
        ))
        self.recorder.record("perception", "seeded", self.guard.epoch_id, dict(
            seeded=seeded, seed_s=seed_s, n_objects=len(scene), labels=[o.label for o in self.scene],
        ))

    async def run(self, mode: RunMode) -> TaskEvalResult:
        start = now_ns()
        timeout = min(self.task.timeout_s, self.cfg.timeout_s)
        deadline = start + timeout * 1e9
        self.perception.start()
        seed_timeout = min(4.0 if self.cfg.perception_backend == "sam3" else .8, timeout)
        seeded = await self.perception.wait_until_seeded(seed_timeout)
        perception_seed_s = (now_ns() - start) / 1e9
        self._refresh()
        images, initial_seqs = self._images("S2", initial=True, objects=self.scene)
        sam3_mode = self.cfg.perception_backend == "sam3"
        min_id_conf = 0.30 if sam3_mode else 0.45
        context = AppendOnlyContextManagerV3(self.task.instruction, self.scene, images,
                                             min_id_conf=min_id_conf,
                                             prompt_profile=getattr(self.cfg, "prompt_profile", "v26"))
        prefix_hash = context.get_static_prefix_hash()
        prefix_intact = True
        self._record_bootstrap(context, seeded, perception_seed_s)
        handlers = {"look": self._observe, "probe": self._observe, "done": self._finish,
                    "approach": self._approach}
        send_local = getattr(self.hal, "send_local_motion", None)
        if send_local:
            def dispatch_local(seg, cmd):
                return send_local(cmd, rim=seg.name == "grasp" and seg.args.get("mode") == "rim")

            # Use local force-feedback FSMs for articulated/insertion primitives; keep
            # grasp/place on the calibrated HAL send_motion controller so LIBERO descents
            # do not stall at 0.03 m/s or false-abort on normal rim contact.
            handlers.update(dict.fromkeys(("arc", "push_pull", "insert"), dispatch_local))
        blend_enabled = mode == "async_m2" and self.cfg.hal_backend in ("libero", "mujoco")
        self.engine = engine = StreamingEngineV3(
            self.hal, guard=self.guard, context=context, binder=self.binder, recorder=self.recorder,
            handlers=handlers, clock_ns=now_ns,
            default_min_id_conf=min_id_conf,
            default_max_geometry_age_ms=5000.0 if sam3_mode else 500.0,
            enable_blending=blend_enabled,
            queue_max_depth=4,
        )
        self.guard.on_flush(lambda event: self.perception.request_keyframe())
        last_epoch = self.guard.epoch_id
        episode_over = getattr(self.hal, "is_episode_over", lambda: False)
        job = None
        try:
            t_loop_ready = now_ns()
            bootstrap_s = (t_loop_ready - start) / 1e9
            engine.mark_loop_ready(t_loop_ready)
            while now_ns() < deadline and not self.guard.estop_latched:
                state = self._refresh()
                if (self._done_requested_ns is not None
                        and not engine.queue
                        and state.in_flight_cmd is None
                        and now_ns() - self._done_requested_ns >= self._done_settle_ns):
                    self.done = True
                if self.hal.check_goal()[0]:
                    exit_reason = "goal_reached"
                    break
                if episode_over():
                    exit_reason = "episode_over"
                    break
                if self.done:
                    exit_reason = "done_settled"
                    break
                self._servo(state)
                engine.tick()
                if job is not None:
                    if job.done():
                        await job
                        job = None
                    elif turn is not engine.inflight:
                        await self.client.abort_request(turn.plan_id)
                        await self._cancel_inference(job, turn, "epoch_changed")
                        job = None
                if self.guard.estop_latched:
                    exit_reason = "estop_latched"
                    break
                if self.steps >= self.cfg.max_steps and not engine.queue and job is None:
                    exit_reason = "max_steps"
                    break
                recovery = last_epoch != self.guard.epoch_id
                # Upgrade idle turns after a T2_BARRIER settles so the policy sees fresh grasp/place images,
                # while keeping in-flight lookahead turns at S0 (fast, 0-image streaming).
                for rcr in context.get_rcr_lines():
                    parts = rcr.split()
                    if (len(parts) == 3 and parts[1] in ("grasp", "place", "release", "insert", "push_pull")
                            and parts[0] not in self._seen_settled_barriers):
                        self._seen_settled_barriers.add(parts[0])
                        if not engine.queue and self.vision == "S0":
                            self.vision = "S2"
                if not engine.queue and self.steps > 0 and self.vision == "S0":
                    self.vision = "S1"
                category = "recovery" if recovery else ("S0" if engine.queue.active and self.vision == "S2" else self.vision)
                lookahead = self.cfg.enable_lookahead is not False and mode == "async_m2"
                if (job is None and self.steps < self.cfg.max_steps
                        and not self.done and self._done_requested_ns is None
                        and (not engine.queue or (lookahead and len(engine.queue) == 1 and engine.queue.active))
                        and engine.should_lookahead(category)):
                    tier = engine.recovery_tier if recovery else category
                    last_flush = self.guard.last_flush_event
                    ref_ambiguous_recovery = bool(
                        recovery and last_flush is not None and last_flush.reason == "ref_ambiguous"
                    )
                    if recovery:
                        await self._wait_for_recovery()
                        if (self.guard.estop_latched or now_ns() >= deadline
                                or last_flush is not self.guard.last_flush_event):
                            continue
                    state = self._refresh()
                    scene, refresh = self._prompt_scene(state)
                    images, seqs = self._images(tier, objects=scene)
                    if not self.steps:
                        seqs = {**initial_seqs, **seqs}
                    snap = WorldSnapshot(state.monotonic_ns, self.guard.epoch_id, {}, scene,
                                         state.eef_pose, state.gripper_width, state.wrench_6d,
                                         state.in_flight_cmd, is_holding_object=state.is_holding_object,
                                         eef_speed_mps=state.eef_speed_mps)
                    tcp = tuple(round(x*1000) for x in state.eef_pose[:3])
                    delta = f"tcp={tcp} holding={int(state.is_holding_object)} width={round(state.gripper_width*1000)}"
                    if ref_ambiguous_recovery:
                        min_conf = engine._default_min_id_conf
                        valid = ",".join(
                            f"{o.short_id}:{o.label}"
                            for o in self.scene
                            if o.status != "stale" and o.id_conf >= min_conf
                        )
                        delta += f" valid_ids=[{valid}]"
                    prefix_intact = prefix_intact and context.get_static_prefix_hash() == prefix_hash
                    turn = engine.begin_turn(category, objects=scene, refresh=refresh, delta_text=delta,
                                             images=images, frame_seqs=seqs)
                    active = engine.queue.active
                    if (turn.speculative and state.is_holding_object and active
                            and active.name in ("place", "release")):
                        self._verify_done_plan_id = turn.plan_id
                    self.vision = "S0"
                    last_epoch = turn.epoch_id
                    self.steps += 1
                    job = asyncio.create_task(self._infer(turn, snap))
                await asyncio.sleep(.005)
            else:
                exit_reason = "estop_latched" if self.guard.estop_latched else "timeout"
        finally:
            engine.finish_episode()
            if job is not None:
                if job.done():
                    await job
                else:
                    await self._cancel_inference(job, turn, "episode_end")
        success, goal = self.hal.check_goal()
        final_state = self.hal.get_state()
        self.recorder.record("scheduler", "episode_end", self.guard.epoch_id, dict(
            success=success, exit_reason=exit_reason, goal_details=goal,
            final_eef_mm=[round(float(x) * 1000, 1) for x in final_state.eef_pose[:3]],
            final_holding=bool(final_state.is_holding_object),
            final_width_mm=round(final_state.gripper_width * 1000, 1), steps=self.steps, aborts=self.aborts,
        ))
        m = engine.metrics
        gaps = m.idle_gaps_ms
        policy_ttfa_s = m.ttfa_s
        e2e_ttfa_s = bootstrap_s + policy_ttfa_s if policy_ttfa_s is not None else None
        warm = self.replies[1:]
        warm_cached = sum(r.cached_tokens for r in warm)
        warm_hit_rate = warm_cached / max(1, sum(r.prompt_tokens for r in warm)) if warm else None
        # Mamba/GDN reuse is aligned to complete blocks, excluding the final block.
        block_size = 896
        c_max = sum(max(0, (r.prompt_tokens // block_size - 1) * block_size) for r in self.replies[:-1])
        l3_count = self.guard.l3_count
        overlap_v2 = m.overlap_v2
        return TaskEvalResult(
            task_id=self.task.task_id, mode=mode, success=success, wall_time_s=(now_ns()-start)/1e9,
            mean_idle_gap_ms=sum(gaps)/max(1, len(gaps)), max_idle_gap_ms=max(gaps, default=0.),
            idle_gaps_ms=gaps, total_commands=len(gaps), blended_commands=m.blended_commands,
            flush_count=self.guard.flush_count, aborted_inferences=self.aborts,
            prefix_cache_hit_rate=sum(r.cached_tokens for r in self.replies) /
                                  max(1, sum(r.prompt_tokens for r in self.replies)),
            record_path=str(self.recorder.output_path) if getattr(self.recorder, "output_path", None) else None,
            details=dict(engine_version="v3", steps=self.steps, goal_details=goal, seeded=seeded,
                         exit_reason=exit_reason, n_warm_turns=len(warm), warm_prefix_cache_hit_rate=warm_hit_rate,
                         aligned_cache_efficiency=warm_cached / c_max if c_max > 0 else None,
                         prefix_intact=prefix_intact and context.get_static_prefix_hash() == prefix_hash,
                         overlap=overlap_v2, overlap_v2=overlap_v2, overlap_legacy=m.overlap_legacy,
                         total_infer_overlap=m.total_infer_overlap, overlapped_infer_s=m.overlapped_infer_s,
                         consumed_infer_span_s=m.consumed_infer_span_s, total_infer_span_s=m.total_infer_span_s,
                         spec_hit_rate=m.spec_hit_rate, spec_hits=m.spec_hits,
                         spec_discarded=m.spec_discarded, wasted_infer_ms=m.wasted_infer_ms,
                         l2_attempts=m.l2_attempts, l2_recovered=m.l2_recovered, stale_commands=m.stale_commands,
                         ghosts=m.ghosts, l3_triggers=l3_count, l3_false_triggers=l3_count,
                         late_chunks_ignored=m.late_chunks_ignored, ttfa_s=policy_ttfa_s,
                         policy_ttfa_s=policy_ttfa_s, perception_seed_s=perception_seed_s,
                         bootstrap_s=bootstrap_s, e2e_ttfa_s=e2e_ttfa_s,
                         idle_gap_s=m.idle_gap_s, consumed_infer_wall_s=m.consumed_infer_wall_s),
        )
