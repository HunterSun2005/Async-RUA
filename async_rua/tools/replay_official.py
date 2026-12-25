"""Replay imported decisions in the official local simulator and validate P2 Action-Lines.

The second pass uses a fresh reset, recorded launch observations and the official
arm controller. It never dispatches to real hardware or to a model service.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import shutil
from collections import Counter
from dataclasses import asdict
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from async_rua.contracts.types import RobotState, SceneObject
from async_rua.contracts.types_v3 import PlanSegment
from async_rua.perception_daemon.affordance import compute_affordances
from async_rua.perception_daemon.spatial_graph import annotate_relations
from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.scheduler.streaming_engine import BindingError, LateBinder
from async_rua.tools import check_metadata, dataset_output, read_jsonl, scene_objects, write_row
from async_rua.tools.import_official import SOURCE, identity
from async_rua.tools.official_cells import Decisions, Unsupported
from async_rua.tools.official_recovery import pinched_body, plan_repair, recover_trace, retained, run_repair
from async_rua.tools.reannotate_v2 import bind_v25, held_delta_xy, reground_episode_v25, verify_reground_geometry
from async_rua.tools.transpile_trace import _arc_point, transpile_episode


class NoRetry(Unsupported):
    """The explicit waypoint form cannot resolve this failure."""


class LocalSession:
    """In-process subset of the harness session required by LiberoHost."""

    def __init__(self, server):
        self.server = server
        self.step_limit = server.sim.horizon

    @property
    def step(self):
        return self.server.sim.steps

    @property
    def over(self):
        return self.server.sim.over

    def over_reason(self):
        return "episode over"

    def call(self, op, **args):
        return self.server.handle(op, args)

    def fail(self, reason):
        raise RuntimeError(f"LIBERO server failed: {reason}")


def _reset(server, episode):
    from rua_harness.benches.libero.host import LiberoHost

    opened = server.open(episode["task_id"], episode["seed"], profile="libero")
    facts = opened["facts"]
    state = server.sim.init_states[facts["init_state"]]
    digest = hashlib.sha256(np.asarray(state, dtype="<f8").tobytes()).hexdigest()
    if (facts["task"], facts["seed"], facts["suite"]) != (
            episode["task_id"], episode["seed"], episode["suite"]):
        raise ValueError("simulator identity mismatch")
    return LiberoHost(LocalSession(server), opened), digest


def _pose(sim):
    tcp = sim.tcp()
    return [*tcp[:3, 3].tolist(), *Rotation.from_matrix(tcp[:3, :3]).as_quat().tolist()]


class Reconstruction:
    def __init__(self, server, episode, directory, *, relaxed_sim=False):
        self.host, digest = _reset(server, episode)
        self.sim = server.sim
        self.directory = directory
        self.tracks = {}
        self.relaxed_sim = relaxed_sim
        self.turn = 0
        self.trace = {k: v for k, v in episode.items() if k != "decisions"}
        self.trace.update(init_state_sha256=digest, instruction=self.sim.facts["instruction"],
                          snapshots=[], rpcs=[], measurements=[], dry_runs=0, success=False,
                          perception_source="rounded_tool_output", frame_source="local_simulator",
                          placeholder_fields=["quat_xyzw", "id_conf"],
                          frame_dir=str(directory), split="eval", relaxed_sim=relaxed_sim)
        check_metadata(self.trace)

    def observe(self, thing):
        # Only printed measurements already consumed in this cell can appear
        # in a launch snapshot. Never fill a prior observation from a later turn.
        oid = thing["id"]
        self.tracks[oid] = (self.sim.steps, thing)
        self.trace["measurements"].append(dict(turn=self.turn, step=self.sim.steps, **thing))

    def snapshot(self):
        from async_rua.sim_wallclock.libero_adapter import libero_camera_dict_to_calibration
        step = self.sim.steps
        scene = []
        for oid, (seen, thing) in self.tracks.items():
            age = (step - seen) * 50
            if age > 500:
                continue
            obj = SceneObject("thing_"+oid, thing["label"], thing["center"], (0., 0., 0., 1.),
                              thing["size"], 1., age, "tracked")
            enriched = compute_affordances(obj, "o"+oid)
            enriched.top_z = thing["top"]
            enriched.anchors["top"] = (*thing["center"][:2], thing["top"])
            enriched.grasp_yaw = None  # A printed grip suggestion is not a commanded wrist rotation.
            scene.append(enriched)
        frames = {}
        camera_calibrations = {}
        try:
            obs = self.sim.observe(cams=["agentview", "wrist"], robot_mask=True)
            camera_calibrations = {
                cam: asdict(libero_camera_dict_to_calibration(cam, value))
                for cam, value in obs.get("cameras", {}).items()
            }
        except (AttributeError, KeyError, TypeError, ValueError):
            pass
        for cam in ("agentview", "wrist"):
            path = self.directory / f"{step:04}-{cam}.jpg"
            if not path.exists():
                rgb = self.sim.picture(cam)[::-1]
                Image.fromarray(rgb).resize((384, 384), Image.Resampling.LANCZOS).save(path, quality=82)
            frames[cam] = str(path)
        self.trace["snapshots"].append(dict(
            rpc_index=len(self.trace["rpcs"]), step=step, eef_pose=_pose(self.sim),
            holding=self.host.holding, gripper_width=float(self.sim.finger_width()),
            pinched_body=pinched_body(self.sim) if self.relaxed_sim else None, opening=self.host.grip_goal,
            objects=[asdict(o) for o in annotate_relations(scene)], frames=frames,
            frame_seqs={cam: step for cam in frames},
            camera_calibrations=camera_calibrations,
        ))

    def motion(self, name, args, kw):
        from rua_harness.kernel.host import Stop

        if name == "state":
            status = self.host.dispatch(name, tuple(args), kw)
            return dict(at=status.at, holding=status.holding, width_m=status.width_m)
        dry = name in ("goto", "arc") and kw.get("dry_run", False)
        if dry:
            self.trace["dry_runs"] += 1
        else:
            self.snapshot()
        start = self.sim.steps
        prev_grip = self.host.grip_goal
        events = []
        self.host.log = events.append
        try:
            result = self.host.dispatch(name, tuple(args), kw)
        except Stop:
            if not self.sim.over:
                raise
            result = None
        if not dry:
            params = {}
            if name in ("goto", "arc"):
                event, = [e for e in events if e["kind"] == name]
                params.update(speed=event["speed"], grip=event["grip"])
                if name == "arc":
                    params.update(center=list(map(float, event["center"])), axis=list(map(float, event["axis"])),
                                  deg=float(event["angle"]))
                else:
                    pitch, yaw, roll = event["angles"]
                    params.update(xyz=list(map(float, event["target"])), yaw=yaw, pitch=pitch, roll=roll)
                    if kw.get("by") is not None and (not args or args[0] is None) and kw.get("xyz") is None:
                        params["by"] = list(map(float, kw["by"]))
                if event["grip"] is not None and not math.isclose(event["grip"], prev_grip):
                    params["grip_change"] = True
            elif name == "gripper":
                params.update(opening=self.host.grip_goal, width_m=self.host.grip_goal * .08)
            elif name == "wait":
                params["ms"] = (self.sim.steps - start) * 50
            settled = self.sim.success or (result is not None and getattr(result, "ok", True))
            self.trace["rpcs"].append(dict(name=name, args=params, turn=self.turn, start_step=start,
                                           end_step=self.sim.steps, holding=self.host.holding,
                                           status="completed" if settled else "interrupted"))
            if name in ("goto", "arc") and not settled:
                stop = {k: bool(event["result"].get(k)) for k in
                        ("blocked", "jammed", "stretched", "stalled", "at_limit")}
                stop["err_deg"] = float(event["result"]["err_deg"])
                self.trace["rpcs"][-1]["stop"] = stop
        if self.sim.over:
            raise Stop("episode over")
        return {k: getattr(result, k) for k in ("ok", "blocked", "holding", "at", "width_m") if hasattr(result, k)}

    def run(self, episode, *, recover_missing=False):
        from rua_harness.kernel.host import Stop

        cells = Decisions(self.motion, self.observe)
        try:
            for self.turn, turn in enumerate(episode["decisions"]):
                cells.run(turn, recover_missing=recover_missing)
        except Stop:
            if not self.sim.over:
                raise
        if cells.pending:
            raise Unsupported("unresolved measurement")
        self.snapshot()
        self.trace.update(success=bool(self.sim.success), steps=self.sim.steps,
                          source_recoveries=cells.recoveries)
        return self.trace


def _wrist_rotation(q):
    norm = math.hypot(*q)
    if len(q) != 4 or not math.isfinite(norm) or norm == 0:
        raise Unsupported("invalid wrist quaternion")
    return Rotation.from_quat(np.asarray(q, dtype=float) / norm)


def check_translation(ep):
    """Reject control parameters lost by the current P2 idioms, including merged RPCs."""
    rpcs = ep.trace["rpcs"]
    contacts = {a["index"]: a for a in ep.trace.get("adjustments", []) if a["kind"] == "contact_stop"}
    yaw = None
    for i, line in enumerate(ep.lines):
        start = ep.snapshot_indices[i]
        end = ep.snapshot_indices[i+1] if i+1 < len(ep.lines) else len(rpcs)
        action = parse_action_line(line)
        if "yaw" in action.args:
            yaw = action.args["yaw"] / 10
        for j in range(start, end):
            rpc = rpcs[j]
            args = rpc["args"]
            if rpc["name"] in ("goto", "arc"):
                if args.get("speed") is not None:
                    raise NoRetry("explicit motion speed")
                if args.get("grip_change"):
                    raise NoRetry("simultaneous grip change")
            if rpc.get("status") == "interrupted":
                correction = contacts.get(j)
                if not correction or action.name != correction["action"] or end != start+1:
                    raise Unsupported("unmatched contact adjustment")
                if action.name == "push_pull":
                    delta = [d/1000 for d in action.args["dxyz"]]
                    if action.ref.kind != "here" or math.dist(delta, correction["delta_xyz"]) > .0001:
                        raise Unsupported("contact displacement mismatch")
                elif (action.args.get("axis", "z") != correction["axis"]
                      or abs(action.args["deg"] - correction["deg"]) > .01):
                    raise Unsupported("contact angle mismatch")
            elif rpc["name"] == "goto":
                if "q" in action.args:
                    expected = Rotation.from_euler("ZYX", [args["yaw"], args["pitch"], args["roll"]], degrees=True)
                    if (expected.inv() * _wrist_rotation(action.args["q"])).magnitude() > math.radians(.2) + 1e-12:
                        raise Unsupported("wrist quaternion mismatch")
                    yaw = None
                elif args["pitch"] != 90 or args["roll"] != 0:
                    raise Unsupported("non-vertical wrist orientation")
                elif yaw is None or abs(yaw - args["yaw"]) > .051:
                    raise Unsupported("wrist yaw changed during compression")
            if rpc["name"] == "gripper" and action.name == "place" and args["opening"] != 1:
                raise Unsupported("partial opening during place")
            # A terminal success can interrupt the last gripper movement.
            if rpc.get("holding") is None and j+1 < len(rpcs):
                raise Unsupported("unknown intermediate holding state")


def _execute_line(host, cmd):
    """Lower a bound P2 command to the official Panda controller."""
    from rua_harness.kernel.host import Stop

    args = cmd.args
    if cmd.name == "wait":
        return host.dispatch("wait", (round(args["duration_s"] * 20),), {})
    if cmd.name == "lift":
        if not host.dispatch("goto", (), {"by": (0, 0, args["delta_z"])}).ok:
            raise NoRetry("translated lift interrupted")
        return
    if cmd.name in ("push_pull", "arc"):
        start = np.asarray(host.proprio["tcp"])[:3, 3].tolist()
        if cmd.name == "push_pull":
            goal = [x+d for x, d in zip(start, args["delta_xyz"], strict=True)]
            move = host.dispatch("goto", (goal,), {})
            if not move.ok:
                actual = getattr(move, "at", None)
                if actual is None:
                    actual = np.asarray(host.proprio["tcp"])[:3, 3]
                if (not getattr(move, "blocked", False)
                        or any(getattr(move, k, False) for k in ("jammed", "stretched", "at_limit"))
                        or not math.dist(actual, goal) <= .015 + 1e-12):
                    raise NoRetry("translated push_pull interrupted")
            return
        deg = args["deg"]
        if not 0 < abs(deg) <= 360:
            raise Unsupported("invalid arc sweep")
        for step in range(1, math.ceil(abs(deg)/5)+1):
            angle = math.copysign(min(step*5, abs(deg)), deg)
            goal = _arc_point(start, args["target_xyz"], args.get("axis", "z"), angle)
            if not host.dispatch("goto", (goal,), {}).ok:
                raise NoRetry("translated arc interrupted")
        return
    if cmd.name not in ("move_to", "approach_object", "transport_to", "grasp", "release", "place_on"):
        raise Unsupported(f"unsupported physical command {cmd.name}")
    if "target_xyz" in args:
        goal = list(args["target_xyz"])
        goal[2] += args.get("z_offset_m", 0)
        angles = {}
        if "quat_xyzw" in args:
            from rua_harness.benches.pose import angles_of, rotation_of

            rotation = _wrist_rotation(args["quat_xyzw"])
            pitch, yaw, roll = angles_of(rotation.as_matrix())
            controller = rotation_of(pitch, yaw, roll)
            if (not np.allclose(controller, rotation.as_matrix(), atol=1e-3, rtol=0)
                    and (rotation.inv() * Rotation.from_matrix(controller)).magnitude() > math.radians(.2) + 1e-12):
                raise Unsupported("controller cannot represent wrist rotation")
            angles.update(pitch=pitch, yaw=yaw, roll=roll)
        elif "yaw_rad" in args:
            angles.update(pitch=90, yaw=math.degrees(args["yaw_rad"]), roll=0)
        if cmd.name != "grasp" or math.dist(host.proprio["tcp"][:3, 3], goal) > .001:
            try:
                move = host.dispatch("goto", (goal,), angles)
            except Stop:
                if cmd.name == "grasp":
                    raise Unsupported("goal reached before translated gripper command") from None
                raise
            if not move.ok:
                raise NoRetry("translated motion interrupted")
    if cmd.name in ("grasp", "release", "place_on"):
        opening = args.get("width_m", .08) / .08
        result = host.dispatch("gripper", (opening,), {})
        if result.holding != (cmd.name == "grasp"):
            raise Unsupported("translated grasp postcondition")


def bind_line(sim, text, snap, holding, index, *, binder=None):
    action = parse_action_line(text)
    state = RobotState(0, _pose(sim), [0.]*6, 0., float(sim.finger_width()),
                       [0.]*6, is_holding_object=bool(holding))
    seg = PlanSegment(str(index), "physical", 1, index, action.name, action.tier, action.ref, action.args)
    objects = scene_objects(snap)
    if binder is None:
        binder = LateBinder(clock_ns=lambda: 0)
        binder.held_delta_xy = held_delta_xy(objects, state.eef_pose)
    binder.registry = objects
    seg.binding = binder.bind(seg, state)
    return seg.to_action_command()


def physical_replay(server, ep):
    # Legacy single-command samples may omit RPCs. Without separate launch
    # snapshots or an RPC log there is no way to verify a multi-command path.
    if not ep.trace.get("rpcs") and len(ep.lines) > len(ep.trace["snapshots"]):
        return False
    binder = LateBinder(clock_ns=lambda: 0, place_frame=ep.trace.get("place_frame", "obj"))
    return _replay_commands(server, ep.trace, ep.lines, ep.snapshot_indices,
                            partial(bind_line, binder=binder), binder=binder)


def _replay_commands(server, trace, lines, indices, bind, *, binder=None):
    from rua_harness.kernel.host import Stop

    host, digest = _reset(server, trace)
    if digest != trace["init_state_sha256"]:
        raise ValueError("initial state changed")
    holding = host.holding
    retained_at = {a["index"] for a in trace.get("adjustments", []) if a["kind"] == "bilateral_contact"}
    body = None
    rpc_count = len(trace["rpcs"]) if "rpcs" in trace else len(trace["snapshots"])-1
    for i, (text, index) in enumerate(zip(lines, indices, strict=True)):
        snap = trace["snapshots"][index]
        if binder is not None and i == 0 and holding:
            binder.held_delta_xy = held_delta_xy(scene_objects(snap), _pose(server.sim))
        cmd = bind(server.sim, text, snap, holding, i)
        end = indices[i+1] if i+1 < len(lines) else rpc_count
        corrected = not retained_at.isdisjoint(range(index, end))
        terminal = False
        try:
            _execute_line(host, cmd)
        except Stop:
            release_left = i == len(lines)-2 and parse_action_line(lines[-1]).name == "release"
            if not server.sim.success or not (i == len(lines)-1 or release_left):
                return False
            # A successful simulator stop may leave the last opening's holding
            # flag unknown. There is no post-release pinch to verify.
            if release_left or cmd.name in ("place_on", "release"):
                return True
            terminal = True
        if (not terminal and i+1 < len(lines)) or corrected:
            expected = trace["snapshots"][end]["holding"]
            current = host.holding
            released = cmd.name in ("release", "place_on") and expected is False
            if retained_at and not released:
                contact = pinched_body(server.sim)
                if corrected:
                    if contact is None or (body is not None and contact != body):
                        raise Unsupported("translated bilateral contact lost")
                    if current is False and retained(holding, current, server.sim.finger_width(), host.grip_goal, True):
                        current = True
                if body is None and contact is not None:
                    body = contact
            if not terminal and (current is None or current != expected):
                raise Unsupported("translated holding state diverged")
            if not current or released:
                body = None
                if binder is not None:
                    binder.held_delta_xy = None
            elif binder is not None and cmd.name == "grasp":
                # Settle once using the actual post-close TCP. Preserve the rigid
                # offset while the object moves, just as StreamingEngineV3 does.
                oid = parse_action_line(text).ref.obj_id
                binder.held_delta_xy = (held_delta_xy(scene_objects(snap), _pose(server.sim), oid)
                                        if oid else None)
            holding = current
        if terminal:
            return True
    return False


def _geometry_passes(audit):
    maximum = audit["max_err_m"] if "max_err_m" in audit else audit["max_grasp_place_err_m"]
    return not audit.get("unbound_indices") and maximum <= .010 + 1e-12


def physical_replay_v25(server, ep_view):
    """Require terminal simulator success when a server is supplied."""
    if server is None:
        return (not ep_view.get("unresolved_grasps") and not ep_view.get("soft_unresolved_grasp")
                and _geometry_passes(verify_reground_geometry(ep_view)))
    from rua_harness.kernel.host import CallFailed

    binder = LateBinder(clock_ns=lambda: 0, place_frame=ep_view.get("place_frame", "obj"))

    def bind(sim, text, snap, holding, i):
        state = RobotState(0, _pose(sim), [0.]*6, 0., float(sim.finger_width()),
                           [0.]*6, is_holding_object=bool(holding))
        return bind_v25(ep_view, i, state, binder=binder)

    try:
        return _replay_commands(server, ep_view, ep_view["lines"], ep_view["snapshot_indices"], bind,
                                binder=binder)
    except (BindingError, Unsupported, CallFailed):
        return False


class LadderRejected(Unsupported):
    """No v2.5 encoding passed verification."""


def resolve_ladder_v25(ep, cache_entry, *, server=None, seed=0, v27=False):
    """Stop at the first passing encoding. Once physics fails, replay every retry."""
    replay = False
    for level in ("L0", "L1", "L2"):
        try:
            kwargs = dict(seed=seed, ladder_level=level)
            if v27:
                kwargs["v27"] = True
            view = reground_episode_v25(ep, cache_entry, **kwargs)
        except BindingError:
            continue
        audit = view.get("geometry_audit") or verify_reground_geometry(view)
        if audit.get("unbound_indices") or view.get("unresolved_grasps") or not view["lines"]:
            continue
        if view.get("soft_unresolved_grasp") and server is None:
            continue
        replay = replay or (server is not None and (audit["needs_physics_replay"]
                                                   or bool(view.get("soft_unresolved_grasp"))))
        if replay:
            if not physical_replay_v25(server, view):
                continue
        elif not _geometry_passes(audit):
            continue
        view["v25_physics_verified"] = replay
        return view
    raise LadderRejected(f"no v25 encoding verified for {ep['episode_id']}")


def _replay_batch(batch):
    from rua_harness.benches.libero.server import Server

    server = Server()
    verified = []
    try:
        for item in batch:
            ep, entry, seed = item[:3]
            v27 = item[3] if len(item) > 3 else False
            try:
                verified.append(resolve_ladder_v25(ep, entry, server=server, seed=seed, v27=v27))
            except LadderRejected:
                continue
    finally:
        server.op_close()
    return verified


def run_parallel_ladder_v25(episodes, cache, *, workers=8, seed=0, v27=False):
    """Group expensive resets by task, reuse one Server per batch, preserve input order."""
    episodes = list(episodes.values() if isinstance(episodes, dict) else episodes)
    cache = cache or {}
    accepted, pending = {}, {}
    for ep in episodes:
        eid = ep["episode_id"]
        entry = cache.get(eid)
        if workers <= 0:
            try:
                accepted[eid] = resolve_ladder_v25(ep, entry, seed=seed, v27=v27)
            except LadderRejected:
                pass
            continue
        try:
            kwargs = dict(seed=seed, ladder_level="L0")
            if v27:
                kwargs["v27"] = True
            view = reground_episode_v25(ep, entry, **kwargs)
            audit = view["geometry_audit"]
            if (view["lines"] and not view.get("unresolved_grasps") and not view.get("soft_unresolved_grasp")
                    and not audit["needs_physics_replay"] and _geometry_passes(audit)):
                accepted[eid] = dict(view, v25_physics_verified=False)
                continue
        except BindingError:
            pass
        pending.setdefault(ep["task_id"], []).append((ep, entry, seed, v27))
    if pending:
        task_groups = sorted(pending.values(), key=len, reverse=True)
        n_workers = min(workers, len(task_groups))
        if n_workers == 1:
            results = [_replay_batch(g) for g in task_groups]
        else:
            results = []
            done_eps = 0
            total_eps = sum(len(g) for g in task_groups)
            with multiprocessing.get_context("spawn").Pool(n_workers) as pool:
                for batch_res in pool.imap_unordered(_replay_batch, task_groups, chunksize=1):
                    results.append(batch_res)
                    done_eps += len(batch_res)
                    print(f"[ladder] progress: {len(results)}/{len(task_groups)} task groups done (accepted_batch={len(batch_res)}, cum_accepted={done_eps}/{total_eps})", flush=True)
        for batch in results:
            accepted.update((v["episode_id"], v) for v in batch)
    views = [accepted[e["episode_id"]] for e in episodes if e["episode_id"] in accepted]
    histogram = Counter(v["ladder_level"] for v in views)
    if len(views) < len(episodes):
        histogram["rejected"] = len(episodes)-len(views)
    return views, dict(histogram)


def run_one(episode, directory, *, relaxed_sim=False, repair=None, recover_missing=False,
            allow_short_contact_noop=False):
    from rua_harness.benches.libero.server import Server
    from rua_harness.kernel.host import CallFailed

    suite, _, _ = identity(dict(benchmark="libero", episode=episode["episode_id"],
                                episode_success=episode["source_success"], task=episode["task_id"],
                                seed=episode["seed"]))
    if suite != episode["suite"] or episode["split"] != "eval" or episode["source"] != SOURCE:
        raise ValueError("invalid imported episode metadata")
    server = Server()
    report = dict(episode_id=episode["episode_id"], task=episode["task_id"], seed=episode["seed"],
                  turns=len(episode["decisions"]), stage="reset", reason="")
    try:
        reconstruction = Reconstruction(server, episode, directory, relaxed_sim=relaxed_sim)
        report.update(stage="reconstruct", init_state_sha256=reconstruction.trace["init_state_sha256"])
        if repair:
            trace = run_repair(reconstruction, *repair)
            report["repair_edits"] = trace["repair_edits"]
        else:
            trace = reconstruction.run(episode, recover_missing=recover_missing)
        with dataset_output(directory/"raw.jsonl") as out:
            write_row(out, trace)
        report.update(steps=trace["steps"], motions=len(trace["rpcs"]), source_replayed=trace["success"],
                      turns_visited=reconstruction.turn+1, dry_runs=trace["dry_runs"],
                      measurements=len(trace["measurements"]), stage="transpile")
        if relaxed_sim and trace["success"]:
            trace = recover_trace(trace)
        report.update(source_recoveries=trace["source_recoveries"], adjustments=trace.get("adjustments", []))
        # Keep compact idioms when they work. Re-issue all original waypoints when merging
        # lost an angle, offset or intermediate observation. Never retry a safety refusal.
        modes = [True] if repair or report["adjustments"] else [False, True]
        for exact in modes:
            report.update(stage="transpile", encoding="waypoints" if exact else "compact", reason="")
            ep = transpile_episode(trace, verify_replay=True, preserve_waypoints=exact,
                                   allow_short_contact_noop=allow_short_contact_noop)
            report["adjustments"] = ep.trace.get("adjustments", [])
            report.update(transpiled=ep.transpile_valid, kinematic=ep.replay_verified, actions=len(ep.lines))
            if not trace["success"]:
                report.update(stage="source_goal", reason="reconstructed trajectory missed goal")
                break
            if not ep.transpile_valid or not ep.replay_verified:
                report.update(stage="kinematic" if ep.transpile_valid else "transpile", reason=ep.error)
                break
            try:
                report["stage"] = "translation"
                check_translation(ep)
                report["stage"] = "physical"
                report["physical"] = physical_replay(server, ep)
                report["physical_steps"] = server.sim.steps
                if report["physical"]:
                    report["stage"] = "verified"
                    break
                report["reason"] = "translated trajectory missed goal or ended early"
            except NoRetry as exc:
                report["reason"] = f"Unsupported: {exc}"
                break
            except Unsupported as exc:
                report["reason"] = f"Unsupported: {exc}"
            if exact:
                break
            report["compact_failure"] = report["reason"]
            report.pop("physical", None)
            report.pop("physical_steps", None)
        if ep.transpile_valid:
            row = dict(ep.to_dict(), encoding=report["encoding"])
            with dataset_output(directory/"lines.jsonl") as out:
                write_row(out, row)
            if report["stage"] == "verified":
                with dataset_output(directory/"verified.jsonl") as out:
                    write_row(out, dict(row, physics_verified=True))
    except (Unsupported, CallFailed, ValueError, IndexError, KeyError, TypeError, SyntaxError, OverflowError) as exc:
        if report["stage"] == "reset":
            raise
        report["reason"] = f"{type(exc).__name__}: {str(exc)[:260]}"
        if report["stage"] == "reconstruct":
            report["turn"] = reconstruction.turn
    finally:
        server.op_close()
    return report


def run_p0(episode, directory):
    original = run_one(episode, directory, relaxed_sim=True)
    if original["stage"] == "verified":
        return original
    retry = {}
    if original["reason"] == "Unsupported: missing Thing output":
        retry["recover_missing"] = True
    elif original.get("source_replayed"):
        source, = read_jsonl(directory/"raw.jsonl")
        plan = plan_repair(source)
        if not plan:
            return original
        retry["repair"] = (source, plan)
    else:
        return original
    candidate = directory/"candidate"
    candidate.mkdir()
    report = run_one(episode, candidate, relaxed_sim=True, **retry)
    if original["init_state_sha256"] != report["init_state_sha256"]:
        raise ValueError("candidate reset mismatch")
    if report["stage"] != "verified":
        original["rejected_candidate"] = report
        return original
    report["original"] = original
    report["repair_type"] = "motion" if "repair" in retry else "measurement"
    shutil.copyfile(candidate/"verified.jsonl", directory/"verified.jsonl")
    return report


def summarize(reports):
    stages = Counter(r["stage"] for r in reports)
    reproduced = [r for r in reports if r.get("source_replayed")]
    valid = [r for r in reproduced if r.get("transpiled")]
    verified = [r for r in reports if r["stage"] == "verified"]
    return dict(episodes=len(reports), tasks=len({r["task"] for r in reports}),
                seeds=dict(Counter(r["seed"] for r in reports)), decisions=sum(r["turns"] for r in reports),
                reconstructed=sum("steps" in r for r in reports), source_goal=len(reproduced),
                transpiled=sum(r.get("transpiled", False) for r in reports),
                source_goal_and_transpiled=len(valid), source_goal_and_kinematic=sum(r["kinematic"] for r in valid),
                physical_attempts=stages["physical"] + len(verified), verified=len(verified),
                verified_actions=sum(r["actions"] for r in verified), terminal_stages=dict(stages))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--p0", action="store_true", help="Include relaxed simulation and revalidate edited candidates")
    p.add_argument("--relaxed-sim", action="store_true", help="Validate thin grips and near-stall endpoints in simulation")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    reports = []
    with (root/"audit.jsonl").open("w") as log, dataset_output(root/"verified.jsonl") as verified:
        for i, episode in enumerate(islice(read_jsonl(args.input), args.limit)):
            folder = root/f"{i:05d}"
            folder.mkdir()
            report = run_p0(episode, folder) if args.p0 else run_one(episode, folder, relaxed_sim=args.relaxed_sim)
            report["directory"] = folder.name
            reports.append(report)
            write_row(log, report)
            log.flush()
            if report["stage"] == "verified":
                verified.write((folder/"verified.jsonl").read_text())
            print(i+1, report["stage"], report["reason"][:100], flush=True)
        if not reports:
            raise ValueError("no imported episodes")
    summary = summarize(reports)
    if args.p0:
        summary["repairs"] = dict(Counter(r["repair_type"] for r in reports if "repair_type" in r))
        summary["original"] = summarize([r.get("original", r) for r in reports])
    (root/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
