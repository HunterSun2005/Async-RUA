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
from async_rua.tools.reannotate_v2 import bind_v25, reground_episode_v25, verify_reground_geometry
from async_rua.tools.transpile_trace import transpile_episode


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
        ))

    def motion(self, name, args, kw):
        from rua_harness.kernel.host import Stop

        if name == "state":
            status = self.host.dispatch(name, tuple(args), kw)
            return dict(at=status.at, holding=status.holding, width_m=status.width_m)
        dry = name == "goto" and kw.get("dry_run", False)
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
            if name == "goto":
                event, = [e for e in events if e["kind"] == "goto"]
                pitch, yaw, roll = event["angles"]
                params.update(xyz=list(map(float, event["target"])), yaw=yaw,
                              pitch=pitch, roll=roll, speed=event["speed"], grip=event["grip"])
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
            if name == "goto" and not settled:
                stop = {k: bool(event["result"].get(k)) for k in
                        ("blocked", "jammed", "stretched", "stalled", "at_limit")}
                stop["err_deg"] = float(event["result"]["err_deg"])
                self.trace["rpcs"][-1]["stop"] = stop
        if self.sim.over:
            raise Stop("episode over")
        return {k: getattr(result, k) for k in ("ok", "holding", "at", "width_m") if hasattr(result, k)}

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


def check_translation(ep):
    """Reject control parameters lost by the current P2 idioms, including merged RPCs."""
    rpcs = ep.trace["rpcs"]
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
            if rpc["name"] == "goto":
                if args["speed"] is not None:
                    raise NoRetry("explicit motion speed")
                if args.get("grip_change"):
                    raise NoRetry("simultaneous grip change")
                if "q" in action.args:
                    expected = Rotation.from_euler("ZYX", [args["yaw"], args["pitch"], args["roll"]], degrees=True)
                    if (expected.inv() * Rotation.from_quat(action.args["q"])).magnitude() > 1e-6:
                        raise Unsupported("wrist quaternion mismatch")
                    yaw = None
                elif args["pitch"] != 90 or args["roll"] != 0:
                    raise Unsupported("non-vertical wrist orientation")
                elif yaw is None or abs(yaw - args["yaw"]) > .051:
                    raise Unsupported("wrist yaw changed during compression")
            if rpc["name"] == "gripper" and action.name == "place" and args["opening"] != 1:
                raise Unsupported("partial opening during place")
            # A terminal success can interrupt the last gripper movement.
            if rpc["holding"] is None and j+1 < len(rpcs):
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
    if cmd.name not in ("move_to", "approach_object", "transport_to", "grasp", "release", "place_on"):
        raise Unsupported(f"unsupported physical command {cmd.name}")
    if "target_xyz" in args:
        goal = list(args["target_xyz"])
        goal[2] += args.get("z_offset_m", 0)
        angles = {}
        if "quat_xyzw" in args:
            from rua_harness.benches.pose import angles_of, rotation_of

            rotation = Rotation.from_quat(args["quat_xyzw"]).as_matrix()
            pitch, yaw, roll = angles_of(rotation)
            if not np.allclose(rotation_of(pitch, yaw, roll), rotation, atol=1e-6):
                raise Unsupported("controller cannot represent wrist rotation")
            angles.update(pitch=pitch, yaw=yaw, roll=roll)
        elif "yaw_rad" in args:
            angles.update(pitch=90, yaw=math.degrees(args["yaw_rad"]), roll=0)
        if cmd.name != "grasp" or math.dist(host.proprio["tcp"][:3, 3], goal) > .001:
            try:
                move = host.dispatch("goto", (goal,), angles)
            except Stop:
                if cmd.name in ("grasp", "place_on"):
                    raise Unsupported("goal reached before translated gripper command") from None
                raise
            if not move.ok:
                raise NoRetry("translated motion interrupted")
    if cmd.name in ("grasp", "release", "place_on"):
        opening = args.get("width_m", .08) / .08
        result = host.dispatch("gripper", (opening,), {})
        if result.holding != (cmd.name == "grasp"):
            raise Unsupported("translated grasp postcondition")


def bind_line(sim, text, snap, holding, index):
    action = parse_action_line(text)
    state = RobotState(0, _pose(sim), [0.]*6, 0., float(sim.finger_width()),
                       [0.]*6, is_holding_object=bool(holding))
    seg = PlanSegment(str(index), "physical", 1, index, action.name, action.tier, action.ref, action.args)
    seg.binding = LateBinder(scene_objects(snap), clock_ns=lambda: 0).bind(seg, state)
    return seg.to_action_command()


def physical_replay(server, ep):
    return _replay_commands(server, ep.trace, ep.lines, ep.snapshot_indices, bind_line)


def _replay_commands(server, trace, lines, indices, bind):
    from rua_harness.kernel.host import Stop

    host, digest = _reset(server, trace)
    if digest != trace["init_state_sha256"]:
        raise ValueError("initial state changed")
    holding = host.holding
    retained_at = {a["index"] for a in trace.get("adjustments", []) if a["kind"] == "bilateral_contact"}
    body = None
    for i, (text, index) in enumerate(zip(lines, indices, strict=True)):
        cmd = bind(server.sim, text, trace["snapshots"][index], holding, i)
        terminal = False
        try:
            _execute_line(host, cmd)
        except Stop:
            if not server.sim.success or i != len(lines)-1:
                return False
            terminal = True
        if i+1 < len(lines) or index in retained_at:
            # Contact corrections always use one action per RPC. Recheck the final
            # corrected move too, even if the environment stops on that move.
            end = indices[i+1] if i+1 < len(lines) else index+1
            expected = trace["snapshots"][end]["holding"]
            current = host.holding
            if retained_at:
                contact = pinched_body(server.sim)
                if index in retained_at:
                    if body is None or contact != body:
                        raise Unsupported("translated bilateral contact lost")
                    if retained(holding, current, server.sim.finger_width(), host.grip_goal, True):
                        current = True
                body = contact
            if current is None or current != expected:
                raise Unsupported("translated holding state diverged")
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
        return not ep_view.get("unresolved_grasps") and _geometry_passes(verify_reground_geometry(ep_view))
    from rua_harness.kernel.host import CallFailed

    def bind(sim, text, snap, holding, i):
        state = RobotState(0, _pose(sim), [0.]*6, 0., float(sim.finger_width()),
                           [0.]*6, is_holding_object=bool(holding))
        return bind_v25(ep_view, i, state)

    try:
        return _replay_commands(server, ep_view, ep_view["lines"], ep_view["snapshot_indices"], bind)
    except (BindingError, Unsupported, CallFailed):
        return False


class LadderRejected(Unsupported):
    """No v2.5 encoding passed verification."""


def resolve_ladder_v25(ep, cache_entry, *, server=None, seed=0):
    """Stop at the first passing encoding. Once physics fails, replay every retry."""
    replay = False
    for level in ("L0", "L1", "L2"):
        try:
            view = reground_episode_v25(ep, cache_entry, seed=seed, ladder_level=level)
        except BindingError:
            continue
        audit = view.get("geometry_audit") or verify_reground_geometry(view)
        if audit.get("unbound_indices") or view.get("unresolved_grasps") or not view["lines"]:
            continue
        replay = replay or (server is not None and audit["needs_physics_replay"])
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
        for ep, entry, seed in batch:
            try:
                verified.append(resolve_ladder_v25(ep, entry, server=server, seed=seed))
            except LadderRejected:
                continue
    finally:
        server.op_close()
    return verified


def run_parallel_ladder_v25(episodes, cache, *, workers=8, seed=0):
    """Group expensive resets by task, reuse one Server per batch, preserve input order."""
    episodes = list(episodes.values() if isinstance(episodes, dict) else episodes)
    cache = cache or {}
    accepted, pending = {}, {}
    for ep in episodes:
        eid = ep["episode_id"]
        entry = cache.get(eid)
        try:
            if workers <= 0:
                accepted[eid] = resolve_ladder_v25(ep, entry, seed=seed)
                continue
            view = reground_episode_v25(ep, entry, seed=seed)
        except (LadderRejected, BindingError):
            continue
        if view.get("unresolved_grasps"):
            continue
        if view["geometry_audit"]["needs_physics_replay"]:
            pending.setdefault(ep["task_id"], []).append((ep, entry, seed))
        elif view["lines"]:
            accepted[eid] = dict(view, v25_physics_verified=False)
    if pending:
        batches = [[] for _ in range(min(workers, len(pending)))]
        for group in sorted(pending.values(), key=len, reverse=True):
            min(batches, key=len).extend(group)
        if workers == 1:
            results = [_replay_batch(batches[0])]
        else:
            with multiprocessing.get_context("spawn").Pool(len(batches)) as pool:
                results = pool.map(_replay_batch, batches, chunksize=1)
        for batch in results:
            accepted.update((v["episode_id"], v) for v in batch)
    views = [accepted[e["episode_id"]] for e in episodes if e["episode_id"] in accepted]
    histogram = Counter(v["ladder_level"] for v in views)
    if len(views) < len(episodes):
        histogram["rejected"] = len(episodes)-len(views)
    return views, dict(histogram)


def run_one(episode, directory, *, relaxed_sim=False, repair=None, recover_missing=False):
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
            ep = transpile_episode(trace, verify_replay=True, preserve_waypoints=exact)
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
