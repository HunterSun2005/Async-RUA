"""Collect executed offline teacher trajectories. Run with python -m async_rua.tools.collect_teacher."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from PIL import Image

from async_rua.contracts.types import ActionCommand, SceneObject
from async_rua.perception_daemon.affordance import enrich_scene
from async_rua.perception_daemon.geometry_3d import project_world_points
from async_rua.perception_daemon.spatial_graph import annotate_relations
from async_rua.tools import EVAL_SUITES, TRAIN_SUITES, read_jsonl, write_row


def check_suite(suite, allow_eval_suite=False):
    if suite in EVAL_SUITES and not allow_eval_suite:
        raise ValueError(f"held-out suite {suite} requires --allow-eval-suite for smoke tests")
    if suite not in TRAIN_SUITES | EVAL_SUITES:
        raise ValueError(f"unknown suite {suite}")


def _episode(suite, task, seed, digest, directory):
    return dict(episode_id=f"{suite}-{task.task_id}-{seed}-{digest[:12]}", suite=suite,
                task_id=task.task_id, seed=seed, init_state_sha256=digest,
                instruction=task.instruction, success=False, steps=0, rpcs=[], snapshots=[],
                split="eval" if suite in EVAL_SUITES else "train",
                source="mujoco_scripted" if suite == "mujoco" else "libero_mode_a",
                frame_dir=str((directory / digest).resolve()))


def _snapshot(trace, hal, objects, ids):
    state = hal.get_state()
    scene = annotate_relations(enrich_scene(objects, ids=ids, tcp_xyz=state.eef_pose[:3]))
    snap = dict(rpc_index=len(trace["rpcs"]), eef_pose=state.eef_pose,
                holding=state.is_holding_object, gripper_width=state.gripper_width,
                objects=[asdict(o) for o in scene],
                affordance={o.short_id: o.anchors for o in scene},
                spatial_graph={o.short_id: o.relations for o in scene},
                frames={}, frame_seqs={}, pixels={}, camera_calibrations={})
    directory = Path(trace["frame_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    for cam, frame in hal.get_rgbd_frames().items():
        if getattr(frame, "calibration", None) is not None:
            snap["camera_calibrations"][cam] = asdict(frame.calibration)
        path = directory / f"{len(trace['snapshots']):04d}-{cam}.jpg"
        Image.fromarray(frame.rgb).resize((384, 384), Image.Resampling.LANCZOS).save(path, quality=82)
        snap["frames"][cam] = str(path)
        snap["frame_seqs"][cam] = int(frame.frame_seq)
        # Pixel references use native frame coordinates, including after JPEG resizing.
        h, w = frame.depth.shape
        pixels = {}
        for obj in scene:
            uv, depth = project_world_points(np.asarray([obj.pos_xyz]), frame.calibration)
            u, v = map(round, uv[0])
            if (0 <= u < w and 0 <= v < h and depth[0] > 0 and
                    abs(frame.depth[v, u] - depth[0]) < max(obj.bbox_xyz)):
                pixels[obj.short_id] = [u, v]
        snap["pixels"][cam] = pixels
    trace["snapshots"].append(snap)


def _script(task):
    objects = {o["name"]: o for o in task.objects}
    for goal in task.goal.get("subgoals", [task.goal]):
        obj = objects[goal.get("object", goal.get("top_object"))]
        zone = objects[goal.get("zone", goal.get("bottom_object"))]
        x, y, z = obj["pos"]
        a, b, c = zone["pos"]
        height = c + zone["size_xyz"][2] / 2 + obj["size_xyz"][2] / 2 + .006
        yield "goto", {"xyz": [x, y, z + .100]}
        yield "goto", {"xyz": [x, y, z]}
        yield "gripper", {"opening": "close"}
        yield "goto", {"by": [0, 0, .160]}
        yield "goto", {"xyz": [a, b, height + .135]}
        yield "goto", {"xyz": [a, b, height]}
        yield "gripper", {"opening": "open"}


def _mujoco(task_id, seed, directory, seen):
    from async_rua.sim_wallclock import MuJoCoWallClockHAL, get_task_by_id

    task = get_task_by_id(task_id, seed)
    # Hash the physical layout, deliberately excluding seed, task id and labels.
    layout = [{k: obj.get(k) for k in ("shape", "pos", "size_xyz", "mass", "rgba")}
              for obj in task.objects]
    digest = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
    if digest in seen:
        return None
    trace = _episode("mujoco", task, seed, digest, directory)
    hal = MuJoCoWallClockHAL(task, use_standard_trapezoid=True)
    ids = {}
    renderers = hal._create_renderers()

    def capture():
        hal._render_all_cameras(renderers)
        scene = []
        for obj in task.objects:
            body = hal._data.body(hal._object_body_ids[obj["name"]])
            scene.append(SceneObject(obj["name"], obj["label"], tuple(map(float, body.xpos)),
                                     tuple(map(float, np.roll(body.xquat, -1))),
                                     tuple(obj["size_xyz"]), 1., 0,
                                     "held" if hal._held_object_name == obj["name"] else "tracked"))
        _snapshot(trace, hal, scene, ids)

    def advance(n):
        # Single owner, no wall-clock thread. Use exactly the HAL's physics/controller tick.
        with hal._lock:
            for _ in range(n):
                hal._step_physics_locked()
                hal._sim_step_count += 1

    try:
        advance(20)
        capture()
        for i, (name, args) in enumerate(_script(task)):
            if name == "goto":
                xyz = args.get("xyz")
                if xyz is None:
                    xyz = [x + d for x, d in zip(hal.get_state().eef_pose, args["by"])]
                cmd = ActionCommand(str(i), 1, "T1_BLENDABLE", "move_to", {"target_xyz": xyz})
            else:
                close = args["opening"] == "close"
                cmd = ActionCommand(str(i), 1, "T2_BARRIER", "grasp" if close else "release",
                                    {"width_m": 0. if close else .08})
            result = hal.send_motion(cmd)
            for _ in range(3000):
                if cmd.cmd_id in hal._cmd_results:
                    result = hal.wait_for_cmd(cmd.cmd_id, timeout_s=0)
                    break
                advance(1)
            advance(40)
            trace["rpcs"].append(dict(name=name, args=args, status=result.status,
                                      holding=hal.get_state().is_holding_object))
            capture()
            if result.status != "completed":
                break
        trace.update(success=bool(hal.check_goal()[0]), steps=hal.sim_step_count)
        return trace
    finally:
        hal._close_renderers(renderers)


def _goto_args(cmd, pos, kw):
    # The single-arm proxy always passes (xyz,), including (None,) for relative
    # motion. Only a TCP-relative displacement may be mined as a lift.
    args = {"xyz": cmd.args["target_xyz"]}
    origin = pos[0] if pos else kw.get("xyz")
    if origin is None and kw.get("by") is not None:
        args["by"] = list(map(float, kw["by"]))
    if kw.get("yaw") is not None:
        args["yaw"] = float(kw["yaw"])
    return args


def _libero(suite, task_id, seed, directory, seen, server):
    from async_rua.runner import AsyncRUARunner, RunnerConfig
    from async_rua.scheduler.kernel_bridge import AsyncRobotDispatch, _parse_point
    from rua_harness.benches.libero import protocol

    # Leave space for the next tool result and images on the 28k teacher server.
    server.setdefault("mode_a_history_token_limit", 22528)
    cfg = RunnerConfig(mode="async_m1", llm_backend="vllm", hal_backend="libero",
                       libero_clock_mode="eval_pause_idle", libero_suite=suite,
                       libero_task_id=int(task_id), perception_backend="sam3", seed=seed,
                       enable_lookahead=False, mode_a_seed_timeout_s=3.0,
                       mode_a_compact_on_overflow=True, **server)
    with ExitStack() as stack:
        # The harness only publishes limits for evaluation suites. Restore the
        # training-only horizon when the serial collector closes this episode.
        if suite == "libero_90" and suite not in protocol.OFFICIAL_STEPS:
            stack.enter_context(patch.dict(protocol.OFFICIAL_STEPS, {suite: 400}))
        runner = stack.enter_context(AsyncRUARunner(cfg))
        sim = runner.hal._sim
        initial = sim.init_states[sim.facts["init_state"]]
        digest = hashlib.sha256(np.asarray(initial, dtype="<f8").tobytes()).hexdigest()
        if digest in seen:
            return None
        task = runner._default_libero_task_spec()
        trace = _episode(suite, task, seed, digest, directory)
        ids = {}

        class TraceDispatch(AsyncRobotDispatch):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.capture()

            def capture(self):
                objects, _ = self.perception.get_scene_objects()
                _snapshot(trace, self.hal, objects, ids)

            def dispatch(self, name, args, kwargs):
                self.call = (name, args, kwargs)
                result = super().dispatch(name, args, kwargs)
                if name in ("measure", "find", "look", "to_world", "to_pixel", "things",
                            "state", "pose", "task", "camera", "image", "depth"):
                    payload = {}
                    if name == "measure":
                        payload["xyz"] = _parse_point(result).tolist()
                    trace["rpcs"].append(dict(name=name, args=payload, status="completed"))
                    if name == "measure":
                        self.capture()
                return result

            def _dispatch_and_wait(self, cmd, **kwargs):
                # This also captures gripper calls nested in goto and moves nested in home.
                name, pos, kw = self.call
                count = self._cell_commands_dispatched
                status = "interrupted"
                try:
                    result, elapsed = super()._dispatch_and_wait(cmd, **kwargs)
                    status = result.status
                    return result, elapsed
                finally:
                    if self._cell_commands_dispatched > count:
                        if cmd.name in ("grasp", "release"):
                            name, args = "gripper", {"opening": "close" if cmd.name == "grasp" else "open",
                                                     "width_m": cmd.args["width_m"]}
                        elif cmd.name == "wait":
                            name, args = "wait", {"ms": round(1000 * cmd.args["duration_s"])}
                        elif name == "arc":
                            args = dict(center=_parse_point(pos[0] if pos else kw["center"]).tolist(),
                                        deg=float(pos[1] if len(pos) > 1 else kw["angle"]),
                                        axis=np.asarray(kw.get("axis", [0, 0, 1])).tolist())
                        else:
                            name, args = "goto", _goto_args(cmd, pos, kw)
                        if self._cell_goal_reached:
                            status = "completed"
                        trace["rpcs"].append(dict(name=name, args=args, status=status,
                                                  holding=self.hal.get_state().is_holding_object))
                        self.capture()

        cfg.mode_a_dispatch_cls = TraceDispatch
        result = runner.run_task(task)
        trace.update(success=bool(result.success), steps=int(sim.steps), clock_mode=cfg.libero_clock_mode,
                     force_sustain_clock="simulation" if cfg.libero_sim_force_time else "monotonic")
        if cfg.libero_move_bounds:
            trace["libero_move_bounds"] = runner.hal.move_bounds
        return trace


def collect_teacher(output, *, backend="mujoco", suite=None, task_id=None, seeds=(0,),
                    allow_eval_suite=False, **server):
    """Append unique trajectories, including diagnostic failures, and return the number added."""
    suite = suite or ("mujoco" if backend == "mujoco" else "libero_90")
    check_suite(suite, allow_eval_suite)
    if backend not in ("mujoco", "libero") or (suite == "mujoco") != (backend == "mujoco"):
        raise ValueError("backend/suite mismatch")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    directory = path.with_suffix(".frames")
    seen = {row["init_state_sha256"] for row in read_jsonl(path)} if path.exists() else set()
    count = 0
    with path.open("a", encoding="utf-8") as stream:
        for seed in seeds:
            if backend == "mujoco":
                trace = _mujoco(task_id or "pick_red_cube_to_blue_zone", seed, directory, seen)
            else:
                trace = _libero(suite, task_id or 0, seed, directory, seen, server)
            if trace is not None:
                write_row(stream, trace)
                stream.flush()
                seen.add(trace["init_state_sha256"])
                count += 1
    return count


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--backend", choices=["mujoco", "libero"], default="mujoco")
    p.add_argument("--suite")
    p.add_argument("--task-id")
    p.add_argument("--allow-eval-suite", action="store_true")
    p.add_argument("--libero-sim-force-time", action="store_true",
                   help="Use elapsed LIBERO physics time for force sustain checks while paused")
    p.add_argument("--libero-move-bounds", action="store_true",
                   help="Validate move_to targets against the paused LIBERO workspace")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=1)
    for key in ("vllm-url", "vllm-model", "sam3-url"):
        p.add_argument("--" + key, default=argparse.SUPPRESS)
    args = vars(p.parse_args(argv))
    seed = args.pop("seed")
    args["seeds"] = range(seed, seed + args.pop("episodes"))
    print(json.dumps({"added": collect_teacher(**args)}))


if __name__ == "__main__":
    main()
