"""Collect physically verified 3W press-and-return packs on the staged FR3 HAL.

Run with python -m async_rua.tools.collect_3w_press --episodes 45 --output press.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from async_rua.contracts import ActionCommand, SceneObject, make_id
from async_rua.contracts.types_v3 import PlanSegment
from async_rua.perception_daemon.affordance import compute_affordances
from async_rua.perception_daemon.spatial_graph import annotate_relations
from async_rua.tests.experimental_staged_3w.sam3_bimanual_seal import (
    WorkcellObjects, _seal_commands, locate_workcell_objects,
)
from async_rua.tests.experimental_staged_3w.staged_3w_hal import Experimental3WMultiArmHAL, NoResetArmView
from async_rua.tests.experimental_staged_3w.staged_3w_runner import (
    LOCAL_HARNESS_SRC, LOCAL_WORKCELL_DIR, RETURN, _prepare_workcell,
)
from async_rua.tools import dataset_output, scene_objects, write_row
from async_rua.tools.import_official import V26_SFT_DATASET, V27_SFT_DATASET

SAM3_URL = "http://127.0.0.1:18301"
PRESS_HOLD = "pick up the white cover, press it onto the fixture and keep holding it under pressure"
PRESS_INSTRUCTIONS = (
    PRESS_HOLD,
    "pick up the white cover and press it onto the fixture without releasing it",
    "grasp the white cover, press it onto the fixture and keep holding it down",
    "pick up the white cover and hold it against the fixture under pressure",
)
PICK = ["approach(o2.grip,dz=90,yaw=0)", 'grasp(o2.grip+(0,0,-3),mode="center",w=32)']
TRANSFER = ["lift(dz=140)", "carry(o1.top,dz=95)"]
INSERT = "insert(o1.top,depth=25,f=80)"
DONE = 'done("ok")'
RETURN_TRANSFER = ["lift(dz=120)", "carry(o1.top,dz=128)"]
PLACE = "place(o1.top,dz=1)"


class _TrialFailed(RuntimeError):
    """One motion failed. The next trial starts in a fresh workcell."""


class _CollectorHAL(Experimental3WMultiArmHAL):
    """At paused barriers the physics thread renders the exact observation used for SFT."""

    def _capture_frames_on_thread(self):
        if not any(ch.active for ch in self._channels.values()):
            super()._capture_frames_on_thread()


def _domain(seed):
    rng = np.random.default_rng(seed)
    return dict(cover_xy_m=rng.uniform(-.015, .015, 2).tolist(), yaw_deg=float(rng.uniform(-1.0, 1.0)),
                fixture_xy_m=rng.uniform(-.010, .010, 2).tolist(), left_xyz_m=rng.uniform(-.020, .020, 3).tolist())


def _phase1(hal, sam3_url):
    import expert
    import workcell

    d = hal._env.data
    # The coupled teacher uses the seal centreline and the support deck, not the cap.
    seal = d.flexvert_xpos
    fixture = d.site("fixture_center").xpos.copy()
    cover = d.site("cover_center").xpos.copy()
    offset, axes = hal._frame_transform("world", "left_base")
    geometry = WorkcellObjects(tuple(seal.mean(0)), tuple(np.ptp(seal, axis=0)), tuple(fixture),
                               workcell.DECK, tuple(cover), tuple(offset + axes @ cover))
    # Keep the unobstructed visual fixture and home anchors for the two later stages.
    detected = locate_workcell_objects(hal, sam3_url) if sam3_url else geometry
    # Use the expert's coupled release opening on the spring-loaded fixture.
    release = next(step["targets"]["left"]["grip"] for step in expert.trajectory()
                   if len(step["targets"]) == 2 and step["targets"]["left"]["xyz"][1] > 0
                   and step["targets"]["left"]["grip"] is not None)
    for name, pair in _seal_commands(hal, geometry):
        if name in ("settle", "seat"):
            for cmd in pair.values():
                # Slide the ring off the pads without catching the spring-loaded cap on withdrawal.
                cmd.args["target_xyz"][2] += .002
                if name == "seat":
                    cmd.args["grip"] = release
        group = hal.send_coupled_motion(pair, allow_close_approach=True)
        result = hal.wait_for_cmd(group.group_cmd_id, timeout_s=60)
        if result.status != "completed":
            raise _TrialFailed(f"Phase 1 {name} failed: {result.message}")
    hal.current_agentview()
    p = hal.progress
    if not (p["stage"] == "on_fixture" and p["on_fixture"] and p["released"]):
        return None
    return detected


def _randomize(hal, domain):
    import mujoco

    # Relocate the seated assembly as one rigid unit. Preserve flex deformation,
    # spring stroke, velocities, contacts and all previously earned milestones.
    with hal._lock:
        m, d = hal._env.model, hal._env.data
        cover = d.joint("cover_freejoint").qpos
        cover[:2] += domain["cover_xy_m"]
        a = np.deg2rad(domain["yaw_deg"])/2
        cover[3:] = (np.cos(a), 0, 0, np.sin(a))
        # The official predicate reads the randomized start pose from qpos0.
        m.joint("cover_freejoint").qpos0[:] = cover
        m.body("fixture").pos[:2] += domain["fixture_xy_m"]
        d.joint("seal_free").qpos[:2] += domain["fixture_xy_m"]
        mujoco.mj_forward(m, d)
        return hashlib.sha256(d.qpos.tobytes()+np.asarray(domain["left_xyz_m"]).tobytes()).hexdigest()


def _motion(view, cmd):
    name = cmd.name
    result = view.send_motion(cmd)
    if result.status == "accepted":
        result = view.wait_for_cmd(cmd.cmd_id, timeout_s=60)
    # The staged HAL soft-holds the instant the official pressed predicate fires.
    if result.status != "completed" and not (
            name == "compliant_insert" and result.status == "aborted" and view.parent._pressed_hold):
        raise _TrialFailed(f"{name} failed: {result.status} {result.message}")
    view.parent.current_agentview()


def _execute(view, snap, lines, *, binder=None):
    """Bind each turn in the measured object frame, including the in-hand XY offset."""
    from async_rua.scheduler.action_line_parser import parse_action_line
    from async_rua.scheduler.streaming_engine import LateBinder
    from async_rua.tools.reannotate_v2 import held_delta_xy

    objects = scene_objects(snap)
    if binder is None:
        binder = LateBinder(objects, place_frame="obj")
        # Stage 2B starts with the cover already held.
        binder.held_delta_xy = held_delta_xy(objects, snap["eef_pose"])
    else:
        binder.registry = objects
    for i, line in enumerate(lines):
        a = parse_action_line(line)
        seg = PlanSegment(make_id("teacher"), "teacher", view.min_epoch_id, i, a.name, a.tier, a.ref, a.args)
        state = view.get_state()
        seg.binding = binder.bind(seg, state)
        _motion(view, seg.to_action_command())
        if a.name == "grasp":
            # Match StreamingEngineV3._settle and preserve the offset through lift and carry.
            settled = view.get_state()
            if settled.is_holding_object:
                binder.held_delta_xy = held_delta_xy(objects, settled.eef_pose, seg.binding.target_id)
        elif a.name == "release" or (a.name == "place" and a.args.get("release", 1)):
            binder.held_delta_xy = None
    return binder


def _snapshot(view, anchor, *, home=False, initial_cover=None, prompt_profile="v26"):
    hal = view.parent
    state = view.get_state()
    offset, axes = hal._frame_transform("world", "left_base")
    center = offset + axes @ hal._env.data.site("cover_center").xpos
    if initial_cover is not None:
        center = initial_cover
    # The home anchor records the seated cover centre. The fixture anchor records its top.
    pos = (*anchor[:2], .012 if home else anchor[2]/2)
    size = (.044, .054, .024) if home else (.044, .068, anchor[2])
    step = hal.progress["steps"]
    conf = np.random.default_rng(step).integers(85, 97, size=2)
    target = SceneObject("target", "start spot" if home else "fixture", pos,
                         (0, 0, 0, 1), size, int(conf[0])/100, 0, "tracked")
    lid = SceneObject("cover", "white cover", tuple(center), (0, 0, 0, 1), (.046, .056, .024),
                      int(conf[1])/100, 0, "held" if state.is_holding_object else "tracked")
    scene = annotate_relations([
        compute_affordances(obj, f"o{i}", tcp_xyz=state.eef_pose[:3],
                            affordance_profile="v27" if prompt_profile == "v27" else "v26")
        for i, obj in enumerate((target, lid), 1)
    ])
    frames = {}
    for cam, frame in view.get_rgbd_frames().items():
        buf = io.BytesIO()
        Image.fromarray(frame.rgb).save(buf, "PNG")
        frames[cam] = buf.getvalue()
    return dict(objects=scene, frames=frames,
                camera_calibrations={cam: asdict(frame.calibration) for cam, frame in view.get_rgbd_frames().items()
                                     if getattr(frame, "calibration", None) is not None},
                holding=state.is_holding_object,
                gripper_width=state.gripper_width, eef_pose=state.eef_pose, step=step)


def _packs(metadata, press, back, instruction, *, prompt_profile: str = "v26", som_mode: str = "off"):
    from async_rua.tools.augment_async import _Pack
    from async_rua.tools.train_qlora_v3 import validate_pack

    if (metadata.get("seal_success") is not True or not press[-1]["holding"]
            or not back[0]["holding"] or back[-1]["holding"] is not False):
        return
    if instruction not in PRESS_INSTRUCTIONS:
        raise ValueError("stage2a requires an explicit press-hold instruction")

    def start(stage, snaps, task):
        ep = dict(metadata, task_id=stage, instruction=task, snapshots=snaps,
                  metadata={"allow_holding_done": stage == "stage2a"})
        return _Pack(ep, scene_objects(snaps[0]), v25=True,
                     prompt_profile=prompt_profile, som_mode=som_mode)

    def finish(pack, kind):
        row = pack.result(kind, 0)
        row.update(dataset=V27_SFT_DATASET if prompt_profile == "v27" else V26_SFT_DATASET,
                   complete=True, seal_success=metadata["seal_success"],
                   domain=metadata["domain"], press_force_n=metadata["press_force_n"],
                   groove_max_error_m=metadata["groove_max_error_m"], perception=metadata["perception"])
        validate_pack(row)
        return row

    for retry in (False, True):
        pack = start("stage2a", press, instruction)
        pack.turn(PICK, press[0], tier="S2")
        pack.turn(TRANSFER, press[1], tier="S2")
        if retry:
            # A low-force insertion stopped short. The pre-contact observation
            # remains valid after retraction. Only supervise the corrective suffix.
            active = pack.turn(["insert(o1.top,depth=5,f=6)"], press[2], tier="S2", defer=True)
            pack.flush(active, press[2], 2, 1, reason="force_limit_exceeded: 16.12N > 6.00N")
            pack.counterfactual_turn = len(pack.turns)
        pack.turn([INSERT], press[2], tier="S2", refresh=["o1", "o2"])
        pack.turn([DONE], press[3], tier="S2", refresh=["o2"])
        yield finish(pack, "insert_repress" if retry else "verified_path")
    pack = start("stage2b", back, RETURN)
    pack.turn(RETURN_TRANSFER, back[0], tier="S2")
    pack.turn([PLACE], back[1], tier="S2")
    pack.turn([DONE], back[2], tier="S2", refresh=["o2"])
    yield finish(pack, "verified_path")


def _episode(hal, seed, sam3_url, instruction, *, prompt_profile="v26", som_mode="off"):
    import workcell

    detected = _phase1(hal, sam3_url)
    if detected is None:
        return []
    domain = _domain(seed)
    initial = _randomize(hal, domain)
    view = NoResetArmView(hal, "left", frame="arm_base")
    view.reset()
    offset, axes = hal._frame_transform("world", "left_base")
    fixture = offset + axes @ np.array(detected.fixture_top_xyz)
    fixture[:2] += (axes @ [*domain["fixture_xy_m"], 0])[:2]
    fixture[2] = workcell.DECK
    home = np.array(detected.cover_home_left_base_xyz)
    home[:2] += (axes @ [*domain["cover_xy_m"], 0])[:2]
    home[2] = workcell.COVER_HEIGHT/2
    start = np.add(view.get_state().eef_pose[:3], domain["left_xyz_m"])
    _motion(view, ActionCommand(make_id("start"), view.min_epoch_id, "T1_BLENDABLE", "move_to",
                                dict(target_xyz=start.tolist())))
    if not hal.progress["on_fixture"]:
        return []
    hal.set_stage_goal_fn(lambda m: m["cover_held"] and m["cover_in_fixture"]
                          and m["seal_in_groove"] and m["press_force_n"] >= 5)
    press = [_snapshot(view, fixture, initial_cover=home, prompt_profile=prompt_profile)]
    binder = _execute(view, press[0], PICK)
    if not hal.progress["cover_held"]:
        return []
    press.append(_snapshot(view, fixture, prompt_profile=prompt_profile))
    _execute(view, press[1], TRANSFER, binder=binder)
    press.append(_snapshot(view, fixture, prompt_profile=prompt_profile))
    _execute(view, press[2], [INSERT], binder=binder)
    measured = hal.progress
    if not (hal._pressed_hold and measured["stage_idx"] >= 7 and view.get_state().is_holding_object):
        return []
    press.append(_snapshot(view, fixture, prompt_profile=prompt_profile))
    hal.set_stage_goal_fn(None)
    if not view.reset().is_holding_object:
        return []
    back = [_snapshot(view, home, home=True, prompt_profile=prompt_profile)]
    binder = _execute(view, back[0], RETURN_TRANSFER)
    if not hal.progress["retained"]:
        return []
    back.append(_snapshot(view, home, home=True, prompt_profile=prompt_profile))
    _execute(view, back[1], [PLACE], binder=binder)
    hal.advance_dwell_steps(10)
    hal.current_agentview()
    success = hal.is_seal_success()
    if not success or view.get_state().is_holding_object:
        return []
    back.append(_snapshot(view, home, home=True, prompt_profile=prompt_profile))
    metadata = dict(episode_id=f"3w/{seed}", suite="mujoco", seed=seed, source="mujoco_3w_press",
                    split="train", seal_success=success, init_state_sha256=initial, domain=domain, press_force_n=measured["press_force_n"],
                    groove_max_error_m=hal.progress["groove_max_error_m"], perception="sam3" if sam3_url else "geometry")
    return list(_packs(metadata, press, back, instruction, prompt_profile=prompt_profile, som_mode=som_mode))


def collect(episodes, output, *, seed=0, sam3_url=SAM3_URL, prompt_profile="v26", som_mode="off"):
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    local = LOCAL_HARNESS_SRC / "rua_harness/real/franka/workcell_proxy.py"
    wc, harness = _prepare_workcell(LOCAL_WORKCELL_DIR, LOCAL_HARNESS_SRC if local.exists() else None)
    successes = packs = 0
    with dataset_output(output) as stream:
        for i in range(episodes):
            hal = _CollectorHAL(workcell_dir=wc, harness_src=harness, coordinate_frame="world",
                                clock_mode="eval_pause_idle", render_size=(1280, 720) if sam3_url else (512, 384),
                                min_inter_arm_dist_m=.025, close_approach_dist_m=.025, max_steps=3000)
            try:
                hal.start()
                try:
                    episode_args = (dict(prompt_profile=prompt_profile, som_mode=som_mode)
                                    if prompt_profile != "v26" or som_mode != "off" else {})
                    rows = _episode(hal, seed+i, sam3_url,
                                    PRESS_INSTRUCTIONS[successes % len(PRESS_INSTRUCTIONS)], **episode_args)
                except _TrialFailed as exc:
                    print(f"episode={seed+i} discarded: {exc}", file=sys.stderr)
                    continue
                for row in rows:
                    write_row(stream, row)
                successes += bool(rows)
                packs += len(rows)
                print(f"episode={seed+i} stage={hal.progress['stage']} packs={len(rows)}", file=sys.stderr)
            finally:
                hal.stop()
        if not successes:
            raise RuntimeError("no measured seal_success, no dataset published")
    return dict(episodes=episodes, successes=successes, packs=packs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=45)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sam3-url", default=SAM3_URL)
    parser.add_argument("--no-sam3", action="store_true")
    parser.add_argument("--prompt-profile", choices=("v26", "v27"), default="v26")
    parser.add_argument("--som-mode", choices=("off", "id_pill"), default="off")
    args = parser.parse_args(argv)
    print(json.dumps(collect(args.episodes, args.output, seed=args.seed,
                             sam3_url=None if args.no_sam3 else args.sam3_url,
                             prompt_profile=args.prompt_profile, som_mode=args.som_mode)))


if __name__ == "__main__":
    main()
