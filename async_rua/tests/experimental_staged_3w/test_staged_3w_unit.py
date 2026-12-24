"""Offline regression tests using the real controller, registry and camera math."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from async_rua.contracts import ActionCommand, CameraCalibration, RGBDFrame
from async_rua.contracts.mocks import MockMultiArmHAL
from async_rua.perception_daemon import FusedObservation3D, PerceptionDaemon
from async_rua.perception_daemon.affordance import enrich_scene

from . import Experimental3WMultiArmHAL, NoResetArmView, WorkcellObjects, sam3_bimanual_seal
from .staged_3w_runner import START_ID, inject_start_spot


@pytest.fixture
def hal(monkeypatch):
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(mj_forward=lambda *_: None))
    metrics = dict(stage="reset", cover_held=False, seal_in_groove=False, cover_in_fixture=False)
    task = SimpleNamespace(
        STAGES=(
            "reset",
            "right_grasp",
            "both_grasp",
            "stretched",
            "on_fixture",
            "cover_lifted",
            "aligned",
            "pressed",
            "retained",
            "returned",
        ),
        update_progress=Mock(return_value=metrics),
        seal_success=Mock(return_value=False),
    )
    monkeypatch.setitem(sys.modules, "task_3w_seal", task)
    controller = Experimental3WMultiArmHAL()
    controller._adapter = SimpleNamespace(base={"left": (np.zeros(3), np.eye(3))})
    data = SimpleNamespace(qpos=np.zeros(22), ctrl=np.zeros(16), contact=[])
    data.site = lambda name: SimpleNamespace(xpos=np.array([0.08 if name.startswith("right") else 0, 0, 0]))
    controller._env = SimpleNamespace(
        data=data,
        model=SimpleNamespace(geom_bodyid=[1, 2]),
        physics_step=lambda _: None,
        solve=Mock(side_effect=lambda arm, pose, seed: seed),
        _grip_ctrl=float,
    )
    controller._measured_tip = lambda arm, frame=None: (np.array([0.30, 0.0, 0.25]), np.eye(3))
    controller._gripper_width_m = lambda ch: 0.02
    controller._pad_loads_fn = lambda *_: (1, 1)
    controller._reset_channels_locked()
    return controller


def move(**args):
    return ActionCommand("left_move", 1, "T1_BLENDABLE", "move_to", dict(target_xyz=[0.327, 0.0, 0.25], **args))


def test_slerp_and_partial_grip_follow_shared_trajectory_clock(hal):
    quat = Rotation.from_euler("y", 117, degrees=True).as_quat()
    cmd = move(grip=0.28, grip_steps=3, settle_steps=2, quat_xyzw=quat)
    assert hal.send_motion(cmd).status == "accepted"
    channel = hal._channels["left"]
    plan = channel.active
    assert plan.seg_total_steps == 4
    np.testing.assert_allclose(plan.start_rot, np.eye(3))
    for i in range(1, 5):
        assert channel.grip_goal == 1.0
        hal._step_control_locked(1)
        t = i / 4
        angle = 117 * (10 * t**3 - 15 * t**4 + 6 * t**5)
        pose = hal._env.solve.call_args.args[1]
        np.testing.assert_allclose(pose[:3, :3], Rotation.from_euler("y", angle, degrees=True).as_matrix(), atol=1e-12)
    assert channel.grip_goal == 0.28
    for _ in range(5):
        assert channel.active is plan
        hal._step_control_locked(1)
    assert hal._env.data.ctrl[channel.grip_ctrl] == 0.28
    assert hal.wait_for_cmd(cmd.cmd_id, timeout_s=0).status == "completed"
    assert hal._task.update_progress.call_count == 10  # including initialization


def test_servo_retarget_continues_from_measured_rotation(hal):
    cmd = move(pitch_deg=90.0)
    hal.send_motion(cmd)
    for _ in range(2):
        hal._step_control_locked(1)
    halfway = Rotation.from_euler("y", 45, degrees=True).as_matrix()
    hal._measured_tip = lambda arm: (np.array([0.314, 0.0, 0.25]), halfway)
    assert hal.retarget_arm("left", cmd.cmd_id, [0.341, 0, 0.25])
    hal._step_control_locked(1)
    pose = hal._env.solve.call_args.args[1]
    angle = np.rad2deg(Rotation.from_matrix(pose[:3, :3]).magnitude())
    assert 45 < angle < 90


@pytest.mark.parametrize(
    "args", [{"grip": -0.1}, {"grip": 1.1}, {"grip": np.nan}, {"grip": 0.0, "grip_steps": -1}, {"settle_steps": 1.5}]
)
def test_bad_move_parameters_do_not_start_motion(hal, args):
    with pytest.raises(ValueError):
        hal.send_motion(move(**args))
    assert hal.get_state().in_flight_cmd is None


def test_press_holds_before_place_can_open_and_survives_view_reset(hal):
    ch = hal._channels["left"]
    ch.grip_goal = 0.0
    hal.soft_hold_arm = Mock(wraps=hal.soft_hold_arm)
    hal.set_stage_goal_fn(lambda m: m["cover_in_fixture"] and m["seal_in_groove"] and m["cover_held"])
    cmd = ActionCommand("press", 1, "T2_BARRIER", "place_on", {"target_xyz": [0.30, 0, 0.24], "release": True})
    hal.send_motion(cmd)
    hal._step_control_locked(1)
    assert not hal.check_goal()[0]
    hal._task.update_progress.return_value.update(
        stage="pressed", cover_held=True, cover_in_fixture=True, seal_in_groove=True
    )
    hal._step_control_locked(1)  # exactly the tick on which place_on schedules release
    hal.soft_hold_arm.assert_called_once_with("left", "stage_goal_reached")
    assert hal.check_goal()[0] and hal.progress["stage_idx"] == 7
    assert list(hal.stage_steps) == list(hal._task.STAGES[:8])
    assert ch.motion_mode == "soft_hold" and ch.grip_goal == 0.0
    release = ActionCommand("late", 1, "T2_BARRIER", "release")
    assert hal.send_motion(release).status == "rejected_barrier"
    hal.set_stage_goal_fn(None)
    assert not hal.check_goal()[0]
    hal._task.seal_success.return_value = True
    assert hal.check_goal()[0]
    assert NoResetArmView(hal, "left").reset().is_holding_object
    assert ch.motion_mode == "idle" and ch.grip_goal == 0.0


def test_collision_guard_uses_pinch_and_actual_body_contacts(hal):
    hal._channels["left"].arm_bodies = {1}
    hal._channels["right"].arm_bodies = {2}
    contacts = hal._env.data.contact
    contacts.extend([SimpleNamespace(efc_address=0, geom=(-1, 0)), SimpleNamespace(efc_address=-1, geom=(0, 1))])
    # The mocked fingertip positions coincide.
    assert hal._inter_arm_distance() == pytest.approx(0.08)
    contacts.append(SimpleNamespace(efc_address=0, geom=(1, 0)))
    assert hal._inter_arm_distance() == 0.0


@pytest.mark.parametrize("steps", [3, 8, 10])
def test_dwell_steps_advance_paused_clock_exactly(hal, steps):
    wait = hal.wait_for_cmd

    def drive(cmd_id, timeout_s):
        for _ in range(steps):
            assert hal._channels["left"].active.phase == "wait"
            hal._step_control_locked(1)
        return wait(cmd_id, timeout_s=0)

    hal.wait_for_cmd = drive
    hal.advance_dwell_steps(steps)
    assert hal.progress["steps"] == steps


def test_no_reset_forwards_arm_base_calls_and_keeps_parent_alive():
    parent = MockMultiArmHAL()
    parent.reset = Mock(side_effect=AssertionError("Unexpected physics reset"))
    parent.get_arm_state_in_frame = Mock(return_value=parent.get_state())
    parent.get_rgbd_frames_for_arm = Mock(return_value=parent.get_rgbd_frames())
    parent.send_arm_motion_in_frame = Mock(return_value="sent")
    parent.get_arm_guard_overrides = Mock(return_value={"l3_force_limit_n": 250, "default_l2_force_limit_n": 80})
    parent.bump_min_epoch(6)
    view = NoResetArmView(parent, "left", frame="arm_base", guard_overrides_override={"default_l2_force_limit_n": 100})
    view.start()
    assert view.reset() is parent.get_arm_state_in_frame.return_value
    parent.get_arm_state_in_frame.assert_called_once_with("left", frame="arm_base")
    assert view.min_epoch_id == 1
    cmd = move()
    assert view.send_motion(cmd) == "sent"
    parent.send_arm_motion_in_frame.assert_called_once_with("left", cmd, frame="arm_base")
    assert set(view.get_rgbd_frames()) == {"agentview", "wrist"}
    parent.get_rgbd_frames_for_arm.assert_called_once_with("left", frame="arm_base")
    assert view.guard_overrides == {"l3_force_limit_n": 250, "default_l2_force_limit_n": 100}
    view.stop()
    assert parent.running
    parent.reset.assert_not_called()


def test_sam3_localizes_from_one_agentview_and_remembers_home(monkeypatch):
    ext = np.eye(4)
    ext[2, 3] = 1.0
    cal = CameraCalibration("agentview", 720, 720, 1000, 1000, 360, 360, ext.tolist())
    depth = np.zeros((720, 720))
    frame = RGBDFrame("agentview", 1, np.zeros((720, 720, 3), dtype=np.uint8), depth, b"", cal)
    detections = []
    for label, u, v, d in [
        ("small green object", 100, 100, 1.0),
        ("grey box", 360, 360, 0.9),
        ("white box", 600, 210, 0.96),
    ]:
        mask = np.zeros_like(depth, dtype=bool)
        mask[v - 10 : v + 11, u - 20 : u + 21] = True
        depth[mask] = d
        if label != "small green object":
            # Offset side wall must not bias top-band XY.
            side = np.s_[v - 10 : v + 11, u + 21 : u + 41]
            mask[side] = True
            depth[side] = d + 0.024
        detections.append(SimpleNamespace(label=label, mask=mask, score=0.95))
    segmenter = Mock()
    segmenter.segment.return_value = detections
    constructor = Mock(return_value=nullcontext(segmenter))
    monkeypatch.setattr(sam3_bimanual_seal, "Sam3Segmenter", constructor)
    offset = np.array([0.3, -0.2, 0.05])
    axes = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    hal = SimpleNamespace(
        coordinate_frame="world",
        get_rgbd_frames=Mock(return_value={"agentview": frame}),
        _frame_transform=Mock(return_value=(offset, axes)),
    )
    obj = sam3_bimanual_seal.locate_workcell_objects(hal, "mock-url")
    constructor.assert_called_once_with(url="mock-url", prompt_fallback=False, min_score=0.22)
    segmenter.segment.assert_called_once_with(frame, expected_labels=[d.label for d in detections])
    hal.get_rgbd_frames.assert_called_once_with()
    hal._frame_transform.assert_called_once_with("world", "left_base")
    assert obj.seal_xyz == pytest.approx((-0.26, 0.26, 0.0))
    assert obj.seal_span == pytest.approx((0.036, 0.018, 0.0))
    assert obj.fixture_top_xyz == pytest.approx((0, 0, 0.1))
    assert obj.fixture_top_z == pytest.approx(0.1)
    assert obj.cover_world_xyz == pytest.approx((0.2304, 0.144, 0.028))
    assert obj.cover_home_left_base_xyz == pytest.approx(offset + axes @ obj.cover_world_xyz)
    detections.pop()
    with pytest.raises(RuntimeError, match="white box"):
        sam3_bimanual_seal.locate_workcell_objects(hal, "mock-url")


def test_coupled_barriers_use_sam3_contacts_then_park():
    hal = MockMultiArmHAL(min_inter_arm_dist_m=0.025, close_approach_dist_m=0.025)
    axes = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    hal._frame_transform = lambda src, dst: (np.zeros(3), axes)
    hal.send_coupled_motion = Mock(wraps=hal.send_coupled_motion)
    hal.progress = dict(stage="on_fixture", on_fixture=True, released=True, left_grasp=False, right_grasp=False)
    objects = WorkcellObjects((0.18, -0.12, 0), (0.042, 0.06, 0.002), (0.44, 0.07, 0.05), 0.05, (0, 0, 0), (0, 0, 0))
    result = sam3_bimanual_seal.run_stage1_to_4_seal_on_fixture(hal, objects)
    assert result["success"]
    trace = result["trace"]
    assert [row["name"] for row in trace] == [
        "pre", "over", "desc", "lift", "str", "carry", "hook", "drape", "settle", "seat", "up", "pull", "park"
    ]
    assert all(call.kwargs["allow_close_approach"] for call in hal.send_coupled_motion.call_args_list)
    for arm, sign, pitch in (("left", -1, 117), ("right", 1, 63)):
        targets = [row["targets"][arm] for row in trace]
        assert [t.get("grip") for t in targets] == [
            0.28, None, 0, None, None, None, None, None, None, 0.28, None, None, 1
        ]
        rot = axes @ Rotation.from_euler("y", pitch, degrees=True).as_matrix()
        np.testing.assert_allclose(Rotation.from_quat(targets[2]["quat_xyzw"]).as_matrix(), rot, atol=1e-12)
        assert targets[2]["target_xyz"] == pytest.approx([0.18 + sign * 0.022, -0.12, 0.002] - 0.0125 * rot[:, 0])
        rot_seat = Rotation.from_euler("x", 2.0, degrees=True).as_matrix() @ rot
        np.testing.assert_allclose(Rotation.from_quat(targets[9]["quat_xyzw"]).as_matrix(), rot_seat, atol=1e-12)
        assert targets[9]["target_xyz"] == pytest.approx([0.44 + sign * 0.0305, 0.072, 0.0495] - 0.0125 * rot_seat[:, 0])
    assert trace[-1]["targets"]["left"]["target_xyz"] == [0.02, 0.22, 0.35]
    assert trace[-1]["targets"]["right"]["target_xyz"] == [0.82, 0.24, 0.40]


def test_start_spot_is_static_through_occlusion_and_conflicting_probes():
    home = (0.32, -0.16, 0.012)
    daemon = PerceptionDaemon(MockMultiArmHAL())
    try:
        inject_start_spot(daemon, home)
        registry = daemon.registry
        anchor = registry.get_object(START_ID)
        assert anchor.label == "start spot" and anchor.pos_xyz == home
        assert anchor.bbox_xyz == (0.044, 0.054, 0.024)
        conflict = FusedObservation3D(
            "start spot", (0.4, 0.1, 0.05), (0, 0, 0, 1), (0.1, 0.1, 0.1), 0.99, (1, 1, 1), 40
        )
        registry.update([], 40_000_000_000)
        registry.update([conflict, replace(conflict, label="box")], 41_000_000_000)
        registry.upsert_observations([replace(conflict, label="start_spot")], 42_000_000_000)
        objects, _ = daemon.get_scene_objects()
        assert len(objects) == 2
        scene = enrich_scene(objects, ids={START_ID: "o1"})
        spot = next(o for o in scene if o.short_id == "o1")
        assert spot.status == "tracked" and spot.age_ms == 0 and spot.last_seen_ns == 0
        assert spot.anchors["center"] == home
        assert spot.anchors["top"] == pytest.approx((home[0], home[1], home[2] + 0.012))
    finally:
        daemon.close()
