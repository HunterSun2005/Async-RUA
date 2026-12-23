"""Dual-arm behavior without a workcell checkout, GPU, or live renderer."""

from __future__ import annotations

import json
import math
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from async_rua.contracts import (
    ActionCommand,
    CoupledMotionResult,
    MultiArmHAL,
    MultiArmState,
    RobotHAL,
)
from async_rua.contracts.mocks import MockMultiArmHAL
from async_rua.flush_guard.epoch_guard_v3 import EpochFlushGuardV3
from async_rua.sim_wallclock import Fr3WorkcellWallClockHAL, MultiArmView, SwitchingArmView
from async_rua.sim_wallclock.fr3_workcell_adapter import FINGERTIP_OFFSET_M


def move(cmd_id, x, epoch=1, **kwargs):
    return ActionCommand(cmd_id, epoch, "T1_BLENDABLE", "move_to", {"target_xyz": [x, 0.0, 0.3], **kwargs})


def pair(left=-0.08, right=0.16):
    return {"left": move("l", left), "right": move("r", right)}


def test_contracts_and_default_arm():
    hal = MockMultiArmHAL(initial_positions={"right": [0.4, 0.1, 0.25]})
    assert isinstance(hal, MultiArmHAL) and isinstance(hal, RobotHAL)
    assert hal.arm_ids == ("left", "right") and hal.default_arm_id == "left"
    assert hal.get_state().eef_pose[:3] == [-0.2, 0.0, 0.3]
    assert hal.get_arm_state("right").eef_pose[:3] == [0.4, 0.1, 0.25]
    assert hal.send_motion(move("explicit", 0.3, arm="right")).status == "accepted"
    assert hal.get_state().in_flight_cmd is None
    assert hal.wait_for_cmd("explicit").actual_eef_pose[:3] == pytest.approx([0.3, 0, 0.3])
    dispatch = hal.send_coupled_motion(pair(), group_cmd_id="both")
    assert isinstance(dispatch, CoupledMotionResult)
    result = json.loads(json.dumps(dispatch.to_dict()))
    assert result["arm_ids"] == ["left", "right"]
    assert result["epoch_ids"] == {"left": 1, "right": 1}
    assert result["arm_results"]["right"]["cmd_id"] == "r"
    state = hal.get_multi_arm_state()
    assert isinstance(state, MultiArmState)
    snapshot = json.loads(json.dumps(state.to_dict()))
    assert snapshot["coupled_cmd_id"] == "both"
    assert snapshot["arms"]["left"]["in_flight_cmd"]["cmd_id"] == "l"
    state.arms["left"].eef_pose[0] = 999
    assert hal.get_state().eef_pose[0] == -0.2


def test_view_lifecycle_cameras_switching_and_optional_hooks():
    hal = MockMultiArmHAL()
    with pytest.raises(KeyError):
        hal.arm_view("middle")
    fixed = hal.arm_view("right")
    switching = SwitchingArmView(hal, "left", owns_parent=True)
    assert isinstance(fixed, RobotHAL) and isinstance(switching, RobotHAL)
    fixed.start()
    fixed.start()
    assert hal.running and fixed.reset().eef_pose[0] == 0.2
    fixed.close()
    assert hal.running
    switching.start()
    all_frames = hal.get_rgbd_frames()
    assert set(all_frames) == {"agentview", "wrist", "left_wrist", "right_wrist"}
    assert all_frames["wrist"].rgb is all_frames["left_wrist"].rgb
    assert switching.get_rgbd_frames()["wrist"].rgb[0, 0, 0] == 1
    switching.set_active_arm("right")
    with pytest.raises(KeyError):
        switching.set_active_arm("unknown")
    assert switching.active_arm_id == "right"
    frames = switching.get_rgbd_frames()
    assert set(frames) == {"agentview", "wrist"}
    assert frames["wrist"].cam_name == frames["wrist"].calibration.name == "wrist"
    assert frames["wrist"].rgb[0, 0, 0] == 2
    assert switching.bump_min_epoch(4) == fixed.min_epoch_id == 4
    assert hal.min_epoch_id == 1
    assert switching.send_motion(move("stale", 0.3)).status == "rejected_stale_epoch"
    switching.reset_min_epoch()
    assert switching.send_motion(move("r", 0.35, arm="left")).status == "accepted"
    assert not hal.retarget("r", [0.34, 0, 0.3])
    assert fixed.retarget("r", [0.34, 0, 0.3])
    switching.set_active_arm("left")
    assert switching.wait_for_cmd("r").status == "completed"
    assert fixed.get_state().eef_pose[0] == pytest.approx(0.34)
    assert switching.get_state().eef_pose[0] == -0.2
    assert switching.check_goal() == hal.check_goal()
    switching.stop()
    switching.close()
    assert not hal.running

    # A minimal parent can supply raw camera names and omit optional arm hooks.
    parent = SimpleNamespace(
        arm_ids=hal.arm_ids,
        get_rgbd_frames_for_arm=Mock(return_value=all_frames),
        guard_overrides={"test": 1},
        workspace_bounds="bounds",
        min_epoch_id=6,
    )
    view = MultiArmView(parent, "right", frame="arm_base")
    assert view.get_rgbd_frames()["wrist"].rgb is all_frames["right_wrist"].rgb
    parent.get_rgbd_frames_for_arm.assert_called_once_with("right", frame="arm_base")
    assert all_frames["right_wrist"].cam_name == "right_wrist"
    assert view.workspace_bounds == "bounds" and view.guard_overrides == {"test": 1}
    assert view.clock_mode == "eval_pause_idle" and view.min_epoch_id == 6
    assert not view.is_episode_over() and not view.retarget("none", [0, 0, 0])


def test_independent_progress_blend_and_epoch_purge():
    hal = MockMultiArmHAL()
    left, right = (hal.arm_view(a) for a in hal.arm_ids)
    left.send_motion(move("l", -0.55))
    right.send_motion(move("r", 0.5))
    hal.step(6)
    assert left.get_state().eef_pose[0] < -0.2 and right.get_state().eef_pose[0] > 0.2
    assert left.send_motion(move("l-next", -0.6)).message == "queued_for_corner_blend"
    assert right.send_motion(move("r-next", 0.65)).message == "queued_for_corner_blend"
    left.bump_min_epoch(2)
    assert hal.wait_for_cmd("l-next").message == "stale_epoch"
    assert left.get_state().in_flight_cmd.cmd_id == "l"
    held = left.soft_hold("local only")
    assert hal.wait_for_cmd("l").status == "aborted" and held.motion_mode == "soft_hold"
    assert right.min_epoch_id == 1 and right.get_state().motion_mode == "moving"
    assert hal.wait_for_cmd("r").message == "blended_into:r-next"
    assert hal.wait_for_cmd("r-next").status == "completed"
    assert left.get_state().eef_pose == held.eef_pose
    assert right.get_state().eef_pose[0] == pytest.approx(0.65)
    left.send_motion(move("l2", -0.4, epoch=2))
    right.compliant_retract(distance_m=0.03)
    assert right.get_state().eef_pose[2] == pytest.approx(0.33)
    assert hal.wait_for_cmd("l2").status == "completed"


def test_coupled_clock_atomic_validation_and_waits():
    hal = MockMultiArmHAL()
    hal.send_motion(move("prior", -0.42))
    hal.bump_arm_min_epoch("right", 3)
    before = hal.get_arm_states()
    dispatch = hal.send_coupled_motion(pair())
    assert dispatch.status == "rejected_stale_epoch"
    assert hal.get_arm_states() == before
    assert hal.wait_for_cmd(dispatch.group_cmd_id).status == "rejected_stale_epoch"
    assert all(r.status == "rejected_stale_epoch" for r in dispatch.arm_results.values())
    cmds = pair()
    cmds["right"].epoch_id = 3
    cmds["right"].args["target_xyz"] = [float("nan"), 0, 0]
    with pytest.raises(ValueError):
        hal.send_coupled_motion(cmds)
    assert hal.get_arm_states() == before
    cmds["right"] = move("r", 0.16, epoch=3)
    group = hal.send_coupled_motion(cmds)
    assert group.status == "accepted" and hal.wait_for_cmd("prior").status == "aborted"
    assert hal.send_motion(move("other", -0.5)).status == "rejected_barrier"
    hal.step(10)
    state = hal.get_multi_arm_state()
    assert state.coupled_arm_ids == hal.arm_ids
    left, right = state.arms.values()
    assert 0 < left.in_flight_cmd.progress == right.in_flight_cmd.progress < 1
    assert left.in_flight_cmd.remaining_time_ms == right.in_flight_cmd.remaining_time_ms
    assert (left.eef_pose[0] + 0.2) / 0.12 == pytest.approx((0.2 - right.eef_pose[0]) / 0.04)
    assert hal.wait_for_cmd(group.group_cmd_id).status == "completed"
    assert hal.get_multi_arm_state().coupled_cmd_id is None
    for arm, cmd in cmds.items():
        result = hal.wait_for_cmd(cmd.cmd_id, timeout_s=0)
        assert result.status == "completed"
        assert result.actual_eef_pose[:3] == pytest.approx(cmd.args["target_xyz"])
        assert hal.get_arm_state(arm).motion_mode == "idle"


@pytest.mark.parametrize("level,mode", [("L1_SOFT_HOLD", "soft_hold"), ("L2_COMPLIANT_ABORT", "compliant_retract")])
def test_coupled_flush_from_real_guard(level, mode):
    hal = MockMultiArmHAL()
    view = hal.arm_view("right")
    guard = EpochFlushGuardV3(hal=view)
    group = hal.send_coupled_motion(pair())
    hal.step(3)
    evt = guard.trigger_flush(level, "contact", view.get_state())
    assert evt.new_epoch == 2
    assert hal.get_multi_arm_state().coupled_arm_ids == ()
    for arm, state in hal.get_arm_states().items():
        assert state.motion_mode == mode and state.in_flight_cmd is None
        assert state.eef_pose[2] == pytest.approx(0.325 if mode == "compliant_retract" else 0.3)
        assert hal.get_arm_min_epoch(arm) == evt.new_epoch
        assert hal.send_arm_motion(arm, move("old-" + arm, 0.25)).status == "rejected_stale_epoch"
    for cmd_id in ("l", "r", group.group_cmd_id):
        assert hal.wait_for_cmd(cmd_id).status == "aborted"


def test_estop_global_latched_until_reset():
    hal = MockMultiArmHAL()
    right = hal.arm_view("right")
    group = hal.send_coupled_motion(pair())
    assert right.hard_estop("fault").eef_pose[0] == 0.2
    assert hal.get_multi_arm_state().estop_latched and right.is_episode_over()
    for cmd_id in ("l", "r", group.group_cmd_id):
        assert hal.wait_for_cmd(cmd_id).status == "aborted"
    assert hal.soft_hold().motion_mode == right.compliant_retract().motion_mode == "estop"
    assert hal.send_motion(move("again", -0.1)).status == "rejected_estop"
    assert hal.send_coupled_motion(pair()).status == "rejected_estop"
    right.reset()
    assert not hal.is_episode_over()
    assert hal.send_motion(move("after", -0.1)).status == "accepted"


@pytest.mark.parametrize(
    "separation,close,status",
    [(0.03, False, "aborted"), (0.03, True, "completed"), (0.01, True, "aborted"), (-0.25, False, "aborted")],
)
def test_collision_guard_checks_entire_path(separation, close, status):
    hal = MockMultiArmHAL()
    result = hal.send_coupled_motion(pair(-separation / 2, separation / 2), allow_close_approach=close)
    for cmd_id in (result.group_cmd_id, "l", "r"):
        terminal = hal.wait_for_cmd(cmd_id)
        assert terminal.status == status
        if status == "aborted":
            assert terminal.message == "inter_arm_collision_guard"
    state = hal.get_multi_arm_state()
    assert state.coupled_cmd_id is None
    if status == "aborted":
        assert all(s.motion_mode == "soft_hold" for s in state.arms.values())
        assert state.min_inter_arm_dist_m < (0.02 if close else 0.05)
    else:
        assert state.min_inter_arm_dist_m == pytest.approx(separation)


def test_collision_only_holds_active_independent_arm():
    hal = MockMultiArmHAL()
    hal.send_motion(move("l", 0.4))
    hal.send_motion(move("next", -0.3))
    assert hal.wait_for_cmd("l").message == "inter_arm_collision_guard"
    assert hal.wait_for_cmd("next").status == "aborted"
    assert hal.get_state().motion_mode == "soft_hold"
    assert hal.get_arm_state("right").motion_mode == "idle"


@pytest.fixture
def fr3(monkeypatch):
    """A Cartesian stand-in for each arm's first three joints, with opposing bases."""
    monkeypatch.setitem(
        sys.modules,
        "mujoco",
        SimpleNamespace(mj_forward=lambda model, data: None, mjtObj=SimpleNamespace(mjOBJ_GEOM=1)),
    )
    hal = Fr3WorkcellWallClockHAL(render_size=(6, 4))
    base = {
        "left": (np.array([0.1, -0.3, 0.2]), np.eye(3)),
        "right": (np.array([1.1, -0.3, 0.2]), np.diag([-1.0, -1.0, 1.0])),
    }
    data = SimpleNamespace(qpos=np.zeros(22), ctrl=np.zeros(16), contact=[])
    down = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    for ch in hal._channels.values():
        data.qpos[ch.arm_qpos][:3] = [0.3, 0, 0.333]

    def measured(arm):
        return data.qpos[hal._channels[arm].arm_qpos][:3].copy(), down

    def site(name):
        if "pinch" in name:
            arm = "right" if name.startswith("right_") else "left"
            origin, axes = base[arm]
            return SimpleNamespace(xpos=origin + axes @ measured(arm)[0])
        return SimpleNamespace(xpos=np.array([0.0, 0.0, 0.01 if name == "cover_center" else 0.0]))

    def solve(arm, pose, seed):
        origin, axes = base[arm]
        seed[:3] = axes.T @ (pose[:3, 3] - origin)
        return seed

    def step(data):
        for ch in hal._channels.values():
            data.qpos[ch.arm_qpos] = data.ctrl[ch.arm_ctrl]

    data.site = site
    data.body = lambda name: SimpleNamespace(
        xpos=np.array([0.02 if "left_pad" in name else 0.0, 0.0, 0.0]), xquat=[1.0, 0.0, 0.0, 0.0]
    )
    hal._env = SimpleNamespace(
        data=data, model=SimpleNamespace(ngeom=1), solve=Mock(side_effect=solve), physics_step=step, _grip_ctrl=float
    )
    hal._adapter = SimpleNamespace(base=base, measured=measured)
    hal._pad_loads_fn = lambda model, data, prefix: [0.5, 0.5]
    hal._task_metrics_fn = lambda model, data: dict(
        cover_held=True,
        cover_lifted=True,
        aligned=True,
        cover_in_fixture=True,
        press_force_n=2.5,
        right_grasp=True,
        left_grasp=False,
        stretched=True,
        on_fixture=True,
    )
    hal._reset_channels_locked()
    return hal


@pytest.mark.parametrize("frame", ["world", "left_base", "right_base"])
def test_fr3_coordinate_roundtrip_and_bounds(fr3, frame):
    assert isinstance(fr3, RobotHAL) and isinstance(fr3, MultiArmHAL)
    assert FINGERTIP_OFFSET_M == 0.033
    fr3.coordinate_frame = frame
    fr3._site_to_tool = Rotation.from_euler("x", 0.37).as_matrix()
    origin, axes = fr3._frame_origin_axes(frame)
    for arm in fr3.arm_ids:
        pos, rot = fr3._measured_tip(arm)
        expected = fr3._env.data.site(fr3._channels[arm].grip_prefix + "pinch").xpos
        np.testing.assert_allclose(origin + axes @ pos, expected - [0, 0, 0.033], atol=1e-12)
        pose = fr3._tip_to_pinch_world_pose(arm, pos, rot)
        np.testing.assert_allclose(pose[:3, 3], expected, atol=1e-12)
        np.testing.assert_allclose(pose[:3, :3] @ fr3._site_to_tool, axes @ rot, atol=1e-12)
        view = fr3.arm_view(arm)
        assert view.guard_overrides["workspace_bounds"] == view.workspace_bounds
    if frame == "world":
        np.testing.assert_allclose(fr3._workspace_box("left"), [[0.22, -0.98, 0.205], [0.88, -0.05, 0.82]])
        np.testing.assert_allclose(fr3._workspace_box("right"), [[0.32, -0.98, 0.205], [0.98, -0.05, 0.82]])
    elif frame == "left_base":
        np.testing.assert_allclose(fr3._workspace_box("left"), [[0.12, -0.68, 0.005], [0.78, 0.25, 0.62]])
        np.testing.assert_allclose(fr3.workspace_bounds, [[0.08, 0.82], [-0.72, 0.29], [-0.02, 0.67]])
    else:
        np.testing.assert_allclose(fr3._workspace_box("right"), [[0.12, -0.25, 0.005], [0.78, 0.68, 0.62]])


def test_fr3_target_orientation_and_default_arm():
    hal = Fr3WorkcellWallClockHAL(default_arm="right", coordinate_frame="right_base", default_yaw_deg=25)
    assert hal._render_all_wrists and hal.default_arm_id == "right"
    hal.bump_min_epoch(5)
    assert hal.get_arm_min_epoch("right") == 5 and hal.get_arm_min_epoch("left") == 1
    expected = Rotation.from_euler("ZYX", [25, 90, 0], degrees=True).as_matrix()
    for args in ({}, {"yaw_deg": 25}, {"yaw_rad": math.radians(25)}):
        np.testing.assert_allclose(hal._resolve_target_rot(args, np.eye(3)), expected, atol=1e-12)
    current = Rotation.from_euler("ZYX", [40, 90, 0], degrees=True).as_matrix()
    np.testing.assert_allclose(hal._resolve_target_rot({}, current), current)
    angles = {"pitch_deg": 60, "yaw_deg": -20, "roll_deg": 5}
    tilted = Rotation.from_euler("ZYX", [-20, 60, 5], degrees=True)
    np.testing.assert_allclose(hal._resolve_target_rot(angles, current), tilted.as_matrix())
    np.testing.assert_allclose(
        hal._resolve_target_rot({"quat_xyzw": tilted.as_quat()}, current), tilted.as_matrix(), atol=1e-12
    )


def test_fr3_independent_motion_parking_and_goal(fr3):
    assert not fr3._render_all_wrists
    fr3.send_motion(move("right-move", 0.65, arm="right"))
    assert fr3._render_all_wrists
    for _ in range(15):
        fr3._step_control_locked(1)
    assert fr3.wait_for_cmd("right-move", 0).status == "completed"
    ch = fr3._channels["right"]
    assert not np.allclose(ch.hold_q, ch.home_q)
    parked = ch.hold_q.copy()
    fr3.send_motion(move("left-move", 0.36))
    for _ in range(16):
        fr3._step_control_locked(1)
        np.testing.assert_allclose(fr3._env.data.ctrl[ch.arm_ctrl], parked)
    assert {call.args[0] for call in fr3._env.solve.call_args_list} == {"left", "right"}
    assert fr3.get_state().eef_pose[0] == pytest.approx(0.36)
    assert fr3.get_arm_state("right").eef_pose[0] == pytest.approx(0.65)
    ok, details = fr3.check_goal()
    assert ok and details["cover_on_fixture_relaxed_8mm"] and details["milestones_reached"]["aligned"]
    assert details["min_inter_arm_dist_m"] == pytest.approx(0.29)
    assert details["right_grasp_now"] and not details["left_grasp_now"]
    assert details["stretched_now"] and details["on_fixture_now"]


def test_fr3_shared_segments_gripper_settle_and_retract(fr3):
    cmds = {
        "left": move("l", 0.36),
        "right": ActionCommand("r", 1, "T2_BARRIER", "grasp", {"target_xyz": [0.58, 0, 0.26]}),
    }
    group = fr3.send_coupled_motion(cmds)
    for _ in range(100):
        state = fr3.get_multi_arm_state()
        if state.coupled_cmd_id is None:
            break
        left, right = [ch.active for ch in fr3._channels.values()]
        assert left.seg_idx == right.seg_idx and left.seg_total_steps == right.seg_total_steps
        assert left.phase_limit_steps == right.phase_limit_steps == 22
        assert state.arms["left"].in_flight_cmd.progress == state.arms["right"].in_flight_cmd.progress
        fr3._step_control_locked(1)
    for cid in (group.group_cmd_id, "l", "r"):
        assert fr3.wait_for_cmd(cid, 0).status == "completed"
    assert fr3.get_arm_state("right").is_holding_object
    assert not fr3.get_state().is_holding_object
    group = fr3.send_coupled_motion(pair(0.28, 0.7))
    fr3.arm_view("right").compliant_retract(0.04)
    assert fr3.wait_for_cmd(group.group_cmd_id, 0).status == "aborted"
    for arm, state in fr3.get_arm_states().items():
        assert state.motion_mode == "compliant_retract"
        assert state.in_flight_cmd.planned_end_pose[2] == pytest.approx(state.eef_pose[2] + 0.04)
        assert fr3.get_arm_min_epoch(arm) == 2


def test_fr3_pinch_distance_guard(fr3):
    group = fr3.send_coupled_motion(pair(0.35, 0.65))
    data = fr3._env.data
    data.site = lambda name: SimpleNamespace(xpos=np.array([0.04 if name.startswith("right") else 0.0, 0, 0]))
    fr3._step_control_locked(1)
    assert fr3.get_multi_arm_state().min_inter_arm_dist_m == pytest.approx(0.04)
    assert fr3.wait_for_cmd(group.group_cmd_id, 0).message == "inter_arm_collision_guard"
    assert all(s.motion_mode == "soft_hold" for s in fr3.get_arm_states().values())


def test_fr3_inter_arm_body_contact_triggers_collision_guard(fr3):
    fr3._channels["left"].arm_bodies = {1}
    fr3._channels["right"].arm_bodies = {2}
    fr3._env.model.geom_bodyid = [1, 2]
    group = fr3.send_coupled_motion(pair(0.35, 0.65))
    fr3._env.data.contact = [SimpleNamespace(efc_address=0, geom=(0, 1))]
    fr3._step_control_locked(1)
    assert fr3.get_multi_arm_state().min_inter_arm_dist_m == 0.0
    assert fr3.wait_for_cmd(group.group_cmd_id, 0).message == "inter_arm_collision_guard"
    assert all(s.motion_mode == "soft_hold" for s in fr3.get_arm_states().values())


def test_fr3_camera_promotion_calibration_and_aliases(fr3):
    env = fr3._env
    cameras = {"base_camera": 1, "wrist": 2, "right_wrist": 3}
    env._owners = np.array([1])
    env._renderers = {}
    for name in cameras:
        renderer = Mock()
        renderer.scene.camera = [SimpleNamespace(frustum_near=1, frustum_top=1, frustum_bottom=-1, frustum_center=0)]
        renderer.render.return_value = np.zeros((4, 6, 2), dtype=int)
        env._renderers[name] = renderer
    env.render = lambda camera, depth: (
        np.ones((4, 6)) if depth else np.full((4, 6, 3), cameras[camera], dtype=np.uint8)
    )
    env.data.camera = lambda name: SimpleNamespace(xpos=np.array([1.2, 0.1, 0.9]), xmat=np.eye(3))
    fr3._capture_frames_on_thread()
    assert set(fr3.get_rgbd_frames()) == {"agentview", "wrist", "left_wrist"}
    env._renderers["right_wrist"].render.assert_not_called()
    right = fr3.arm_view("right")
    assert fr3._render_all_wrists
    fr3._capture_frames_on_thread()
    frames = fr3.get_rgbd_frames()
    assert frames["wrist"].rgb is frames["left_wrist"].rgb
    assert frames["right_wrist"].cam_name == "right_wrist"
    images = right.get_rgbd_frames()
    assert set(images) == {"wrist", "agentview"}
    wrist = images["wrist"]
    assert wrist.cam_name == wrist.calibration.name == "wrist"
    assert wrist.rgb.shape == (4, 4, 3) and np.all(wrist.rgb == 3)
    np.testing.assert_allclose(np.array(wrist.calibration.extrinsic_c2w)[:3, 3], [1.1, 0.4, 0.7])
    local = MultiArmView(fr3, "right", frame="arm_base").get_rgbd_frames()["wrist"]
    np.testing.assert_allclose(np.array(local.calibration.extrinsic_c2w)[:3, 3], [-0.1, -0.4, 0.7])


def test_invalid_dispatch_does_not_reserve_command_or_displace_queue():
    hal = MockMultiArmHAL()
    hal.send_motion(move("first", -0.55))
    hal.send_motion(move("queued", -0.65))
    with pytest.raises(ValueError):
        hal.send_motion(move("retry", float("nan")))
    assert hal.get_state().in_flight_cmd.cmd_id == "first"
    assert hal.wait_for_cmd("queued").status == "completed"
    assert hal.send_motion(move("retry", -0.5)).status == "accepted"
    assert hal.wait_for_cmd("retry").status == "completed"


def test_fr3_wait_for_group_on_simulation_thread(fr3, monkeypatch):
    # Run the real control thread with the in-memory workcell and synthetic frames.
    fr3._env.model.opt = SimpleNamespace(timestep=0.002)
    fr3._env.close = Mock()
    fr3._env.reset = Mock()
    fr3._control_dt = 0.002
    frames = MockMultiArmHAL().get_rgbd_frames()

    def capture():
        with fr3._frame_lock:
            fr3._latest_frames = {k: v for k, v in frames.items() if k in ("agentview", "left_wrist")}
            if fr3._render_all_wrists:
                fr3._latest_frames["right_wrist"] = frames["right_wrist"]
                fr3._right_wrist_ready.set()

    monkeypatch.setattr(fr3, "_init_sim_on_thread", capture)
    monkeypatch.setattr(fr3, "_capture_frames_on_thread", capture)
    try:
        fr3.start()
        assert "right_wrist" not in fr3.get_rgbd_frames()
        assert fr3.arm_view("right").get_rgbd_frames()["wrist"].rgb is frames["right_wrist"].rgb
        assert fr3._steps == 0
        group = fr3.send_coupled_motion(pair(0.38, 0.63))
        assert fr3.wait_for_cmd(group.group_cmd_id, 2).status == "completed"
        assert all(fr3.wait_for_cmd(cid, 0).status == "completed" for cid in ("l", "r"))
        fr3.hard_estop()
        assert fr3.reset().motion_mode == "idle"
        assert not fr3.get_multi_arm_state().estop_latched
    finally:
        fr3.stop()
    fr3._env.close.assert_called_once()


def test_fr3_rotated_workspace_clamps_in_local_axes(fr3):
    fr3.coordinate_frame = "world"
    origin = np.array([0.1, -0.3, 0.2])
    axes = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    fr3._adapter.base["right"] = (origin, axes)
    _, corner = fr3._workspace_box("right")
    local = axes.T @ (fr3._clamp_tcp("right", corner) - origin)
    np.testing.assert_allclose(local, np.clip(axes.T @ (corner - origin), [0.12, -0.25, 0.005], [0.78, 0.68, 0.62]))
    assert not np.allclose(origin + axes @ local, corner)


def test_coupled_subset_flush_leaves_unrelated_arm_running():
    hal = MockMultiArmHAL(arm_ids=("left", "right", "spare"))
    hal.send_arm_motion("spare", move("independent", 0.9))
    group = hal.send_coupled_motion(pair())
    hal.step(5)
    hal.soft_hold_arm("left")
    assert hal.wait_for_cmd(group.group_cmd_id).status == "aborted"
    assert [hal.get_arm_min_epoch(arm) for arm in hal.arm_ids] == [2, 2, 1]
    assert hal.get_arm_state("spare").in_flight_cmd.cmd_id == "independent"
    assert hal.wait_for_cmd("independent").status == "completed"


def test_fr3_arm_base_view_consistent_state_bounds_and_motion(fr3):
    fr3.coordinate_frame = "world"
    right_local = MultiArmView(fr3, "right", frame="arm_base")
    # Local workspace bounds must be in right_base, matching RIGHT_WORKSPACE_MIN/MAX + margin.
    np.testing.assert_allclose(right_local.workspace_bounds, [[0.08, 0.82], [-0.29, 0.72], [-0.02, 0.67]])
    assert right_local.guard_overrides["workspace_bounds"] == right_local.workspace_bounds
    # Initial right arm tip in right_base is [0.3, 0.0, 0.3].
    np.testing.assert_allclose(right_local.get_state().eef_pose[:3], [0.3, 0.0, 0.3], atol=1e-9)
    # Send motion in right_base coordinates -> lands at [0.36, 0.05, 0.30] in right_base!
    cmd = ActionCommand("local-r", 1, "T1_BLENDABLE", "move_to", {"target_xyz": [0.36, 0.05, 0.30]})
    assert right_local.send_motion(cmd).status == "accepted"
    assert right_local.retarget("local-r", [0.38, 0.04, 0.30])
    for _ in range(30):
        fr3._step_control_locked(1)
    assert right_local.wait_for_cmd("local-r", 0).status == "completed"
    np.testing.assert_allclose(right_local.get_state().eef_pose[:3], [0.38, 0.04, 0.30], atol=1e-6)
    # And in shared world frame (origin=[1.1,-0.3,0.2], axes=diag(-1,-1,1)), [0.38,0.04,0.30] -> [0.72,-0.34,0.50]!
    np.testing.assert_allclose(fr3.get_arm_state("right").eef_pose[:3], [0.72, -0.34, 0.50], atol=1e-6)


def test_fr3_compliant_insert_gentle_seat_verify_then_press(fr3):
    ch = fr3._channels["left"]
    ch.grip_goal = 0.0  # Holding cover
    dest = [0.40, -0.30, 0.24]  # world frame; seat_xyz = [0.40, -0.30, 0.277] (depth 25 mm + 12 mm seat clearance)
    cmd = ActionCommand(
        "ins-ok", 1, "T2_BARRIER", "compliant_insert", {"target_xyz": dest, "depth_m": 0.025, "verify_steps": 3}
    )
    assert fr3.send_motion(cmd).status == "accepted"
    stages_seen = []
    verify_z = []
    for _ in range(120):
        plan = ch.active
        if plan is None:
            break
        stage = plan.insert_state["stage"]
        if not stages_seen or stages_seen[-1] != stage:
            stages_seen.append(stage)
        if plan.phase == "verify":
            verify_z.append(fr3._measured_tip("left")[0][2])
        fr3._step_control_locked(1)
    assert fr3.wait_for_cmd("ins-ok", 0).status == "completed"
    assert stages_seen == ["seating", "verifying", "pressing"]
    assert len(verify_z) == 3 and np.allclose(verify_z, 0.277, atol=1e-4)
    np.testing.assert_allclose(fr3._measured_tip("left")[0], dest, atol=1e-4)


def test_fr3_compliant_insert_aborts_without_pressing_when_misaligned(fr3):
    ch = fr3._channels["left"]
    ch.grip_goal = 0.0
    # Simulate an unrecoverable 8 mm lateral catch at seat height.
    orig_step = fr3._env.physics_step

    def jammed_step(data):
        orig_step(data)
        if ch.active is not None and ch.active.insert_state is not None:
            data.qpos[ch.arm_qpos][0] += 0.008

    fr3._env.physics_step = jammed_step
    dest = [0.40, -0.30, 0.24]
    cmd = ActionCommand(
        "ins-jam",
        1,
        "T2_BARRIER",
        "compliant_insert",
        {"target_xyz": dest, "depth_m": 0.025, "verify_steps": 2, "max_seat_retries": 1},
    )
    assert fr3.send_motion(cmd).status == "accepted"
    stages_seen = []
    min_z = 999.0
    for _ in range(180):
        plan = ch.active
        if plan is None:
            break
        stages_seen.append(plan.insert_state["stage"])
        min_z = min(min_z, fr3._measured_tip("left")[0][2])
        fr3._step_control_locked(1)
    res = fr3.wait_for_cmd("ins-jam", 0)
    assert res.status == "aborted" and "seat_alignment_failed" in res.message
    assert "pressing" not in stages_seen
    assert "abort_lift" in stages_seen
    # Never crushed down to press depth 0.24; stayed at or above seat height 0.277.
    assert min_z >= 0.276


def test_fr3_place_on_settles_before_opening_gripper(fr3):
    ch = fr3._channels["left"]
    ch.grip_goal = 0.0
    cmd = ActionCommand("plc-1", 1, "T2_BARRIER", "place_on", {"target_xyz": [0.40, -0.30, 0.24], "z_offset_m": 0.005})
    assert fr3.send_motion(cmd).status == "accepted"
    saw_pre_grip_closed = False
    saw_grip_open = False
    for _ in range(120):
        plan = ch.active
        if plan is None:
            break
        if plan.phase == "pre_grip_settle":
            assert ch.grip_goal == 0.0
            saw_pre_grip_closed = True
        elif plan.phase == "grip":
            assert ch.grip_goal == 1.0
            saw_grip_open = True
        fr3._step_control_locked(1)
    assert fr3.wait_for_cmd("plc-1", 0).status == "completed"
    assert saw_pre_grip_closed and saw_grip_open
