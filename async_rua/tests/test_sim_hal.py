"""Milestone 1 verification tests for sim_wallclock (MuJoCoWallClockHAL) and primitives."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import pytest

from async_rua.contracts import RGBDFrame, RobotHAL
from async_rua.primitives import (
    PRIMITIVE_REGISTRY,
    infer_command_tier,
    make_command,
    render_primitives_doc,
    validate_primitive_args,
)
from async_rua.sim_wallclock import (
    WORKSPACE_X_BOUNDS,
    WORKSPACE_Y_BOUNDS,
    LiberoRuaHarnessAdapter,
    MuJoCoWallClockHAL,
    depth_view_to_rgbd_frame,
    get_benchmark_tasks,
    get_task_by_id,
)


def _backproject_red_centroid(frame: RGBDFrame) -> tuple[int, np.ndarray]:
    """Segment vivid red pixels from RGB and back-project to world 3D via CameraCalibration."""
    rgb = frame.rgb
    depth = frame.depth
    cal = frame.calibration
    mask = (rgb[:, :, 0] > 140) & (rgb[:, :, 1] < 75) & (rgb[:, :, 2] < 75) & (depth > 0.02)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, np.zeros(3, dtype=np.float64)
    ds = depth[ys, xs].astype(np.float64)
    local = np.stack(
        [
            (xs.astype(np.float64) - cal.cx) / cal.fx * ds,
            -(ys.astype(np.float64) - cal.cy) / cal.fy * ds,
            -ds,
        ],
        axis=1,
    )
    ext = np.asarray(cal.extrinsic_c2w, dtype=np.float64)
    world = local @ ext[:3, :3].T + ext[:3, 3]
    return len(xs), world.mean(axis=0)


# ------------------------------------------------------------------
# 1. Tasks, Primitives, and Protocol Conformance
# ------------------------------------------------------------------
def test_benchmark_tasks_and_workspace_bounds() -> None:
    tasks = get_benchmark_tasks()
    assert len(tasks) == 5
    expected_ids = {
        "pick_red_cube_to_blue_zone",
        "pick_green_cylinder_to_tray",
        "stack_red_on_blue",
        "sort_two_blocks",
        "pick_and_avoid_obstacle",
    }
    assert {t.task_id for t in tasks} == expected_ids

    for t in tasks:
        reloaded = get_task_by_id(t.task_id)
        assert reloaded.task_id == t.task_id
        assert len(t.objects) >= 2
        for obj in t.objects:
            x, y, z = obj["pos"]
            assert WORKSPACE_X_BOUNDS[0] <= x <= WORKSPACE_X_BOUNDS[1], (t.task_id, obj["name"], x)
            assert WORKSPACE_Y_BOUNDS[0] <= y <= WORKSPACE_Y_BOUNDS[1], (t.task_id, obj["name"], y)
            assert z > 0.0

    # Seeded determinism vs variation
    s1_a = get_task_by_id("pick_red_cube_to_blue_zone", seed=7)
    s1_b = get_task_by_id("pick_red_cube_to_blue_zone", seed=7)
    s0 = get_task_by_id("pick_red_cube_to_blue_zone", seed=0)
    assert s1_a.objects[0]["pos"] == s1_b.objects[0]["pos"]
    assert s1_a.objects[0]["pos"] != s0.objects[0]["pos"]

    with pytest.raises(KeyError):
        get_task_by_id("nonexistent_task")


def test_primitives_registry_validation_and_deterministic_doc() -> None:
    expected = {
        "keep_going",
        "wait",
        "done",
        "move_to",
        "approach_object",
        "lift",
        "transport_to",
        "grasp",
        "release",
        "place_on",
        "compliant_insert",
    }
    assert set(PRIMITIVE_REGISTRY) == expected
    assert infer_command_tier("keep_going") == "T0_READONLY"
    assert infer_command_tier("wait") == "T0_READONLY"
    assert infer_command_tier("done") == "T0_READONLY"
    assert infer_command_tier("move_to") == "T1_BLENDABLE"
    assert infer_command_tier("approach_object") == "T1_BLENDABLE"
    assert infer_command_tier("lift") == "T1_BLENDABLE"
    assert infer_command_tier("transport_to") == "T1_BLENDABLE"
    assert infer_command_tier("grasp") == "T2_BARRIER"
    assert infer_command_tier("release") == "T2_BARRIER"
    assert infer_command_tier("place_on") == "T2_BARRIER"
    assert infer_command_tier("compliant_insert") == "T2_BARRIER"

    assert validate_primitive_args("move_to", {"target_xyz": [0.45, 0.0, 0.15]})[0]
    assert not validate_primitive_args("move_to", {})[0]
    assert not validate_primitive_args("move_to", {"target_xyz": [9.0, 0.0, 0.15]})[0]
    assert not validate_primitive_args("grasp", {"width_m": 0.5})[0]
    assert not validate_primitive_args("unknown_op", {})[0]

    cmd = make_command("approach_object", epoch_id=3, args={"target_xyz": [0.44, -0.13, 0.024], "z_offset_m": 0.08})
    assert cmd.tier == "T1_BLENDABLE"
    assert cmd.epoch_id == 3

    doc1 = render_primitives_doc()
    doc2 = render_primitives_doc()
    assert doc1 == doc2
    for name in expected:
        assert name in doc1


def test_protocol_conformance_and_libero_adapter_no_import() -> None:
    hal = MuJoCoWallClockHAL(task_id="pick_red_cube_to_blue_zone")
    assert isinstance(hal, RobotHAL)

    adapter = LiberoRuaHarnessAdapter()
    assert isinstance(adapter, RobotHAL)

    # Verify DepthView -> RGBDFrame bridging without importing LIBERO
    @dataclass
    class _FakeCam:
        name: str = "agentview"
        width: int = 64
        height: int = 48
        fx: float = 55.0
        fy: float = 55.0
        cx: float = 31.5
        cy: float = 23.5
        pose: np.ndarray = None  # type: ignore[assignment]

        def __post_init__(self) -> None:
            self.pose = np.eye(4, dtype=np.float64)

    @dataclass
    class _FakeDepthView:
        cam: str
        image: np.ndarray
        depth: np.ndarray
        camera: _FakeCam

    view = _FakeDepthView(
        cam="agentview",
        image=np.full((48, 64, 3), 120, dtype=np.uint8),
        depth=np.full((48, 64), 0.75, dtype=np.float32),
        camera=_FakeCam(),
    )
    frame = depth_view_to_rgbd_frame(view)
    assert frame.cam_name == "agentview"
    assert frame.rgb.shape == (48, 64, 3)
    assert frame.depth.shape == (48, 64)
    assert frame.rgb_jpeg[:2] == b"\xff\xd8"
    assert frame.calibration.fx == pytest.approx(55.0)


# ------------------------------------------------------------------
# 2. Independent 250 Hz Wall-Clock Thread (Never Freezes!)
# ------------------------------------------------------------------
def test_wallclock_250hz_thread_advances_while_caller_sleeps() -> None:
    with MuJoCoWallClockHAL(task_id="pick_red_cube_to_blue_zone") as hal:
        steps_0 = hal.sim_step_count
        t_0 = hal.sim_time_s
        wall_0 = time.monotonic()

        # Simulate LLM thinking pause on caller thread — physics MUST keep ticking!
        time.sleep(0.30)

        steps_1 = hal.sim_step_count
        t_1 = hal.sim_time_s
        wall_dt = time.monotonic() - wall_0

        delta_steps = steps_1 - steps_0
        delta_sim_s = t_1 - t_0

        # Expect ~75 steps (0.30s * 250Hz); allow realistic Linux scheduler margin.
        assert delta_steps >= 45, f"expected >= 45 physics steps in {wall_dt:.2f}s, got {delta_steps}"
        assert delta_sim_s >= 0.18, f"expected >= 0.18s sim_time advance, got {delta_sim_s:.3f}s"
        # Two consecutive property reads on a live 250 Hz thread can differ by at most 1-2 ticks.
        assert abs(delta_sim_s - delta_steps * 0.004) <= 0.008

    # After context exit stop(), thread must be joined cleanly and sim_time matches step_count exactly.
    assert not hal.is_running
    assert abs(hal.sim_time_s - hal.sim_step_count * 0.004) < 1e-6
    stopped_steps = hal.sim_step_count
    time.sleep(0.05)
    assert hal.sim_step_count == stopped_steps


# ------------------------------------------------------------------
# 3. EGL RGB-D Rendering & CameraCalibration 3D Accuracy
# ------------------------------------------------------------------
def test_egl_rgbd_frames_and_3d_backprojection_accuracy() -> None:
    with MuJoCoWallClockHAL(task_id="pick_red_cube_to_blue_zone") as hal:
        time.sleep(0.08)
        frames = hal.get_rgbd_frames()
        assert set(frames.keys()) == {"agentview", "wrist"}

        agent = frames["agentview"]
        wrist = frames["wrist"]

        assert agent.rgb.shape == (240, 320, 3)
        assert agent.rgb.dtype == np.uint8
        assert agent.depth.shape == (240, 320)
        assert agent.depth.dtype == np.float32
        assert np.isfinite(agent.depth).all()
        assert len(agent.rgb_jpeg) > 500
        assert agent.rgb_jpeg[:2] == b"\xff\xd8"
        decoded = cv2.imdecode(np.frombuffer(agent.rgb_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape == (240, 320, 3)

        assert wrist.rgb.shape == (120, 160, 3)
        assert wrist.depth.shape == (120, 160)
        assert np.isfinite(wrist.depth).all()
        assert len(wrist.rgb_jpeg) > 200

        # Verify RGBDFrame contains NO GT pose attributes
        assert not hasattr(agent, "gt_poses")
        assert not hasattr(agent, "scene_objects")

        # Verify back-projection of rendered red_cube pixels matches physical [0.44, -0.13, 0.024..0.048]
        n_px, centroid = _backproject_red_centroid(agent)
        assert n_px >= 40, f"expected >= 40 red pixels in agentview, got {n_px}"
        # Visible surface of 4.8cm cube centered at (0.44, -0.13, 0.024) has top at z=0.048 and front at x=0.464.
        assert abs(centroid[0] - 0.44) <= 0.025, f"x error too large: {centroid}"
        assert abs(centroid[1] - (-0.13)) <= 0.020, f"y error too large: {centroid}"
        assert 0.018 <= centroid[2] <= 0.055, f"z outside cube surface bounds: {centroid}"

        # Move EEF directly above the red cube so wrist camera sees it clearly and verify wrist calibration too.
        cmd = make_command("move_to", epoch_id=1, args={"target_xyz": [0.41, -0.13, 0.16]})
        hal.send_motion(cmd)
        res = hal.wait_for_cmd(cmd.cmd_id, timeout_s=5.0)
        assert res.status == "completed"
        time.sleep(0.08)

        wrist_now = hal.get_rgbd_frames()["wrist"]
        w_px, w_centroid = _backproject_red_centroid(wrist_now)
        assert w_px >= 40, f"expected >= 40 red pixels in wrist view, got {w_px}"
        assert abs(w_centroid[0] - 0.44) <= 0.020, f"wrist x error too large: {w_centroid}"
        assert abs(w_centroid[1] - (-0.13)) <= 0.020, f"wrist y error too large: {w_centroid}"
        assert 0.035 <= w_centroid[2] <= 0.055, f"wrist z should match top face (~0.048): {w_centroid}"


# ------------------------------------------------------------------
# 4. Smooth Decel Tail (Lookahead Readiness) & Tier 1 Velocity Blending
# ------------------------------------------------------------------
def test_smooth_velocity_profile_and_tier1_blending() -> None:
    with MuJoCoWallClockHAL(task_id="pick_red_cube_to_blue_zone") as hal:
        cmd1 = make_command("move_to", epoch_id=1, args={"target_xyz": [0.55, 0.20, 0.16]})
        r1 = hal.send_motion(cmd1)
        assert r1.status == "accepted"

        peak_speed = 0.0
        tail_speeds: list[float] = []
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = hal.get_state()
            peak_speed = max(peak_speed, st.eef_speed_mps)
            if st.in_flight_cmd is not None and 20.0 <= st.in_flight_cmd.remaining_time_ms <= 340.0:
                tail_speeds.append(st.eef_speed_mps)
            if st.in_flight_cmd is None:
                break
            time.sleep(0.015)

        res1 = hal.wait_for_cmd(cmd1.cmd_id, timeout_s=2.0)
        assert res1.status == "completed"
        assert peak_speed >= 0.16, f"expected cruise speed near 0.22 m/s, saw peak {peak_speed:.3f}"
        assert len(tail_speeds) >= 4, "expected samples in final 340 ms deceleration tail"
        assert max(tail_speeds) < 0.08, f"expected decel tail speed < 0.08 m/s, saw {tail_speeds}"

        # Now test Tier 1 staged corner velocity blending
        cmd_a = make_command("move_to", epoch_id=1, args={"target_xyz": [0.32, -0.20, 0.20]}, blend_radius_m=0.03)
        hal.send_motion(cmd_a)
        time.sleep(0.35)  # wait until cruising mid-flight
        mid_state = hal.get_state()
        assert mid_state.in_flight_cmd is not None
        assert mid_state.eef_speed_mps > 0.10

        cmd_b = make_command("move_to", epoch_id=1, args={"target_xyz": [0.52, -0.10, 0.18]}, blend_radius_m=0.03)
        rb = hal.send_motion(cmd_b)
        assert rb.status == "blended"
        res_a = hal.wait_for_cmd(cmd_a.cmd_id, timeout_s=4.0)
        assert res_a.status == "completed"
        assert res_a.message == f"blended_into:{cmd_b.cmd_id}"

        res_b = hal.wait_for_cmd(cmd_b.cmd_id, timeout_s=5.0)
        assert res_b.status == "completed"
        assert res_b.actual_eef_pose is not None
        err = np.linalg.norm(np.array(res_b.actual_eef_pose[:3]) - np.array([0.52, -0.10, 0.18]))
        assert err < 0.012


def test_zero_stop_tier1_corner_blending_faster_than_rest_to_rest() -> None:
    pt_a = [0.54, -0.14, 0.18]
    pt_b = [0.54, 0.18, 0.18]

    with MuJoCoWallClockHAL(task_id="pick_red_cube_to_blue_zone") as hal:
        # 1. Measure rest-to-rest baseline wall time: home -> A (stop) -> B (stop)
        t0_sync = time.monotonic()
        r_a_sync = hal.execute_sync(make_command("move_to", 1, {"target_xyz": pt_a}), timeout_s=6.0)
        r_b_sync = hal.execute_sync(make_command("move_to", 1, {"target_xyz": pt_b}), timeout_s=6.0)
        sync_wall_s = time.monotonic() - t0_sync
        assert r_a_sync.status == "completed" and r_b_sync.status == "completed"

        # 2. Reset and execute zero-stop staged corner blend: A -> B with blend_radius_m=0.03
        hal.reset()
        t0_blend = time.monotonic()
        cmd_a = make_command("move_to", 2, {"target_xyz": pt_a}, blend_radius_m=0.03)
        cmd_b = make_command("move_to", 2, {"target_xyz": pt_b}, blend_radius_m=0.03)
        assert hal.send_motion(cmd_a).status == "accepted"
        time.sleep(0.20)  # still far from A -> should stage in _queued_blend_cmd
        rb = hal.send_motion(cmd_b)
        assert rb.status == "blended"
        assert rb.message == "queued_for_corner_blend"

        # Sample EEF speed continuously across the corner handoff window
        corner_speeds: list[float] = []
        cmd_b_started_ns: int | None = None
        entered_cruise = False
        saw_b_active = False
        b_active_since = 0.0
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            st = hal.get_state()
            inf = st.in_flight_cmd
            if inf is None:
                break
            if inf.cmd_id == cmd_a.cmd_id and st.eef_speed_mps > 0.14:
                entered_cruise = True
            if inf.cmd_id == cmd_b.cmd_id:
                if not saw_b_active:
                    saw_b_active = True
                    cmd_b_started_ns = inf.started_ns
                    b_active_since = time.monotonic()
            # Record speeds from cruise of A through the first 0.40s of B (the entire corner transition)
            if entered_cruise and (not saw_b_active or (time.monotonic() - b_active_since) <= 0.40):
                corner_speeds.append(st.eef_speed_mps)
            time.sleep(0.01)

        res_a = hal.wait_for_cmd(cmd_a.cmd_id, timeout_s=2.0)
        res_b = hal.wait_for_cmd(cmd_b.cmd_id, timeout_s=4.0)
        blend_wall_s = time.monotonic() - t0_blend

        assert res_a.status == "completed"
        assert res_a.message == f"blended_into:{cmd_b.cmd_id}"
        assert res_b.status == "completed"
        assert cmd_b_started_ns is not None
        idle_gap_ms = (cmd_b_started_ns - res_a.monotonic_ns) / 1_000_000.0
        assert idle_gap_ms == pytest.approx(0.0, abs=0.01), f"expected 0 ms idle gap, got {idle_gap_ms:.3f} ms"

        assert len(corner_speeds) >= 10
        min_corner_speed = min(corner_speeds)
        assert min_corner_speed > 0.02, (
            f"expected continuous non-zero velocity (>0.02 m/s) across corner, got min {min_corner_speed:.4f} m/s"
        )
        assert blend_wall_s < sync_wall_s - 0.25, (
            f"expected blended ({blend_wall_s:.2f}s) measurably faster than rest-to-rest ({sync_wall_s:.2f}s)"
        )
        assert res_b.actual_eef_pose is not None
        assert np.linalg.norm(np.array(res_b.actual_eef_pose[:3]) - np.array(pt_b)) < 0.012


def test_flush_clears_queued_blend_no_ghost_execution() -> None:
    with MuJoCoWallClockHAL(task_id="pick_red_cube_to_blue_zone") as hal:
        cmd_a = make_command("move_to", 1, {"target_xyz": [0.56, -0.18, 0.16]}, blend_radius_m=0.03)
        cmd_b = make_command("move_to", 1, {"target_xyz": [0.56, 0.20, 0.16]}, blend_radius_m=0.03)
        assert hal.send_motion(cmd_a).status == "accepted"
        time.sleep(0.15)
        rb = hal.send_motion(cmd_b)
        assert rb.status == "blended"
        assert rb.message == "queued_for_corner_blend"

        # L1 flush must abort BOTH active cmd_a AND staged queued cmd_b immediately!
        st_hold = hal.soft_hold("target_moved")
        assert st_hold.motion_mode == "soft_hold"
        assert st_hold.in_flight_cmd is None

        res_a = hal.wait_for_cmd(cmd_a.cmd_id, timeout_s=1.0)
        res_b = hal.wait_for_cmd(cmd_b.cmd_id, timeout_s=1.0)
        assert res_a.status == "aborted"
        assert res_b.status == "aborted"

        time.sleep(0.35)
        st_later = hal.get_state()
        assert st_later.in_flight_cmd is None
        assert st_later.motion_mode == "soft_hold"
        assert st_later.eef_speed_mps < 0.015
        # Verify EEF never drifted toward B's y=+0.20
        assert st_later.eef_pose[1] < 0.05


def test_tier2_barrier_rejection_compliant_insert_and_staged_post_grasp_lift() -> None:
    with MuJoCoWallClockHAL(task_id="pick_red_cube_to_blue_zone") as hal:
        # 1. Hard Tier 2 barrier rejects grasp/release while EEF speed > 0.05 m/s
        move_cmd = make_command("move_to", 1, {"target_xyz": [0.58, 0.20, 0.16]})
        hal.send_motion(move_cmd)
        time.sleep(0.30)
        assert hal.get_state().eef_speed_mps > 0.05
        rej = hal.send_motion(make_command("grasp", 1, {"width_m": 0.0}))
        assert rej.status == "rejected_barrier"
        hal.wait_for_cmd(move_cmd.cmd_id, timeout_s=5.0)

        # 2. Compliant insert halts cleanly when contact force >= force_limit_n
        ins_cmd = make_command(
            "compliant_insert",
            1,
            {"delta_z": -0.08, "speed_mps": 0.05, "force_limit_n": 4.5},
        )
        assert hal.send_motion(ins_cmd).status == "accepted"
        time.sleep(0.12)
        hal.inject_force_spike([0.0, 0.0, 6.0, 0.0, 0.0, 0.0], duration_ms=500.0)
        ins_res = hal.wait_for_cmd(ins_cmd.cmd_id, timeout_s=3.0)
        assert ins_res.status == "completed"
        assert "halted on contact" in ins_res.message

        # 3. Staged Tier 1 lift submitted during grasp closure launches with 0 ms handoff gap
        hal.reset()
        hal.execute_sync(
            make_command("approach_object", 2, {"target_xyz": [0.44, -0.13, 0.024], "z_offset_m": 0.08}),
            timeout_s=5.0,
        )
        grasp_cmd = make_command(
            "grasp", 2, {"target_xyz": [0.44, -0.13, 0.026], "width_m": 0.0, "object_label": "red_cube"}
        )
        assert hal.send_motion(grasp_cmd).status == "accepted"
        # Wait until grasp enters gripper_close phase (eef near target, remaining_time ~150-350 ms)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            st = hal.get_state()
            if st.in_flight_cmd and st.in_flight_cmd.remaining_time_ms <= 280.0:
                break
            time.sleep(0.01)

        lift_cmd = make_command("lift", 2, {"delta_z": 0.12})
        r_lift = hal.send_motion(lift_cmd)
        assert r_lift.status == "blended"
        assert r_lift.message == "queued_after_barrier"

        grasp_res = hal.wait_for_cmd(grasp_cmd.cmd_id, timeout_s=3.0)
        assert grasp_res.status == "completed"
        lift_res = hal.wait_for_cmd(lift_cmd.cmd_id, timeout_s=4.0)
        assert lift_res.status == "completed"
        assert hal.get_state().is_holding_object
        assert lift_res.actual_eef_pose is not None and lift_res.actual_eef_pose[2] > 0.12


def test_pick_green_cylinder_to_tray_full_success() -> None:
    with MuJoCoWallClockHAL(task_id="pick_green_cylinder_to_tray") as hal:
        assert not hal.check_goal()[0]

        # Approach slightly off-center (+8 mm in x/y) to mimic realistic perception noise,
        # then grasp cylinder, lift, transport, place onto yellow_tray, and lift away.
        seq = [
            make_command("approach_object", 1, {"target_xyz": [0.428, -0.132, 0.028], "z_offset_m": 0.09}),
            make_command(
                "grasp",
                1,
                {"target_xyz": [0.42, -0.14, 0.028], "width_m": 0.0, "object_label": "green_cylinder"},
            ),
            make_command("lift", 1, {"delta_z": 0.13}),
            make_command("transport_to", 1, {"target_xyz": [0.48, 0.14, 0.15]}),
            make_command("place_on", 1, {"target_xyz": [0.48, 0.14, 0.046], "release": True}),
            make_command("lift", 1, {"delta_z": 0.10}),
            make_command("done", 1, {"summary": "green_cylinder placed onto yellow_tray"}),
        ]
        for cmd in seq:
            res = hal.execute_sync(cmd, timeout_s=6.0)
            assert res.status == "completed", (cmd.name, res)
            if cmd.name == "grasp":
                assert hal.get_state().is_holding_object

        ok, details = hal.check_goal()
        assert ok, f"pick_green_cylinder_to_tray failed: {details}"


# ------------------------------------------------------------------
# 5. Full End-to-End Pick-and-Place, Stacking & Obstacle Clearance
# ------------------------------------------------------------------
def test_full_pick_and_place_red_cube_to_blue_zone() -> None:
    with MuJoCoWallClockHAL(task_id="pick_red_cube_to_blue_zone") as hal:
        ok0, _ = hal.check_goal()
        assert not ok0

        seq = [
            make_command("approach_object", 1, {"target_xyz": [0.44, -0.13, 0.024], "z_offset_m": 0.09}),
            make_command("grasp", 1, {"target_xyz": [0.44, -0.13, 0.026], "width_m": 0.0, "object_label": "red_cube"}),
            make_command("lift", 1, {"delta_z": 0.13}),
            make_command("transport_to", 1, {"target_xyz": [0.46, 0.13, 0.15]}),
            make_command("place_on", 1, {"target_xyz": [0.46, 0.13, 0.040], "release": True}),
            make_command("lift", 1, {"delta_z": 0.10}),
            make_command("done", 1, {"summary": "red_cube placed on blue_zone"}),
        ]

        for idx, cmd in enumerate(seq):
            res_sub = hal.send_motion(cmd)
            assert res_sub.status in ("accepted", "completed", "noop"), (cmd.name, res_sub)
            res = hal.wait_for_cmd(cmd.cmd_id, timeout_s=6.0)
            assert res.status == "completed", (cmd.name, res)
            if cmd.name == "grasp":
                assert hal.get_state().is_holding_object

        ok, details = hal.check_goal()
        assert ok, f"pick_red_cube_to_blue_zone goal failed: {details}"


def test_reset_across_tasks_and_obstacle_clearance_and_stacking() -> None:
    with MuJoCoWallClockHAL(task_id="pick_and_avoid_obstacle") as hal:
        # 1. Pick orange_block and lift cleanly over central divider wall onto purple_pad
        for cmd in [
            make_command("approach_object", 1, {"target_xyz": [0.33, -0.02, 0.024], "z_offset_m": 0.09}),
            make_command("grasp", 1, {"target_xyz": [0.33, -0.02, 0.026], "object_label": "orange_block"}),
            make_command("transport_to", 1, {"target_xyz": [0.555, 0.02, 0.12], "clearance_z": 0.21}),
            make_command("place_on", 1, {"target_xyz": [0.555, 0.02, 0.040], "release": True}),
            make_command("lift", 1, {"delta_z": 0.08}),
        ]:
            res = hal.execute_sync(cmd, timeout_s=6.0)
            assert res.status == "completed", (cmd.name, res)
        ok_obs, info_obs = hal.check_goal()
        assert ok_obs, f"pick_and_avoid_obstacle failed: {info_obs}"

        # 2. Live hot-reset to stack_red_on_blue on the SAME EGL background thread!
        hal.reset(get_task_by_id("stack_red_on_blue"))
        for cmd in [
            make_command("approach_object", 2, {"target_xyz": [0.43, -0.12, 0.024], "z_offset_m": 0.09}),
            make_command("grasp", 2, {"target_xyz": [0.43, -0.12, 0.026], "object_label": "red_cube"}),
            make_command("lift", 2, {"delta_z": 0.13}),
            make_command("transport_to", 2, {"target_xyz": [0.47, 0.10, 0.15]}),
            make_command("place_on", 2, {"target_xyz": [0.47, 0.10, 0.080], "release": True}),
            make_command("lift", 2, {"delta_z": 0.08}),
        ]:
            res = hal.execute_sync(cmd, timeout_s=6.0)
            assert res.status == "completed", (cmd.name, res)
        ok_stack, info_stack = hal.check_goal()
        assert ok_stack, f"stack_red_on_blue failed: {info_stack}"


# ------------------------------------------------------------------
# 6. Safety Flush Stops (L1 / L2 / L3) & Fault Injection Hooks
# ------------------------------------------------------------------
def test_safety_stops_soft_hold_compliant_retract_hard_estop() -> None:
    with MuJoCoWallClockHAL(task_id="pick_red_cube_to_blue_zone") as hal:
        # L1: soft_hold interrupts in-flight motion cleanly and decelerates to rest
        cmd1 = make_command("move_to", 1, {"target_xyz": [0.58, 0.22, 0.14]})
        hal.send_motion(cmd1)
        time.sleep(0.25)
        st_hold = hal.soft_hold("target_moved")
        assert st_hold.motion_mode == "soft_hold"
        assert st_hold.in_flight_cmd is None
        assert hal.wait_for_cmd(cmd1.cmd_id, timeout_s=1.0).status == "aborted"
        time.sleep(0.20)
        assert hal.get_state().eef_speed_mps < 0.02

        # L2: force spike + compliant_retract lifts +z & shifts -x, then clears injected force
        hal.inject_force_spike([0.0, 0.0, 10.5, 0.0, 0.0, 0.0], duration_ms=1500.0)
        st_spike = hal.get_state()
        assert st_spike.force_norm_n() >= 10.0

        z_before = st_spike.eef_pose[2]
        x_before = st_spike.eef_pose[0]
        st_ret = hal.compliant_retract(distance_m=0.05, reason="force_spike_10n")
        assert st_ret.motion_mode == "compliant_retract"
        time.sleep(0.65)
        st_after = hal.get_state()
        assert st_after.eef_pose[2] >= z_before + 0.035, (z_before, st_after.eef_pose[2])
        assert st_after.eef_pose[0] <= x_before - 0.008, (x_before, st_after.eef_pose[0])
        assert st_after.force_norm_n() < 2.0, f"expected injected force cleared after retract, got {st_after.force_norm_n()}"

        # L3: hard_estop locks immediately and blocks new motions until reset/clear
        cmd2 = make_command("move_to", 2, {"target_xyz": [0.40, -0.15, 0.14]})
        hal.send_motion(cmd2)
        time.sleep(0.20)
        st_stop = hal.hard_estop("emergency_test")
        assert st_stop.motion_mode == "estop"
        assert st_stop.eef_speed_mps == pytest.approx(0.0, abs=1e-4)
        assert hal.wait_for_cmd(cmd2.cmd_id, timeout_s=1.0).status == "aborted"

        blocked = hal.send_motion(make_command("move_to", 2, {"target_xyz": [0.45, 0.0, 0.20]}))
        assert blocked.status == "aborted"
        hal.clear_estop()
        assert hal.get_state().motion_mode == "idle"


def test_fault_injection_teleport_and_camera_occlusion() -> None:
    with MuJoCoWallClockHAL(task_id="pick_red_cube_to_blue_zone") as hal:
        time.sleep(0.08)
        n0, c0 = _backproject_red_centroid(hal.get_rgbd_frames()["agentview"])
        assert n0 >= 40

        # 1. Object teleport physically shifts MuJoCo freejoint -> reflected in live RGB-D render
        new_pos = hal.inject_object_teleport("red_cube", (0.06, 0.08, 0.0))
        assert new_pos[0] == pytest.approx(0.50, abs=1e-3)
        assert new_pos[1] == pytest.approx(-0.05, abs=1e-3)
        time.sleep(0.10)  # let >=2 render cycles refresh RGB-D
        n1, c1 = _backproject_red_centroid(hal.get_rgbd_frames()["agentview"])
        assert n1 >= 40
        assert (c1[0] - c0[0]) == pytest.approx(0.06, abs=0.02)
        assert (c1[1] - c0[1]) == pytest.approx(0.08, abs=0.02)

        # 2. Camera occlusion blacks out agentview at sensor layer while wrist stays live, then recovers
        hal.inject_camera_occlusion("agentview", duration_ms=250.0)
        frames_occ = hal.get_rgbd_frames()
        assert float(frames_occ["agentview"].rgb.mean()) == 0.0
        assert float(frames_occ["agentview"].depth.max()) == 0.0
        assert float(frames_occ["wrist"].rgb.mean()) > 5.0

        time.sleep(0.35)
        frames_rec = hal.get_rgbd_frames()
        assert float(frames_rec["agentview"].rgb.mean()) > 10.0
        assert float(frames_rec["agentview"].depth.max()) > 0.2
