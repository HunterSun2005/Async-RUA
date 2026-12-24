"""Phase A regression tests using the detached 20 Hz adapter and offline evaluation."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from async_rua import runner
from async_rua.contracts.types import SceneObject
from async_rua.contracts.types_v3 import SceneObjectV3
from async_rua.eval import cli, preflight
from async_rua.eval.attribution import FailureTaxonomy
from async_rua.eval.runners.g0_offline import score_diagnostic_slices
from async_rua.primitives import make_command
from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.sim_wallclock import libero_adapter as la
from async_rua.tools.eval_gates_v3 import G0_LIMITS_V26, _bound_position, evaluate_g0


def _dispatch(hal, name, **args):
    cmd = make_command(name, 1, args)
    result = hal.send_motion(cmd)
    assert result.status == "accepted", result
    return cmd.cmd_id


def _tick(hal):
    assert hal._step_once_on_sim_thread()[0]
    return hal.get_state()


@pytest.mark.parametrize("width,steps", [(0.05, 3), (0.0, 8), (0.07, 0)])
def test_preopen_holds_tcp_until_width_or_timeout(width, steps):
    hal = la.LiberoRuaHarnessAdapter()
    hal._gripper_width = width
    hal._target_grip_opening = width / 0.08
    start = hal.get_state().eef_pose
    _dispatch(hal, "grasp", target_xyz=[0.35, 0, 0.08])
    for _ in range(steps):
        assert hal._active_exec.phase == "preopen"
        assert _tick(hal).eef_pose == pytest.approx(start)
        assert hal._target_grip_opening == 1.0
    if 0 < steps < 8:
        assert hal.get_state().gripper_width >= 0.072
    assert hal._active_exec.phase == "traj"
    assert hal._active_exec.phase_start_sim_s == pytest.approx(steps * 0.05)
    assert _tick(hal).eef_pose[2] < start[2]


@pytest.mark.parametrize("drop", [0.09, 0.10, 0.12, 0.20])
def test_place_touchdown_speed_and_two_full_stationary_ticks_before_release(drop):
    hal = la.LiberoRuaHarnessAdapter()
    hal._gripper_width = 0.04
    hal._target_grip_opening = 0.5
    hal._is_holding = True
    start = hal._tcp_pose_4x4.copy()
    dest = np.array([0.35, 0, start[2, 3] - drop])
    cmd = _dispatch(hal, "place_on", target_xyz=[0.35, 0, dest[2] - 0.01], z_offset_m=0.01, release=True)
    original = la._SmoothPoseTrajectory([start[:3, 3], dest], start[:3, :3], start[:3, :3],
                                        speed_mps=0.12, use_tail=False)
    z = [start[2, 3]]
    for _ in range(60):
        state = _tick(hal)
        if state.gripper_width > 0.04:
            break
        z.append(state.eef_pose[2])
    else:
        pytest.fail("place_on never opened the gripper")
    assert hal._target_grip_opening == 1.0
    assert (len(z) - 1) <= math.ceil(original.duration_s / 0.05)
    assert z[-4] > dest[2] + 1e-8
    assert z[-3:] == pytest.approx([dest[2]] * 3)
    assert max(-np.diff(z) / 0.05) == pytest.approx(0.14)
    slow = [v for h, v in zip(z, -np.diff(z) / 0.05) if h <= dest[2] + 0.025]
    assert max(slow) == pytest.approx(0.08)
    for _ in range(16):
        if hal._active_exec is None:
            break
        _tick(hal)
    assert hal.wait_for_cmd(cmd, timeout_s=0).status == "completed"


def test_place_lateral_approach_aligns_before_vertical_touchdown():
    hal = la.LiberoRuaHarnessAdapter()
    _dispatch(hal, "place_on", target_xyz=[0.46, -0.05, 0.06])
    traj = hal._active_exec.traj
    for t in np.linspace(0, traj.duration_s, 100):
        pose, velocity, _ = traj.evaluate(t)
        if pose[2, 3] <= 0.085:
            assert pose[:2, 3] == pytest.approx([0.46, -0.05])
            assert np.linalg.norm(velocity) <= 0.08 + 1e-9


def test_place_without_release_preserves_original_motion():
    hal = la.LiberoRuaHarnessAdapter()
    hal._target_grip_opening = 0.5
    hal._gripper_width = 0.04
    _dispatch(hal, "place_on", target_xyz=[0.35, 0, 0.08], release=False)
    assert hal._active_exec.traj.speed_mps == 0.12
    for _ in range(60):
        if hal._active_exec is None:
            break
        assert _tick(hal).gripper_width == pytest.approx(0.04)
    assert hal._active_exec is None


@pytest.mark.parametrize("options,limit", [({}, 10), ({"stop_on_force_n": "6"}, 6)])
def test_soft_touchdown_brakes_at_contact(options, limit):
    hal = la.LiberoRuaHarnessAdapter()
    cmd = _dispatch(hal, "move_to", target_xyz=[0.35, 0, 0.08], stop_on_contact=True, **options)
    for _ in range(4):
        _tick(hal)
    hal.inject_force_spike([0, 0, limit, 0, 0, 0])
    _tick(hal)
    assert hal._active_exec.phase == "traj"
    hal.inject_force_spike([0, 0, limit + 1, 0, 0, 0])
    contact = _tick(hal).eef_pose
    assert contact[2] > 0.08
    assert _tick(hal).eef_pose == pytest.approx(contact)
    result = hal.wait_for_cmd(cmd, timeout_s=0)
    assert (result.status, result.message) == ("completed", "soft_touchdown")
    assert hal.get_state().eef_speed_mps <= 0.03


@pytest.mark.parametrize("z,enabled", [(0.35, True), (0.08, False)])
def test_soft_touchdown_requires_opt_in_and_descent(z, enabled):
    hal = la.LiberoRuaHarnessAdapter()
    _dispatch(hal, "move_to", target_xyz=[0.35, 0, z], stop_on_contact=enabled)
    hal.inject_force_spike([0, 0, 15, 0, 0, 0])
    _tick(hal)
    assert hal._active_exec.phase == "traj"


def test_guarded_descent_retains_contact_monitoring_inside_blend_zone():
    hal = la.LiberoRuaHarnessAdapter()
    cmd = _dispatch(hal, "move_to", target_xyz=[0.35, 0, 0.26], stop_on_contact=True)
    queued = make_command("move_to", 1, {"target_xyz": [0.35, 0, 0.33]})
    assert hal.send_motion(queued).status == "blended"
    assert hal._active_exec.cmd.cmd_id == cmd
    hal.inject_force_spike([0, 0, 11, 0, 0, 0])
    _tick(hal)
    _tick(hal)
    assert hal.wait_for_cmd(cmd, timeout_s=0).message == "soft_touchdown"
    assert hal._active_exec.cmd.cmd_id == queued.cmd_id


@pytest.mark.parametrize("name,force,limit", [
    ("move_to", 0, 4), ("approach_object", 9.9, 4), ("transport_to", 0, 4),
    ("move_to", 10, 2), ("grasp", 0, 2), ("lift", 0, 2),
])
def test_strain_uses_contact_before_synthetic_wrench(name, force, limit):
    hal = la.LiberoRuaHarnessAdapter(robot=SimpleNamespace(straining=lambda: True))
    args = {"delta_z": 0.08} if name == "lift" else {"target_xyz": [0.35, 0, 0.08]}
    cmd = _dispatch(hal, name, **args)
    hal.inject_force_spike([0, 0, force, 0, 0, 0])
    for _ in range(limit - 1):
        assert _tick(hal).force_norm_n() >= 12
        assert hal._active_exec is not None
    _tick(hal)
    result = hal.wait_for_cmd(cmd, timeout_s=0)
    assert (result.status, result.message) == ("aborted", "motor_strain_limit")
    assert la.DEFAULT_CRUISE_SPEED_MPS == 0.22
    assert la.ARM_TURN_RAD_S == math.radians(60)


def test_perception_workspace_compatibility(monkeypatch):
    app = runner.AsyncRUARunner(runner.RunnerConfig(hal_backend="libero"), hal=object())
    monkeypatch.setattr(runner, "PerceptionConfig", lambda *, seed: seed)
    assert app._perception_config(seed=1) == 1
    monkeypatch.setattr(runner, "PerceptionConfig", lambda *, workspace_bounds=None: workspace_bounds)
    assert app._perception_config() == {"x": (0, 0.95), "y": (-0.60, 0.60), "z": (-0.05, 0.85)}
    app.config.hal_backend = "mujoco"
    assert app._perception_config() is None


def _object(i, label):
    obj = SceneObject(str(i), label, (0.4, 0, 0.05), (0, 0, 0, 1), (0.05, 0.05, 0.04), 1, 0, "tracked")
    return SceneObjectV3.from_v1(obj, short_id=f"o{i}")


def test_v26_cached_geometry_and_strict_pixel_diagnostics():
    row = dict(ground_truth="grasp(px(agentview,10,20))", prediction="grasp(px(agent,77,20))",
               pixel_hits={"agentview:10:20": [0.4, 0, 0.1]})
    historical = evaluate_g0([row], profile="v26")
    m = historical["metrics"]
    assert historical["checks"].keys() == G0_LIMITS_V26.keys()
    assert m["geom_bound_pairs"] == 1 and m["geom_err_bound_contact_median_cm"] == 0
    assert m["pixel_pairs"] == 1 and m["pixel_exact_hit_rate"] == 0
    assert m["pixel_dist_px_p50"] == m["pixel_dist_px_p90"] == 67
    assert m["keep_append_f1"] == 1 and m["keep_support_pos"] == m["done_support_pos"] == 0
    strict = evaluate_g0([row], profile="v27_strict")
    assert strict["metrics"]["geom_bound_pairs"] == 0
    assert strict["v27_strict"] == historical["v27_strict"]
    close = dict(row, prediction="grasp(px(agentview,13,24))")
    wrist = dict(row, prediction="grasp(px(wrist,10,20))")
    m = evaluate_g0([row, close, wrist], profile="v26")["metrics"]
    assert m["pixel_pairs"] == 2 and m["pixel_exact_hit_rate"] == 0.5
    assert m["pixel_dist_px_p50"] == 36 and m["pixel_dist_px_p90"] == 67


def test_label_split_support_and_historical_container_geometry():
    objects = [_object(1, "cup"), _object(2, "cup"), _object(3, "basket")]
    rows = [
        dict(ground_truth="grasp(o1)", prediction="grasp(o2)", objects=objects),
        dict(ground_truth="place(o3)", prediction="place(o3)", scene_objects=objects),
        dict(ground_truth="done()", prediction="done()"),
        dict(ground_truth="keep()", prediction="keep()"),
    ]
    m = evaluate_g0(rows, profile="v26")["metrics"]
    assert m["ref_obj_acc"] == 0.5
    assert m["ref_obj_acc_duplicate"] == 0 and m["ref_obj_acc_unique"] == 1
    assert m["done_support_pos"] == m["keep_support_pos"] == 1
    assert m["pixel_pairs"] == 0 and m["pixel_exact_hit_rate"] is None
    assert _bound_position(parse_action_line("move(o3.center)"), dict(objects=objects, holding=True)) == (
        0.4, 0, 0.05
    )


@pytest.mark.parametrize("side", ["front", "back", "left", "right"])
def test_camera_rims_keep_physical_distance_and_v26_equivalence(side):
    cup = _object(1, "cup")
    cup.anchors[f"rim_{side}"] = (0.42, 0, 0.07)
    row = dict(objects=[cup], ground_truth=f"grasp(o1.rim_{side})", prediction="grasp(o1.rim_north)")
    assert _bound_position(parse_action_line("grasp(o1.rim_nearest)"), row) == pytest.approx((0.42, 0, 0.07))
    cup.anchors["rim_north"] = (0.38, 0, 0.07)
    m = evaluate_g0([row], profile="v26")["metrics"]
    assert m["ref_acc"] == 1 and m["ref_acc_strict"] == 0
    assert m["geom_err_bound_contact_median_cm"] == pytest.approx(4)
    assert evaluate_g0([row], profile="v27_strict")["metrics"]["ref_acc"] == 0


def test_pixel_diagnostic_denominators():
    pixel = "grasp(px(agentview,20,30))"
    rows = [
        dict(ground_truth=pixel, prediction=pixel if i < 10 or 12 <= i < 25 else "keep()",
             diagnostic_turn=i < 12, augmentation="px_missing_target")
        for i in range(31)
    ]
    rows.append(dict(rows[0], ground_truth="keep()"))
    report = score_diagnostic_slices(rows)
    for key, n, hits in [("px_missing_target", 31, 23), ("px_missing_target_diag_only", 12, 10)]:
        assert report[key]["n"] == n
        assert report[key]["px_emit_rate"] == hits / n


def _event(kind, epoch=1, **payload):
    return dict(event_type=kind, epoch_id=epoch, payload=payload)


@pytest.mark.parametrize("payload", [{}, {"seg_id": "s1"}])
def test_ref_ambiguous_flush_is_one_failure(payload):
    bind = _event("bind_failed", seg_id="s1", reason="ref_ambiguous")
    flush = _event("flush_triggered", 2, old_epoch=1, new_epoch=2, level="L0_REPLAN",
                   reason="ref_ambiguous", **payload)
    assert FailureTaxonomy.classify({}, [bind, flush])["primary"] == "unknown_residual"
    for epoch, seg in [(2, "s1"), (1, "s2")]:
        other = _event("bind_failed", epoch, seg_id=seg, reason="ref_ambiguous")
        assert FailureTaxonomy.classify({}, [bind, flush, other])["primary"] == "ref_ambiguous_drift"


def test_l2_recovery_requires_current_epoch_actuation_and_distinct_subgoal():
    events = [
        _event("flush_triggered", 2, level="L2_COMPLIANT_ABORT", new_epoch=2),
        _event("settled", 1, name="move", outcome="done"),
        _event("seg_lifecycle", 2, name="keep", state="done"),
        _event("settled", 2, name="look", outcome="done"),
        _event("settled", 2, name="wait", outcome="done"),
        _event("settled", 2, name="other", tier="T0_READONLY", outcome="done"),
        _event("settled", 2, name="grasp", outcome="failed"),
    ]
    result = FailureTaxonomy.classify({}, events)
    assert result["primary"] == "l2_collision_unrecovered"
    assert result["l2_recovered"] == result["l2_actuation_resumed"] == result["l2_subgoal_recovered"] == 0
    events.append(_event("settled", 2, name="move", outcome="done"))
    result = FailureTaxonomy.classify({}, events)
    assert result["l2_recovered"] == result["l2_actuation_resumed"] == 1
    assert result["l2_subgoal_recovered"] == 0
    events.append(_event("settled", 2, name="grasp", outcome="done", holding=True))
    result = FailureTaxonomy.classify({"success": True}, events)
    assert result["primary"] is None
    assert result["l2_attempts"] == result["l2_actuation_resumed"] == result["l2_subgoal_recovered"] == 1


@pytest.mark.parametrize("command", ["g2", "g3"])
def test_realtime_preflight_and_override_archive(command, monkeypatch, tmp_path):
    calls = []

    def check(args, profile):
        calls.append(profile)
        return dict(ok=args.allow_foreign_gpu, contamination_flag="dirty", foreign_pids=[42],
                    apps=[dict(pid=42, foreign=True)], errors=[] if args.allow_foreign_gpu else ["foreign"])

    monkeypatch.setattr(cli, "_preflight", check)
    monkeypatch.setattr(cli, "_git", lambda op, *a: "123456789" if op == "rev-parse" else "")
    monkeypatch.setattr(cli, "_runner", lambda name: lambda **kw: dict(
        results=[dict(task_id="task", success=True, details=dict(policy_ttfa_s=1, overlap_v2=0.9))],
        gate_report=dict(gate=command.upper(), passed=True, metrics={}),
    ))
    args = [command, "--root", str(tmp_path), "--lock-path", str(tmp_path / "lock")]
    with pytest.raises(SystemExit):
        cli.main(args)
    assert cli.main(args + ["--allow-foreign-gpu"]) == 0
    assert calls == ["realtime", "realtime"]
    path, = tmp_path.glob("*/*/*/run_meta.json")
    meta = json.loads(path.read_text())
    assert meta["eligible_for_release"] is False
    assert meta["contamination"]["foreign_pids"] == [42]
    assert meta["contamination"]["apps"][0]["foreign"]
    monkeypatch.setattr(cli, "_preflight", lambda *a: dict(ok=True, contamination_flag="clean"))
    assert cli.main(args + ["--resume", str(path.parent)]) == 0
    meta = json.loads(path.read_text())
    assert meta["eligible_for_release"] is False
    assert meta["contamination"]["history"][0]["foreign_pids"] == [42]


def test_dirty_or_unchecked_runs_are_ineligible():
    clean = dict(ok=True, contamination_flag="clean")
    assert preflight.eligible_for_release(clean, git_dirty=False)
    assert not preflight.eligible_for_release(clean, git_dirty=True)
    assert not preflight.eligible_for_release({}, git_dirty=False)


@pytest.mark.parametrize("dirty", [True, False])
def test_git_status_is_applied_to_clean_gpu_archive(tmp_path, monkeypatch, dirty):
    monkeypatch.setattr(cli, "_git", lambda op, *a: "123456789" if op == "rev-parse" else (" M file" if dirty else ""))
    args = cli._parser().parse_args(["g2", "--root", str(tmp_path)])
    run, _ = cli._new_run(args, cli.get_suite("g2_core10"), dict(ok=True, contamination_flag="clean"))
    meta = json.loads((run / "run_meta.json").read_text())
    assert meta["git_dirty"] is dirty
    assert meta["eligible_for_release"] is (not dirty)
