"""Localize the workcell in one RGB-D frame and execute the coupled seal grasp."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from async_rua.contracts import ActionCommand, RGBDFrame, make_id
from async_rua.perception_daemon import Sam3Segmenter, back_project_pixels, valid_depth_mask
from async_rua.sim_wallclock.fr3_workcell_adapter import FINGERTIP_OFFSET_M

from .staged_3w_hal import Experimental3WMultiArmHAL

XYZ = tuple[float, float, float]
SEAL_BACKOFF_M = 0.0455
SEAL = "small green object"
FIXTURE = "grey box"
COVER = "white box"


@dataclass(frozen=True)
class WorkcellObjects:
    seal_xyz: XYZ
    seal_span: XYZ
    fixture_top_xyz: XYZ
    fixture_top_z: float
    cover_world_xyz: XYZ
    cover_home_left_base_xyz: XYZ


def _clouds(frame: RGBDFrame, sam3_url: str, prompts: list[str]) -> dict[str, np.ndarray]:
    with Sam3Segmenter(url=sam3_url, prompt_fallback=False, min_score=0.22) as segmenter:
        detections = segmenter.segment(frame, expected_labels=prompts)
    clouds = {}
    valid = valid_depth_mask(frame.depth)
    for cue in prompts:
        candidates = (d for d in detections if d.label == cue)
        best = max(candidates, key=lambda d: d.score, default=None)
        if best is None:
            raise RuntimeError(f"SAM3 missed {cue!r} in agentview")
        v, u = np.nonzero(valid & best.mask)
        if not len(u):
            raise RuntimeError(f"No valid depth for {cue!r} in agentview")
        clouds[cue] = back_project_pixels(u, v, frame.depth[v, u], frame.calibration)
    return clouds


def _box(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.percentile(points, [5, 95], axis=0)
    return (lo + hi) / 2, hi - lo


def _top(points: np.ndarray) -> np.ndarray:
    top_z = np.percentile(points[:, 2], 95)
    center, _ = _box(points[points[:, 2] >= top_z - 0.010])
    center[2] = top_z
    return center


def _cover_center(points: np.ndarray) -> np.ndarray:
    # The visible side walls bias XY. Use the lid for XY and the whole
    # cover's vertical extent for the center remembered by the policy.
    center = _top(points)
    center[2] = _box(points)[0][2]
    return center


def measure_cover_world(frame: RGBDFrame, sam3_url: str) -> np.ndarray:
    """Re-measure the cover alone for the final visual home error."""
    return _cover_center(_clouds(frame, sam3_url, [COVER])[COVER])


def locate_workcell_objects(hal: Experimental3WMultiArmHAL, sam3_url: str) -> WorkcellObjects:
    if hal.coordinate_frame != "world":
        raise ValueError("The coupled sequence requires world-frame camera calibration")
    frame = hal.get_rgbd_frames()["agentview"]
    clouds = _clouds(frame, sam3_url, [SEAL, FIXTURE, COVER])
    seal, span = _box(clouds[SEAL])
    fixture = _top(clouds[FIXTURE])
    cover = _cover_center(clouds[COVER])
    offset, axes = hal._frame_transform("world", "left_base")
    home = offset + axes @ cover
    return WorkcellObjects(tuple(seal), tuple(span), tuple(fixture), float(fixture[2]), tuple(cover), tuple(home))


def _seal_commands(hal: Experimental3WMultiArmHAL, objects: WorkcellObjects):
    from rua_harness.benches.pose import rotation_of

    sx, sy, _ = objects.seal_xyz
    half_x = objects.seal_span[0] * 0.5 + 0.001
    fx, fy, _ = objects.fixture_top_xyz
    top = objects.fixture_top_z
    # name, center x/y, half separation, contact height, world-X drape tilt (deg), post-motion opening
    # Positive tilt_x lowers the -Y edge below the boss rim to hook it while raising the +Y edge above the boss cap.
    # fmt: off
    contacts = (
        ("pre",    sx, sy,         0.080,  0.080,        0.0, 0.28),
        ("over",   sx, sy,         half_x, 0.025,        0.0, None),
        ("desc",   sx, sy,         half_x, 0.002,        0.0, 0.0),
        ("lift",   sx, sy,         0.025,  0.015,        0.0, None),
        ("str",    sx, sy,         0.029,  0.082,        0.0, None),
        ("carry",  fx, fy - 0.008, 0.0295, top + 0.030, 22.0, None),
        ("hook",   fx, fy - 0.008, 0.0295, top + 0.0025,22.0, None),
        ("drape",  fx, fy + 0.010, 0.0295, top + 0.004, 14.0, None),
        ("settle", fx, fy + 0.005, 0.0305, top - 0.0005, 2.0, None),
        ("seat",   fx, fy + 0.002, 0.0305, top - 0.0005, 2.0, 0.28),
        ("up",     fx, fy + 0.002, 0.032,  top + 0.045,  0.0, None),
        ("pull",   fx, fy,         0.068,  top + 0.045,  0.0, None),
    )
    # fmt: on
    axes = {arm: hal._frame_transform(f"{arm}_base", "world")[1] for arm in ("left", "right")}
    tilted = {
        "left": axes["left"] @ rotation_of(117.0, 0.0, 0.0),
        "right": axes["right"] @ rotation_of(63.0, 0.0, 0.0),
    }

    def command(arm, tip, rot, grip):
        args = {"target_xyz": list(tip), "quat_xyzw": Rotation.from_matrix(rot).as_quat().tolist()}
        if grip is not None:
            args.update(grip=grip, grip_steps=22 if grip == 0.0 else 12)
        return ActionCommand(make_id(arm), hal.get_arm_min_epoch(arm), "T2_BARRIER", "move_to", args)

    for name, x, y, dx, z, tilt_x_deg, grip in contacts:
        pair = {}
        drape_rot = Rotation.from_euler("x", tilt_x_deg, degrees=True).as_matrix() if tilt_x_deg else np.eye(3)
        for arm, sign in (("left", -1), ("right", 1)):
            rot = drape_rot @ tilted[arm]
            contact = np.array([x + sign * dx, y, z])
            pinch = contact - SEAL_BACKOFF_M * rot[:, 0]
            tip = pinch + FINGERTIP_OFFSET_M * rot[:, 0]
            pair[arm] = command(arm, tip, rot, grip)
        yield name, pair

    park = {"left": [0.02, 0.22, 0.35], "right": [0.82, 0.24, 0.40]}
    yield "park", {arm: command(arm, tip, axes[arm] @ rotation_of(90.0, 0.0, 0.0), 1.0) for arm, tip in park.items()}


def run_stage1_to_4_seal_on_fixture(
    hal: Experimental3WMultiArmHAL,
    workcell_objs: WorkcellObjects,
    *,
    timeout_s: float = 45.0,
) -> dict:
    """Wait for each coupled barrier and retain diagnostics even on a failed approach."""
    trace = []
    for name, pair in _seal_commands(hal, workcell_objs):
        group = hal.send_coupled_motion(pair, allow_close_approach=True)
        result = hal.wait_for_cmd(group.group_cmd_id, timeout_s=timeout_s)
        trace.append(
            {
                "name": name,
                "targets": {arm: cmd.args for arm, cmd in pair.items()},
                "result": result.to_dict(),
                "progress": hal.progress,
            }
        )
        if result.status != "completed":
            hal.soft_hold_arm("left", f"{name}_failed")
            return {"success": False, "failed_motion": name, "trace": trace, "progress": hal.progress}

    m = hal.progress
    arms = hal.get_arm_states()
    parked = all(s.motion_mode == "idle" and s.in_flight_cmd is None and not s.is_holding_object for s in arms.values())
    success = (
        m["stage"] == "on_fixture"
        and m["on_fixture"]
        and m["released"]
        and not (m["left_grasp"] or m["right_grasp"])
        and parked
    )
    return {
        "success": bool(success),
        "trace": trace,
        "progress": m,
        "arms": {arm: state.to_dict() for arm, state in arms.items()},
    }
