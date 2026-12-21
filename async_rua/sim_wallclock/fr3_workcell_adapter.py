"""Single-arm (left FR3) wall-clock RobotHAL adapter for the dual-FR3 MuJoCo 3W workcell.

Imports `/data0/wx/Agent/Fast-RUA/examples/mujoco` strictly read-only without modifying
any files outside `async_rua/`. Exposes the left FR3 + Robotiq 2F-85 in left-arm base
coordinates (`left_base`) with square center-cropped `720x720` RGB-D frames, exact
pinhole `CameraCalibration`, MuJoCo geometry `robot_mask`, fingertip TCP offset
calibration (`43 mm` below `gripper_pinch`), and single-arm lid-capping milestones
(`cover_held -> cover_lifted -> aligned -> cover_in_fixture`).
"""
from __future__ import annotations

import io
import math
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from async_rua.contracts.types import (
    ActionCommand,
    CameraCalibration,
    CommandResult,
    InFlightStatus,
    RGBDFrame,
    RobotState,
    TaskSpec,
    now_ns,
)

DEFAULT_WORKCELL_DIR = Path("/data0/wx/Agent/Fast-RUA/examples/mujoco")
DEFAULT_HARNESS_SRC = Path("/data0/wx/Agent/Fast-RUA/harness/src")

# Custom STEP 2F-85 fingertips extend ~33 mm below gripper_pinch when grasping lid_top cleanly.
FINGERTIP_OFFSET_M: float = 0.033
GRIPPER_MAX_WIDTH_M: float = 0.085
DEFAULT_CONTROL_HZ: float = 20.0
DEFAULT_SPEED_MPS: float = 0.14
DEFAULT_MAX_STEPS: int = 300
CORNER_BLEND_REM_MS: float = 240.0
CORNER_BLEND_RADIUS_M: float = 0.025

# Safe left-arm fingertip TCP workspace bounds in left_base (metres).
LEFT_WORKSPACE_MIN = np.array([0.12, -0.68, 0.005], dtype=np.float64)
LEFT_WORKSPACE_MAX = np.array([0.78, 0.25, 0.62], dtype=np.float64)

ClockMode = Literal["eval_pause_idle", "wallclock_realtime"]


def _ensure_workcell_imports(workcell_dir: Path, harness_src: Path) -> None:
    for p in (str(workcell_dir), str(harness_src)):
        if p not in sys.path and Path(p).is_dir():
            sys.path.insert(0, p)


def _encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _clamp_tcp(xyz: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(xyz, dtype=np.float64), LEFT_WORKSPACE_MIN, LEFT_WORKSPACE_MAX)


@dataclass
class _ActiveMotion:
    cmd: ActionCommand
    started_ns: int
    waypoints_tcp: list[np.ndarray]
    target_rot_left: np.ndarray  # 3x3 tool frame (col0=approach, col1=closing) in left_base
    post_grip: Optional[float] = None  # 0.0=close, 1.0=open after trajectory
    pre_open: bool = False
    seg_idx: int = 0
    seg_start_pos: Optional[np.ndarray] = None
    seg_progress_steps: int = 0
    seg_total_steps: int = 1
    phase: Literal["traj", "grip", "settle", "wait"] = "traj"
    phase_steps: int = 0
    phase_limit_steps: int = 1
    planned_end_pose: Optional[list[float]] = None
    total_est_steps: int = 20
    elapsed_steps: int = 0


class Fr3WorkcellWallClockHAL:
    """Single-arm (left FR3) RobotHAL wrapping the read-only 3W MuJoCo workcell."""

    def __init__(
        self,
        *,
        workcell_dir: Path | str = DEFAULT_WORKCELL_DIR,
        harness_src: Path | str = DEFAULT_HARNESS_SRC,
        clock_mode: ClockMode = "eval_pause_idle",
        control_hz: float = DEFAULT_CONTROL_HZ,
        max_steps: int = DEFAULT_MAX_STEPS,
        render_size: tuple[int, int] = (1280, 720),
        crop_square: bool = True,
        jpeg_quality: int = 85,
        pedestal: bool = False,
        default_yaw_deg: float = 0.0,
        record_frames_dir: Optional[Path | str] = None,
        record_frame_stride: int = 5,
    ) -> None:
        self._workcell_dir = Path(workcell_dir)
        self._harness_src = Path(harness_src)
        self.clock_mode: ClockMode = clock_mode
        self._control_hz = float(control_hz)
        self._control_dt = 1.0 / self._control_hz
        self._max_steps = int(max_steps)
        self._render_size = tuple(render_size)
        self._crop_square = bool(crop_square)
        self._jpeg_quality = int(jpeg_quality)
        self._pedestal = bool(pedestal)
        self._default_yaw_deg = float(default_yaw_deg)
        self._record_frames_dir = Path(record_frames_dir) if record_frames_dir else None
        self._record_frame_stride = max(1, int(record_frame_stride))
        self._recorded_frames: list[tuple[int, np.ndarray, np.ndarray]] = []

        self._lock = threading.RLock()
        self._frame_lock = threading.RLock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._env: Any = None
        self._tool: Any = None
        self._adapter: Any = None
        self._rotation_of: Any = None
        self._site_to_tool: Optional[np.ndarray] = None
        self._arm_ctrl_left: slice = slice(0, 7)
        self._arm_qpos_left: slice = slice(0, 7)
        self._grip_ctrl_left: int = 7
        self._arm_ctrl_right: slice = slice(8, 15)
        self._grip_ctrl_right: int = 15
        self._right_home_q: Optional[np.ndarray] = None
        self._task_metrics_fn: Any = None
        self._pad_loads_fn: Any = None

        self._min_epoch_id: int = 1
        self._motion_mode: Literal["idle", "moving", "soft_hold", "compliant_retract", "estop"] = "idle"
        self._estop_latched: bool = False
        self._grip_goal: float = 1.0  # 1.0 open, 0.0 closed
        self._steps: int = 0
        self._frame_seq: int = 0
        self._active: Optional[_ActiveMotion] = None
        self._queued_blend: Optional[ActionCommand] = None
        self._cmd_results: dict[str, CommandResult] = {}
        self._cmd_events: dict[str, threading.Event] = {}
        self._latest_state: Optional[RobotState] = None
        self._latest_frames: dict[str, RGBDFrame] = {}
        self._prev_tcp_pos: Optional[np.ndarray] = None
        self._eef_vel = np.zeros(6, dtype=np.float64)
        self._milestones_seen: dict[str, bool] = {
            "cover_held": False,
            "cover_lifted": False,
            "aligned": False,
            "cover_in_fixture": False,
        }
        self._thread_error: Optional[BaseException] = None
        self._ready_event = threading.Event()

    # ------------------------------------------------------------------
    # Epoch fencing
    # ------------------------------------------------------------------
    @property
    def min_epoch_id(self) -> int:
        with self._lock:
            return self._min_epoch_id

    @property
    def workspace_bounds(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Left FR3 arm fingertip safety box in `left_base` metres for EpochFlushGuard."""
        return (
            (float(LEFT_WORKSPACE_MIN[0]) - 0.04, float(LEFT_WORKSPACE_MAX[0]) + 0.04),
            (float(LEFT_WORKSPACE_MIN[1]) - 0.04, float(LEFT_WORKSPACE_MAX[1]) + 0.04),
            (-0.02, float(LEFT_WORKSPACE_MAX[2]) + 0.05),
        )

    @property
    def guard_overrides(self) -> dict[str, Any]:
        """Force/workspace calibration matching the stiff solref=0.005 FR3 3W workcell."""
        return {
            "workspace_bounds": self.workspace_bounds,
            "default_l2_force_limit_n": 80.0,
            "l3_force_limit_n": 250.0,
            "l3_consecutive_breaches": 3,
            "primitive_force_limits": {
                "grasp": 180.0,
                "place_on": 150.0,
                "compliant_insert": 150.0,
                "push_pull": 150.0,
            },
        }

    def bump_min_epoch(self, new_epoch: int) -> int:
        with self._lock:
            self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            if self._queued_blend is not None and self._queued_blend.epoch_id < self._min_epoch_id:
                self._abort_queued_locked("stale_epoch")
            return self._min_epoch_id

    def reset_min_epoch(self, epoch: int = 1) -> None:
        with self._lock:
            self._min_epoch_id = max(1, int(epoch))

    def is_episode_over(self) -> bool:
        with self._lock:
            return self._steps >= self._max_steps or self._estop_latched

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._stop_event.clear()
            self._ready_event.clear()
            self._thread_error = None
            self._running = True
            self._thread = threading.Thread(
                target=self._sim_loop,
                name="async-rua-fr3-workcell",
                daemon=True,
            )
            self._thread.start()
        if not self._ready_event.wait(timeout=30.0):
            raise TimeoutError("Fr3WorkcellWallClockHAL failed to initialize within 30s")
        if self._thread_error is not None:
            raise RuntimeError(f"Fr3WorkcellWallClockHAL init failed: {self._thread_error}") from self._thread_error

    def stop(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5.0)
        self.flush_recorded_frames()
        with self._lock:
            self._running = False
            self._thread = None

    def close(self) -> None:
        self.stop()

    def reset(self, task_spec: Optional[TaskSpec] = None) -> RobotState:
        if not self._running:
            self.start()
        with self._lock:
            self._abort_active_locked("reset")
            self._abort_queued_locked("reset")
            self._estop_latched = False
            self._motion_mode = "idle"
            self._min_epoch_id = 1
            self._grip_goal = 1.0
            self._steps = 0
            self._recorded_frames.clear()
            self._cmd_results.clear()
            self._cmd_events.clear()
            self._milestones_seen = {k: False for k in self._milestones_seen}
            self._reset_requested = True
            self._reset_done = threading.Event()
        self._reset_done.wait(timeout=15.0)
        return self.get_state()

    # ------------------------------------------------------------------
    # Simulator thread initialization & loop
    # ------------------------------------------------------------------
    def _init_sim_on_thread(self) -> None:
        _ensure_workcell_imports(self._workcell_dir, self._harness_src)
        from harness_adapter import HarnessAdapter, SITE_TO_TOOL  # type: ignore[import-not-found]
        from libero_env import ARM_CTRL, ARM_QPOS, FastRuaLiberoMujocoEnv, GRIPPER_CTRL  # type: ignore[import-not-found]
        from mujoco_tool import MujocoRuaHarnessTool  # type: ignore[import-not-found]
        from native_session import pad_loads  # type: ignore[import-not-found]
        from rua_harness.benches.pose import rotation_of  # type: ignore[import-not-found]
        from task_3w_seal import task_metrics  # type: ignore[import-not-found]

        self._env = FastRuaLiberoMujocoEnv(
            render_size=self._render_size,
            images=True,
            pedestal=self._pedestal,
        )
        self._tool = MujocoRuaHarnessTool(self._env)
        self._adapter = HarnessAdapter(self._tool)
        self._rotation_of = rotation_of
        self._site_to_tool = SITE_TO_TOOL.copy()
        self._arm_ctrl_left = ARM_CTRL["left"]
        self._arm_qpos_left = ARM_QPOS["left"]
        self._grip_ctrl_left = GRIPPER_CTRL["left"]
        self._arm_ctrl_right = ARM_CTRL["right"]
        self._grip_ctrl_right = GRIPPER_CTRL["right"]
        self._task_metrics_fn = task_metrics
        self._pad_loads_fn = pad_loads
        self._left_gripper_bodies: set[int] = {
            b
            for b in range(self._env.model.nbody)
            if "gripper" in self._env.model.body(b).name
            and not self._env.model.body(b).name.startswith("right_")
        }
        self._right_home_q = self._env.data.qpos[ARM_QPOS["right"]].copy()
        self._reset_requested = False
        self._reset_done = threading.Event()
        self._reset_done.set()

        if self._record_frames_dir is not None:
            self._record_frames_dir.mkdir(parents=True, exist_ok=True)

        self._capture_frames_on_thread()
        with self._lock:
            self._latest_state = self._build_state_locked(now_ns())

    def _sim_loop(self) -> None:
        try:
            self._init_sim_on_thread()
        except BaseException as exc:
            self._thread_error = exc
            self._ready_event.set()
            return
        self._ready_event.set()

        substeps = max(1, round(self._control_dt / self._env.model.opt.timestep))
        try:
            while not self._stop_event.is_set():
                t0 = time.monotonic()
                do_reset = False
                with self._lock:
                    if self._reset_requested:
                        self._reset_requested = False
                        do_reset = True
                if do_reset:
                    self._env.reset()
                    self._right_home_q = self._env.data.qpos[slice(15, 22)].copy()
                    self._prev_tcp_pos = None
                    self._capture_frames_on_thread()
                    with self._lock:
                        self._latest_state = self._build_state_locked(now_ns())
                        self._reset_done.set()
                    continue

                stepped = False
                with self._lock:
                    should_step = (
                        not self._estop_latched
                        and self._steps < self._max_steps
                        and (self.clock_mode == "wallclock_realtime" or self._active is not None)
                    )
                    if should_step:
                        self._step_control_locked(substeps)
                        stepped = True

                if stepped:
                    self._capture_frames_on_thread()
                    with self._lock:
                        self._latest_state = self._build_state_locked(now_ns())
                    if self._record_frames_dir is not None and (
                        self._steps % self._record_frame_stride == 0 or self._steps == 1
                    ):
                        self._dump_debug_frame()

                elapsed = time.monotonic() - t0
                sleep_s = max(0.002, self._control_dt - elapsed)
                self._stop_event.wait(sleep_s)
        except BaseException as exc:
            self._thread_error = exc
        finally:
            if self._env is not None:
                try:
                    self._env.close()
                except Exception:
                    pass

    def _dump_debug_frame(self) -> None:
        if self._record_frames_dir is None:
            return
        with self._frame_lock:
            ag = self._latest_frames.get("agentview")
            wr = self._latest_frames.get("wrist")
        if ag is not None and wr is not None:
            # Buffer in RAM (<0.5 ms) so 20 Hz wallclock_realtime physics has zero disk I/O jitter.
            self._recorded_frames.append((self._steps, ag.rgb.copy(), wr.rgb.copy()))

    def flush_recorded_frames(self) -> int:
        """Write buffered frames to `record_frames_dir` after the episode finishes."""
        if self._record_frames_dir is None or not self._recorded_frames:
            return 0
        self._record_frames_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        while self._recorded_frames:
            step, ag_rgb, wr_rgb = self._recorded_frames.pop(0)
            Image.fromarray(ag_rgb).save(self._record_frames_dir / f"step_{step:04d}_agentview.jpg", quality=88)
            Image.fromarray(wr_rgb).save(self._record_frames_dir / f"step_{step:04d}_wrist.jpg", quality=88)
            n += 1
        return n

    # ------------------------------------------------------------------
    # Kinematics & perception helpers (left_base frame)
    # ------------------------------------------------------------------
    def _measured_tip_left(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(tip_xyz_left, tool_rot_left)` with 43 mm fingertip TCP offset."""
        pinch_pos, tool_rot = self._adapter.measured("left")
        tip_pos = pinch_pos + FINGERTIP_OFFSET_M * tool_rot[:, 0]
        return tip_pos, tool_rot

    def _tip_to_pinch_world_pose(self, tip_xyz_left: np.ndarray, tool_rot_left: np.ndarray) -> np.ndarray:
        """Convert left_base fingertip TCP pose into world-frame `gripper_pinch` 4x4 matrix."""
        origin, axes = self._adapter.base["left"]
        pinch_left = np.asarray(tip_xyz_left, dtype=np.float64) - FINGERTIP_OFFSET_M * tool_rot_left[:, 0]
        pose = np.eye(4, dtype=np.float64)
        pose[:3, 3] = origin + axes @ pinch_left
        pose[:3, :3] = axes @ tool_rot_left @ self._site_to_tool.T
        return pose

    def _gripper_width_m(self) -> float:
        a = self._env.data.body("gripper_left_pad").xpos
        b = self._env.data.body("gripper_right_pad").xpos
        return float(np.clip(np.linalg.norm(a - b) - 0.000235, 0.0, GRIPPER_MAX_WIDTH_M))

    def _pad_wrench_6d(self) -> list[float]:
        """True net external 3D force vector on the left gripper in `left_base` frame.

        Internal pinch forces between opposing 2F-85 pads cancel out vectorially;
        only external table/fixture/payload forces remain (e.g. ~0.53 N when lifting
        the 54 g cover in free air, ~40-60 N during rigid press-fit).
        """
        f_world = np.zeros(3, dtype=np.float64)
        wrench = np.empty(6, dtype=np.float64)
        bodies = getattr(self, "_left_gripper_bodies", ())
        for i, c in enumerate(self._env.data.contact):
            if c.efc_address < 0:
                continue
            b0 = self._env.model.geom_bodyid[c.geom[0]] if c.geom[0] >= 0 else -1
            b1 = self._env.model.geom_bodyid[c.geom[1]] if c.geom[1] >= 0 else -1
            in0, in1 = b0 in bodies, b1 in bodies
            if in0 == in1:
                continue
            mujoco.mj_contactForce(self._env.model, self._env.data, i, wrench)
            rot_c = np.asarray(c.frame, dtype=np.float64).reshape(3, 3)
            f_on_1 = rot_c.T @ wrench[:3]
            f_world += f_on_1 if in1 else -f_on_1
        _origin, axes = self._adapter.base["left"]
        f_left = axes.T @ f_world
        return [float(f_left[0]), float(f_left[1]), float(f_left[2]), 0.0, 0.0, 0.0]

    def _is_holding(self) -> bool:
        width = self._gripper_width_m()
        if self._grip_goal > 0.5 or width <= 0.001:
            return False
        loads = self._pad_loads_fn(self._env.model, self._env.data, "gripper_")
        return bool(min(float(loads[0]), float(loads[1])) > 0.001)

    def _capture_frames_on_thread(self) -> None:
        ts = now_ns()
        self._frame_seq += 1
        seq = self._frame_seq
        origin, axes = self._adapter.base["left"]
        cam_map = (("agentview", "base_camera"), ("wrist", "wrist"))
        built: dict[str, RGBDFrame] = {}
        for out_name, mj_cam in cam_map:
            rgb = self._env.render(mj_cam, depth=False)
            depth = self._env.render(mj_cam, depth=True).astype(np.float32)
            renderer = self._env._renderers[mj_cam]
            renderer.update_scene(self._env.data, camera=mj_cam)
            renderer.enable_segmentation_rendering()
            try:
                seg_img = renderer.render().copy()
            finally:
                renderer.disable_segmentation_rendering()
            geom_ids, obj_types = seg_img[:, :, 0], seg_img[:, :, 1]
            is_geom = (obj_types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom_ids >= 0) & (geom_ids < self._env.model.ngeom)
            robot_mask = np.zeros(rgb.shape[:2], dtype=bool)
            robot_mask[is_geom] = self._env._owners[geom_ids[is_geom]] > 0

            w, h = self._render_size
            c = renderer.scene.camera[0]
            f = float(h * c.frustum_near / (c.frustum_top - c.frustum_bottom))
            cx = float(w / 2 - c.frustum_center * f / c.frustum_near - 0.5)
            cy = float(c.frustum_top * f / c.frustum_near - 0.5)

            if self._crop_square and w > h:
                x0 = (w - h) // 2
                x1 = x0 + h
                rgb = np.ascontiguousarray(rgb[:, x0:x1, :])
                depth = np.ascontiguousarray(depth[:, x0:x1])
                robot_mask = np.ascontiguousarray(robot_mask[:, x0:x1])
                cx -= float(x0)
                w = h

            cam_d = self._env.data.camera(mj_cam)
            eye = axes.T @ (cam_d.xpos - origin)
            rot_c2w = axes.T @ cam_d.xmat.reshape(3, 3)
            ext = np.eye(4, dtype=np.float64)
            ext[:3, :3] = rot_c2w
            ext[:3, 3] = eye
            cal = CameraCalibration(out_name, int(w), int(h), f, f, cx, cy, ext.tolist())
            built[out_name] = RGBDFrame(
                cam_name=out_name,
                monotonic_ns=ts,
                rgb=rgb,
                depth=depth,
                rgb_jpeg=b"",
                calibration=cal,
                frame_seq=seq,
                robot_mask=robot_mask,
            )
        with self._frame_lock:
            self._latest_frames = built

    # ------------------------------------------------------------------
    # Step control & trajectory execution
    # ------------------------------------------------------------------
    def _step_control_locked(self, substeps: int) -> None:
        # Keep right arm parked cleanly at home pose.
        if self._right_home_q is not None:
            self._env.data.ctrl[self._arm_ctrl_right] = self._right_home_q
            self._env.data.ctrl[self._grip_ctrl_right] = self._env._grip_ctrl(1.0)
        self._env.data.ctrl[self._grip_ctrl_left] = self._env._grip_ctrl(self._grip_goal)

        active = self._active
        if active is not None:
            active.elapsed_steps += 1
            if active.pre_open:
                self._grip_goal = 1.0
                self._env.data.ctrl[self._grip_ctrl_left] = self._env._grip_ctrl(1.0)
                active.pre_open = False

            if active.phase == "wait":
                active.phase_steps += 1
                if active.phase_steps >= active.phase_limit_steps:
                    self._finish_active_locked("completed", "wait complete", launch_queued=True)
            elif active.phase == "traj":
                # Check zero-stop Tier 1 corner blend handoff.
                if (
                    self._queued_blend is not None
                    and active.cmd.tier == "T1_BLENDABLE"
                    and self._should_blend_now_locked(active)
                ):
                    nxt = self._queued_blend
                    self._queued_blend = None
                    self._finish_active_locked("completed", f"blended_into:{nxt.cmd_id}", launch_queued=False)
                    self._launch_motion_locked(nxt)
                    active = self._active

                if active is not None and active.phase == "traj":
                    if active.seg_start_pos is None:
                        cur_tip, _ = self._measured_tip_left()
                        active.seg_start_pos = cur_tip.copy()
                        dist = float(np.linalg.norm(active.waypoints_tcp[active.seg_idx] - cur_tip))
                        active.seg_total_steps = max(2, int(math.ceil(dist / (DEFAULT_SPEED_MPS * self._control_dt))))
                        active.seg_progress_steps = 0

                    active.seg_progress_steps += 1
                    frac = min(1.0, active.seg_progress_steps / max(1, active.seg_total_steps))
                    # Smooth minimum-jerk profile s(t) = 10t^3 - 15t^4 + 6t^5
                    s = frac * frac * frac * (10.0 - 15.0 * frac + 6.0 * frac * frac)
                    goal_tip = active.seg_start_pos + s * (active.waypoints_tcp[active.seg_idx] - active.seg_start_pos)
                    target_pose = self._tip_to_pinch_world_pose(goal_tip, active.target_rot_left)
                    q_cur = self._env.data.qpos[self._arm_qpos_left].copy()
                    q_sol = self._env.solve("left", target_pose, seed=q_cur)
                    # Cap per-tick joint step to avoid IK jumps.
                    dq = np.clip(q_sol - q_cur, -0.14, 0.14)
                    self._env.data.ctrl[self._arm_ctrl_left] = q_cur + dq

                    if active.seg_progress_steps >= active.seg_total_steps:
                        active.seg_idx += 1
                        active.seg_start_pos = None
                        if active.seg_idx >= len(active.waypoints_tcp):
                            if active.post_grip is not None:
                                self._grip_goal = float(active.post_grip)
                                self._env.data.ctrl[self._grip_ctrl_left] = self._env._grip_ctrl(self._grip_goal)
                                active.phase = "grip"
                                active.phase_steps = 0
                                active.phase_limit_steps = 22 if active.post_grip < 0.5 else 12
                            else:
                                active.phase = "settle"
                                active.phase_steps = 0
                                active.phase_limit_steps = 4
            elif active.phase in ("grip", "settle"):
                active.phase_steps += 1
                if active.phase_steps >= active.phase_limit_steps:
                    self._finish_active_locked("completed", "motion complete", launch_queued=True)

        # Advance MuJoCo physics by one 20 Hz control tick (500 Hz -> 25 substeps).
        for _ in range(substeps):
            self._env.physics_step(self._env.data)
        mujoco.mj_forward(self._env.model, self._env.data)
        self._steps += 1

        tip_now, _ = self._measured_tip_left()
        if self._prev_tcp_pos is not None:
            self._eef_vel[:3] = (tip_now - self._prev_tcp_pos) / self._control_dt
        self._prev_tcp_pos = tip_now.copy()

        # Update monotonic lid-capping milestone latches.
        m = self._task_metrics_fn(self._env.model, self._env.data)
        for k in self._milestones_seen:
            if m.get(k):
                self._milestones_seen[k] = True

    def _should_blend_now_locked(self, active: _ActiveMotion) -> bool:
        if active.cmd.tier != "T1_BLENDABLE" or active.phase != "traj":
            return False
        rem_steps = max(0, active.total_est_steps - active.elapsed_steps)
        rem_ms = rem_steps * self._control_dt * 1000.0
        cur_tip, _ = self._measured_tip_left()
        end_tip = active.waypoints_tcp[-1]
        dist = float(np.linalg.norm(cur_tip - end_tip))
        return rem_ms <= CORNER_BLEND_REM_MS or dist <= max(active.cmd.blend_radius_m, CORNER_BLEND_RADIUS_M)

    def _resolve_target_rot(self, args: dict[str, Any], cur_rot: np.ndarray) -> np.ndarray:
        if args.get("quat_xyzw") is not None:
            return Rotation.from_quat(args["quat_xyzw"]).as_matrix()
        if args.get("yaw_rad") is not None:
            yaw_deg = math.degrees(float(args["yaw_rad"]))
            return self._rotation_of(90.0, yaw_deg, 0.0)
        # Preserve current top-down yaw across grasp/place/transport once aligned downward.
        if float(cur_rot[2, 0]) < -0.95:
            return cur_rot.copy()
        return self._rotation_of(90.0, self._default_yaw_deg, 0.0)

    def _launch_motion_locked(self, cmd: ActionCommand) -> None:
        ts = now_ns()
        cur_tip, cur_rot = self._measured_tip_left()
        args = cmd.args or {}
        name = cmd.name

        if name == "wait":
            dur = float(args.get("duration_s", 0.25))
            n_steps = max(1, int(math.ceil(dur / self._control_dt)))
            self._active = _ActiveMotion(
                cmd=cmd,
                started_ns=ts,
                waypoints_tcp=[cur_tip.copy()],
                target_rot_left=cur_rot.copy(),
                phase="wait",
                phase_limit_steps=n_steps,
                planned_end_pose=self._pose7_from(cur_tip, cur_rot),
                total_est_steps=n_steps,
            )
            self._motion_mode = "moving"
            return

        if name == "release":
            self._grip_goal = 1.0
            self._active = _ActiveMotion(
                cmd=cmd,
                started_ns=ts,
                waypoints_tcp=[cur_tip.copy()],
                target_rot_left=cur_rot.copy(),
                post_grip=1.0,
                phase="grip",
                phase_limit_steps=11,
                planned_end_pose=self._pose7_from(cur_tip, cur_rot),
                total_est_steps=11,
            )
            self._motion_mode = "moving"
            return

        target_rot = self._resolve_target_rot(args, cur_rot)
        waypoints: list[np.ndarray] = []
        post_grip: Optional[float] = None
        pre_open = False

        if name == "move_to":
            dest = _clamp_tcp(np.asarray(args["target_xyz"], dtype=np.float64))
            waypoints = [dest]
        elif name == "approach_object":
            tx, ty, tz = [float(v) for v in args["target_xyz"]]
            z_off = float(args.get("z_offset_m", 0.08))
            waypoints = [_clamp_tcp(np.array([tx, ty, tz + z_off]))]
            if not self._is_holding():
                pre_open = True
        elif name == "lift":
            dz = float(args.get("delta_z", 0.10))
            dest = _clamp_tcp(np.array([cur_tip[0], cur_tip[1], cur_tip[2] + dz]))
            waypoints = [dest]
            target_rot = cur_rot.copy()
        elif name == "transport_to":
            dest = _clamp_tcp(np.asarray(args["target_xyz"], dtype=np.float64))
            clear_z = float(args.get("clearance_z", max(cur_tip[2], dest[2] + 0.08, 0.14)))
            mid = _clamp_tcp(np.array([dest[0], dest[1], max(clear_z, dest[2])]))
            waypoints = [mid, dest] if np.linalg.norm(mid - dest) > 0.015 else [dest]
        elif name == "grasp":
            pre_open = True
            if "target_xyz" in args:
                dest = _clamp_tcp(np.asarray(args["target_xyz"], dtype=np.float64))
                # Hover briefly above target if horizontally offset, then descend vertically.
                if math.hypot(cur_tip[0] - dest[0], cur_tip[1] - dest[1]) > 0.025:
                    waypoints.append(_clamp_tcp(np.array([dest[0], dest[1], max(cur_tip[2], dest[2] + 0.07)])))
                waypoints.append(dest)
            else:
                waypoints = [cur_tip.copy()]
            post_grip = 0.0
        elif name == "place_on":
            tx, ty, tz = [float(v) for v in args["target_xyz"]]
            z_off = float(args.get("z_offset_m", 0.01))
            dest = _clamp_tcp(np.array([tx, ty, tz + z_off]))
            if math.hypot(cur_tip[0] - dest[0], cur_tip[1] - dest[1]) > 0.025:
                waypoints.append(_clamp_tcp(np.array([dest[0], dest[1], max(cur_tip[2], dest[2] + 0.08)])))
            waypoints.append(dest)
            post_grip = 1.0 if bool(args.get("release", True)) else None
        else:
            raise ValueError(f"Unsupported Fr3Workcell command: {name!r}")

        total_dist = 0.0
        prev = cur_tip
        for wp in waypoints:
            total_dist += float(np.linalg.norm(wp - prev))
            prev = wp
        est_steps = max(4, int(math.ceil(total_dist / (DEFAULT_SPEED_MPS * self._control_dt)))) + (
            (22 if post_grip < 0.5 else 12) if post_grip is not None else 4
        )

        self._active = _ActiveMotion(
            cmd=cmd,
            started_ns=ts,
            waypoints_tcp=waypoints,
            target_rot_left=target_rot,
            post_grip=post_grip,
            pre_open=pre_open,
            phase="traj",
            planned_end_pose=self._pose7_from(waypoints[-1], target_rot),
            total_est_steps=est_steps,
        )
        self._motion_mode = "moving"

    def _finish_active_locked(
        self,
        status: Literal["completed", "aborted", "blended"],
        message: str,
        *,
        launch_queued: bool,
    ) -> None:
        active = self._active
        if active is None:
            return
        self._active = None
        ts = now_ns()
        tip_pos, tip_rot = self._measured_tip_left()
        res = CommandResult(
            cmd_id=active.cmd.cmd_id,
            epoch_id=active.cmd.epoch_id,
            status=status,
            message=message,
            actual_eef_pose=self._pose7_from(tip_pos, tip_rot),
            duration_ms=(ts - active.started_ns) / 1e6,
            monotonic_ns=ts,
        )
        self._cmd_results[active.cmd.cmd_id] = res
        evt = self._cmd_events.get(active.cmd.cmd_id)
        if evt is not None:
            evt.set()
        if launch_queued and status == "completed" and self._queued_blend is not None:
            nxt = self._queued_blend
            self._queued_blend = None
            self._launch_motion_locked(nxt)
        elif self._active is None and self._motion_mode in ("moving", "compliant_retract"):
            self._motion_mode = "idle"

    def _abort_active_locked(self, reason: str) -> None:
        if self._active is not None:
            self._finish_active_locked("aborted", reason, launch_queued=False)

    def _abort_queued_locked(self, reason: str) -> None:
        q = self._queued_blend
        if q is None:
            return
        self._queued_blend = None
        ts = now_ns()
        res = CommandResult(cmd_id=q.cmd_id, epoch_id=q.epoch_id, status="aborted", message=reason, monotonic_ns=ts)
        self._cmd_results[q.cmd_id] = res
        evt = self._cmd_events.get(q.cmd_id)
        if evt is not None:
            evt.set()

    @staticmethod
    def _pose7_from(pos: np.ndarray, rot: np.ndarray) -> list[float]:
        quat = Rotation.from_matrix(rot).as_quat()
        return [float(pos[0]), float(pos[1]), float(pos[2]), float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]

    def _build_state_locked(self, ts: int) -> RobotState:
        tip_pos, tip_rot = self._measured_tip_left()
        pose7 = self._pose7_from(tip_pos, tip_rot)
        in_flight: Optional[InFlightStatus] = None
        if self._active is not None:
            rem_steps = max(0, self._active.total_est_steps - self._active.elapsed_steps)
            prog = min(1.0, self._active.elapsed_steps / max(1, self._active.total_est_steps))
            in_flight = InFlightStatus(
                cmd_id=self._active.cmd.cmd_id,
                remaining_time_ms=rem_steps * self._control_dt * 1000.0,
                planned_end_pose=list(self._active.planned_end_pose or pose7),
                eef_speed_mps=float(np.linalg.norm(self._eef_vel[:3])),
                name=self._active.cmd.name,
                tier=self._active.cmd.tier,
                epoch_id=self._active.cmd.epoch_id,
                progress=prog,
                started_ns=self._active.started_ns,
            )
        return RobotState(
            monotonic_ns=ts,
            eef_pose=pose7,
            eef_vel=self._eef_vel.tolist(),
            eef_speed_mps=float(np.linalg.norm(self._eef_vel[:3])),
            gripper_width=self._gripper_width_m(),
            wrench_6d=self._pad_wrench_6d(),
            in_flight_cmd=in_flight,
            motion_mode=self._motion_mode,
            is_holding_object=self._is_holding(),
        )

    # ------------------------------------------------------------------
    # Public RobotHAL API
    # ------------------------------------------------------------------
    def get_state(self) -> RobotState:
        with self._lock:
            if self._latest_state is not None:
                return replace(self._latest_state)
            return self._build_state_locked(now_ns())

    def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
        with self._frame_lock:
            return dict(self._latest_frames)

    def retarget(self, cmd_id: str, new_target_xyz: Sequence[float]) -> bool:
        with self._lock:
            active = self._active
            if (
                active is None
                or active.cmd.cmd_id != cmd_id
                or active.cmd.tier != "T1_BLENDABLE"
                or active.phase != "traj"
                or self._estop_latched
            ):
                return False
            arr = np.asarray(new_target_xyz, dtype=np.float64)
            if arr.shape != (3,) or not np.all(np.isfinite(arr)):
                return False
            clamped = _clamp_tcp(arr)
            if float(np.linalg.norm(clamped - active.waypoints_tcp[-1])) > 0.05:
                return False
            active.waypoints_tcp[-1] = clamped
            active.seg_start_pos = None
            active.planned_end_pose = self._pose7_from(clamped, active.target_rot_left)
            return True

    def send_motion(self, cmd: ActionCommand) -> CommandResult:
        ts = now_ns()
        with self._lock:
            cur_pose = self.get_state().eef_pose
            if self._estop_latched:
                res = CommandResult(cmd.cmd_id, cmd.epoch_id, "rejected_estop", "estop latched", cur_pose, 0.0, ts)
                self._cmd_results[cmd.cmd_id] = res
                return res
            if cmd.epoch_id < self._min_epoch_id:
                res = CommandResult(cmd.cmd_id, cmd.epoch_id, "rejected_stale_epoch", "stale epoch", cur_pose, 0.0, ts)
                self._cmd_results[cmd.cmd_id] = res
                return res
            if cmd.name in ("keep_going", "done"):
                res = CommandResult(cmd.cmd_id, cmd.epoch_id, "noop", "noop", cur_pose, 0.0, ts)
                self._cmd_results[cmd.cmd_id] = res
                return res
            if self._motion_mode in ("soft_hold", "compliant_retract"):
                self._motion_mode = "idle"

            if cmd.tier == "T1_BLENDABLE" and self._active is not None and self._active.cmd.tier == "T1_BLENDABLE":
                if self._should_blend_now_locked(self._active):
                    prev_id = self._active.cmd.cmd_id
                    self._abort_queued_locked(f"superseded_by:{cmd.cmd_id}")
                    self._cmd_events[cmd.cmd_id] = threading.Event()
                    self._finish_active_locked("completed", f"blended_into:{cmd.cmd_id}", launch_queued=False)
                    self._launch_motion_locked(cmd)
                    self._latest_state = self._build_state_locked(ts)
                    return CommandResult(cmd.cmd_id, cmd.epoch_id, "blended", f"blended_from:{prev_id}", cur_pose, 0.0, ts)
                self._abort_queued_locked(f"replaced_by:{cmd.cmd_id}")
                self._cmd_events[cmd.cmd_id] = threading.Event()
                self._queued_blend = cmd
                return CommandResult(cmd.cmd_id, cmd.epoch_id, "blended", "queued_for_corner_blend", cur_pose, 0.0, ts)

            if self._active is not None:
                self._finish_active_locked("completed", f"transitioned_to:{cmd.name}", launch_queued=False)
            self._cmd_events[cmd.cmd_id] = threading.Event()
            self._launch_motion_locked(cmd)
            self._latest_state = self._build_state_locked(ts)
            return CommandResult(cmd.cmd_id, cmd.epoch_id, "accepted", f"{cmd.name} executing", cur_pose, 0.0, ts)

    def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult:
        with self._lock:
            res = self._cmd_results.get(cmd_id)
            if res is not None:
                return res
            evt = self._cmd_events.get(cmd_id)
        if evt is not None and timeout_s > 0:
            evt.wait(timeout=timeout_s)
        with self._lock:
            res = self._cmd_results.get(cmd_id)
            if res is not None:
                return res
        return CommandResult(cmd_id, self._min_epoch_id, "aborted", "pending_or_unknown", monotonic_ns=now_ns())

    def soft_hold(self, reason: str = "") -> RobotState:
        with self._lock:
            self._abort_active_locked(f"soft_hold:{reason}")
            self._abort_queued_locked(f"soft_hold:{reason}")
            if not self._estop_latched:
                self._motion_mode = "soft_hold"
            self._latest_state = self._build_state_locked(now_ns())
            return replace(self._latest_state)

    def compliant_retract(self, distance_m: float = 0.03, reason: str = "") -> RobotState:
        with self._lock:
            self._abort_active_locked(f"compliant_retract:{reason}")
            self._abort_queued_locked(f"compliant_retract:{reason}")
            if not self._estop_latched:
                cur_tip, cur_rot = self._measured_tip_left()
                ret_cmd = ActionCommand(
                    cmd_id=f"retract_{now_ns()}",
                    epoch_id=self._min_epoch_id,
                    tier="T1_BLENDABLE",
                    name="move_to",
                    args={"target_xyz": _clamp_tcp(cur_tip + np.array([0.0, 0.0, abs(distance_m)])).tolist()},
                )
                self._launch_motion_locked(ret_cmd)
                self._motion_mode = "compliant_retract"
            self._latest_state = self._build_state_locked(now_ns())
            return replace(self._latest_state)

    def hard_estop(self, reason: str = "") -> RobotState:
        with self._lock:
            self._estop_latched = True
            self._abort_active_locked(f"hard_estop:{reason}")
            self._abort_queued_locked(f"hard_estop:{reason}")
            self._motion_mode = "estop"
            self._latest_state = self._build_state_locked(now_ns())
            return replace(self._latest_state)

    def check_goal(self) -> tuple[bool, dict[str, Any]]:
        """Single-arm lid-capping goal (no rubber seal required): press white cover onto fixture."""
        with self._lock:
            if self._env is None:
                return False, {}
            m = self._task_metrics_fn(self._env.model, self._env.data)
            cover = self._env.data.site("cover_center").xpos.copy()
            fixture = self._env.data.site("fixture_center").xpos.copy()
            xy_err_mm = float(np.linalg.norm(cover[:2] - fixture[:2]) * 1000.0)
            depth_mm = float((cover[2] - fixture[2]) * 1000.0)
            upright = bool(abs(float(self._env.data.body("cover").xquat[0])) > math.cos(math.radians(5.0) / 2.0))
            # Single-arm lid-capping success: cover seated upright on fixture (strict < 2 mm OR relaxed < 8 mm logged)
            strict_ok = bool(m.get("cover_in_fixture", False))
            details = {
                "steps": self._steps,
                "cover_held_now": bool(m["cover_held"]),
                "cover_lifted_now": bool(m["cover_lifted"]),
                "aligned_now": bool(m["aligned"]),
                "cover_in_fixture_now": strict_ok,
                "press_force_n": round(float(m["press_force_n"]), 3),
                "cover_xy_err_mm": round(xy_err_mm, 2),
                "cover_depth_above_fixture_mm": round(depth_mm, 2),
                "cover_upright": upright,
                "milestones_reached": dict(self._milestones_seen),
                "cover_on_fixture_relaxed_8mm": bool(upright and xy_err_mm <= 8.0 and 8.0 <= depth_mm <= 22.0),
            }
            return strict_ok, details
