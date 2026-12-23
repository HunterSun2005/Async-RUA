"""Wall-clock dual-FR3 HAL for the 3W workcell.

Both arms share one simulation thread and one coordinate frame. The legacy
RobotHAL interface selects the left arm in left-base coordinates by default.
The workcell and its harness are imported only when the simulator starts.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from async_rua.contracts.types import (
    ActionCommand,
    CameraCalibration,
    RGBDFrame,
    RobotState,
    TaskSpec,
    now_ns,
)

from ._multi_arm_control import _ActiveMotion, _Channel, _MultiArmControl
from .multi_arm_view import MultiArmView, _select_frames, _wrist_alias

DEFAULT_WORKCELL_DIR = Path("/data0/wx/Agent/Fast-RUA/examples/mujoco")
DEFAULT_HARNESS_SRC = Path("/data0/wx/Agent/Fast-RUA/harness/src")

# Custom STEP 2F-85 fingertips extend ~33 mm below gripper_pinch when grasping lid_top cleanly.
FINGERTIP_OFFSET_M: float = 0.033
GRIPPER_MAX_WIDTH_M: float = 0.085
DEFAULT_CONTROL_HZ: float = 20.0
DEFAULT_SPEED_MPS: float = 0.14
DEFAULT_MAX_STEPS: int = 300

# Safe left-arm fingertip TCP workspace bounds in left_base (metres).
LEFT_WORKSPACE_MIN = np.array([0.12, -0.68, 0.005], dtype=np.float64)
LEFT_WORKSPACE_MAX = np.array([0.78, 0.25, 0.62], dtype=np.float64)

RIGHT_WORKSPACE_MIN = np.array([0.12, -0.25, 0.005], dtype=np.float64)
RIGHT_WORKSPACE_MAX = np.array([0.78, 0.68, 0.62], dtype=np.float64)

CoordinateFrame = Literal["world", "left_base", "right_base"]
ClockMode = Literal["eval_pause_idle", "wallclock_realtime"]


def _ensure_workcell_imports(workcell_dir: Path, harness_src: Path) -> None:
    for p in (str(workcell_dir), str(harness_src)):
        if p not in sys.path and Path(p).is_dir():
            sys.path.insert(0, p)


@dataclass(kw_only=True)
class _ArmChannel(_Channel):
    arm_qpos: slice
    arm_ctrl: slice
    grip_ctrl: int
    grip_prefix: str
    pad_body_names: tuple[str, str]
    wrist_mj_cam: str
    gripper_bodies: set[int] = field(default_factory=set)
    arm_bodies: set[int] = field(default_factory=set)
    home_q: np.ndarray = field(default_factory=lambda: np.zeros(7))
    hold_q: np.ndarray = field(default_factory=lambda: np.zeros(7))


class Fr3WorkcellWallClockHAL(_MultiArmControl[_ArmChannel]):
    """Independent and synchronized motion on a single dual-FR3 physics clock."""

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
        default_arm: Literal["left", "right"] = "left",
        coordinate_frame: CoordinateFrame = "left_base",
        render_all_wrists: bool = False,
        min_inter_arm_dist_m: float = 0.045,
        close_approach_dist_m: float = 0.020,
    ) -> None:
        if coordinate_frame not in ("world", "left_base", "right_base"):
            raise ValueError(f"Unknown coordinate frame: {coordinate_frame}")
        channels = {}
        for arm in ("left", "right"):
            left = arm == "left"
            prefix = "gripper_" if left else "right_gripper_"
            channels[arm] = _ArmChannel(
                arm_id=arm,
                arm_qpos=slice(0, 7) if left else slice(15, 22),
                arm_ctrl=slice(0, 7) if left else slice(8, 15),
                grip_ctrl=7 if left else 15,
                grip_prefix=prefix,
                pad_body_names=(prefix + "left_pad", prefix + "right_pad"),
                wrist_mj_cam="wrist" if left else "right_wrist",
            )
        super().__init__(
            channels, default_arm, 1.0 / control_hz, DEFAULT_SPEED_MPS, min_inter_arm_dist_m, close_approach_dist_m
        )
        self.coordinate_frame = coordinate_frame
        self._render_all_wrists = render_all_wrists or default_arm == "right"
        self._right_wrist_ready = threading.Event()
        self._workcell_dir = Path(workcell_dir)
        self._harness_src = Path(harness_src)
        self.clock_mode: ClockMode = clock_mode
        self._control_hz = float(control_hz)
        self._max_steps = int(max_steps)
        self._render_size = tuple(render_size)
        self._crop_square = bool(crop_square)
        self._jpeg_quality = int(jpeg_quality)
        self._pedestal = bool(pedestal)
        self._default_yaw_deg = float(default_yaw_deg)
        self._record_frames_dir = Path(record_frames_dir) if record_frames_dir else None
        self._record_frame_stride = max(1, int(record_frame_stride))
        self._recorded_frames: list[tuple[int, np.ndarray, np.ndarray, Optional[np.ndarray]]] = []

        self._frame_lock = threading.RLock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._env: Any = None
        self._tool: Any = None
        self._adapter: Any = None
        self._site_to_tool = np.eye(3)
        self._task_metrics_fn: Any = None
        self._pad_loads_fn: Any = None
        self._steps = 0
        self._frame_seq = 0
        self._latest_frames: dict[str, RGBDFrame] = {}
        self._reset_requested = False
        self._reset_done = threading.Event()
        self._milestones_seen: dict[str, bool] = {
            "cover_held": False,
            "cover_lifted": False,
            "aligned": False,
            "cover_in_fixture": False,
        }
        self._thread_error: Optional[BaseException] = None
        self._ready_event = threading.Event()

    def arm_view(self, arm_id: str, *, owns_parent: bool = False) -> MultiArmView:
        view = super().arm_view(arm_id, owns_parent=owns_parent)
        if arm_id == "right":
            self._render_all_wrists = True
        return view

    def _activate(self, ch: _ArmChannel, plan: _ActiveMotion) -> None:
        if ch.arm_id == "right":
            self._render_all_wrists = True
        super()._activate(ch, plan)

    def _frame_origin_axes(self, frame_name: str) -> tuple[np.ndarray, np.ndarray]:
        if frame_name == "world":
            return np.zeros(3), np.eye(3)
        if frame_name not in ("left_base", "right_base"):
            raise ValueError(f"Unknown coordinate frame: {frame_name}")
        return self._adapter.base[frame_name.removesuffix("_base")]

    def _frame_transform(self, source: str, target: str) -> tuple[np.ndarray, np.ndarray]:
        """Translation and rotation mapping points from source to target."""
        if source == target:
            return np.zeros(3), np.eye(3)
        src, src_axes = self._frame_origin_axes(source)
        dst, dst_axes = self._frame_origin_axes(target)
        return dst_axes.T @ (src - dst), dst_axes.T @ src_axes

    @staticmethod
    def _local_workspace_box(arm_id: str) -> tuple[np.ndarray, np.ndarray]:
        if arm_id == "left":
            return LEFT_WORKSPACE_MIN, LEFT_WORKSPACE_MAX
        if arm_id == "right":
            return RIGHT_WORKSPACE_MIN, RIGHT_WORKSPACE_MAX
        raise KeyError(arm_id)

    def _workspace_box(self, arm_id: str, frame: Optional[CoordinateFrame] = None) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self._local_workspace_box(arm_id)
        target_frame = frame or self.coordinate_frame
        if target_frame == f"{arm_id}_base":
            return lo, hi
        offset, axes = self._frame_transform(f"{arm_id}_base", target_frame)
        # Exact axis-aligned enclosure, including rotations that exchange or flip axes.
        center = offset + axes @ ((hi + lo) / 2)
        extent = np.abs(axes) @ ((hi - lo) / 2)
        return center - extent, center + extent

    def _clamp_tcp(self, arm_id: str, xyz: np.ndarray) -> np.ndarray:
        xyz = super()._clamp_tcp(arm_id, xyz)
        bounds = self._local_workspace_box(arm_id)
        if self.coordinate_frame == f"{arm_id}_base":
            return np.clip(xyz, *bounds)
        # Corners of the shared-frame enclosure can lie outside a rotated local box.
        offset, axes = self._frame_transform(f"{arm_id}_base", self.coordinate_frame)
        return offset + axes @ np.clip(axes.T @ (xyz - offset), *bounds)

    @property
    def workspace_bounds(self) -> tuple[tuple[float, float], ...]:
        return self.get_arm_workspace_bounds(self.default_arm_id)

    def get_arm_workspace_bounds(
        self, arm_id: str, *, frame: Literal["shared", "arm_base"] = "shared"
    ) -> tuple[tuple[float, float], ...]:
        # Preserve the single-arm guard's measurement tolerance around the command box.
        target_frame: CoordinateFrame = f"{arm_id}_base" if frame == "arm_base" else self.coordinate_frame  # type: ignore[assignment]
        lo, hi = self._workspace_box(arm_id, frame=target_frame)
        return tuple(zip((lo - [0.04, 0.04, 0.025]).tolist(), (hi + [0.04, 0.04, 0.05]).tolist()))

    @property
    def guard_overrides(self) -> dict[str, Any]:
        return self.get_arm_guard_overrides(self.default_arm_id)

    def get_arm_guard_overrides(
        self, arm_id: str, *, frame: Literal["shared", "arm_base"] = "shared"
    ) -> dict[str, Any]:
        """Force/workspace calibration matching the stiff solref=0.005 FR3 3W workcell."""
        return {
            "workspace_bounds": self.get_arm_workspace_bounds(arm_id, frame=frame),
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

    def is_episode_over(self) -> bool:
        with self._lock:
            return self._steps >= self._max_steps or self._estop_latched

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if not self._running:
                self._stop_event.clear()
                self._right_wrist_ready.clear()
                self._ready_event.clear()
                self._thread_error = None
                self._running = True
                self._thread = threading.Thread(
                    target=self._sim_loop,
                    name="async-rua-fr3-workcell",
                    daemon=True,
                )
                self._thread.start()
        # A second view can start while the first is still initializing the workcell.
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
        self.start()
        with self._lock:
            self._reset_done.clear()
            self._reset_requested = True
        if not self._reset_done.wait(timeout=15.0):
            raise TimeoutError("FR3 reset timed out")
        if self._thread_error is not None:
            raise RuntimeError("FR3 reset failed") from self._thread_error
        return self.get_state()

    def _reset_channels_locked(self) -> None:
        self._estop_latched = False
        self._steps = 0
        self._commands.clear()
        self._milestones_seen = {k: False for k in self._milestones_seen}
        for arm, ch in self._channels.items():
            ch.home_q = self._env.data.qpos[ch.arm_qpos].copy()
            ch.hold_q = ch.home_q.copy()
            ch.min_epoch_id = 1
            ch.motion_mode = "idle"
            ch.grip_goal = 1.0
            ch.eef_vel.fill(0)
            ch.prev_tcp_pos = self._measured_tip(arm)[0].copy()
            ch.latest_state = None
        self._last_distance = self._inter_arm_distance()

    def _init_sim_on_thread(self) -> None:
        _ensure_workcell_imports(self._workcell_dir, self._harness_src)
        from harness_adapter import HarnessAdapter, SITE_TO_TOOL  # type: ignore[import-not-found]
        from libero_env import ARM_CTRL, ARM_QPOS, FastRuaLiberoMujocoEnv, GRIPPER_CTRL  # type: ignore[import-not-found]
        from mujoco_tool import MujocoRuaHarnessTool  # type: ignore[import-not-found]
        from native_session import pad_loads  # type: ignore[import-not-found]
        from task_3w_seal import task_metrics  # type: ignore[import-not-found]

        self._env = FastRuaLiberoMujocoEnv(
            render_size=self._render_size,
            images=True,
            pedestal=self._pedestal,
        )
        self._tool = MujocoRuaHarnessTool(self._env)
        self._adapter = HarnessAdapter(self._tool)
        self._site_to_tool = SITE_TO_TOOL.copy()
        self._task_metrics_fn = task_metrics
        self._pad_loads_fn = pad_loads
        for arm, ch in self._channels.items():
            ch.arm_ctrl = ARM_CTRL[arm]
            ch.arm_qpos = ARM_QPOS[arm]
            ch.grip_ctrl = GRIPPER_CTRL[arm]
            ch.gripper_bodies = set()
            ch.arm_bodies = set()
            arm_prefixes = ("right_fr3_", "right_gripper_") if arm == "right" else ("fr3_", "gripper_")
            for i in range(self._env.model.nbody):
                name = self._env.model.body(i).name
                if "gripper" in name and name.startswith("right_") == (arm == "right"):
                    ch.gripper_bodies.add(i)
                if name.startswith(arm_prefixes):
                    ch.arm_bodies.add(i)
        if self._record_frames_dir is not None:
            self._record_frames_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._reset_channels_locked()
        self._capture_frames_on_thread()

    def _sim_loop(self) -> None:
        try:
            self._init_sim_on_thread()
            substeps = max(1, round(self._control_dt / self._env.model.opt.timestep))
            self._ready_event.set()
            while not self._stop_event.is_set():
                t0 = time.monotonic()
                stepped = False
                with self._lock:
                    reset = self._reset_requested
                    if reset:
                        self._reset_requested = False
                        self._abort_all_locked("reset")
                        self._env.reset()
                        self._recorded_frames.clear()
                        self._reset_channels_locked()
                    elif not self.is_episode_over() and (
                        self.clock_mode == "wallclock_realtime" or any(ch.active for ch in self._channels.values())
                    ):
                        self._step_control_locked(substeps)
                        stepped = True
                    elif self._steps >= self._max_steps:
                        self._abort_all_locked("max_steps")

                # A new right view can request its first image while idle physics is paused.
                if reset or stepped or (self._render_all_wrists and not self._right_wrist_ready.is_set()):
                    self._capture_frames_on_thread()
                if reset:
                    self._reset_done.set()
                if (
                    stepped
                    and self._record_frames_dir is not None
                    and (self._steps % self._record_frame_stride == 0 or self._steps == 1)
                ):
                    self._dump_debug_frame()
                self._stop_event.wait(max(0.002, self._control_dt - (time.monotonic() - t0)))
        except BaseException as exc:
            self._thread_error = exc
        finally:
            self._ready_event.set()
            self._reset_done.set()
            with self._lock:
                self._abort_all_locked("sim_error" if self._thread_error else "stopped")
                self._running = False
            if self._env is not None:
                self._env.close()

    def _dump_debug_frame(self) -> None:
        if self._record_frames_dir is None:
            return
        with self._frame_lock:
            ag = self._latest_frames.get("agentview")
            wr = self._latest_frames.get(f"{self.default_arm_id}_wrist")
            rw = self._latest_frames.get("right_wrist") if self._render_all_wrists else None
        if ag is not None and wr is not None:
            # Buffer in RAM (<0.5 ms) so 20 Hz wallclock_realtime physics has zero disk I/O jitter.
            self._recorded_frames.append(
                (self._steps, ag.rgb.copy(), wr.rgb.copy(), rw.rgb.copy() if rw is not None else None)
            )

    def flush_recorded_frames(self) -> int:
        """Write buffered frames to `record_frames_dir` after the episode finishes."""
        if self._record_frames_dir is None or not self._recorded_frames:
            return 0
        directory = self._record_frames_dir
        directory.mkdir(parents=True, exist_ok=True)
        frames = self._recorded_frames.copy()

        def save(item: tuple[int, str, np.ndarray]) -> None:
            step, view, rgb = item
            path = directory / f"step_{step:04d}_{view}.jpg"
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                raise OSError(f"JPEG encoding failed for {path}")
            path.write_bytes(buf)

        images = ((step, name, rgb) for step, ag, wr, rw in frames
                  for name, rgb in (("agentview", ag), ("wrist", wr), ("right_wrist", rw))
                  if rgb is not None)
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="fr3-jpeg") as pool:
            # Consume all results so a failed encode leaves the RAM recording intact.
            for _ in pool.map(save, images):
                pass
        del self._recorded_frames[:len(frames)]
        return len(frames)

    def export_recorded_frames_video(
        self,
        out_mp4: Path,
        *,
        fps: int = 20,
        stage_steps: dict[str, int] | None = None,
        codec: str = "auto",
        clear_after: bool = False,
    ) -> dict:
        """Export a snapshot of the RAM recording directly, before stop() flushes JPEGs."""
        from async_rua.eval.video import export_triplet_frames_to_mp4

        frames = self._recorded_frames.copy()
        result = export_triplet_frames_to_mp4(
            frames, out_mp4, fps=fps, stage_steps=stage_steps, codec=codec
        )
        if clear_after:
            del self._recorded_frames[:len(frames)]
        return result

    def _measured_tip(
        self,
        arm_id: str,
        frame: Optional[CoordinateFrame] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Harness measurements are pinch poses in each arm's local base."""
        pinch, tool_rot = self._adapter.measured(arm_id)
        offset, axes = self._frame_transform(f"{arm_id}_base", frame or self.coordinate_frame)
        return offset + axes @ (pinch + FINGERTIP_OFFSET_M * tool_rot[:, 0]), axes @ tool_rot

    def _tip_to_pinch_world_pose(
        self,
        arm_id: str,
        tip_xyz: np.ndarray,
        tool_rot_in_frame: np.ndarray,
        frame: Optional[CoordinateFrame] = None,
    ) -> np.ndarray:
        if arm_id not in self.arm_ids:
            raise KeyError(arm_id)
        origin, axes = self._frame_origin_axes(frame or self.coordinate_frame)
        pinch = np.asarray(tip_xyz) - FINGERTIP_OFFSET_M * tool_rot_in_frame[:, 0]
        pose = np.eye(4)
        pose[:3, 3] = origin + axes @ pinch
        pose[:3, :3] = axes @ tool_rot_in_frame @ self._site_to_tool.T
        return pose

    def _inter_arm_distance(self) -> float:
        left_bodies = self._channels["left"].arm_bodies
        right_bodies = self._channels["right"].arm_bodies
        if left_bodies and right_bodies:
            model, data = self._env.model, self._env.data
            for c in data.contact:
                if c.efc_address < 0:
                    continue
                b0 = model.geom_bodyid[c.geom[0]] if c.geom[0] >= 0 else -1
                b1 = model.geom_bodyid[c.geom[1]] if c.geom[1] >= 0 else -1
                if (b0 in left_bodies and b1 in right_bodies) or (b0 in right_bodies and b1 in left_bodies):
                    return 0.0
        left, _ = self._measured_tip("left", "world")
        right, _ = self._measured_tip("right", "world")
        data = self._env.data
        pinch_delta = data.site("gripper_pinch").xpos - data.site("right_gripper_pinch").xpos
        return float(min(np.linalg.norm(left - right), np.linalg.norm(pinch_delta)))

    def _gripper_width_m(self, ch: _ArmChannel) -> float:
        a, b = (self._env.data.body(name).xpos for name in ch.pad_body_names)
        return float(np.clip(np.linalg.norm(a - b) - 0.000235, 0.0, GRIPPER_MAX_WIDTH_M))

    def _pad_wrench_6d(self, ch: _ArmChannel) -> list[float]:
        """Sum external gripper contact forces, excluding internal pad contacts."""
        import mujoco

        f_world = np.zeros(3, dtype=np.float64)
        wrench = np.empty(6, dtype=np.float64)
        bodies = ch.gripper_bodies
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
        _, axes = self._frame_origin_axes(self.coordinate_frame)
        return (axes.T @ f_world).tolist() + [0.0] * 3

    def _is_holding(self, ch: _ArmChannel) -> bool:
        if ch.grip_goal > 0.5 or self._gripper_width_m(ch) <= 0.001:
            return False
        loads = self._pad_loads_fn(self._env.model, self._env.data, ch.grip_prefix)
        return bool(min(float(loads[0]), float(loads[1])) > 0.001)

    def _capture_frames_on_thread(self) -> None:
        import mujoco

        ts = now_ns()
        self._frame_seq += 1
        seq = self._frame_seq
        origin, axes = self._frame_origin_axes(self.coordinate_frame)
        cam_map = [("agentview", "base_camera"), ("left_wrist", self._channels["left"].wrist_mj_cam)]
        if self._render_all_wrists:
            cam_map.append(("right_wrist", self._channels["right"].wrist_mj_cam))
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
            is_geom = (
                (obj_types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom_ids >= 0) & (geom_ids < self._env.model.ngeom)
            )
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
            if "right_wrist" in built:
                self._right_wrist_ready.set()

    def get_rgbd_frames(self, arm_id: Optional[str] = None) -> dict[str, RGBDFrame]:
        if arm_id is not None and arm_id not in self.arm_ids:
            raise KeyError(arm_id)
        if arm_id == "right":
            self._render_all_wrists = True
        if self._running and (arm_id or self.default_arm_id) == "right":
            if not self._right_wrist_ready.wait(timeout=5.0):
                raise TimeoutError("Right wrist capture timed out") from self._thread_error
        with self._frame_lock:
            frames = dict(self._latest_frames)
        if arm_id is not None:
            return _select_frames(frames, arm_id)
        if frames:
            default_wr = frames.get(f"{self.default_arm_id}_wrist")
            if default_wr is not None:
                frames["wrist"] = _wrist_alias(default_wr)
        return frames

    def get_rgbd_frames_for_arm(self, arm_id: str, *, frame: str = "shared") -> dict[str, RGBDFrame]:
        frames = self.get_rgbd_frames(arm_id)
        if frame == "arm_base" and self.coordinate_frame != f"{arm_id}_base":
            transform = np.eye(4)
            transform[:3, 3], transform[:3, :3] = self._frame_transform(self.coordinate_frame, f"{arm_id}_base")
            for name, image in frames.items():
                ext = transform @ image.calibration.extrinsic_c2w
                frames[name] = replace(image, calibration=replace(image.calibration, extrinsic_c2w=ext.tolist()))
        return frames

    def get_arm_state_in_frame(self, arm_id: str, *, frame: Literal["shared", "arm_base"] = "shared") -> RobotState:
        state = self.get_arm_state(arm_id)
        if frame != "arm_base" or self.coordinate_frame == f"{arm_id}_base":
            return state
        offset, axes = self._frame_transform(self.coordinate_frame, f"{arm_id}_base")
        pos = offset + axes @ np.asarray(state.eef_pose[:3], dtype=np.float64)
        rot = axes @ Rotation.from_quat(state.eef_pose[3:7]).as_matrix()
        vel_lin = axes @ np.asarray(state.eef_vel[:3], dtype=np.float64)
        vel_ang = axes @ np.asarray(state.eef_vel[3:6], dtype=np.float64)
        f_lin = axes @ np.asarray(state.wrench_6d[:3], dtype=np.float64)
        f_ang = axes @ np.asarray(state.wrench_6d[3:6], dtype=np.float64)
        in_flight = state.in_flight_cmd
        if in_flight is not None:
            end_pos = offset + axes @ np.asarray(in_flight.planned_end_pose[:3], dtype=np.float64)
            end_rot = axes @ Rotation.from_quat(in_flight.planned_end_pose[3:7]).as_matrix()
            in_flight = replace(in_flight, planned_end_pose=self._pose7_from(end_pos, end_rot))
        return replace(
            state,
            eef_pose=self._pose7_from(pos, rot),
            eef_vel=vel_lin.tolist() + vel_ang.tolist(),
            wrench_6d=f_lin.tolist() + f_ang.tolist(),
            in_flight_cmd=in_flight,
        )

    def send_arm_motion_in_frame(
        self, arm_id: str, cmd: ActionCommand, *, frame: Literal["shared", "arm_base"] = "shared"
    ):
        if frame != "arm_base" or self.coordinate_frame == f"{arm_id}_base":
            return self.send_arm_motion(arm_id, cmd)
        offset, axes = self._frame_transform(f"{arm_id}_base", self.coordinate_frame)
        args = dict(cmd.args or {})
        if "target_xyz" in args:
            pt = np.asarray(args["target_xyz"], dtype=np.float64)
            args["target_xyz"] = (offset + axes @ pt).tolist()
        if args.get("quat_xyzw") is not None:
            rot = axes @ Rotation.from_quat(args["quat_xyzw"]).as_matrix()
            args["quat_xyzw"] = Rotation.from_matrix(rot).as_quat().tolist()
        elif any(args.get(k) is not None for k in ("yaw_rad", "yaw_deg", "pitch_deg", "roll_deg")):
            cur_rot = self._measured_tip(arm_id, frame=f"{arm_id}_base")[1]  # type: ignore[arg-type]
            local_rot = self._resolve_target_rot(args, cur_rot)
            shared_rot = axes @ local_rot
            for k in ("yaw_rad", "yaw_deg", "pitch_deg", "roll_deg"):
                args.pop(k, None)
            args["quat_xyzw"] = Rotation.from_matrix(shared_rot).as_quat().tolist()
        return self.send_arm_motion(arm_id, replace(cmd, args=args))

    def retarget_arm_in_frame(
        self,
        arm_id: str,
        cmd_id: str,
        new_target_xyz,
        *,
        frame: Literal["shared", "arm_base"] = "shared",
    ) -> bool:
        if frame != "arm_base" or self.coordinate_frame == f"{arm_id}_base":
            return self.retarget_arm(arm_id, cmd_id, new_target_xyz)
        offset, axes = self._frame_transform(f"{arm_id}_base", self.coordinate_frame)
        shared_pt = offset + axes @ np.asarray(new_target_xyz, dtype=np.float64)
        return self.retarget_arm(arm_id, cmd_id, shared_pt)

    def _park_locked(self, ch: _ArmChannel) -> None:
        super()._park_locked(ch)
        ch.hold_q = self._env.data.qpos[ch.arm_qpos].copy()
        self._env.data.ctrl[ch.arm_ctrl] = ch.hold_q

    def _apply_control_locked(self, ch: _ArmChannel, goal: Optional[np.ndarray]) -> None:
        data = self._env.data
        data.ctrl[ch.grip_ctrl] = self._env._grip_ctrl(ch.grip_goal)
        if ch.active is None:
            data.ctrl[ch.arm_ctrl] = ch.hold_q
        elif goal is not None:
            pose = self._tip_to_pinch_world_pose(ch.arm_id, goal, ch.active.target_rot)
            q_cur = data.qpos[ch.arm_qpos].copy()
            q_sol = self._env.solve(ch.arm_id, pose, seed=q_cur)
            data.ctrl[ch.arm_ctrl] = q_cur + np.clip(q_sol - q_cur, -0.14, 0.14)
        # Keep the last IK setpoint during gripper and settling phases.

    def _step_control_locked(self, substeps: int) -> None:
        import mujoco

        self._advance_control_locked()
        for _ in range(substeps):
            self._env.physics_step(self._env.data)
        mujoco.mj_forward(self._env.model, self._env.data)
        self._steps += 1
        for ch in self._channels.values():
            if ch.active:
                ch.hold_q = self._env.data.qpos[ch.arm_qpos].copy()
        self._complete_tick_locked()
        if self._steps >= self._max_steps:
            self._abort_all_locked("max_steps")
        ts = now_ns()
        for ch in self._channels.values():
            ch.latest_state = self._build_state_locked(ch, ts)

        # Update monotonic lid-capping milestone latches.
        m = self._task_metrics_fn(self._env.model, self._env.data)
        for k in self._milestones_seen:
            if m.get(k):
                self._milestones_seen[k] = True

    def _resolve_target_rot(self, args: dict[str, Any], cur_rot: np.ndarray) -> np.ndarray:
        if args.get("quat_xyzw") is not None:
            return Rotation.from_quat(args["quat_xyzw"]).as_matrix()
        top_down = cur_rot[2, 0] < -0.95
        yaw = args.get("yaw_deg")
        if args.get("yaw_rad") is not None:
            yaw = math.degrees(float(args["yaw_rad"]))
        if yaw is None and top_down:
            if args.get("pitch_deg") is None and args.get("roll_deg") is None:
                return cur_rot.copy()
            yaw = math.degrees(math.atan2(-cur_rot[0, 1], cur_rot[1, 1]))
        angles = [self._default_yaw_deg if yaw is None else yaw, args.get("pitch_deg", 90.0), args.get("roll_deg", 0.0)]
        # Harness tool axes use Rz(yaw) Ry(pitch) Rx(roll).
        return Rotation.from_euler("ZYX", angles, degrees=True).as_matrix()

    def _plan_motion_locked(self, ch: _ArmChannel, cmd: ActionCommand, ts: int) -> _ActiveMotion:
        cur_tip, cur_rot = self._measured_tip(ch.arm_id)
        name, args = cmd.name, (cmd.args or {})
        if name in ("wait", "release"):
            release = name == "release"
            steps = 11 if release else max(1, math.ceil(float(args.get("duration_s", 0.25)) / self._control_dt))
            return _ActiveMotion(
                cmd,
                ts,
                cur_tip,
                [cur_tip],
                cur_rot,
                self._pose7_from(cur_tip, cur_rot),
                phase="grip" if release else "wait",
                phase_limit_steps=steps,
            )

        def clamp(xyz: np.ndarray) -> np.ndarray:
            return self._clamp_tcp(ch.arm_id, xyz)

        target_rot = self._resolve_target_rot(args, cur_rot)
        waypoints: list[np.ndarray] = []
        speed_scales: list[float] = []
        post_grip: Optional[float] = None
        pre_open = False
        pre_grip_settle = 0
        insert_state: Optional[dict[str, Any]] = None

        if name == "move_to":
            dest = clamp(np.asarray(args["target_xyz"], dtype=np.float64))
            waypoints = [dest]
        elif name == "approach_object":
            tx, ty, tz = [float(v) for v in args["target_xyz"]]
            z_off = float(args.get("z_offset_m", 0.08))
            waypoints = [clamp(np.array([tx, ty, tz + z_off]))]
            if not self._is_holding(ch):
                pre_open = True
        elif name == "lift":
            dz = float(args.get("delta_z", 0.10))
            dest = clamp(np.array([cur_tip[0], cur_tip[1], cur_tip[2] + dz]))
            waypoints = [dest]
            target_rot = cur_rot.copy()
        elif name == "transport_to":
            dest = clamp(np.asarray(args["target_xyz"], dtype=np.float64))
            clear_z = float(args.get("clearance_z", max(cur_tip[2], dest[2] + 0.08, 0.14)))
            mid = clamp(np.array([dest[0], dest[1], max(clear_z, dest[2])]))
            waypoints = [mid, dest] if np.linalg.norm(mid - dest) > 0.015 else [dest]
        elif name == "grasp":
            pre_open = True
            if "target_xyz" in args:
                dest = clamp(np.asarray(args["target_xyz"], dtype=np.float64))
                # Hover briefly above target if horizontally offset, then descend vertically.
                if math.hypot(cur_tip[0] - dest[0], cur_tip[1] - dest[1]) > 0.025:
                    waypoints.append(clamp(np.array([dest[0], dest[1], max(cur_tip[2], dest[2] + 0.07)])))
                waypoints.append(dest)
            else:
                waypoints = [cur_tip.copy()]
            post_grip = 0.0
        elif name == "place_on":
            tx, ty, tz = [float(v) for v in args["target_xyz"]]
            z_off = float(args.get("z_offset_m", 0.01))
            dest = clamp(np.array([tx, ty, tz + z_off]))
            if math.hypot(cur_tip[0] - dest[0], cur_tip[1] - dest[1]) > 0.025:
                waypoints.append(clamp(np.array([dest[0], dest[1], max(cur_tip[2], dest[2] + 0.08)])))
                speed_scales.append(1.0)
            # Gentle final touchdown + short settle before opening to avoid bounce/slide.
            touch_above = clamp(np.array([dest[0], dest[1], dest[2] + 0.025]))
            prev_z = waypoints[-1][2] if waypoints else cur_tip[2]
            if prev_z > touch_above[2] + 0.005:
                waypoints.append(touch_above)
                speed_scales.append(1.0)
            waypoints.append(dest)
            speed_scales.append(0.5)
            do_release = bool(args.get("release", True))
            post_grip = 1.0 if do_release else None
            pre_grip_settle = 2 if do_release else 0
        elif name == "compliant_insert":
            if "target_xyz" in args:
                tx, ty, tz = [float(v) for v in args["target_xyz"]]
            else:
                tx, ty, tz = float(cur_tip[0]), float(cur_tip[1]), float(cur_tip[2]) + float(args.get("delta_z", -0.02))
            dest = clamp(np.array([tx, ty, tz]))
            gentle_seat = bool(args.get("gentle_seat", True))
            if gentle_seat:
                # Stage 1 (gentle seat): descend softly to light boss-contact height (~6 mm above
                # fixture top, where a centered cover seats cleanly while an off-center cover shows
                # measurable lateral bevel deflection) and verify alignment before full press.
                raw_offset = float(
                    args.get("seat_offset_m", float(args.get("depth_m", 0.025)) + 0.012)
                )
                seat_offset = float(np.clip(raw_offset, 0.015, 0.060))
                seat_xyz = clamp(np.array([dest[0], dest[1], dest[2] + seat_offset]))
                if math.hypot(cur_tip[0] - seat_xyz[0], cur_tip[1] - seat_xyz[1]) > 0.015:
                    waypoints.append(clamp(np.array([seat_xyz[0], seat_xyz[1], max(cur_tip[2], seat_xyz[2] + 0.06)])))
                    speed_scales.append(1.0)
                pre_seat = clamp(np.array([seat_xyz[0], seat_xyz[1], seat_xyz[2] + 0.025]))
                prev_z = waypoints[-1][2] if waypoints else cur_tip[2]
                if prev_z > pre_seat[2] + 0.005:
                    waypoints.append(pre_seat)
                    speed_scales.append(0.8)
                waypoints.append(seat_xyz)
                speed_scales.append(float(args.get("seat_speed_scale", 0.35)))
                insert_state = {
                    "stage": "seating",
                    "dest_xyz": dest.copy(),
                    "seat_xyz": seat_xyz.copy(),
                    "press_speed_scale": float(args.get("press_speed_scale", 1.0)),
                    "verify_steps": max(1, int(args.get("verify_steps", 4))),
                    "xy_tol_m": float(args.get("seat_xy_tol_m", 0.003)),
                    "z_tol_m": float(args.get("seat_z_tol_m", 0.010)),
                    "retries": 0,
                    "max_retries": max(0, int(args.get("max_seat_retries", 3))),
                }
            else:
                if math.hypot(cur_tip[0] - dest[0], cur_tip[1] - dest[1]) > 0.015:
                    waypoints.append(clamp(np.array([dest[0], dest[1], max(cur_tip[2], dest[2] + 0.08)])))
                waypoints.append(dest)
            post_grip = None  # Keep holding/pressing after compliant insertion.
        else:
            raise ValueError(f"Unsupported Fr3Workcell command: {name!r}")

        settle = 10 if name == "compliant_insert" else (4 if post_grip is None else (22 if post_grip < 0.5 else 12))
        end_pos = insert_state["dest_xyz"] if insert_state is not None else waypoints[-1]
        return _ActiveMotion(
            cmd,
            ts,
            cur_tip,
            waypoints,
            target_rot,
            self._pose7_from(end_pos, target_rot),
            post_grip=post_grip,
            pre_open=pre_open,
            pre_grip_settle_steps=pre_grip_settle,
            segment_speed_scales=speed_scales,
            insert_state=insert_state,
            phase_limit_steps=settle,
        )

    def _on_traj_finished_locked(self, ch: _ArmChannel, p: _ActiveMotion) -> bool:
        state = p.insert_state
        if state is None:
            return False
        if state["stage"] == "seating":
            # Stage 2: hold gently at seat height to verify alignment before pressing.
            state["stage"] = "verifying"
            p.phase = "verify"
            p.phase_steps = 0
            p.phase_limit_steps = int(state["verify_steps"])
            return True
        if state["stage"] == "abort_lift":
            self._finish_locked(ch, "aborted", state.get("abort_reason", "seat_alignment_failed"))
            return True
        return False

    def _on_verify_finished_locked(self, ch: _ArmChannel, p: _ActiveMotion) -> None:
        state = p.insert_state
        if state is None or state["stage"] != "verifying":
            return super()._on_verify_finished_locked(ch, p)
        tip, _ = self._measured_tip(ch.arm_id)
        seat_xyz = np.asarray(state["seat_xyz"], dtype=np.float64)
        dest_xyz = np.asarray(state["dest_xyz"], dtype=np.float64)
        err_xy = tip[:2] - seat_xyz[:2]
        lat_err = float(math.hypot(err_xy[0], err_xy[1]))
        z_err = float(tip[2] - seat_xyz[2])
        holding = self._is_holding(ch)
        seated_ok = holding and lat_err <= float(state["xy_tol_m"]) and z_err <= float(state["z_tol_m"])

        def _replan(new_waypoints: list[np.ndarray], scales: list[float], next_stage: str, final_settle: int) -> None:
            state["stage"] = next_stage
            p.phase = "traj"
            p.phase_steps = 0
            p.phase_limit_steps = final_settle
            p.seg_start_pos = tip.copy()
            p.waypoints_tcp = [self._clamp_tcp(ch.arm_id, w) for w in new_waypoints]
            p.segment_speed_scales = scales
            p.seg_idx = 0
            p.seg_progress_steps = 0
            if hasattr(p, "start_rotation"):
                p.start_rotation(self._measured_tip(ch.arm_id)[1])
            self._align_plans([p])
            p.total_est_steps += p.elapsed_steps

        if seated_ok:
            # Stage 3: seating confirmed — ramp down slowly into controlled press.
            press_dest = np.array([seat_xyz[0], seat_xyz[1], dest_xyz[2]], dtype=np.float64)
            _replan([press_dest], [float(state["press_speed_scale"])], "pressing", 10)
            return

        if holding and int(state["retries"]) < int(state["max_retries"]):
            retry_idx = int(state["retries"])
            state["retries"] = retry_idx + 1
            if lat_err > float(state["xy_tol_m"]):
                # Relieve edge catch by shifting opposite to measured bevel slip.
                nudge = np.clip(-0.6 * err_xy, -0.005, 0.005)
            else:
                # Caught high with low lateral slip: small alternating X micro-search.
                nudge = np.array([0.003 if retry_idx % 2 == 0 else -0.003, 0.0], dtype=np.float64)
            new_seat = self._clamp_tcp(
                ch.arm_id,
                np.array([seat_xyz[0] + nudge[0], seat_xyz[1] + nudge[1], seat_xyz[2]], dtype=np.float64),
            )
            state["seat_xyz"] = new_seat
            lift_pt = np.array([tip[0], tip[1], max(tip[2], new_seat[2]) + 0.020], dtype=np.float64)
            over_pt = np.array([new_seat[0], new_seat[1], new_seat[2] + 0.020], dtype=np.float64)
            _replan([lift_pt, over_pt, new_seat], [0.8, 0.8, 0.35], "seating", int(state["verify_steps"]))
            return

        # Alignment never verified: retract gently instead of crushing blindly.
        reason = "cover_dropped_before_press" if not holding else f"seat_alignment_failed(xy={lat_err*1000:.1f}mm,z={z_err*1000:.1f}mm)"
        state["abort_reason"] = reason
        retract_pt = np.array([tip[0], tip[1], tip[2] + 0.020], dtype=np.float64)
        _replan([retract_pt], [0.8], "abort_lift", 2)

    @staticmethod
    def _pose7_from(pos: np.ndarray, rot: np.ndarray) -> list[float]:
        quat = Rotation.from_matrix(rot).as_quat()
        return [
            float(pos[0]),
            float(pos[1]),
            float(pos[2]),
            float(quat[0]),
            float(quat[1]),
            float(quat[2]),
            float(quat[3]),
        ]

    def _build_state_locked(self, ch: _ArmChannel, ts: int) -> RobotState:
        return RobotState(
            monotonic_ns=ts,
            eef_pose=self._pose7_from(*self._measured_tip(ch.arm_id)),
            eef_vel=ch.eef_vel.tolist(),
            eef_speed_mps=float(np.linalg.norm(ch.eef_vel[:3])),
            gripper_width=self._gripper_width_m(ch),
            wrench_6d=self._pad_wrench_6d(ch),
            in_flight_cmd=self._flight(ch),
            motion_mode=ch.motion_mode,
            is_holding_object=self._is_holding(ch),
        )

    def compliant_retract(self, distance_m: float = 0.03, reason: str = "") -> RobotState:
        """Preserve the original 30 mm default for direct RobotHAL callers."""
        return self.compliant_retract_arm(self.default_arm_id, distance_m, reason)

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
                "min_inter_arm_dist_m": m.get("min_inter_arm_dist_m", self._last_distance),
                "right_grasp_now": bool(m.get("right_grasp", False)),
                "left_grasp_now": bool(m.get("left_grasp", False)),
                "stretched_now": bool(m.get("stretched", False)),
                "on_fixture_now": bool(m.get("on_fixture", False)),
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
