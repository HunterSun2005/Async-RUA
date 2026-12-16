"""Adapter bridging Fast-RUA's ``rua_harness`` / LIBERO ``Arm`` & ``DepthView`` to ``RobotHAL``.

LIBERO, robosuite, and ``rua_harness`` are NEVER imported at module import time;
they are imported lazily only when attaching to a live LIBERO environment via
:meth:`LiberoRuaHarnessAdapter.from_libero_task`. Any duck-typed ``robot`` or
``sim``/``arm`` backend following Fast-RUA's ``rua_harness`` conventions can also
be injected directly.
"""

from __future__ import annotations

import math
import queue
import threading
from typing import Any, Callable, Optional

import cv2
import numpy as np

from async_rua.contracts import (
    ActionCommand,
    CameraCalibration,
    CommandResult,
    InFlightStatus,
    MotionMode,
    RGBDFrame,
    RobotState,
    TaskSpec,
    now_ns,
)
from async_rua.primitives import validate_primitive_args

LIBERO_CONTROL_DT: float = 0.05  # 20 Hz robosuite OSC_POSE control step
MAX_PANDA_GRIPPER_WIDTH: float = 0.08


def libero_camera_dict_to_calibration(cam_name: str, cam_dict: dict[str, Any]) -> CameraCalibration:
    """Convert a ``rua_harness.benches.libero`` camera dict into ``CameraCalibration``.

    Both ``rua_harness.vision.cameras.Camera`` and ``async_rua.contracts.CameraCalibration``
    use the exact same pinhole convention: camera looks along ``-z`` with ``+y`` up,
    top-left pixel ``(0, 0)``, and ``extrinsic_c2w`` as a 4x4 camera-to-world matrix.
    """
    width = int(cam_dict["width"])
    height = int(cam_dict["height"])
    k = cam_dict.get("k")
    if k is not None:
        k_arr = np.asarray(k, dtype=np.float64)
        fx = float(k_arr[0, 0])
        fy = float(k_arr[1, 1])
        cx = float(k_arr[0, 2])
        cy = float(k_arr[1, 2])
    else:
        focal = float(cam_dict["focal"])
        fx = focal
        fy = focal
        cx = (width - 1.0) * 0.5
        cy = (height - 1.0) * 0.5

    pose = np.asarray(cam_dict["pose"], dtype=np.float64).reshape(4, 4)
    return CameraCalibration(
        name=cam_name,
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        extrinsic_c2w=[[float(v) for v in row] for row in pose.tolist()],
    )


def depth_view_to_rgbd_frame(
    view: Any,
    *,
    monotonic_ns: Optional[int] = None,
    jpeg_quality: int = 85,
    frame_seq: int = 0,
) -> RGBDFrame:
    """Convert a ``rua_harness.vision.rgbd.DepthView`` into an Async-RUA ``RGBDFrame``."""
    ts = now_ns() if monotonic_ns is None else int(monotonic_ns)
    cam = view.camera
    rgb = np.asarray(view.image, dtype=np.uint8)
    depth = np.asarray(view.depth, dtype=np.float32)
    pose = np.asarray(cam.pose, dtype=np.float64).reshape(4, 4)

    cal = CameraCalibration(
        name=str(getattr(view, "cam", getattr(cam, "name", "agentview"))),
        width=int(cam.width),
        height=int(cam.height),
        fx=float(cam.fx),
        fy=float(cam.fy),
        cx=float(cam.cx),
        cy=float(cam.cy),
        extrinsic_c2w=[[float(v) for v in row] for row in pose.tolist()],
    )
    ok, buf = cv2.imencode(
        ".jpg",
        rgb[:, :, ::-1],
        [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpeg_quality, 30, 98))],
    )
    return RGBDFrame(
        cam_name=cal.name,
        monotonic_ns=ts,
        rgb=rgb.copy(),
        depth=depth.copy(),
        rgb_jpeg=buf.tobytes() if ok else b"",
        calibration=cal,
        frame_seq=int(frame_seq),
    )


class LiberoRuaHarnessAdapter:
    """Async-RUA ``RobotHAL`` adapter wrapping Fast-RUA's LIBERO ``Arm`` / ``Robot`` & ``DepthView``.

    Supports two attachment modes:
    1. Pass a live ``robot`` proxy (``rua_harness.benches.libero.proxy.Robot``-like)
       or ``sim`` + ``arm`` (``rua_harness.benches.libero.sim.LiberoSim`` &
       ``rua_harness.benches.arm.Arm``) directly to ``__init__``.
    2. Use :meth:`from_libero_task` to lazily import ``rua_harness.benches.libero``
       only when a live LIBERO environment is actually requested.
    """

    def __init__(
        self,
        *,
        robot: Any = None,
        sim: Any = None,
        arm: Any = None,
        view_provider: Optional[Callable[[], dict[str, Any]]] = None,
        camera_names: tuple[str, ...] = ("agentview", "wrist"),
        jpeg_quality: int = 85,
        poll_hz: float = 20.0,
    ) -> None:
        self._robot = robot
        self._sim = sim
        self._arm = arm
        self._view_provider = view_provider
        self._camera_names = tuple(camera_names)
        self._jpeg_quality = int(jpeg_quality)
        self._poll_period_s = 1.0 / max(1.0, float(poll_hz))

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cmd_queue: queue.Queue[Optional[ActionCommand]] = queue.Queue()
        self._cancel_active = threading.Event()

        self._motion_mode: MotionMode = "idle"
        self._min_epoch_id: int = 1
        self._in_flight: Optional[InFlightStatus] = None
        self._eef_pose: list[float] = [0.35, 0.0, 0.28, 1.0, 0.0, 0.0, 0.0]
        self._gripper_width: float = MAX_PANDA_GRIPPER_WIDTH
        self._is_holding: bool = False
        self._wrench_6d: list[float] = [0.0] * 6
        self._latest_frames: dict[str, RGBDFrame] = {}
        self._frame_seq: int = 0

        self._cmd_events: dict[str, threading.Event] = {}
        self._cmd_results: dict[str, CommandResult] = {}

    @classmethod
    def from_libero_task(
        cls,
        task_name: str,
        *,
        seed: int = 0,
        size: int = 256,
        embodiment: Optional[str] = None,
        camera_config: Optional[str] = None,
    ) -> "LiberoRuaHarnessAdapter":
        """Lazily import and construct a live LIBERO-PRO ``LiberoSim`` + ``Arm`` adapter."""
        from rua_harness.benches.arm import Arm  # type: ignore[import-not-found]
        from rua_harness.benches.libero.sim import LiberoSim  # type: ignore[import-not-found]

        sim = LiberoSim(
            task=task_name,
            size=size,
            embodiment=embodiment,
            camera_config=camera_config,
        )
        sim.reset(seed)
        arm = Arm(sim)
        return cls(sim=sim, arm=arm)

    # ------------------------------------------------------------------
    # RobotHAL Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._refresh_observations()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="libero-rua-hal-worker",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._cancel_active.set()
        self._cmd_queue.put(None)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._thread = None

    def reset(self, task_spec: Optional[TaskSpec] = None) -> RobotState:
        seed = int(task_spec.seed) if task_spec is not None else 0
        self._cancel_active.set()
        # Drain queued commands
        while True:
            try:
                pending = self._cmd_queue.get_nowait()
                if pending is not None:
                    self._record_result(pending, "aborted", "reset requested")
            except queue.Empty:
                break

        with self._lock:
            self._motion_mode = "idle"
            self._min_epoch_id = 1
            self._in_flight = None
            if self._sim is not None and hasattr(self._sim, "reset"):
                self._sim.reset(seed)
            elif self._robot is not None and hasattr(self._robot, "home"):
                self._robot.home()
            self._cancel_active.clear()
        self._refresh_observations()
        return self.get_state()

    # ------------------------------------------------------------------
    # State & RGB-D Observation Bridging
    # ------------------------------------------------------------------
    def _refresh_observations(self) -> None:
        ts = now_ns()
        with self._lock:
            # 1. Proprioception from robot proxy or sim/arm
            if self._robot is not None and hasattr(self._robot, "state"):
                st = self._robot.state()
                at = getattr(st, "at", None)
                if at is not None and len(at) >= 3:
                    self._eef_pose[:3] = [float(at[0]), float(at[1]), float(at[2])]
                grip_w = getattr(st, "width_m", getattr(st, "gripper_width", None))
                if grip_w is not None:
                    self._gripper_width = float(grip_w)
                holding = getattr(st, "holding", None)
                if holding is not None:
                    self._is_holding = bool(holding)
            elif self._sim is not None and hasattr(self._sim, "hand_pose"):
                pose_mat = np.asarray(self._sim.hand_pose(), dtype=np.float64)
                if pose_mat.shape == (4, 4):
                    self._eef_pose[:3] = [float(v) for v in pose_mat[:3, 3]]
                if hasattr(self._sim, "gripper_width"):
                    self._gripper_width = float(self._sim.gripper_width())

            # 2. RGB-D frames from DepthView provider or sim/robot cameras
            new_frames: dict[str, RGBDFrame] = {}
            self._frame_seq += 1
            if self._view_provider is not None:
                views = self._view_provider()
                for cam_name, view in views.items():
                    new_frames[cam_name] = depth_view_to_rgbd_frame(
                        view,
                        monotonic_ns=ts,
                        jpeg_quality=self._jpeg_quality,
                        frame_seq=self._frame_seq,
                    )
            elif self._robot is not None and hasattr(self._robot, "image") and hasattr(self._robot, "depth"):
                for cam_name in self._camera_names:
                    try:
                        rgb = np.asarray(self._robot.image(cam_name), dtype=np.uint8)
                        depth = np.asarray(self._robot.depth(cam_name), dtype=np.float32)
                    except Exception:
                        continue
                    h, w = rgb.shape[:2]
                    f = 0.5 * float(h) / math.tan(math.radians(45.0) * 0.5)
                    cal = CameraCalibration(
                        name=cam_name,
                        width=w,
                        height=h,
                        fx=f,
                        fy=f,
                        cx=(w - 1.0) * 0.5,
                        cy=(h - 1.0) * 0.5,
                        extrinsic_c2w=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                    )
                    ok, buf = cv2.imencode(
                        ".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
                    )
                    new_frames[cam_name] = RGBDFrame(
                        cam_name=cam_name,
                        monotonic_ns=ts,
                        rgb=rgb,
                        depth=depth,
                        rgb_jpeg=buf.tobytes() if ok else b"",
                        calibration=cal,
                        frame_seq=self._frame_seq,
                    )
            elif self._sim is not None and hasattr(self._sim, "render"):
                for cam_name in self._camera_names:
                    try:
                        rgb, depth = self._sim.render(cam_name)
                        cam_dict = self._sim.camera(cam_name)
                    except Exception:
                        continue
                    cal = libero_camera_dict_to_calibration(cam_name, cam_dict)
                    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
                    depth_f32 = np.asarray(depth, dtype=np.float32)
                    ok, buf = cv2.imencode(
                        ".jpg", rgb_u8[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
                    )
                    new_frames[cam_name] = RGBDFrame(
                        cam_name=cam_name,
                        monotonic_ns=ts,
                        rgb=rgb_u8,
                        depth=depth_f32,
                        rgb_jpeg=buf.tobytes() if ok else b"",
                        calibration=cal,
                        frame_seq=self._frame_seq,
                    )

            if new_frames:
                self._latest_frames = new_frames

    def get_state(self) -> RobotState:
        with self._lock:
            return RobotState(
                monotonic_ns=now_ns(),
                eef_pose=list(self._eef_pose),
                eef_vel=[0.0] * 6,
                eef_speed_mps=0.0 if self._in_flight is None else self._in_flight.eef_speed_mps,
                gripper_width=self._gripper_width,
                wrench_6d=list(self._wrench_6d),
                in_flight_cmd=self._in_flight,
                is_holding_object=self._is_holding,
                motion_mode=self._motion_mode,
            )

    def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
        with self._lock:
            return dict(self._latest_frames)

    # ------------------------------------------------------------------
    # Motion Dispatch & Async Worker
    # ------------------------------------------------------------------
    def send_motion(self, cmd: ActionCommand) -> CommandResult:
        ok, reason = validate_primitive_args(cmd.name, cmd.args)
        if not ok:
            res = CommandResult(
                cmd_id=cmd.cmd_id,
                epoch_id=cmd.epoch_id,
                status="aborted",
                message=f"invalid args: {reason}",
                actual_eef_pose=self.get_state().eef_pose,
            )
            self._store_immediate(res)
            return res

        with self._lock:
            if self._motion_mode == "estop":
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="rejected_barrier",
                    message="hal_in_estop",
                    actual_eef_pose=list(self._eef_pose),
                )
                self._store_immediate(res)
                return res

            if int(cmd.epoch_id) < self._min_epoch_id:
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="rejected_stale_epoch",
                    message=f"hal_stale_epoch:{cmd.epoch_id}<{self._min_epoch_id}",
                    actual_eef_pose=list(self._eef_pose),
                )
                self._store_immediate(res)
                return res

            if cmd.name == "keep_going":
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="noop",
                    message="continuing current LIBERO motion",
                    actual_eef_pose=list(self._eef_pose),
                )
                self._store_immediate(res)
                return res

            if cmd.name == "done":
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="completed",
                    message="task marked done",
                    actual_eef_pose=list(self._eef_pose),
                )
                self._store_immediate(res)
                return res

            self._cmd_events[cmd.cmd_id] = threading.Event()
            self._cancel_active.clear()
            self._motion_mode = "moving"
            self._cmd_queue.put(cmd)
            return CommandResult(
                cmd_id=cmd.cmd_id,
                epoch_id=cmd.epoch_id,
                status="accepted",
                message=f"queued {cmd.name} for LIBERO backend",
                actual_eef_pose=list(self._eef_pose),
            )

    def _store_immediate(self, res: CommandResult) -> None:
        with self._lock:
            self._cmd_results[res.cmd_id] = res
            evt = threading.Event()
            evt.set()
            self._cmd_events[res.cmd_id] = evt

    def _record_result(self, cmd: ActionCommand, status: Any, message: str, started_ns: Optional[int] = None) -> None:
        end_ns = now_ns()
        dur_ms = 0.0 if started_ns is None else (end_ns - started_ns) / 1_000_000.0
        with self._lock:
            res = CommandResult(
                cmd_id=cmd.cmd_id,
                epoch_id=cmd.epoch_id,
                status=status,
                message=message,
                actual_eef_pose=list(self._eef_pose),
                duration_ms=dur_ms,
                monotonic_ns=end_ns,
            )
            self._cmd_results[cmd.cmd_id] = res
            evt = self._cmd_events.get(cmd.cmd_id)
            if evt is not None:
                evt.set()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                cmd = self._cmd_queue.get(timeout=self._poll_period_s)
            except queue.Empty:
                self._refresh_observations()
                continue
            if cmd is None:
                break
            self._execute_command(cmd)
            self._refresh_observations()

    def _execute_command(self, cmd: ActionCommand) -> None:
        started_ns = now_ns()
        args = cmd.args or {}
        with self._lock:
            cur_xyz = list(self._eef_pose[:3])
            self._in_flight = InFlightStatus(
                cmd_id=cmd.cmd_id,
                remaining_time_ms=500.0,
                planned_end_pose=list(self._eef_pose),
                eef_speed_mps=float(args.get("speed_mps", 0.20)),
                name=cmd.name,
                tier=cmd.tier,
                epoch_id=cmd.epoch_id,
                progress=0.0,
                started_ns=started_ns,
            )

        try:
            if self._cancel_active.is_set():
                self._record_result(cmd, "aborted", "cancelled before start", started_ns)
                return

            if cmd.name in ("move_to", "approach_object", "transport_to", "lift"):
                target_xyz = self._resolve_xyz(cmd.name, cur_xyz, args)
                speed = float(args.get("speed_mps", 0.22))
                yaw_deg = math.degrees(float(args["yaw_rad"])) if args.get("yaw_rad") is not None else None
                if cmd.name == "transport_to" and args.get("clearance_z") is not None:
                    cz = float(args["clearance_z"])
                    self._backend_goto([cur_xyz[0], cur_xyz[1], cz], yaw_deg=yaw_deg, speed=speed)
                    self._backend_goto([target_xyz[0], target_xyz[1], cz], yaw_deg=yaw_deg, speed=speed)
                self._backend_goto(target_xyz, yaw_deg=yaw_deg, speed=speed)
            elif cmd.name == "grasp":
                if args.get("target_xyz") is not None:
                    self._backend_goto(
                        [float(v) for v in args["target_xyz"]],
                        speed=float(args.get("speed_mps", 0.14)),
                    )
                self._backend_gripper("close")
            elif cmd.name == "release":
                self._backend_gripper("open")
            elif cmd.name == "place_on":
                tx, ty, tz = [float(v) for v in args["target_xyz"]]
                tz += float(args.get("z_offset_m", 0.0))
                self._backend_goto([tx, ty, tz], speed=float(args.get("speed_mps", 0.12)))
                if bool(args.get("release", True)):
                    self._backend_gripper("open")
            elif cmd.name == "compliant_insert":
                if args.get("target_xyz") is not None:
                    dest = [float(v) for v in args["target_xyz"]]
                else:
                    dest = [cur_xyz[0], cur_xyz[1], cur_xyz[2] + float(args.get("delta_z", -0.04))]
                self._backend_goto(dest, speed=float(args.get("speed_mps", 0.06)))
            elif cmd.name == "wait":
                steps = max(1, int(round(float(args.get("duration_s", 0.2)) / LIBERO_CONTROL_DT)))
                if self._robot is not None and hasattr(self._robot, "wait"):
                    self._robot.wait(steps)
                elif self._arm is not None and hasattr(self._arm, "wait"):
                    self._arm.wait(steps)

            self._refresh_observations()
            status = "aborted" if self._cancel_active.is_set() else "completed"
            self._record_result(cmd, status, f"{cmd.name} {status}", started_ns)
        except Exception as exc:
            self._record_result(cmd, "aborted", f"LIBERO execution error: {exc}", started_ns)
        finally:
            with self._lock:
                self._in_flight = None
                if self._motion_mode == "moving":
                    self._motion_mode = "idle"

    def _resolve_xyz(self, name: str, cur_xyz: list[float], args: dict[str, Any]) -> list[float]:
        if name == "lift":
            tz = float(args["target_z"]) if args.get("target_z") is not None else cur_xyz[2] + float(args.get("delta_z", 0.12))
            return [cur_xyz[0], cur_xyz[1], tz]
        tx, ty, tz = [float(v) for v in args["target_xyz"]]
        if name == "approach_object":
            tz += float(args.get("z_offset_m", args.get("clearance_m", 0.0)))
        return [tx, ty, tz]

    def _backend_goto(
        self,
        xyz: list[float],
        *,
        yaw_deg: Optional[float] = None,
        speed: float = 0.22,
    ) -> None:
        if self._robot is not None and hasattr(self._robot, "goto"):
            self._robot.goto(tuple(xyz), yaw=yaw_deg, speed=min(speed, 0.25))
        elif self._arm is not None and hasattr(self._arm, "goto"):
            self._arm.goto(tuple(xyz), yaw=yaw_deg, speed=min(speed, 0.25))
        with self._lock:
            self._eef_pose[:3] = [float(v) for v in xyz]

    def _backend_gripper(self, opening: str | float) -> None:
        if self._robot is not None and hasattr(self._robot, "gripper"):
            res = self._robot.gripper(opening)
            with self._lock:
                if hasattr(res, "width_m"):
                    self._gripper_width = float(res.width_m)
                if hasattr(res, "holding") and res.holding is not None:
                    self._is_holding = bool(res.holding)
        elif self._arm is not None and hasattr(self._arm, "gripper"):
            self._arm.gripper(opening)
        else:
            with self._lock:
                self._gripper_width = 0.02 if opening == "close" else MAX_PANDA_GRIPPER_WIDTH
                self._is_holding = opening == "close"

    def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult:
        with self._lock:
            existing = self._cmd_results.get(cmd_id)
            if existing is not None:
                return existing
            evt = self._cmd_events.get(cmd_id)
        if evt is None:
            return CommandResult(
                cmd_id=cmd_id,
                epoch_id=0,
                status="aborted",
                message=f"unknown cmd_id {cmd_id!r}",
                actual_eef_pose=self.get_state().eef_pose,
            )
        evt.wait(timeout=max(0.0, float(timeout_s)))
        with self._lock:
            res = self._cmd_results.get(cmd_id)
        if res is not None:
            return res
        return CommandResult(
            cmd_id=cmd_id,
            epoch_id=0,
            status="aborted",
            message=f"timed out waiting for {cmd_id!r}",
            actual_eef_pose=self.get_state().eef_pose,
        )

    # ------------------------------------------------------------------
    # Safety Flush Responses & Goal Check
    # ------------------------------------------------------------------
    def bump_min_epoch(self, new_epoch: int) -> int:
        with self._lock:
            self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            return self._min_epoch_id

    def reset_min_epoch(self, epoch: int = 1) -> None:
        with self._lock:
            self._min_epoch_id = max(1, int(epoch))

    def soft_hold(self, reason: str = "", *, new_epoch: Optional[int] = None) -> RobotState:
        with self._lock:
            if new_epoch is not None:
                self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            if self._motion_mode == "estop":
                return self.get_state()
            self._cancel_active.set()
            self._motion_mode = "soft_hold"
            self._in_flight = None
        return self.get_state()

    def compliant_retract(
        self, distance_m: float = 0.05, reason: str = "", *, new_epoch: Optional[int] = None
    ) -> RobotState:
        with self._lock:
            if new_epoch is not None:
                self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            if self._motion_mode == "estop":
                return self.get_state()
            self._cancel_active.set()
            self._motion_mode = "compliant_retract"
            self._in_flight = None
            target = [self._eef_pose[0] - 0.3 * distance_m, self._eef_pose[1], self._eef_pose[2] + distance_m]
        self._backend_goto(target, speed=0.15)
        return self.get_state()

    def hard_estop(self, reason: str = "", *, new_epoch: Optional[int] = None) -> RobotState:
        self._cancel_active.set()
        with self._lock:
            if new_epoch is not None:
                self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            self._motion_mode = "estop"
            self._in_flight = None
        return self.get_state()

    def check_goal(self) -> tuple[bool, dict[str, Any]]:
        if self._sim is not None:
            if hasattr(self._sim, "check_success"):
                ok = bool(self._sim.check_success())
                return ok, {"backend": "libero", "success": ok}
            ok = bool(getattr(self._sim, "success", False))
            return ok, {"backend": "libero", "success": ok}
        return False, {"backend": "libero_detached", "success": False}
