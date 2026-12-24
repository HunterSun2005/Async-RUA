"""Preemptable 20 Hz wall-clock LIBERO Hardware Abstraction Layer (``RobotHAL``).

Bridges Fast-RUA's real ``rua_harness.benches.libero`` APIs
(``LiberoSim``, ``libero.control.Robot``, ``libero.cameras``, ``arm.Arm``,
and ``vision.rgbd.DepthView``) to Async-RUA's asynchronous ``RobotHAL``
Protocol without requiring ``libero``, ``liberopro``, ``robosuite``, or
``rua_harness`` at module import time.

Key design guarantees:
1. **Zero import-time LIBERO dependency**: ``rua_harness`` / ``liberopro`` /
   ``robosuite`` are lazily imported ONLY inside
   :meth:`LiberoRuaHarnessAdapter.from_libero_task`. Any duck-typed
   ``LiberoSim`` + ``Robot`` pair can be injected into ``__init__``.
2. **Genuine 20 Hz wall-clock background stepping thread (``DT = 0.05 s``)**:
   Steps the simulator continuously on a single dedicated thread paced by
   ``time.monotonic_ns()``. Never calls blocking multi-step ``arm.follow()`` /
   ``arm.goto()`` / ``arm.grip()``; instead computes per-step OSC deltas on
   the fly via ``robot.arm_command(...)`` + ``robot.step(...)``.
3. **Strict sim/renderer thread affinity**: While the wall-clock thread is
   running, ALL calls into ``sim`` and ``robot`` (including ``step``,
   ``observe``, ``tcp``, ``finger_width``, ``proprio``, ``reset``,
   ``env.check_success``, and ``straining``) occur exclusively on the
   background thread — zero cross-thread simulator access.
4. **Single-step preemption & v1.1 atomic safety semantics**:
   - ``soft_hold``, ``compliant_retract``, and ``hard_estop`` interrupt any
     in-flight motion within ``<= 1`` control step (50 ms) on the sim thread.
   - Atomic ``_min_epoch_id`` checked under ``self._lock`` in ``send_motion``.
   - Non-downgradable L3 ``estop`` lock until explicit ``clear_estop()`` or
     ``reset()``.
   - Hard Tier 2 execution barrier enforcing ``TIER2_BARRIER_MAX_SPEED_MPS``
     (``0.03 m/s``) and smooth Tier 1 corner blending without stopping to zero.
   - Real contact/strain 6D wrench estimation (never permanently zero),
     ``robot_mask`` pass-through, real camera calibration (zero hardcoded
     identity extrinsics), and bounded command history pruning (``<= 512``).
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal, Optional, Sequence

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from async_rua.contracts import (
    ActionCommand,
    CameraCalibration,
    CommandResult,
    CommandStatus,
    InFlightStatus,
    MotionMode,
    RGBDFrame,
    RobotState,
    TIER2_BARRIER_MAX_SPEED_MPS,
    TaskSpec,
    now_ns,
)
from async_rua.primitives import infer_command_tier, validate_primitive_args
from async_rua.primitives.local.motion import LocalMotion

#: Official LIBERO / robosuite OSC_POSE control period (20 Hz).
LIBERO_CONTROL_DT: float = 0.05
LIBERO_CONTROL_HZ: float = 1.0 / LIBERO_CONTROL_DT
LIBERO_STEP_NS: int = int(round(LIBERO_CONTROL_DT * 1_000_000_000))

#: Panda parallel-jaw stroke and proprioceptive grasp thresholds (matching armhost.py).
MAX_PANDA_GRIPPER_WIDTH: float = 0.08
HOLD_MIN_WIDTH_M: float = 0.004
HOLD_NEARLY_OPEN_RATIO: float = 0.90
FINGERS_STILL_MPS: float = 0.02

#: LIBERO Panda workspace clamps (respecting libero/control.py FLOOR_Z = -0.05).
LIBERO_X_LIMITS: tuple[float, float] = (0.05, 0.90)
LIBERO_Y_LIMITS: tuple[float, float] = (-0.55, 0.55)
LIBERO_Z_LIMITS: tuple[float, float] = (-0.05, 0.80)
LIBERO_WORKSPACE_BOUNDS: dict[str, tuple[float, float]] = {
    "x": LIBERO_X_LIMITS,
    "y": LIBERO_Y_LIMITS,
    "z": LIBERO_Z_LIMITS,
}
DEFAULT_HOME_XYZ: tuple[float, float, float] = (0.35, 0.0, 0.28)
ClockMode = Literal["wallclock_realtime", "eval_pause_idle"]
HISTORY_DRAIN_INTERVAL_STEPS: int = 5

#: Panda grip-site -> tool axes rotation (matching rua_harness.benches.arm.PANDA_SITE_TO_TOOL).
PANDA_SITE_TO_TOOL: np.ndarray = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)

#: OpenCV -> OpenGL/MuJoCo camera axes transform (matching libero/cameras.py CV_TO_GL).
CV_TO_GL: np.ndarray = np.diag([1.0, -1.0, -1.0, 1.0])

#: Trajectory, blending, gripper, and memory-bounding constants.
DEFAULT_CRUISE_SPEED_MPS: float = 0.22
MAX_ARM_SPEED_MPS: float = 0.25
ARM_TURN_RAD_S: float = math.radians(60.0)
CORNER_BLEND_MIN_RADIUS_M: float = 0.03
CORNER_BLEND_REM_MS: float = 280.0
GRIPPER_CLOSE_MAX_STEPS: int = 20
GRIPPER_OPEN_MAX_STEPS: int = 16
GRIPPER_MIN_STEPS: int = 3
PREOPEN_MAX_STEPS = 8
PLACE_DWELL_STEPS = 2
PLACE_TOUCHDOWN_M = 0.025
PLACE_TOUCHDOWN_MPS = 0.08
SETTLE_MAX_STEPS: int = 6
CMD_HISTORY_MAX_ENTRIES: int = 512
CMD_HISTORY_KEEP_ENTRIES: int = 256
STRAIN_FORCE_N: float = 12.0

#: v1.5 per-step ``Arm.follow``-equivalent dynamics guards (mirroring rua_harness.benches.arm).
#: LIBERO floor (libero/control.py FLOOR_Z) and the lowest z a wrench-directed retract may target.
LIBERO_FLOOR_Z: float = -0.05
RETRACT_MIN_Z: float = max(LIBERO_FLOOR_Z + 0.02, -0.03)
#: Coarse reach ball about the Panda shoulder (robot0_link2, arm frame) -- arm.REACH_M.
REACH_M: float = 0.95
PANDA_SHOULDER_XYZ: tuple[float, float, float] = (0.0, 0.0, 0.333)
#: Slack (m) on workspace-bound preflight so float round-off never rejects a boundary target.
WORKSPACE_PREFLIGHT_TOL_M: float = 0.005
#: Keep offline teacher move goals inside the hard boundary to allow tracking error.
TEACHER_MOVE_MARGIN_M: float = 0.005
#: Tracking-lag blocked detection (arm.BEHIND / FAR_BEHIND / VERY_FAR / KEEP_UP / CLOSING / BLOCKED_STEPS).
BEHIND_M: float = 0.02
FAR_BEHIND_M: float = 0.06
VERY_FAR_M: float = 0.12
KEEP_UP: float = 0.3
CLOSING: float = 0.95
BLOCKED_STEPS: int = 5
#: Elbow stretch guard (arm.STRETCH_STOP / SLOW_ROOM / SLOWEST_ROOM / SLOWEST).
STRETCH_STOP_RAD: float = math.radians(15.0)
SLOW_ROOM_RAD: float = math.radians(50.0)
SLOWEST_ROOM_RAD: float = math.radians(40.0)
SLOWEST: float = 0.4
#: Max change of the elbow speed scale per 20 Hz tick (keeps the slowdown C0-smooth).
SPEED_SCALE_MAX_STEP: float = 0.15
#: Panda joint 4 angle (rad) where the elbow is straight (room = |q4 - straight|).
PANDA_ELBOW_STRAIGHT_RAD: float = 0.0
#: Give-way (arm.give_way): pull the hand this far toward the shoulder at this speed.
GIVE_WAY_M: float = 0.04
GIVE_WAY_SPEED_MPS: float = 0.10
#: Consecutive straining ticks during a motion before it is aborted (runaway-strain guard).
STRAIN_ABORT_STEPS: int = 2
FREE_SPACE_STRAIN_ABORT_STEPS = 4
#: Minimum measured reaction force (N) for a wrench-normal directed compliant retract.
RETRACT_MIN_WRENCH_N: float = 2.0

GUARD_MSG_UNREACHABLE = "unreachable_target"
GUARD_MSG_BLOCKED = "blocked_by_contact"
GUARD_MSG_ELBOW = "elbow_stretch_limit"
GUARD_MSG_STRAIN = "motor_strain_limit"

#: Positional Tier 1 primitives subject to reachability preflight and tracking-lag BLOCKED detection.
T1_POSITIONAL_PRIMITIVES: frozenset[str] = frozenset({"move_to", "approach_object", "lift", "transport_to"})


# ----------------------------------------------------------------------
# SO(3) & Geometry Utilities (pure NumPy, zero external dependencies)
# ----------------------------------------------------------------------
def _rotvec(r: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a 3x3 rotation matrix (matches arm.rotvec)."""
    r = np.asarray(r, dtype=np.float64)
    cos_val = max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) * 0.5))
    angle = math.acos(cos_val)
    if angle < 1e-9:
        return np.zeros(3, dtype=np.float64)
    if angle > math.pi - 1e-6:
        m = (r + np.eye(3, dtype=np.float64)) * 0.5
        axis = np.sqrt(np.clip(np.diag(m), 0.0, None))
        k = int(np.argmax(axis))
        axis = m[:, k] / max(float(axis[k]), 1e-12)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            return np.array([angle, 0.0, 0.0], dtype=np.float64)
        return (axis / norm) * angle
    w = np.array(
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
        dtype=np.float64,
    ) / (2.0 * math.sin(angle))
    return w * angle


def _rotation_from_rotvec(v: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix of an axis-angle vector (matches arm.rotation)."""
    v = np.asarray(v, dtype=np.float64)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = v / angle
    kx = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)


def _mat_to_quat_xyzw(r: np.ndarray) -> list[float]:
    """Convert 3x3 rotation matrix to unit quaternion [qx, qy, qz, qw]."""
    m = np.asarray(r, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        return [0.0, 0.0, 0.0, 1.0]
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(norm) or norm < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [qx / norm, qy / norm, qz / norm, qw / norm]


def _topdown_tool_rot(yaw_rad: float) -> np.ndarray:
    """LIBERO tool orientation pointing straight down (pitch=90 deg) with given yaw (rad).

    Matches ``rua_harness.benches.pose.rotation_of(90.0, math.degrees(yaw_rad), 0.0)``:
    tool x (approach) = [0, 0, -1], tool y (finger line) = [-sin(yaw), cos(yaw), 0].
    """
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry90 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    return rz @ ry90


def _pose4x4_to_7d(pose: np.ndarray) -> list[float]:
    """Convert 4x4 homogeneous matrix to 7D pose [x, y, z, qx, qy, qz, qw]."""
    p = pose[:3, 3]
    q = _mat_to_quat_xyzw(pose[:3, :3])
    return [float(p[0]), float(p[1]), float(p[2]), q[0], q[1], q[2], q[3]]


def _make_pose4x4(xyz: np.ndarray, rot: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = xyz
    return mat


def _clamp_libero_xyz(xyz: np.ndarray) -> np.ndarray:
    return np.array(
        [
            float(np.clip(xyz[0], LIBERO_X_LIMITS[0], LIBERO_X_LIMITS[1])),
            float(np.clip(xyz[1], LIBERO_Y_LIMITS[0], LIBERO_Y_LIMITS[1])),
            float(np.clip(xyz[2], LIBERO_Z_LIMITS[0], LIBERO_Z_LIMITS[1])),
        ],
        dtype=np.float64,
    )


def _build_rounded_path(
    waypoints: Sequence[np.ndarray], samples_per_corner: int = 10
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build a C1-smooth arc-length sampled polyline from 2+ 3D waypoints."""
    if len(waypoints) < 2:
        pts = np.asarray(waypoints, dtype=np.float64).reshape(-1, 3)
        return pts, np.zeros(len(pts), dtype=np.float64), 0.0

    clean: list[np.ndarray] = [np.asarray(waypoints[0], dtype=np.float64)]
    for wp in waypoints[1:]:
        p = np.asarray(wp, dtype=np.float64)
        if float(np.linalg.norm(p - clean[-1])) > 1e-4:
            clean.append(p)
    if len(clean) == 1:
        pts = np.stack([clean[0], clean[0]], axis=0)
        return pts, np.array([0.0, 0.0], dtype=np.float64), 0.0

    if len(clean) == 2:
        pts = np.stack(clean, axis=0)
        length = float(np.linalg.norm(pts[1] - pts[0]))
        return pts, np.array([0.0, length], dtype=np.float64), length

    dense: list[np.ndarray] = [clean[0]]
    for i in range(1, len(clean) - 1):
        prev_p, curr_p, next_p = clean[i - 1], clean[i], clean[i + 1]
        v_in = curr_p - prev_p
        v_out = next_p - curr_p
        len_in = float(np.linalg.norm(v_in))
        len_out = float(np.linalg.norm(v_out))
        r = min(0.035, 0.35 * len_in, 0.35 * len_out)
        p_in = curr_p - (v_in / max(len_in, 1e-9)) * r
        p_out = curr_p + (v_out / max(len_out, 1e-9)) * r
        for k in range(samples_per_corner + 1):
            u = k / samples_per_corner
            q = (1.0 - u) ** 2 * p_in + 2.0 * (1.0 - u) * u * curr_p + u ** 2 * p_out
            dense.append(q)
    dense.append(clean[-1])

    pts = np.stack(dense, axis=0)
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    return pts, cum, float(cum[-1])


class _SmoothPoseTrajectory:
    """Continuous-time C1 6-DoF trajectory with Hermite velocity blending for 20 Hz OSC stepping."""

    def __init__(
        self,
        waypoints: Sequence[np.ndarray],
        rot0: np.ndarray,
        rot1: np.ndarray,
        *,
        v0: Optional[np.ndarray] = None,
        speed_mps: float = DEFAULT_CRUISE_SPEED_MPS,
        blend_radius_m: float = 0.0,
        use_tail: bool = True,
        standard_trapezoid: bool = True,
    ) -> None:
        self.pts, self.cum_s, self.total_len = _build_rounded_path(waypoints)
        self.rot0 = np.asarray(rot0, dtype=np.float64).copy()
        self.rot1 = np.asarray(rot1, dtype=np.float64).copy()
        self._rot_delta = _rotvec(self.rot1 @ self.rot0.T)
        self._rot_angle = float(np.linalg.norm(self._rot_delta))

        self.speed_mps = float(np.clip(speed_mps, 0.01, MAX_ARM_SPEED_MPS))
        self.v0 = (
            np.zeros(3, dtype=np.float64)
            if v0 is None
            else np.asarray(v0, dtype=np.float64).copy()
        )
        self.standard_trapezoid = bool(standard_trapezoid)

        if self.total_len > 1e-6:
            d0 = self.pts[1] - self.pts[0]
            self._dir0 = d0 / max(float(np.linalg.norm(d0)), 1e-9)
        else:
            self._dir0 = np.zeros(3, dtype=np.float64)

        v_proj = float(np.clip(float(np.dot(self.v0, self._dir0)), 0.0, self.speed_mps))
        if self.total_len < 0.03:
            v_proj = 0.0
        self.v_start = v_proj

        nom_acc = 0.15
        if self.standard_trapezoid:
            nom_tail = 0.25 if use_tail else 0.15
            tail_coeff = 0.5
        else:
            nom_tail = 0.50 if use_tail else 0.18
            tail_coeff = 1.0 / 3.0
        self._tail_coeff = tail_coeff

        l_min = 0.5 * (self.v_start + self.speed_mps) * nom_acc + tail_coeff * self.speed_mps * nom_tail
        min_rot_t = self._rot_angle / ARM_TURN_RAD_S

        if self.total_len <= 1e-4:
            self.t_acc = 0.0
            self.t_cruise = 0.0
            self.t_tail = 0.0
            self.v_peak = 0.0
            self.v_start = 0.0
            self.lin_duration_s = 0.0
        elif self.total_len >= l_min:
            self.t_acc = nom_acc
            self.t_tail = nom_tail
            self.v_peak = self.speed_mps
            self.t_cruise = (self.total_len - l_min) / self.v_peak
            self.lin_duration_s = self.t_acc + self.t_cruise + self.t_tail
        else:
            scale = math.sqrt(max(self.total_len / max(l_min, 1e-6), 0.04))
            self.t_acc = max(0.05, nom_acc * scale)
            min_tail_s = 0.10 if (self.standard_trapezoid or not use_tail) else 0.20
            self.t_tail = max(min_tail_s, nom_tail * scale)
            self.t_cruise = 0.0
            denom = 0.5 * self.t_acc + tail_coeff * self.t_tail
            max_v_start = max(0.0, (self.total_len - 0.001) / max(0.5 * self.t_acc, 1e-6))
            self.v_start = min(self.v_start, max_v_start, self.speed_mps)
            self.v_peak = min(
                self.speed_mps,
                max(0.0, (self.total_len - 0.5 * self.v_start * self.t_acc) / max(denom, 1e-6)),
            )
            covered = 0.5 * (self.v_start + self.v_peak) * self.t_acc + tail_coeff * self.v_peak * self.t_tail
            if covered > 1e-7:
                ratio = self.total_len / covered
                self.v_start *= ratio
                self.v_peak *= ratio
            self.lin_duration_s = self.t_acc + self.t_tail

        self.duration_s = max(self.lin_duration_s, min_rot_t, LIBERO_CONTROL_DT)

        self._v_mismatch = self.v0 - self.v_start * self._dir0
        if float(np.linalg.norm(self._v_mismatch)) > 1e-3 and self.duration_s > 0.10:
            desired_blend = 0.15 + min(0.10, float(blend_radius_m) * 2.5)
            self.t_blend = min(desired_blend, 0.55 * self.duration_s)
            self.is_blended = True
        else:
            self.t_blend = 0.0
            self.is_blended = float(np.linalg.norm(self.v0)) > 0.015

    @property
    def end_xyz(self) -> np.ndarray:
        return self.pts[-1].copy()

    @property
    def end_pose_4x4(self) -> np.ndarray:
        return _make_pose4x4(self.end_xyz, self.rot1)

    def _arc_s_and_ds(self, t: float) -> tuple[float, float]:
        if self.total_len <= 1e-6 or self.lin_duration_s <= 1e-9:
            return self.total_len, 0.0
        if t <= 0.0:
            return 0.0, self.v_start
        if t >= self.lin_duration_s:
            return self.total_len, 0.0

        if t <= self.t_acc and self.t_acc > 1e-9:
            phase = math.pi * t / self.t_acc
            s = (
                0.5 * (self.v_start + self.v_peak) * t
                - 0.5 * (self.v_peak - self.v_start) * (self.t_acc / math.pi) * math.sin(phase)
            )
            ds = self.v_start + 0.5 * (self.v_peak - self.v_start) * (1.0 - math.cos(phase))
            return float(np.clip(s, 0.0, self.total_len)), max(0.0, ds)

        s_acc = 0.5 * (self.v_start + self.v_peak) * self.t_acc
        t_end_cruise = self.t_acc + self.t_cruise
        if t <= t_end_cruise:
            s = s_acc + self.v_peak * (t - self.t_acc)
            return float(np.clip(s, 0.0, self.total_len)), self.v_peak

        u = max(0.0, self.lin_duration_s - t)
        if self.t_tail <= 1e-9:
            return self.total_len, 0.0

        if self.standard_trapezoid:
            phase = math.pi * u / self.t_tail
            rem_s = 0.5 * self.v_peak * (u - (self.t_tail / math.pi) * math.sin(phase))
            s = self.total_len - rem_s
            ds = 0.5 * self.v_peak * (1.0 - math.cos(phase))
            return float(np.clip(s, 0.0, self.total_len)), max(0.0, ds)

        frac = u / self.t_tail
        s = self.total_len - self.v_peak * self.t_tail * (frac ** 3) / 3.0
        ds = self.v_peak * (frac ** 2)
        return float(np.clip(s, 0.0, self.total_len)), max(0.0, ds)

    def _sample_polyline(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        if self.total_len <= 1e-6:
            return self.pts[-1].copy(), np.zeros(3, dtype=np.float64)
        idx = int(np.searchsorted(self.cum_s, s, side="right")) - 1
        idx = max(0, min(idx, len(self.pts) - 2))
        s0, s1 = self.cum_s[idx], self.cum_s[idx + 1]
        seg = max(s1 - s0, 1e-9)
        alpha = float(np.clip((s - s0) / seg, 0.0, 1.0))
        p = (1.0 - alpha) * self.pts[idx] + alpha * self.pts[idx + 1]
        tangent = (self.pts[idx + 1] - self.pts[idx]) / seg
        return p, tangent

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(pose_4x4, lin_vel_3, ang_vel_3)`` at elapsed time ``t`` seconds."""
        t_clamped = float(np.clip(t, 0.0, self.duration_s))
        s, ds = self._arc_s_and_ds(t_clamped)
        pos, tangent = self._sample_polyline(s)
        vel = tangent * ds

        if self.t_blend > 1e-6 and t_clamped < self.t_blend:
            q = t_clamped / self.t_blend
            h = t_clamped * ((1.0 - q) ** 2)
            dh = (1.0 - q) * (1.0 - 3.0 * q)
            pos = pos + self._v_mismatch * h
            vel = vel + self._v_mismatch * dh

        u_rot = t_clamped / max(self.duration_s, 1e-6)
        alpha_rot = 0.5 * (1.0 - math.cos(math.pi * u_rot))
        dalpha_dt = 0.5 * (math.pi / max(self.duration_s, 1e-6)) * math.sin(math.pi * u_rot)
        rot = _rotation_from_rotvec(alpha_rot * self._rot_delta) @ self.rot0
        ang_vel = dalpha_dt * self._rot_delta
        return _make_pose4x4(_clamp_libero_xyz(pos), rot), vel, ang_vel


class _PlaceTrajectory(_SmoothPoseTrajectory):
    """Decelerate into the last 25 mm without a stop/restart at the waypoint."""

    def __init__(
        self, start: np.ndarray, dest: np.ndarray, rot0: np.ndarray, rot1: np.ndarray, speed_mps: float
    ) -> None:
        waypoints = [start]
        if start[2] > dest[2] + PLACE_TOUCHDOWN_M:
            touch = dest + np.array([0.0, 0.0, PLACE_TOUCHDOWN_M])
            # Round the lateral turn above the slow zone, leaving the final leg vertical.
            if start[2] > touch[2] + 0.01 and np.linalg.norm(start[:2] - dest[:2]) > 1e-4:
                waypoints.append(touch + np.array([0.0, 0.0, 0.01]))
            waypoints.append(touch)
        waypoints.append(dest)
        super().__init__(waypoints, rot0, rot1, speed_mps=speed_mps, use_tail=False)
        slow = min(self.speed_mps, PLACE_TOUCHDOWN_MPS)
        upper = self.total_len - PLACE_TOUCHDOWN_M if len(waypoints) > 2 else 0.0
        fast = self.speed_mps
        # Fit the three velocity ramps and dwell into the old 0.12 m/s
        # trapezoid's tick budget when possible. Never speed up touchdown.
        ramp = LIBERO_CONTROL_DT
        if upper > 0:
            old_duration = float(np.linalg.norm(dest - start)) / 0.12 + 0.15
            travel = upper / fast + PLACE_TOUCHDOWN_M / slow
            ticks = max(math.ceil(old_duration / ramp - 1e-9) - PLACE_DWELL_STEPS,
                        math.ceil(travel / ramp - 1e-9))
            spare = ticks * ramp - travel
            if spare > 1e-9:
                ramp = min(ramp, spare / (1.5 - 0.5 * slow / fast))
        self._ramps: list[tuple[float, float, float, float]] = []
        t = s = v = 0.0

        def add(duration: float, end_speed: float) -> None:
            nonlocal t, s, v
            if duration > 0:
                self._ramps.append((t, s, v, (end_speed - v) / duration))
                s += (v + end_speed) * duration / 2
                t += duration
                v = end_speed

        overhead = (fast + slow / 2) * ramp
        if upper >= overhead:
            add(ramp, fast)
            add((upper - overhead) / fast, fast)
            add(ramp, slow)
        else:
            add(min(ramp, self.total_len / slow), slow)
        tail = min(ramp, self.total_len / slow)
        add((self.total_len - s) / slow - tail / 2, slow)
        add(tail, 0.0)
        self.lin_duration_s = t
        self.duration_s = max(t, self._rot_angle / ARM_TURN_RAD_S, LIBERO_CONTROL_DT)

    def _arc_s_and_ds(self, t: float) -> tuple[float, float]:
        if t >= self.lin_duration_s:
            return self.total_len, 0.0
        for start, s, v, accel in reversed(self._ramps):
            if t >= start:
                dt = t - start
                return s + dt * (v + accel * dt / 2), v + accel * dt
        return 0.0, 0.0


# ----------------------------------------------------------------------
# Camera Calibration & RGBDFrame Construction Helpers
# ----------------------------------------------------------------------
def _rgbd_frame_supports_robot_mask(frame_cls: type = RGBDFrame) -> bool:
    """Return True if ``frame_cls`` defines a ``robot_mask`` dataclass field."""
    dc_fields = getattr(frame_cls, "__dataclass_fields__", None)
    return bool(dc_fields and "robot_mask" in dc_fields)


def _encode_jpeg(rgb: np.ndarray, jpeg_quality: int) -> bytes:
    quality = int(np.clip(jpeg_quality, 30, 98))
    ok, buf = cv2.imencode(
        ".jpg",
        np.ascontiguousarray(rgb[:, :, ::-1]),
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )
    return buf.tobytes() if ok else b""


def _make_rgbd_frame(
    *,
    cam_name: str,
    monotonic_ns: int,
    rgb: np.ndarray,
    depth: np.ndarray,
    rgb_jpeg: bytes,
    calibration: CameraCalibration,
    frame_seq: int = 0,
    robot_mask: Optional[np.ndarray] = None,
    frame_cls: type = RGBDFrame,
) -> RGBDFrame:
    """Build an ``RGBDFrame``, cleanly attaching ``robot_mask`` if supported by ``RGBDFrame``."""
    kwargs: dict[str, Any] = {
        "cam_name": str(cam_name),
        "monotonic_ns": int(monotonic_ns),
        "rgb": rgb,
        "depth": depth,
        "rgb_jpeg": rgb_jpeg,
        "calibration": calibration,
        "frame_seq": int(frame_seq),
    }
    if _rgbd_frame_supports_robot_mask(frame_cls):
        kwargs["robot_mask"] = (
            np.asarray(robot_mask, dtype=bool).copy() if robot_mask is not None else None
        )
    return frame_cls(**kwargs)


def libero_camera_dict_to_calibration(cam_name: str, cam_dict: dict[str, Any]) -> CameraCalibration:
    """Convert a ``rua_harness.benches.libero`` camera dict into ``CameraCalibration``.

    Supports both native ``LiberoSim.camera(cam)`` dicts (``pose``, ``focal``,
    ``width``, ``height``) and calibrated ``CalibratedCameras.camera(cam)``
    dicts (``pose``, ``k`` / ``K``, ``focal``, ``width``, ``height``), as well
    as OpenCV-convention ``pose_cv`` dicts (converted via ``CV_TO_GL``).
    Never synthesizes a hardcoded identity extrinsic matrix.
    """
    if not isinstance(cam_dict, dict):
        raise ValueError(f"Camera dict for {cam_name!r} must be a dict, got {type(cam_dict).__name__}")

    width = int(cam_dict["width"])
    height = int(cam_dict["height"])
    k = cam_dict.get("k")
    if k is None:
        k = cam_dict.get("K")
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

    if "pose" in cam_dict and cam_dict["pose"] is not None:
        pose = np.asarray(cam_dict["pose"], dtype=np.float64).reshape(4, 4)
    elif "pose_cv" in cam_dict and cam_dict["pose_cv"] is not None:
        pose = np.asarray(cam_dict["pose_cv"], dtype=np.float64).reshape(4, 4) @ CV_TO_GL
    else:
        raise ValueError(f"Camera dict for {cam_name!r} missing required 4x4 'pose' / 'pose_cv'")

    if not np.isfinite(pose).all():
        raise ValueError(f"Camera pose for {cam_name!r} contains non-finite values")

    return CameraCalibration(
        name=str(cam_name),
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
    lazy_jpeg: bool = False,
    frame_seq: int = 0,
    frame_cls: type = RGBDFrame,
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
    robot_mask = getattr(view, "robot", None)
    return _make_rgbd_frame(
        cam_name=cal.name,
        monotonic_ns=ts,
        rgb=rgb.copy(),
        depth=depth.copy(),
        rgb_jpeg=b"" if lazy_jpeg else _encode_jpeg(rgb, jpeg_quality),
        calibration=cal,
        frame_seq=int(frame_seq),
        robot_mask=robot_mask,
        frame_cls=frame_cls,
    )


# ----------------------------------------------------------------------
# Active Execution Record for 20 Hz Preemptable Loop
# ----------------------------------------------------------------------
@dataclass
class _ActiveExecution:
    """Internal state for a single active primitive executed step-by-step at 20 Hz."""

    cmd: ActionCommand
    started_ns: int
    sim_start_s: float
    phase: str  # preopen, traj, soft_touchdown, gripper_close, gripper_open, wait
    traj: Optional[_SmoothPoseTrajectory] = None
    phase_start_sim_s: float = 0.0
    phase_duration_s: float = 0.0
    prior_duration_s: float = 0.0
    planned_end_pose: list[float] = field(default_factory=list)
    gripper_target_opening: float = 1.0  # 0.0 closed .. 1.0 open
    gripper_steps: int = 0
    gripper_goal_sent: bool = False
    post_traj_action: Optional[str] = None  # "grasp_close" | "place_release" | None
    compliant_mode: bool = False
    force_limit_n: float = 5.0
    settle_steps: int = 0
    # v1.5 per-step dynamics guard bookkeeping (fresh per motion => reset on new motion / blend).
    plan_target_xyz: Optional[np.ndarray] = None
    plan_move_xyz: Optional[np.ndarray] = None
    plan_settling: bool = False
    behind_steps: int = 0
    far_before: Optional[float] = None
    strain_steps: int = 0
    max_lag_m: float = 0.0
    pending_target: Optional[np.ndarray] = None
    local: Optional[LocalMotion] = None

    @property
    def guarded_descent(self) -> bool:
        return (
            self.cmd.name == "move_to"
            and bool(self.cmd.args.get("stop_on_contact"))
            and self.traj is not None
            and self.traj.pts[-1, 2] < self.traj.pts[0, 2]
        )


# ----------------------------------------------------------------------
# Preemptable 20 Hz Wall-Clock LIBERO HAL
# ----------------------------------------------------------------------
class LiberoRuaHarnessAdapter:
    """Preemptable 20 Hz wall-clock ``RobotHAL`` backed by ``LiberoSim`` & ``libero.control.Robot``."""

    def __init__(
        self,
        sim: Any = None,
        robot: Any = None,
        *,
        arm: Any = None,
        sim_factory: Optional[Callable[[], tuple[Any, Any]]] = None,
        robot_factory: Optional[Callable[[Any], Any]] = None,
        view_provider: Optional[Callable[[], dict[str, Any]]] = None,
        camera_names: tuple[str, ...] = ("agentview", "wrist"),
        jpeg_quality: int = 85,
        lazy_jpeg: bool = False,
        control_hz: float = LIBERO_CONTROL_HZ,
        render_every_n_steps: int = 1,
        enable_rendering: bool = True,
        sync_step_wait_mode: bool = False,
        use_standard_trapezoid: bool = True,
        owns_sim: bool = False,
        clock_mode: ClockMode = "wallclock_realtime",
        task_instruction: Optional[str] = None,
        task_spec: Optional[TaskSpec] = None,
        task_horizon: Optional[int] = None,
        workspace_bounds: Optional[Any] = None,
        use_libero_move_bounds: bool = False,
        reach_m: float = REACH_M,
        reachability_preflight: bool = True,
        reachability_fn: Optional[Callable[[np.ndarray], bool]] = None,
        elbow_guard: bool = True,
        tracking_guard: bool = True,
        strain_guard: bool = True,
    ) -> None:
        if clock_mode not in ("wallclock_realtime", "eval_pause_idle"):
            raise ValueError(
                f"clock_mode must be 'wallclock_realtime' or 'eval_pause_idle', got {clock_mode!r}"
            )
        if robot is None and arm is not None:
            robot = arm
        if sim is None and robot is not None and hasattr(robot, "sim"):
            sim = robot.sim

        self._sim = sim
        self._robot = robot
        self._sim_factory = sim_factory
        self._robot_factory = robot_factory
        self._view_provider = view_provider
        self._camera_names = tuple(camera_names)
        self._jpeg_quality = int(np.clip(jpeg_quality, 30, 98))
        self._lazy_jpeg = bool(lazy_jpeg)
        self._control_hz = max(1.0, float(control_hz))
        self._control_dt = 1.0 / self._control_hz
        self._step_ns = int(round(self._control_dt * 1_000_000_000))
        self._render_every_n_steps = max(1, int(render_every_n_steps))
        self._enable_rendering = bool(enable_rendering)
        self.sync_step_wait_mode: bool = bool(sync_step_wait_mode)
        self._use_standard_trapezoid: bool = bool(use_standard_trapezoid)
        self._owns_sim = bool(owns_sim)
        self._sim_closed: bool = False
        self._clock_mode: ClockMode = clock_mode
        self._task_spec: Optional[TaskSpec] = task_spec
        self._task_instruction: Optional[str] = (
            str(task_instruction)
            if task_instruction is not None
            else (str(task_spec.instruction) if task_spec is not None and task_spec.instruction else None)
        )
        self._task_horizon: Optional[int] = int(task_horizon) if task_horizon is not None else None

        # v1.5 per-step Arm.follow-equivalent dynamics guards (reach / elbow / BLOCKED / strain).
        self._workspace_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
            self._normalize_bounds(workspace_bounds if workspace_bounds is not None else LIBERO_WORKSPACE_BOUNDS)
        )
        self._move_bounds = None
        if use_libero_move_bounds:
            if clock_mode != "eval_pause_idle" or not reachability_preflight:
                raise ValueError("LIBERO move bounds require paused evaluation with reachability checks")
            for axis, (lo, hi) in zip("xyz", self._workspace_bounds):
                lower, upper = LIBERO_WORKSPACE_BOUNDS[axis]
                if lo < lower or hi > upper:
                    raise ValueError("Move bounds must stay inside the LIBERO workspace")
            self._move_bounds = self._normalize_bounds(
                [(lo + TEACHER_MOVE_MARGIN_M, hi - TEACHER_MOVE_MARGIN_M)
                 for lo, hi in self._workspace_bounds]
            )
        self._reach_m: float = float(reach_m)
        self._reachability_preflight: bool = bool(reachability_preflight)
        self._reachability_fn: Optional[Callable[[np.ndarray], bool]] = reachability_fn
        self._elbow_guard: bool = bool(elbow_guard)
        self._tracking_guard: bool = bool(tracking_guard)
        self._strain_guard: bool = bool(strain_guard)
        self._shoulder_xyz: np.ndarray = np.array(PANDA_SHOULDER_XYZ, dtype=np.float64)
        self._shoulder_resolved: bool = False
        self._elbow_room_rad: Optional[float] = None
        self._prev_elbow_room_rad: Optional[float] = None
        self._elbow_speed_scale: float = 1.0
        self._strain_detected: bool = False
        self._last_guard_event: Optional[dict[str, Any]] = None
        self._last_retract_info: Optional[dict[str, Any]] = None
        self._guard_counts: dict[str, int] = {
            GUARD_MSG_UNREACHABLE: 0,
            GUARD_MSG_BLOCKED: 0,
            GUARD_MSG_ELBOW: 0,
            GUARD_MSG_STRAIN: 0,
        }

        # Concurrency & thread lifecycle
        self._lock = threading.RLock()
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._started_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running: bool = False
        self._startup_error: Optional[BaseException] = None
        self._thread_error: Optional[BaseException] = None

        # Thread-affine reset, FT tare and fault injection requests.
        self._reset_req_lock = threading.Lock()
        self._pending_init_reset_seed: Optional[int] = None
        self._pending_reset_requested: bool = False
        self._pending_reset_seed: int = 0
        self._pending_reset_done: Optional[threading.Event] = None
        self._pending_reset_error: Optional[BaseException] = None
        self._pending_tare_requested: bool = False
        self._pending_tare_done: Optional[threading.Event] = None
        self._pending_tare_error: Optional[BaseException] = None
        self._pending_injections: deque[tuple[Optional[str], np.ndarray, Optional[np.ndarray], Future[bool]]] = deque()

        # Control & safety state
        self._sim_step_count: int = 0
        self._sim_time_s: float = 0.0
        self._sim_over: bool = False
        self._goal_success: bool = False
        self._motion_mode: MotionMode = "idle"
        self._min_epoch_id: int = 1
        self._active_exec: Optional[_ActiveExecution] = None
        self._queued_blend_cmd: Optional[ActionCommand] = None
        self._last_blend_handoff_gap_ms: Optional[float] = None
        self._retract_traj: Optional[_SmoothPoseTrajectory] = None
        self._retract_start_sim_s: float = 0.0
        self._retract_settle_steps: int = 0
        self._preempt_clear_integral: bool = False
        self._soft_hold_brake_steps: int = 0

        # Cached proprioception (updated strictly on sim thread while running)
        init_rot = _topdown_tool_rot(0.0)
        self._tcp_pose_4x4: np.ndarray = _make_pose4x4(np.array(DEFAULT_HOME_XYZ, dtype=np.float64), init_rot)
        self._prev_tcp_pose_4x4: np.ndarray = self._tcp_pose_4x4.copy()
        self._hold_pose_4x4: np.ndarray = self._tcp_pose_4x4.copy()
        self._eef_pose: list[float] = _pose4x4_to_7d(self._tcp_pose_4x4)
        self._eef_vel: list[float] = [0.0] * 6
        self._eef_speed_mps: float = 0.0
        self._gripper_width: float = MAX_PANDA_GRIPPER_WIDTH
        self._finger_speed: float = 0.0
        self._target_grip_opening: float = 1.0  # 0.0 closed .. 1.0 open
        self._joint_pos: list[float] = []
        self._joint_vel: list[float] = []
        self._wrench_6d: list[float] = [0.0] * 6
        self._contact_force_n = 0.0
        self._force_sample_sim_ns: Optional[int] = None
        self._raw_ft_wrench_6d: np.ndarray = np.zeros(6, dtype=np.float64)
        self._ft_bias_6d: np.ndarray = np.zeros(6, dtype=np.float64)
        self._is_holding: bool = False

        # Fault injection (for tests & safety stress scenarios)
        self._injected_wrench_6d: np.ndarray = np.zeros(6, dtype=np.float64)
        self._injected_wrench_until_ns: int = 0

        # Command completion tracking (bounded <= CMD_HISTORY_MAX_ENTRIES)
        self._cmd_events: dict[str, threading.Event] = {}
        self._cmd_results: dict[str, CommandResult] = {}

        # Cached latest state, RGB-D frames, and robot masks
        self._latest_state: RobotState = self._build_robot_state_locked(now_ns())
        self._latest_frames: dict[str, RGBDFrame] = {}
        self._latest_robot_masks: dict[str, np.ndarray] = {}
        self._frame_seq: int = 0

    # ------------------------------------------------------------------
    # Factory for Real rua_harness.benches.libero Environments
    # ------------------------------------------------------------------
    @classmethod
    def from_libero_task(
        cls,
        suite_name: str,
        task_id: Optional[int] = None,
        *,
        seed: int = 0,
        image_size: Optional[int] = None,
        size: Optional[int] = None,
        embodiment: Optional[str] = None,
        profile: Optional[str] = "libero",
        camera_config: Optional[str] = None,
        camera_view: Optional[str] = None,
        camera_seed: Optional[int] = None,
        camera_names: tuple[str, ...] = ("agentview", "wrist"),
        jpeg_quality: int = 85,
        lazy_jpeg: bool = False,
        render_every_n_steps: int = 1,
        control_hz: float = LIBERO_CONTROL_HZ,
        clock_mode: ClockMode = "eval_pause_idle",
        use_libero_move_bounds: bool = False,
    ) -> "LiberoRuaHarnessAdapter":
        """Lazily import ``rua_harness.benches.libero`` and attach to a real LIBERO task.

        Accepts either ``from_libero_task("libero_spatial", 0, ...)`` or
        ``from_libero_task("libero_spatial_t0", ...)``. Defaults to ``profile="libero"``
        (resolved via ``rua_harness.benches.libero.profiles.resolve_profile`` to native
        512x512 LIBERO cameras: ``size=512, camera_config="native", camera_view="native"``),
        while honoring explicit caller overrides for ``size``/``image_size``,
        ``embodiment``, ``camera_config``, ``camera_view``, and ``camera_seed``, and
        ``clock_mode="eval_pause_idle"`` so LIBERO ``OFFICIAL_STEPS`` are not burned
        during LLM thinking. Raises a clear ``ImportError`` if ``rua_harness``,
        ``liberopro``, or ``robosuite`` is not installed.
        """
        try:
            from rua_harness.benches.libero import protocol as libero_protocol  # type: ignore[import-not-found]
            from rua_harness.benches.libero.control import Robot  # type: ignore[import-not-found]
            from rua_harness.benches.libero.sim import LiberoSim  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "LIBERO / rua_harness dependencies are not available in this Python environment. "
                "Install rua_harness, liberopro, and robosuite (or inject a duck-typed LiberoSim + "
                f"Robot into LiberoRuaHarnessAdapter(...)). Original error: {exc}"
            ) from exc

        try:
            from rua_harness.benches.libero import profiles as libero_profiles  # type: ignore[import-not-found]
        except ImportError:
            libero_profiles = None

        task_str = (
            libero_protocol.task_name(suite_name, int(task_id))
            if task_id is not None
            else str(suite_name)
        )
        # Validate task format early before allocating simulator resources.
        libero_protocol.parse_task(task_str)

        explicit_size = (
            int(size)
            if size is not None
            else (int(image_size) if image_size is not None else None)
        )
        base_size = explicit_size if explicit_size is not None else 512

        if libero_profiles is not None and hasattr(libero_profiles, "resolve_profile"):
            options = dict(
                libero_profiles.resolve_profile(
                    profile,
                    task_str,
                    int(seed),
                    size=base_size,
                    embodiment=embodiment,
                    camera_config=camera_config,
                    camera_view=camera_view,
                    camera_seed=camera_seed,
                )
            )
        elif profile == "libero":
            options = {
                "profile": "libero",
                "size": 512,
                "embodiment": "panda",
                "camera_config": "native",
                "camera_view": "native",
                "camera_seed": 0,
            }
        elif profile in (None, "libero_robotiq"):
            options = {
                "profile": profile,
                "size": base_size,
                "embodiment": embodiment,
                "camera_config": camera_config,
                "camera_view": camera_view,
                "camera_seed": camera_seed,
            }
        else:
            raise ValueError(f"Unknown LIBERO environment: {profile}")

        # Honor explicit caller overrides even when profile="libero" supplies defaults.
        if explicit_size is not None:
            options["size"] = explicit_size
        if embodiment is not None:
            options["embodiment"] = embodiment
        if camera_config is not None:
            options["camera_config"] = camera_config
            # Calibrated camera configs cannot use camera_view="native" (select_view rejects it).
            if (
                camera_config != "native"
                and camera_view is None
                and options.get("camera_view") == "native"
            ):
                options["camera_view"] = None
        if camera_view is not None:
            options["camera_view"] = camera_view
        if camera_seed is not None:
            options["camera_seed"] = int(camera_seed)

        task_horizon: Optional[int] = None
        if hasattr(libero_protocol, "official_steps") and callable(libero_protocol.official_steps):
            try:
                task_horizon = int(libero_protocol.official_steps(task_str))
            except Exception:
                task_horizon = None

        init_seed = int(seed)
        sim_kwargs: dict[str, Any] = {
            "task": task_str,
            "size": int(options["size"]),
            "embodiment": options.get("embodiment"),
            "profile": options.get("profile"),
            "camera_config": options.get("camera_config"),
            "camera_view": options.get("camera_view"),
            "camera_seed": options.get("camera_seed"),
        }

        def _factory() -> tuple[Any, Any]:
            # Construct LiberoSim + OffScreenRenderEnv + Robot strictly on the wall-clock
            # thread so EGL context creation, rendering, stepping, and close() share one thread.
            try:
                sim = LiberoSim(**sim_kwargs)
                try:
                    sim.reset(init_seed)
                    robot = Robot(sim)
                except BaseException:
                    if hasattr(sim, "close"):
                        try:
                            sim.close()
                        except Exception:
                            pass
                    raise
            except ImportError as exc:
                raise ImportError(
                    "LIBERO / robosuite runtime packages are required to instantiate "
                    f"LiberoSim({task_str!r}): {exc}"
                ) from exc
            return sim, robot

        init_spec = TaskSpec(
            task_id=task_str,
            instruction="",
            objects=[],
            goal={"type": "libero_env"},
            seed=init_seed,
        )

        return cls(
            sim=None,
            robot=None,
            sim_factory=_factory,
            robot_factory=Robot,
            camera_names=camera_names,
            jpeg_quality=jpeg_quality,
            lazy_jpeg=lazy_jpeg,
            control_hz=control_hz,
            render_every_n_steps=render_every_n_steps,
            owns_sim=True,
            clock_mode=clock_mode,
            use_libero_move_bounds=use_libero_move_bounds,
            task_spec=init_spec,
            task_horizon=task_horizon,
        )

    # ------------------------------------------------------------------
    # Properties & Epoch Controls (v1.1 Atomic Safety Semantics)
    # ------------------------------------------------------------------
    @property
    def sim(self) -> Any:
        return self._sim

    @property
    def robot(self) -> Any:
        return self._robot

    @property
    def task_spec(self) -> Optional[TaskSpec]:
        return self._task_spec

    @property
    def instruction(self) -> str:
        sim = self._sim
        if sim is not None:
            facts = getattr(sim, "facts", None)
            if isinstance(facts, dict) and facts.get("instruction"):
                return str(facts["instruction"])
            info = getattr(sim, "info", None)
            if info is not None and getattr(info, "language", None):
                return str(info.language).strip()
        if self._task_instruction:
            return self._task_instruction
        if self._task_spec is not None and self._task_spec.instruction:
            return str(self._task_spec.instruction)
        return ""

    @property
    def horizon(self) -> int:
        sim = self._sim
        if sim is not None:
            facts = getattr(sim, "facts", None)
            if isinstance(facts, dict):
                raw_h = facts.get("horizon")
                if isinstance(raw_h, (int, float)) and raw_h > 0:
                    return int(raw_h)
            raw_h = getattr(sim, "horizon", None)
            if isinstance(raw_h, (int, float)) and raw_h > 0:
                return int(raw_h)
        if self._task_horizon is not None:
            return int(self._task_horizon)
        return 0
    @property
    def is_running(self) -> bool:
        return self._running and self._thread is not None and self._thread.is_alive()

    @property
    def thread_error(self) -> Optional[BaseException]:
        """Exception captured by the sim-thread watchdog if the background loop crashed."""
        with self._lock:
            return self._thread_error

    @property
    def clock_mode(self) -> ClockMode:
        return self._clock_mode

    @property
    def ft_bias_6d(self) -> list[float]:
        with self._lock:
            return [float(v) for v in self._ft_bias_6d.tolist()]

    def is_episode_over(self) -> bool:
        """Return True if the underlying LIBERO episode has ended (cached safely on sim thread)."""
        if self.is_running:
            with self._lock:
                return bool(self._sim_over)
        with self._lock:
            if self._sim_over:
                return True
        if self._sim is not None:
            return bool(getattr(self._sim, "over", False))
        return False

    def tare_wrench(self) -> list[float]:
        """Capture current static FT reading (in arm frame) as gravity/zero-offset tare bias."""
        if self.is_running:
            done_evt = threading.Event()
            with self._reset_req_lock:
                self._pending_tare_requested = True
                self._pending_tare_done = done_evt
                self._pending_tare_error = None
            self._wake_event.set()
            if not done_evt.wait(timeout=5.0):
                raise RuntimeError("Timed out waiting for background thread wrench tare")
            with self._reset_req_lock:
                err = self._pending_tare_error
            if err is not None:
                raise RuntimeError(f"LIBERO wrench tare failed on sim thread: {err}") from err
            return self.ft_bias_6d
        self._perform_tare_on_sim_thread()
        return self.ft_bias_6d

    @property
    def sim_step_count(self) -> int:
        with self._lock:
            return self._sim_step_count

    @property
    def sim_time_s(self) -> float:
        with self._lock:
            return self._sim_time_s

    @property
    def min_epoch_id(self) -> int:
        with self._lock:
            return self._min_epoch_id

    @property
    def use_standard_trapezoid(self) -> bool:
        with self._lock:
            return self._use_standard_trapezoid

    # ------------------------------------------------------------------
    # v1.5 Per-Step Arm.follow-Equivalent Dynamics Guards (reach / elbow / BLOCKED / strain)
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_bounds(
        bounds: Any,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Normalize ``{'x': (lo, hi), ...}`` or ``((x0, x1), (y0, y1), (z0, z1))`` workspace bounds."""
        if isinstance(bounds, dict):
            raw = (bounds["x"], bounds["y"], bounds["z"])
        else:
            raw = tuple(bounds)
            if len(raw) != 3:
                raise ValueError(f"workspace_bounds must have 3 axes (x, y, z), got {len(raw)}")
        out: list[tuple[float, float]] = []
        for axis, pair in zip(("x", "y", "z"), raw):
            lo, hi = float(pair[0]), float(pair[1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                raise ValueError(f"Invalid {axis} workspace bounds: ({lo}, {hi})")
            out.append((lo, hi))
        return (out[0], out[1], out[2])

    @property
    def workspace_bounds(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        return self._workspace_bounds

    @property
    def move_bounds(self) -> Optional[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
        """Optional teacher target bounds. The actual wrist is still checked against workspace_bounds."""
        return self._move_bounds

    @property
    def shoulder_xyz(self) -> list[float]:
        """Cached Panda shoulder (robot0_link2) position in the arm frame."""
        with self._lock:
            return [float(v) for v in self._shoulder_xyz]

    @property
    def elbow_room_rad(self) -> Optional[float]:
        """Latest elbow room (rad short of straight), or ``None`` when not observable."""
        with self._lock:
            return self._elbow_room_rad

    @property
    def elbow_speed_scale(self) -> float:
        """Current elbow-room trajectory speed scale in ``[SLOWEST, 1.0]``."""
        with self._lock:
            return float(self._elbow_speed_scale)

    @property
    def strain_detected(self) -> bool:
        """Whether ``robot.straining()`` reported joint motor strain on the latest 20 Hz tick."""
        with self._lock:
            return bool(self._strain_detected)

    @property
    def last_guard_event(self) -> Optional[dict[str, Any]]:
        with self._lock:
            return dict(self._last_guard_event) if self._last_guard_event is not None else None

    @property
    def guard_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._guard_counts)

    @property
    def last_retract_info(self) -> Optional[dict[str, Any]]:
        """Direction mode / start / target of the most recent ``compliant_retract``."""
        with self._lock:
            return dict(self._last_retract_info) if self._last_retract_info is not None else None

    def check_reachability(self, target_xyz: Sequence[float], *, check_bounds: bool = True) -> tuple[bool, str]:
        """Coarse ``Arm``-style reachability: workspace bounds + shoulder reach ball (+ optional IK hook).

        Pure geometry on cached state (never touches ``sim`` from the caller thread). ``robot.reachable``
        is only consulted while the sim thread is NOT running (strict sim-thread affinity); a thread-safe
        ``reachability_fn`` passed to ``__init__`` is always consulted.
        """
        try:
            p = np.asarray([float(v) for v in list(target_xyz)[:3]], dtype=np.float64)
        except (TypeError, ValueError):
            return False, f"invalid target_xyz={target_xyz!r}"
        if p.shape != (3,) or not np.isfinite(p).all():
            return False, f"invalid target_xyz={target_xyz!r}"
        if check_bounds:
            tol = WORKSPACE_PREFLIGHT_TOL_M
            for k, axis in enumerate(("x", "y", "z")):
                lo, hi = self._workspace_bounds[k]
                if not (lo - tol <= float(p[k]) <= hi + tol):
                    return False, (
                        f"xyz=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) outside workspace "
                        f"{axis}[{lo}, {hi}]"
                    )
        with self._lock:
            shoulder = self._shoulder_xyz.copy()
        dist = float(np.linalg.norm(p - shoulder))
        if dist > self._reach_m:
            return False, (
                f"xyz=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) is {dist:.3f} m from shoulder "
                f"({shoulder[0]:.3f}, {shoulder[1]:.3f}, {shoulder[2]:.3f}) > reach {self._reach_m:.2f} m"
            )
        if self._reachability_fn is not None:
            try:
                if not bool(self._reachability_fn(p.copy())):
                    return False, f"xyz=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) rejected by reachability_fn"
            except Exception as exc:  # pragma: no cover - defensive
                return False, f"reachability_fn error: {exc!r}"
        robot = self._robot
        reach_fn = getattr(robot, "reachable", None) if robot is not None else None
        if callable(reach_fn) and not self.is_running:
            try:
                if not bool(reach_fn(p.copy())):
                    return False, f"xyz=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) rejected by robot.reachable"
            except Exception:
                pass
        return True, "ok"

    def _preflight_motion_targets(
        self, cmd: ActionCommand, cur_pos: np.ndarray
    ) -> list[tuple[np.ndarray, bool]]:
        """Raw (unclamped) Cartesian targets of a motion: ``[(xyz, check_bounds), ...]``."""
        args = cmd.args or {}
        out: list[tuple[np.ndarray, bool]] = []
        name = cmd.name
        try:
            if name in ("move_to", "transport_to") and args.get("target_xyz") is not None:
                dest = np.asarray(args["target_xyz"], dtype=np.float64).reshape(-1)[:3]
                out.append((dest, True))
                if name == "transport_to" and args.get("clearance_z") is not None:
                    cz = float(np.clip(float(args["clearance_z"]), LIBERO_Z_LIMITS[0], LIBERO_Z_LIMITS[1]))
                    if cz > max(float(cur_pos[2]), float(dest[2])) + 0.015:
                        out.append((np.array([cur_pos[0], cur_pos[1], cz], dtype=np.float64), False))
                        out.append((np.array([dest[0], dest[1], cz], dtype=np.float64), False))
            elif name == "approach_object" and args.get("target_xyz") is not None:
                tx, ty, tz = [float(v) for v in list(args["target_xyz"])[:3]]
                z_off = float(args.get("z_offset_m", args.get("clearance_m", 0.0)) or 0.0)
                out.append((np.array([tx, ty, tz + z_off], dtype=np.float64), True))
            elif name == "lift":
                if args.get("target_z") is not None:
                    tz = float(args["target_z"])
                else:
                    tz = float(cur_pos[2]) + float(args.get("delta_z", 0.12))
                out.append((np.array([cur_pos[0], cur_pos[1], tz], dtype=np.float64), True))
            elif name in ("grasp", "place_on", "compliant_insert") and args.get("target_xyz") is not None:
                # Tier 2 targets are clamped by design; only the shoulder reach ball applies.
                tgt = np.asarray(args["target_xyz"], dtype=np.float64).reshape(-1)[:3].copy()
                if name == "place_on":
                    tgt[2] += float(args.get("z_offset_m", 0.0) or 0.0)
                out.append((tgt, False))
        except (TypeError, ValueError, IndexError):
            return []
        return out

    def _preflight_reachability(self, cmd: ActionCommand, cur_pos: np.ndarray) -> tuple[bool, str]:
        if not self._reachability_preflight:
            return True, "ok"
        for xyz, check_bounds in self._preflight_motion_targets(cmd, cur_pos):
            ok, why = self.check_reachability(xyz, check_bounds=check_bounds)
            if not ok:
                return False, why
        return True, "ok"

    def _resolve_shoulder_on_sim_thread(self) -> None:
        """Cache ``sim.shoulder()`` (arm frame) once per episode on the sim thread."""
        if self._shoulder_resolved:
            return
        self._shoulder_resolved = True
        sim = self._sim
        fn = getattr(sim, "shoulder", None) if sim is not None else None
        if not callable(fn):
            return
        try:
            sh = np.asarray(fn(), dtype=np.float64).reshape(-1)[:3]
        except Exception:
            return
        if sh.shape == (3,) and np.isfinite(sh).all():
            with self._lock:
                self._shoulder_xyz = sh.copy()

    def _read_elbow_room_on_sim_thread(self, joints: Optional[np.ndarray]) -> Optional[float]:
        """Elbow room (rad short of straight): ``robot.elbow_room()`` -> ``robot.bend()`` -> ``robot.elbow`` -> ``|q4|``."""
        robot = self._robot
        if robot is not None:
            for attr in ("elbow_room", "bend"):
                fn = getattr(robot, attr, None)
                if callable(fn):
                    try:
                        val = float(fn())
                    except Exception:
                        continue
                    if math.isfinite(val):
                        return val
        q: Optional[np.ndarray] = None
        if joints is not None:
            q_arr = np.asarray(joints, dtype=np.float64).reshape(-1)
            if q_arr.size >= 4 and np.isfinite(q_arr[:4]).all() and not bool(np.allclose(q_arr, 0.0)):
                q = q_arr
        if robot is not None:
            elbow = getattr(robot, "elbow", None)
            if elbow is not None:
                straight = getattr(elbow, "straight", None)
                if straight is not None and q is not None:
                    try:
                        val = float(straight) - float(q[3])
                        if math.isfinite(val):
                            return val
                    except Exception:
                        pass
                room_fn = getattr(elbow, "room", None)
                if callable(room_fn) and q is not None:
                    try:
                        val = float(room_fn(q))
                        if math.isfinite(val):
                            return val
                    except Exception:
                        pass
        if q is None:
            # Unknown / uninitialized joint readout: never fabricate a stretched elbow.
            return None
        return abs(float(q[3]) - PANDA_ELBOW_STRAIGHT_RAD)

    @staticmethod
    def _elbow_target_speed_scale(room: Optional[float]) -> float:
        """arm.py slowdown: full speed above SLOW_ROOM, SLOWEST at/below SLOWEST_ROOM, linear between."""
        if room is None or room >= SLOW_ROOM_RAD:
            return 1.0
        if room <= SLOWEST_ROOM_RAD:
            return SLOWEST
        frac = (room - SLOWEST_ROOM_RAD) / (SLOW_ROOM_RAD - SLOWEST_ROOM_RAD)
        return SLOWEST + (1.0 - SLOWEST) * frac

    def _update_elbow_speed_scale_locked(self) -> float:
        if not self._elbow_guard:
            self._elbow_speed_scale = 1.0
            return 1.0
        target = self._elbow_target_speed_scale(self._elbow_room_rad)
        cur = float(self._elbow_speed_scale)
        if target < cur:
            cur = max(target, cur - 2.0 * SPEED_SCALE_MAX_STEP)
        else:
            cur = min(target, cur + SPEED_SCALE_MAX_STEP)
        self._elbow_speed_scale = float(np.clip(cur, SLOWEST, 1.0))
        return self._elbow_speed_scale

    def _start_guard_retract_locked(self, target_pos: np.ndarray, speed_mps: float) -> None:
        cur_pos = self._tcp_pose_4x4[:3, 3].copy()
        cur_rot = self._tcp_pose_4x4[:3, :3].copy()
        self._retract_traj = _SmoothPoseTrajectory(
            waypoints=[cur_pos, target_pos],
            rot0=cur_rot,
            rot1=cur_rot,
            v0=np.zeros(3, dtype=np.float64),
            speed_mps=speed_mps,
            use_tail=False,
            standard_trapezoid=True,
        )
        self._retract_start_sim_s = self._sim_time_s
        self._retract_settle_steps = 0
        self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
        self._soft_hold_brake_steps = 0
        self._preempt_clear_integral = True
        self._motion_mode = "compliant_retract"

    def _give_way_target_locked(self) -> np.ndarray:
        """Pull the hand GIVE_WAY_M straight toward the shoulder (arm.give_way without joint path)."""
        cur = self._tcp_pose_4x4[:3, 3].copy()
        toward = self._shoulder_xyz - cur
        norm = float(np.linalg.norm(toward))
        if norm < 1e-6:
            return cur
        target = _clamp_libero_xyz(cur + GIVE_WAY_M * toward / norm)
        target[2] = max(float(target[2]), RETRACT_MIN_Z)
        return target

    def _guard_abort_locked(self, message: str, *, give_way: bool, detail: dict[str, Any]) -> None:
        """Abort the active motion on the sim thread; then give way toward the shoulder or soft-hold."""
        active = self._active_exec
        self._abort_queued_blend_locked(message)
        if active is not None:
            self._finish_active_cmd_locked("aborted", message, launch_queued=False)
        self._preempt_clear_integral = True
        if give_way:
            self._start_guard_retract_locked(self._give_way_target_locked(), GIVE_WAY_SPEED_MPS)
        else:
            # Hold exactly where the hand IS (not where the plan is): stop grinding into the obstacle.
            self._retract_traj = None
            self._retract_settle_steps = 0
            self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
            self._soft_hold_brake_steps = 2
            self._motion_mode = "soft_hold"
        self._guard_counts[message] = self._guard_counts.get(message, 0) + 1
        evt = {
            "guard": message,
            "cmd_id": active.cmd.cmd_id if active is not None else None,
            "cmd_name": active.cmd.name if active is not None else None,
            "sim_step": int(self._sim_step_count),
            "give_way": bool(give_way),
            "eef_xyz": [float(v) for v in self._tcp_pose_4x4[:3, 3]],
        }
        evt.update(detail)
        self._last_guard_event = evt

    def _run_dynamics_guards_locked(self, active: _ActiveExecution) -> bool:
        """Per-step strain / elbow-stretch / tracking-lag guards (``Arm.follow`` order). True if aborted."""
        if active.phase != "traj" or active.traj is None:
            return False

        # 1. Joint motor strain (robot.straining()) sustained >= STRAIN_ABORT_STEPS ticks -> give way.
        if self._strain_guard:
            if self._strain_detected:
                active.strain_steps += 1
            else:
                active.strain_steps = 0
            free_space = (
                active.cmd.tier == "T1_BLENDABLE"
                and active.cmd.name in ("approach_object", "move_to", "transport_to")
                and self._contact_force_n < 10.0
            )
            if active.strain_steps >= (FREE_SPACE_STRAIN_ABORT_STEPS if free_space else STRAIN_ABORT_STEPS):
                self._guard_abort_locked(
                    GUARD_MSG_STRAIN,
                    give_way=True,
                    detail={"strain_steps": int(active.strain_steps)},
                )
                return True

        # 2. Elbow stretch: within STRETCH_STOP of straight and still straightening -> abort + give way.
        room = self._elbow_room_rad
        if self._elbow_guard and room is not None and room < STRETCH_STOP_RAD:
            prev = self._prev_elbow_room_rad
            decreasing = prev is not None and room < prev - 1e-4
            increasing = prev is not None and room > prev + 1e-4
            inward = False
            if active.plan_move_xyz is not None:
                radial = self._tcp_pose_4x4[:3, 3] - self._shoulder_xyz
                rn = float(np.linalg.norm(radial))
                if rn > 1e-6:
                    inward = float(np.dot(active.plan_move_xyz, radial / rn)) < -1e-5
            if decreasing or not (increasing or inward):
                self._guard_abort_locked(
                    GUARD_MSG_ELBOW,
                    give_way=room >= 0.0,
                    detail={"elbow_room_deg": math.degrees(room)},
                )
                return True

        # 3. Tracking-lag BLOCKED detection (positional Tier 1 motions only).
        if (
            self._tracking_guard
            and active.cmd.tier == "T1_BLENDABLE"
            and active.cmd.name in T1_POSITIONAL_PRIMITIVES
            and active.plan_target_xyz is not None
        ):
            tcp = self._tcp_pose_4x4[:3, 3]
            lag = float(np.linalg.norm(active.plan_target_xyz - tcp))
            active.max_lag_m = max(active.max_lag_m, lag)
            if not active.plan_settling:
                move = active.plan_move_xyz if active.plan_move_xyz is not None else np.zeros(3)
                mv = float(np.linalg.norm(move))
                want_v = mv / (2.0 * self._control_dt)
                if want_v < 1e-6:
                    slow = True
                else:
                    v = np.asarray(self._eef_vel[:3], dtype=np.float64)
                    slow = float(np.dot(v, move)) / mv < KEEP_UP * want_v
                behind_now = lag >= VERY_FAR_M or (lag >= BEHIND_M and slow)
                active.far_before = None
            else:
                far = lag / FAR_BEHIND_M
                behind_now = lag > FAR_BEHIND_M and not (
                    active.far_before is not None and far < CLOSING * active.far_before
                )
                active.far_before = far
            active.behind_steps = active.behind_steps + 1 if behind_now else 0
            if active.behind_steps >= BLOCKED_STEPS:
                self._guard_abort_locked(
                    GUARD_MSG_BLOCKED,
                    give_way=False,
                    detail={
                        "lag_m": lag,
                        "max_lag_m": float(active.max_lag_m),
                        "behind_steps": int(active.behind_steps),
                        "force_n": float(np.linalg.norm(self._wrench_6d[:3])),
                    },
                )
                return True
        return False

    def bump_min_epoch(self, new_epoch: int) -> int:
        """Atomically advance the minimum accepted epoch_id (monotonic)."""
        with self._lock:
            self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            if self._queued_blend_cmd is not None and self._queued_blend_cmd.epoch_id < self._min_epoch_id:
                self._abort_queued_blend_locked("stale_epoch")
            return self._min_epoch_id

    def reset_min_epoch(self, epoch: int = 1) -> None:
        """Reset the minimum accepted epoch_id (typically on episode reset)."""
        with self._lock:
            self._min_epoch_id = max(1, int(epoch))

    # ------------------------------------------------------------------
    # RobotHAL Lifecycle: start / stop / close / reset
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start the independent 20 Hz wall-clock LIBERO control & rendering thread."""
        if self.is_running:
            return
        if self._sim_closed and self._sim_factory is not None:
            self._sim = None
            self._robot = None
            self._sim_closed = False
        self._stop_event.clear()
        self._wake_event.clear()
        self._started_event.clear()
        self._startup_error = None
        with self._lock:
            self._thread_error = None
            self._running = False
        self._thread = threading.Thread(
            target=self._wallclock_loop,
            name="libero-wallclock-20hz",
            daemon=True,
        )
        self._thread.start()
        startup_timeout = 60.0 if self._sim_factory is not None else 15.0
        if not self._started_event.wait(timeout=startup_timeout):
            raise RuntimeError("Timed out waiting for LiberoRuaHarnessAdapter 20 Hz thread startup")
        if self._startup_error is not None:
            err = self._startup_error
            self._thread.join(timeout=2.0)
            self._thread = None
            self._running = False
            raise RuntimeError(f"LiberoRuaHarnessAdapter failed to initialize: {err}") from err

    def stop(self) -> None:
        """Stop the 20 Hz background thread cleanly and abort any in-flight commands."""
        self._stop_event.set()
        self._wake_event.set()
        with self._reset_req_lock:
            if self._pending_reset_done is not None:
                self._pending_reset_done.set()
            if self._pending_tare_done is not None:
                self._pending_tare_done.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        self._thread = None
        self._running = False
        with self._lock:
            self._abort_queued_blend_locked("HAL stopped")
            if self._active_exec is not None:
                self._finish_active_cmd_locked("aborted", "HAL stopped", launch_queued=False)
            self._retract_traj = None
            self._retract_settle_steps = 0
            self._soft_hold_brake_steps = 0

    def close(self) -> None:
        """Stop the background thread and close an owned ``LiberoSim`` instance."""
        self.stop()
        if (
            self._owns_sim
            and self._sim is not None
            and not self._sim_closed
            and hasattr(self._sim, "close")
        ):
            try:
                self._sim.close()
            except Exception:
                pass
            self._sim_closed = True

    def reset(
        self,
        task_spec: Optional[TaskSpec] = None,
        *,
        use_standard_trapezoid: Optional[bool] = None,
    ) -> RobotState:
        """Reset robot & LIBERO environment for a new episode (thread-affine with sim thread)."""
        seed = int(task_spec.seed) if task_spec is not None else 0
        with self._lock:
            if use_standard_trapezoid is not None:
                self._use_standard_trapezoid = bool(use_standard_trapezoid)
            if task_spec is not None:
                self._task_spec = task_spec
                if task_spec.instruction:
                    self._task_instruction = str(task_spec.instruction)

        if self.is_running:
            done_evt = threading.Event()
            with self._reset_req_lock:
                self._pending_reset_seed = seed
                self._pending_reset_requested = True
                self._pending_reset_done = done_evt
                self._pending_reset_error = None
            self._wake_event.set()
            if not done_evt.wait(timeout=30.0):
                raise RuntimeError("Timed out waiting for background thread reset")
            with self._reset_req_lock:
                err = self._pending_reset_error
            if err is not None:
                raise RuntimeError(f"LIBERO reset failed on sim thread: {err}") from err
            return self.get_state()

        if self._sim is None and self._sim_factory is not None:
            with self._lock:
                self._pending_init_reset_seed = seed
                self._abort_queued_blend_locked("environment reset")
                if self._active_exec is not None:
                    self._finish_active_cmd_locked("aborted", "environment reset", launch_queued=False)
                self._last_blend_handoff_gap_ms = None
                self._retract_traj = None
                self._retract_settle_steps = 0
                self._preempt_clear_integral = False
                self._soft_hold_brake_steps = 0
                self._motion_mode = "idle"
                self._min_epoch_id = 1
                self._sim_step_count = 0
                self._force_sample_sim_ns = None
                self._sim_time_s = 0.0
                self._sim_over = False
                self._goal_success = False
                self._is_holding = False
                self._target_grip_opening = 1.0
                self._injected_wrench_6d[:] = 0.0
                self._injected_wrench_until_ns = 0
                self._raw_ft_wrench_6d[:] = 0.0
                self._ft_bias_6d[:] = 0.0
                self._cmd_events.clear()
                self._cmd_results.clear()
                self._reset_guard_state_locked()
                self._latest_state = self._build_robot_state_locked(now_ns())
            return self.get_state()

        self._perform_reset_on_sim_thread(seed)
        return self.get_state()

    def _perform_reset_on_sim_thread(self, seed: int) -> None:
        """Execute ``sim.reset(seed)``, rebuild ``Robot``, and clear controller state on sim thread."""
        with self._lock:
            self._abort_queued_blend_locked("environment reset")
            if self._active_exec is not None:
                self._finish_active_cmd_locked("aborted", "environment reset", launch_queued=False)
            self._last_blend_handoff_gap_ms = None
            self._retract_traj = None
            self._retract_settle_steps = 0
            self._preempt_clear_integral = False
            self._soft_hold_brake_steps = 0
            self._motion_mode = "idle"
            self._min_epoch_id = 1
            self._sim_step_count = 0
            self._force_sample_sim_ns = None
            self._sim_time_s = 0.0
            self._sim_over = False
            self._goal_success = False
            self._is_holding = False
            self._target_grip_opening = 1.0
            self._injected_wrench_6d[:] = 0.0
            self._injected_wrench_until_ns = 0
            self._raw_ft_wrench_6d[:] = 0.0
            self._ft_bias_6d[:] = 0.0
            self._cmd_events.clear()
            self._cmd_results.clear()
            self._reset_guard_state_locked()

        if self._sim is not None and hasattr(self._sim, "reset"):
            self._sim.reset(int(seed))
            if self._robot_factory is not None:
                self._robot = self._robot_factory(self._sim)
            elif self._robot is not None:
                if hasattr(self._robot, "reset") and callable(self._robot.reset):
                    self._robot.reset()
                else:
                    if hasattr(self._robot, "integral"):
                        try:
                            self._robot.integral[:] = 0.0
                        except Exception:
                            pass
                    if hasattr(self._robot, "site_now") and hasattr(self._robot, "hold"):
                        try:
                            _, site = self._robot.site_now()
                            self._robot.hold = site.copy()
                        except Exception:
                            pass

        sim = self._sim
        if sim is not None:
            facts = getattr(sim, "facts", None)
            if isinstance(facts, dict):
                if facts.get("instruction") and not self._task_instruction:
                    self._task_instruction = str(facts["instruction"])
                raw_h = facts.get("horizon")
                if isinstance(raw_h, (int, float)) and raw_h > 0:
                    self._task_horizon = int(raw_h)
            if not self._task_horizon:
                raw_h = getattr(sim, "horizon", None)
                if isinstance(raw_h, (int, float)) and raw_h > 0:
                    self._task_horizon = int(raw_h)
        self._drain_robot_history_on_sim_thread(force=True)
        self._sync_proprio_from_sim_thread(reset_prev=True, tare=True)
        with self._lock:
            self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
            self._eef_vel = [0.0] * 6
            self._eef_speed_mps = 0.0
            self._latest_state = self._build_robot_state_locked(now_ns())
        if self._enable_rendering:
            self._capture_observations_on_sim_thread()

    def _reset_guard_state_locked(self) -> None:
        """Clear v1.5 dynamics-guard state for a fresh episode (shoulder re-resolved on sim thread)."""
        self._shoulder_resolved = False
        self._elbow_room_rad = None
        self._prev_elbow_room_rad = None
        self._elbow_speed_scale = 1.0
        self._strain_detected = False
        self._last_guard_event = None

    def _perform_tare_on_sim_thread(self) -> None:
        """Capture current static FT reading in arm frame as zero-offset tare bias (sim thread)."""
        self._sync_proprio_from_sim_thread(reset_prev=False, tare=True)
        with self._lock:
            self._latest_state = self._build_robot_state_locked(now_ns())

    def _drain_robot_history_on_sim_thread(self, *, force: bool = False) -> None:
        """Periodically drain ``Arm.history`` via ``robot.take_history()`` to prevent unbounded growth."""
        robot = self._robot
        if robot is None:
            return
        take_hist = getattr(robot, "take_history", None)
        if not callable(take_hist):
            return
        if not force:
            hist_obj = getattr(robot, "history", None)
            if hist_obj is not None:
                try:
                    if len(hist_obj) < HISTORY_DRAIN_INTERVAL_STEPS:
                        return
                except Exception:
                    pass
            elif (self._sim_step_count + 1) % HISTORY_DRAIN_INTERVAL_STEPS != 0:
                return
        take_hist()

    def _handle_sim_thread_error(self, exc: BaseException) -> None:
        """Record sim-thread exception and abort all waiting commands so callers never hang."""
        ts = now_ns()
        err_msg = f"sim_thread_error: {exc}"
        with self._lock:
            self._thread_error = exc
            self._running = False
            self._retract_traj = None
            self._retract_settle_steps = 0
            self._soft_hold_brake_steps = 0
            self._eef_vel = [0.0] * 6
            self._eef_speed_mps = 0.0
            if self._queued_blend_cmd is not None:
                queued = self._queued_blend_cmd
                self._queued_blend_cmd = None
                q_res = CommandResult(
                    cmd_id=queued.cmd_id,
                    epoch_id=queued.epoch_id,
                    status="aborted",
                    message=err_msg,
                    actual_eef_pose=list(self._eef_pose),
                    duration_ms=0.0,
                    monotonic_ns=ts,
                )
                self._cmd_results[queued.cmd_id] = q_res
                q_evt = self._cmd_events.get(queued.cmd_id)
                if q_evt is not None:
                    q_evt.set()
            if self._active_exec is not None:
                self._finish_active_cmd_locked("aborted", err_msg, finish_ns=ts, launch_queued=False)
            for cid, evt in list(self._cmd_events.items()):
                if cid not in self._cmd_results:
                    self._cmd_results[cid] = CommandResult(
                        cmd_id=cid,
                        epoch_id=self._min_epoch_id,
                        status="aborted",
                        message=err_msg,
                        actual_eef_pose=list(self._eef_pose),
                        duration_ms=0.0,
                        monotonic_ns=ts,
                    )
                evt.set()
            self._latest_state = self._build_robot_state_locked(ts)
        with self._reset_req_lock:
            if self._pending_reset_done is not None:
                self._pending_reset_error = exc
                self._pending_reset_done.set()
                self._pending_reset_requested = False
                self._pending_reset_done = None
            if self._pending_tare_done is not None:
                self._pending_tare_error = exc
                self._pending_tare_done.set()
                self._pending_tare_requested = False
                self._pending_tare_done = None

    def _wait_until_tick_or_req(self, next_tick_ns: int) -> bool:
        """Sleep until the next tick or a thread-affine control request."""
        while not self._stop_event.is_set():
            with self._reset_req_lock:
                if self._pending_reset_requested or self._pending_tare_requested or self._pending_injections:
                    return True
            remaining_ns = next_tick_ns - now_ns()
            if remaining_ns <= 500_000:
                return False
            self._wake_event.wait(timeout=(remaining_ns - 250_000) / 1e9)
            self._wake_event.clear()
        return False

    # ------------------------------------------------------------------
    # Background 20 Hz Wall-Clock Stepping & Rendering Loop
    # ------------------------------------------------------------------
    def _wallclock_loop(self) -> None:
        try:
            if self._sim is None and self._sim_factory is not None:
                sim, robot = self._sim_factory()
                self._sim = sim
                self._robot = robot
                self._sim_closed = False
                pending_seed = self._pending_init_reset_seed
                self._pending_init_reset_seed = None
                if pending_seed is not None:
                    self._perform_reset_on_sim_thread(pending_seed)
                else:
                    facts = getattr(sim, "facts", None)
                    if isinstance(facts, dict):
                        if facts.get("instruction") and not self._task_instruction:
                            self._task_instruction = str(facts["instruction"])
                        raw_h = facts.get("horizon")
                        if isinstance(raw_h, (int, float)) and raw_h > 0:
                            self._task_horizon = int(raw_h)
                    self._drain_robot_history_on_sim_thread(force=True)
                    self._sync_proprio_from_sim_thread(reset_prev=True, tare=True)
                    with self._lock:
                        self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
                        self._latest_state = self._build_robot_state_locked(now_ns())
                    if self._enable_rendering:
                        self._capture_observations_on_sim_thread()
            else:
                self._sync_proprio_from_sim_thread(reset_prev=True, tare=True)
                with self._lock:
                    self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
                    self._latest_state = self._build_robot_state_locked(now_ns())
                if self._enable_rendering:
                    self._capture_observations_on_sim_thread()
        except BaseException as exc:
            with self._lock:
                self._thread_error = exc
                self._running = False
            self._startup_error = exc
            if (
                self._owns_sim
                and self._sim is not None
                and not self._sim_closed
                and hasattr(self._sim, "close")
            ):
                try:
                    self._sim.close()
                except Exception:
                    pass
                self._sim_closed = True
            self._started_event.set()
            return

        self._running = True
        self._started_event.set()

        next_tick_ns = now_ns() + self._step_ns
        steps_since_render = 0

        try:
            while not self._stop_event.is_set():
                # 1. Service thread-affine control requests before stepping, even when paused.
                reset_done: Optional[threading.Event] = None
                reset_seed = 0
                tare_done: Optional[threading.Event] = None
                injection = None
                with self._reset_req_lock:
                    if self._pending_reset_requested:
                        reset_seed = self._pending_reset_seed
                        reset_done = self._pending_reset_done
                        self._pending_reset_requested = False
                        self._pending_reset_done = None
                    elif self._pending_tare_requested:
                        tare_done = self._pending_tare_done
                        self._pending_tare_requested = False
                        self._pending_tare_done = None
                    elif self._pending_injections:
                        injection = self._pending_injections.popleft()
                if reset_done is not None:
                    try:
                        self._perform_reset_on_sim_thread(reset_seed)
                    except BaseException as exc:
                        with self._reset_req_lock:
                            self._pending_reset_error = exc
                    finally:
                        next_tick_ns = now_ns() + self._step_ns
                        steps_since_render = 0
                        reset_done.set()
                    continue
                if tare_done is not None:
                    try:
                        self._perform_tare_on_sim_thread()
                    except BaseException as exc:
                        with self._reset_req_lock:
                            self._pending_tare_error = exc
                    finally:
                        tare_done.set()
                if injection is not None:
                    label, delta, near_xyz, future = injection
                    if future.set_running_or_notify_cancel():
                        try:
                            future.set_result(self._inject_object_on_sim_thread(label, delta, near_xyz))
                        except Exception as exc:
                            future.set_exception(exc)
                if tare_done is not None or injection is not None:
                    if now_ns() < next_tick_ns - 500_000:
                        self._wait_until_tick_or_req(next_tick_ns)
                        continue

                # 2. Execute 20 Hz control & simulation step paced by monotonic wall clock
                #    under an exception watchdog so a crashed sim thread NEVER hangs callers.
                try:
                    now = now_ns()
                    max_catchup = 2
                    ticks_run = 0
                    stepped_any = False
                    force_render = False
                    while ticks_run == 0 or (now >= next_tick_ns and ticks_run < max_catchup):
                        stepped, just_finished = self._step_once_on_sim_thread()
                        if stepped:
                            stepped_any = True
                            steps_since_render += 1
                        if just_finished:
                            force_render = True
                        next_tick_ns += self._step_ns
                        ticks_run += 1
                        now = now_ns()
                        if self._stop_event.is_set():
                            break

                    # Prevent runaway drift if OS preempted thread for > 200 ms.
                    if now - next_tick_ns > 200_000_000:
                        next_tick_ns = now + self._step_ns

                    # 3. Render RGB-D + robot_mask on this same sim thread.
                    if self._enable_rendering and (
                        force_render
                        or (stepped_any and steps_since_render >= self._render_every_n_steps)
                    ):
                        steps_since_render = 0
                        self._capture_observations_on_sim_thread()
                except Exception as exc:
                    self._handle_sim_thread_error(exc)
                    break

                # 4. Sleep until next 50 ms wall-clock tick or control request.
                self._wait_until_tick_or_req(next_tick_ns)
        finally:
            with self._reset_req_lock:
                self._running = False
                while self._pending_injections:
                    self._pending_injections.popleft()[-1].cancel()
            if (
                self._owns_sim
                and self._sim is not None
                and not self._sim_closed
                and hasattr(self._sim, "close")
            ):
                try:
                    self._sim.close()
                except Exception:
                    pass
                self._sim_closed = True

    # ------------------------------------------------------------------
    # Single-Step Control & Simulator Execution (Sim Thread ONLY!)
    # ------------------------------------------------------------------
    def _step_once_on_sim_thread(self) -> tuple[bool, bool]:
        """Advance at most ONE 20 Hz control step on the dedicated sim thread.

        Returns ``(stepped, just_finished)`` where ``stepped`` is False when
        stepping was skipped due to ``sim.over`` or ``clock_mode="eval_pause_idle"``.
        """
        with self._lock:
            mode = self._motion_mode
            clear_integral = self._preempt_clear_integral
            self._preempt_clear_integral = False

        if clear_integral and self._robot is not None and hasattr(self._robot, "integral"):
            try:
                self._robot.integral[:] = 0.0
            except Exception:
                pass

        # If underlying LIBERO episode already ended, refresh goal/state cleanly without re-stepping.
        if self._sim is not None and bool(getattr(self._sim, "over", False)):
            self._sync_proprio_from_sim_thread(reset_prev=False)
            with self._lock:
                self._sim_over = True
                self._abort_queued_blend_locked("episode_over")
                if self._active_exec is not None:
                    if self._goal_success:
                        self._finish_active_cmd_locked(
                            "completed", "episode succeeded", launch_queued=False
                        )
                    else:
                        self._finish_active_cmd_locked(
                            "aborted", "episode_over", launch_queued=False
                        )
                self._latest_state = self._build_robot_state_locked(now_ns())
            return False, False

        # Step-budget-safe eval clock mode: do NOT burn LIBERO OFFICIAL_STEPS while idle!
        with self._lock:
            pause_idle = (
                self._clock_mode == "eval_pause_idle"
                and self._active_exec is None
                and self._retract_traj is None
                and not (self._motion_mode == "soft_hold" and self._soft_hold_brake_steps > 0)
                and not (
                    self._motion_mode == "compliant_retract"
                    and self._retract_settle_steps > 0
                )
            )
        if pause_idle:
            self._sync_proprio_from_sim_thread(reset_prev=False)
            with self._lock:
                if self._motion_mode in ("idle", "soft_hold", "estop") or (
                    self._motion_mode == "compliant_retract" and self._retract_traj is None
                ):
                    self._eef_vel = [0.0] * 6
                    self._eef_speed_mps = 0.0
                self._latest_state = self._build_robot_state_locked(now_ns())
            return False, False

        # Decide ONE-STEP target poses (prev, target, following) and gripper opening.
        estop_zero = False
        grip_opening: Optional[float] = None
        retract_finished = False
        retract_settling = False
        retract_traj_ref: Optional[_SmoothPoseTrajectory] = None
        planned_active: Optional[_ActiveExecution] = None

        with self._lock:
            sim_t = self._sim_time_s
            dt = self._control_dt

            if mode == "estop":
                estop_zero = True
                prev_pose = self._hold_pose_4x4.copy()
                target_pose = self._hold_pose_4x4.copy()
                next_pose = self._hold_pose_4x4.copy()
            elif mode == "compliant_retract" and self._retract_traj is not None:
                retract_traj_ref = self._retract_traj
                elapsed_prev = max(0.0, sim_t - self._retract_start_sim_s)
                elapsed_cur = elapsed_prev + dt
                elapsed_next = min(elapsed_cur + dt, retract_traj_ref.duration_s)
                prev_pose, _, _ = retract_traj_ref.evaluate(elapsed_prev)
                target_pose, _, _ = retract_traj_ref.evaluate(elapsed_cur)
                next_pose, _, _ = retract_traj_ref.evaluate(elapsed_next)
                self._hold_pose_4x4 = target_pose.copy()
                if elapsed_cur >= retract_traj_ref.duration_s - 1e-9:
                    retract_finished = True
            elif mode == "compliant_retract" and self._retract_settle_steps > 0:
                retract_settling = True
                self._retract_settle_steps -= 1
                h = self._hold_pose_4x4.copy()
                prev_pose, target_pose, next_pose = h, h, h
            else:
                if mode == "soft_hold" and self._soft_hold_brake_steps > 0:
                    self._soft_hold_brake_steps -= 1
                prev_pose, target_pose, next_pose, grip_opening = self._plan_active_step_locked(
                    sim_t, dt
                )
                planned_active = self._active_exec

        # Execute EXACTLY ONE 50 ms step on robot/sim (never blocking in arm.follow/goto/grip!).
        self._apply_single_step_to_backend(
            prev_tool=prev_pose,
            target_tool=target_pose,
            next_tool=next_pose,
            grip_opening=grip_opening,
            estop_zero=estop_zero,
        )

        # Periodically drain Arm.history on the sim thread so memory stays strictly bounded.
        self._drain_robot_history_on_sim_thread(force=False)

        # Read post-step proprioception, contact/strain wrench, and goal status BEFORE finalizing commands.
        self._sync_proprio_from_sim_thread(reset_prev=False, stepped=True)

        with self._lock:
            self._sim_step_count += 1
            self._sim_time_s = self._sim_step_count * self._control_dt
            if self._motion_mode == "estop":
                self._eef_vel = [0.0] * 6
                self._eef_speed_mps = 0.0
                self._hold_pose_4x4 = self._tcp_pose_4x4.copy()

            retract_settled_now = False
            if (
                retract_finished
                and retract_traj_ref is not None
                and self._motion_mode == "compliant_retract"
                and self._retract_traj is retract_traj_ref
            ):
                self._retract_traj = None
                self._injected_wrench_6d[:] = 0.0
                self._injected_wrench_until_ns = 0
                if self._eef_speed_mps <= 0.025:
                    self._retract_settle_steps = 0
                    self._motion_mode = "idle"
                    retract_settled_now = True
                else:
                    self._retract_settle_steps = 2
            elif (
                retract_settling
                and self._motion_mode == "compliant_retract"
                and self._retract_traj is None
            ):
                if self._eef_speed_mps <= 0.025 or self._retract_settle_steps <= 0:
                    self._retract_settle_steps = 0
                    self._motion_mode = "idle"
                    if self._clock_mode == "eval_pause_idle" and self._eef_speed_mps > 0.025:
                        self._eef_vel = [0.0] * 6
                        self._eef_speed_mps = 0.0
                    retract_settled_now = True

            # Finalize or advance active command state AFTER post-step proprio + wrench + goal are fresh.
            self._post_step_update_active_locked(planned_active)
            just_finished = (
                (planned_active is not None and self._active_exec is None)
                or retract_finished
                or retract_settled_now
            )
            self._latest_state = self._build_robot_state_locked(now_ns())
        return True, just_finished

    def _plan_active_step_locked(
        self, sim_t: float, dt: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[float]]:
        """Compute one step's ``(prev_pose, target_pose, next_pose, grip_opening)``."""
        active = self._active_exec
        if active is None:
            h = self._hold_pose_4x4.copy()
            return h, h, h, None

        if active.phase == "preopen":
            h = self._hold_pose_4x4.copy()
            return h, h, h, 1.0

        if active.phase in ("wait", "soft_touchdown"):
            h = self._hold_pose_4x4.copy()
            return h, h, h, None

        if active.phase == "traj" and active.traj is not None:
            if active.pending_target is not None:
                target = active.pending_target
                active.pending_target = None
                if active.cmd.epoch_id >= self._min_epoch_id:
                    pose = self._tcp_pose_4x4
                    active.traj = _SmoothPoseTrajectory(
                        [pose[:3, 3].copy(), target], pose[:3, :3], active.traj.rot1,
                        v0=self._eef_vel[:3], speed_mps=active.traj.speed_mps,
                        blend_radius_m=active.cmd.blend_radius_m,
                        standard_trapezoid=self._use_standard_trapezoid,
                    )
                    active.cmd = replace(active.cmd, args={**active.cmd.args, "target_xyz": target.tolist()})
                    active.phase_start_sim_s = sim_t
                    active.phase_duration_s = active.traj.duration_s
                    active.planned_end_pose = _pose4x4_to_7d(active.traj.end_pose_4x4)
                    active.settle_steps = 0
                    active.far_before = None
            # Zero-stop Tier 1 corner handoff on the exact 20 Hz tick entering blend zone.
            if (
                self._queued_blend_cmd is not None
                and active.cmd.tier == "T1_BLENDABLE"
                and self._should_blend_now_locked(active, self._queued_blend_cmd)
            ):
                next_cmd = self._queued_blend_cmd
                self._queued_blend_cmd = None
                handoff_ns = now_ns()
                blend_zone = max(
                    float(active.cmd.blend_radius_m),
                    float(next_cmd.blend_radius_m),
                    CORNER_BLEND_MIN_RADIUS_M,
                )
                self._finish_active_cmd_locked(
                    "completed",
                    f"blended_into:{next_cmd.cmd_id}",
                    finish_ns=handoff_ns,
                    launch_queued=False,
                )
                active = self._launch_tier1_locked(
                    next_cmd,
                    handoff_ns,
                    was_blending=True,
                    blend_zone_m=blend_zone,
                )
                self._last_blend_handoff_gap_ms = 0.0

            # v1.5 elbow-room slowdown: advance trajectory time by scale*dt per 20 Hz tick by
            # shifting phase_start (keeps every elapsed-time consumer consistent).
            speed_scale = self._update_elbow_speed_scale_locked()
            if active.local is not None:
                pose = self._tcp_pose_4x4.copy()
                force = np.asarray(self._wrench_6d[:3])
                step = active.local.step(pose[:3, 3], force, dt * speed_scale)
                if step is not None:
                    target = pose.copy()
                    target[:3, 3] += step.delta_xyz
                    if step.phase == "L2" or not self.check_reachability(target[:3, 3])[0]:
                        self._guard_abort_locked("local_L2", give_way=False, detail={"phase": step.phase})
                        return pose, pose, pose, None
                    if active.cmd.name == "arc":
                        local = active.local
                        radius = pose[:3, 3] - local.hinge
                        tangent = np.cross(local.axis, radius)
                        angle = (tangent @ step.delta_xyz) / (tangent @ tangent)
                        target[:3, :3] = _rotation_from_rotvec(local.axis*angle) @ pose[:3, :3]
                    else:
                        rotation, _, _ = active.traj.evaluate(sim_t + dt - active.phase_start_sim_s)
                        target[:3, :3] = rotation[:3, :3]
                    active.local.finished = step.stopped
                    active.plan_target_xyz = target[:3, 3].copy()
                    active.plan_move_xyz = np.asarray(step.delta_xyz)
                    active.plan_settling = step.stopped
                    self._hold_pose_4x4 = target.copy()
                    return pose, target, target, None
            elapsed_prev = max(0.0, sim_t - active.phase_start_sim_s)

            if elapsed_prev >= active.traj.duration_s - 1e-9:
                # Settling at end pose
                end_p = active.traj.end_pose_4x4
                self._hold_pose_4x4 = end_p.copy()
                active.plan_target_xyz = end_p[:3, 3].copy()
                active.plan_move_xyz = np.zeros(3, dtype=np.float64)
                active.plan_settling = True
                return end_p, end_p, end_p, None

            step_s = dt
            if speed_scale < 1.0 - 1e-9:
                active.phase_start_sim_s += (1.0 - speed_scale) * dt
                step_s = speed_scale * dt
            elapsed_cur = min(elapsed_prev + step_s, active.traj.duration_s)
            elapsed_next = min(elapsed_cur + step_s, active.traj.duration_s)

            prev_pose, _, _ = active.traj.evaluate(elapsed_prev)
            target_pose, _, _ = active.traj.evaluate(elapsed_cur)
            next_pose, _, _ = active.traj.evaluate(elapsed_next)
            self._hold_pose_4x4 = target_pose.copy()
            active.plan_target_xyz = target_pose[:3, 3].copy()
            active.plan_move_xyz = next_pose[:3, 3] - prev_pose[:3, 3]
            active.plan_settling = False

            if active.traj.is_blended and elapsed_cur < active.traj.t_blend:
                self._motion_mode = "blending"
            else:
                self._motion_mode = "moving"

            return prev_pose, target_pose, next_pose, None

        if active.phase in ("gripper_close", "gripper_open"):
            grip_open = None
            if not active.gripper_goal_sent:
                grip_open = active.gripper_target_opening
                active.gripper_goal_sent = True
            self._motion_mode = "moving"
            h = self._hold_pose_4x4.copy()
            return h, h, h, grip_open

        h = self._hold_pose_4x4.copy()
        return h, h, h, None

    def _post_step_update_active_locked(self, planned_active: Optional[_ActiveExecution]) -> None:
        """Update active execution phase/completion using fresh post-step state."""
        active = self._active_exec
        if active is None or active is not planned_active:
            return

        sim_t = self._sim_time_s
        if self._sim_over:
            if active.phase == "gripper_open":
                self._update_holding_after_grip_locked(closing=False)
            elif active.phase == "gripper_close":
                self._update_holding_after_grip_locked(closing=True)
            self._abort_queued_blend_locked("episode_over")
            if self._goal_success:
                self._finish_active_cmd_locked("completed", "episode succeeded", launch_queued=False)
            else:
                self._finish_active_cmd_locked("aborted", "episode_over", launch_queued=False)
            return

        if active.phase == "wait":
            if sim_t - active.phase_start_sim_s >= active.phase_duration_s - 1e-9:
                self._finish_active_cmd_locked("completed", "wait finished")
            return

        if active.phase == "preopen":
            active.gripper_steps += 1
            if self._gripper_width >= 0.072 or active.gripper_steps >= PREOPEN_MAX_STEPS:
                active.prior_duration_s = sim_t - active.phase_start_sim_s
                active.phase = "traj"
                active.phase_start_sim_s = sim_t
                active.gripper_steps = 0
            return

        if active.phase == "soft_touchdown":
            active.settle_steps += 1
            if self._eef_speed_mps <= TIER2_BARRIER_MAX_SPEED_MPS or active.settle_steps >= SETTLE_MAX_STEPS:
                self._finish_active_cmd_locked("completed", "soft_touchdown")
            return

        if active.phase == "traj" and active.traj is not None:
            if (
                active.guarded_descent
                and self._contact_force_n > float(active.cmd.args.get("stop_on_force_n", 10.0))
            ):
                # Brake at the measured TCP, not the deeper commanded pose.
                self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
                self._preempt_clear_integral = True
                active.phase = "soft_touchdown"
                active.prior_duration_s = sim_t - active.sim_start_s
                active.phase_start_sim_s = sim_t
                active.phase_duration_s = SETTLE_MAX_STEPS * self._control_dt
                active.planned_end_pose = list(self._eef_pose)
                active.settle_steps = 0
                return

            # v1.5 per-step Arm.follow-equivalent guards: strain -> elbow stretch -> tracking-lag BLOCKED.
            if self._run_dynamics_guards_locked(active):
                return

            # A correction may have arrived while sim.step ran outside the lock.
            if active.pending_target is not None:
                return

            # Compliant insertion force guard
            if active.compliant_mode and (active.local is None or not active.local.started):
                f_norm = float(np.linalg.norm(self._wrench_6d[:3]))
                if f_norm >= active.force_limit_n:
                    relieved = self._tcp_pose_4x4.copy()
                    relieved[:3, 3] = _clamp_libero_xyz(
                        relieved[:3, 3] + np.array([0.0, 0.0, 0.002], dtype=np.float64)
                    )
                    self._hold_pose_4x4 = relieved
                    self._finish_active_cmd_locked(
                        "completed",
                        f"compliant_insert halted on contact ({f_norm:.2f} N >= {active.force_limit_n:.2f} N)",
                    )
                    return

            elapsed = sim_t - active.phase_start_sim_s
            local = active.local
            if local and local.started and not local.finished:
                return
            if (local and local.finished) or elapsed >= active.traj.duration_s - 1e-9:
                if not local or not local.finished:
                    self._hold_pose_4x4 = active.traj.end_pose_4x4.copy()
                if active.post_traj_action == "grasp_close":
                    active.prior_duration_s += active.traj.duration_s
                    active.phase = "gripper_close"
                    active.phase_start_sim_s = sim_t
                    active.phase_duration_s = GRIPPER_CLOSE_MAX_STEPS * self._control_dt
                    active.gripper_steps = 0
                    active.gripper_goal_sent = False
                    active.traj = None
                    return
                if active.post_traj_action == "place_release":
                    # The arrival tick is not a full stationary tick.
                    if active.plan_settling:
                        active.settle_steps += 1
                    if active.settle_steps < PLACE_DWELL_STEPS:
                        return
                    active.prior_duration_s = sim_t - active.sim_start_s
                    active.phase = "gripper_open"
                    active.phase_start_sim_s = sim_t
                    active.phase_duration_s = GRIPPER_OPEN_MAX_STEPS * self._control_dt
                    active.gripper_steps = 0
                    active.gripper_goal_sent = False
                    active.traj = None
                    return

                # Brief settle so EEF arrives cleanly within Tier 2 barrier speed (<= 0.03 m/s).
                pos_err = float(np.linalg.norm(self._tcp_pose_4x4[:3, 3] - self._hold_pose_4x4[:3, 3]))
                active.settle_steps += 1
                if (
                    pos_err < 0.012 and self._eef_speed_mps <= TIER2_BARRIER_MAX_SPEED_MPS
                ) or active.settle_steps >= SETTLE_MAX_STEPS:
                    self._finish_active_cmd_locked("completed", f"{active.cmd.name} reached target")
            return

        if active.phase == "gripper_close":
            active.gripper_steps += 1
            at_level = self._gripper_at_goal()
            settled = at_level and active.gripper_steps >= GRIPPER_MIN_STEPS and self._finger_speed < FINGERS_STILL_MPS
            if settled or active.gripper_steps >= GRIPPER_CLOSE_MAX_STEPS:
                self._update_holding_after_grip_locked(closing=True)
                msg = (
                    f"grasped object (width={self._gripper_width:.4f} m)"
                    if self._is_holding
                    else f"gripper closed (width={self._gripper_width:.4f} m)"
                )
                self._finish_active_cmd_locked("completed", msg)
            return

        if active.phase == "gripper_open":
            active.gripper_steps += 1
            at_level = self._gripper_at_goal()
            settled = at_level and active.gripper_steps >= GRIPPER_MIN_STEPS and self._finger_speed < FINGERS_STILL_MPS
            if settled or active.gripper_steps >= GRIPPER_OPEN_MAX_STEPS:
                self._update_holding_after_grip_locked(closing=False)
                self._finish_active_cmd_locked("completed", f"{active.cmd.name} released")
            return

    def _gripper_at_goal(self) -> bool:
        if self._robot is not None and hasattr(self._robot, "level") and hasattr(self._robot, "grip_goal"):
            try:
                return abs(float(self._robot.level()) - float(self._robot.grip_goal)) < 1e-4
            except Exception:
                pass
        target_w = self._target_grip_opening * MAX_PANDA_GRIPPER_WIDTH
        return abs(self._gripper_width - target_w) < 0.005

    def _update_holding_after_grip_locked(self, *, closing: bool) -> None:
        if not closing:
            self._is_holding = False
            return
        if self._sim is not None and hasattr(self._sim, "is_holding"):
            attr = getattr(self._sim, "is_holding")
            self._is_holding = bool(attr() if callable(attr) else attr)
            return
        self._is_holding = (
            HOLD_MIN_WIDTH_M < self._gripper_width < HOLD_NEARLY_OPEN_RATIO * MAX_PANDA_GRIPPER_WIDTH
        )

    def _apply_single_step_to_backend(
        self,
        *,
        prev_tool: np.ndarray,
        target_tool: np.ndarray,
        next_tool: np.ndarray,
        grip_opening: Optional[float],
        estop_zero: bool,
    ) -> None:
        """Send ONE 20 Hz action to ``Robot`` / ``LiberoSim`` (or step detached kinematic state)."""
        if grip_opening is not None:
            self._target_grip_opening = float(np.clip(grip_opening, 0.0, 1.0))

        # Path 1: Real or duck-typed libero.control.Robot (subclass of rua_harness.benches.arm.Arm)
        if self._robot is not None and hasattr(self._robot, "arm_command") and hasattr(self._robot, "step"):
            if estop_zero:
                # Freeze gripper goal at current level and command zero OSC delta.
                if hasattr(self._robot, "level") and hasattr(self._robot, "grip_goal"):
                    try:
                        self._robot.grip_goal = float(self._robot.level())
                    except Exception:
                        pass
                if hasattr(self._robot, "action") and self._sim is not None and hasattr(self._sim, "step"):
                    self._sim.step(self._robot.action(np.zeros(6, dtype=np.float64), 0.0))
                else:
                    self._robot.step(np.zeros(6, dtype=np.float64))
                return

            if grip_opening is not None and hasattr(self._robot, "set_grip"):
                self._robot.set_grip(self._target_grip_opening)

            link0 = self._sim.link0() if (self._sim is not None and hasattr(self._sim, "link0")) else np.eye(4)
            inv_link0 = np.linalg.inv(np.asarray(link0, dtype=np.float64))

            def _to_link0_site(tool_pose: np.ndarray) -> np.ndarray:
                site_arm = tool_pose.copy()
                site_arm[:3, :3] = tool_pose[:3, :3] @ PANDA_SITE_TO_TOOL.T
                return inv_link0 @ site_arm

            prev_site = _to_link0_site(prev_tool)
            target_site = _to_link0_site(target_tool)
            next_site = _to_link0_site(next_tool)

            arm6 = np.asarray(self._robot.arm_command(prev_site, target_site, next_site), dtype=np.float64)
            if hasattr(self._robot, "hold"):
                self._robot.hold = target_site.copy()
            self._robot.step(arm6)
            return

        # Path 2: Direct LiberoSim without Robot controller
        if self._sim is not None and hasattr(self._sim, "step"):
            action = np.zeros(7, dtype=np.float64)
            if not estop_zero:
                cur_tcp = self._tcp_pose_4x4
                dp = target_tool[:3, 3] - cur_tcp[:3, 3]
                dr = _rotvec(target_tool[:3, :3] @ cur_tcp[:3, :3].T)
                # Standard robosuite OSC_POSE delta input scaling (output_max = 0.05 m, 0.5 rad)
                action[0:3] = np.clip(dp / 0.05, -1.0, 1.0)
                action[3:6] = np.clip(dr / 0.5, -1.0, 1.0)
                target_w = self._target_grip_opening * MAX_PANDA_GRIPPER_WIDTH
                if target_w < self._gripper_width - 0.002:
                    action[6] = 1.0
                elif target_w > self._gripper_width + 0.002:
                    action[6] = -1.0
                else:
                    action[6] = 0.0
            self._sim.step(action)
            return

        # Path 3: Detached kinematic fallback (no sim/robot attached, e.g. unit smoke test)
        with self._lock:
            self._prev_tcp_pose_4x4 = self._tcp_pose_4x4.copy()
            if not estop_zero:
                self._tcp_pose_4x4 = target_tool.copy()
                target_w = self._target_grip_opening * MAX_PANDA_GRIPPER_WIDTH
                dw = float(np.clip(target_w - self._gripper_width, -0.008, 0.008))
                self._gripper_width = float(np.clip(self._gripper_width + dw, 0.0, MAX_PANDA_GRIPPER_WIDTH))
                self._finger_speed = abs(dw) / self._control_dt
            else:
                self._finger_speed = 0.0

    # ------------------------------------------------------------------
    # Proprioception, Wrench / Strain, Goal & RGB-D Reading (Sim Thread ONLY!)
    # ------------------------------------------------------------------
    def _sync_proprio_from_sim_thread(
        self, *, reset_prev: bool, tare: bool = False, stepped: bool = False
    ) -> None:
        """Read ``sim.proprio()`` / ``tcp()`` / ``finger_width()`` + wrench + goal on sim thread."""
        sim = self._sim
        robot = self._robot
        dt = self._control_dt

        tcp_mat: Optional[np.ndarray] = None
        width: Optional[float] = None
        joints: Optional[np.ndarray] = None
        finger_speed: Optional[float] = None
        joint_vel: Optional[list[float]] = None

        if sim is not None:
            if hasattr(sim, "proprio") and callable(sim.proprio):
                prop = sim.proprio()
                if isinstance(prop, dict):
                    if prop.get("tcp") is not None:
                        tcp_mat = np.asarray(prop["tcp"], dtype=np.float64).reshape(4, 4)
                    if prop.get("width") is not None:
                        width = float(prop["width"])
                    if prop.get("joints") is not None:
                        joints = np.asarray(prop["joints"], dtype=np.float64).reshape(-1)
            if tcp_mat is None and hasattr(sim, "tcp") and callable(sim.tcp):
                tcp_mat = np.asarray(sim.tcp(), dtype=np.float64).reshape(4, 4)
            if width is None and hasattr(sim, "finger_width") and callable(sim.finger_width):
                width = float(sim.finger_width())
            if joints is None and hasattr(sim, "arm_joints") and callable(sim.arm_joints):
                joints = np.asarray(sim.arm_joints(), dtype=np.float64).reshape(-1)
            if hasattr(sim, "finger_speed") and callable(sim.finger_speed):
                finger_speed = float(sim.finger_speed())
            if hasattr(sim, "data") and hasattr(sim, "arm_dof"):
                try:
                    joint_vel = [float(v) for v in np.asarray(sim.data.qvel[sim.arm_dof], dtype=np.float64)]
                except Exception:
                    joint_vel = None

        # Compute EEF velocity (prefer robot.velocity() rotated into arm frame; fallback to finite diff).
        lin_vel: Optional[np.ndarray] = None
        ang_vel: Optional[np.ndarray] = None
        if robot is not None and hasattr(robot, "velocity") and callable(robot.velocity):
            try:
                v_l0, w_l0 = robot.velocity()
                v_l0 = np.asarray(v_l0, dtype=np.float64).reshape(3)
                w_l0 = np.asarray(w_l0, dtype=np.float64).reshape(3)
                if sim is not None and hasattr(sim, "link0") and callable(sim.link0):
                    link0_r = np.asarray(sim.link0(), dtype=np.float64)[:3, :3]
                    lin_vel = link0_r @ v_l0
                    ang_vel = link0_r @ w_l0
                else:
                    lin_vel, ang_vel = v_l0, w_l0
            except Exception:
                lin_vel = None

        eef_rot = tcp_mat[:3, :3] if tcp_mat is not None else self._tcp_pose_4x4[:3, :3]
        wrench_6d = self._read_wrench_6d_on_sim_thread(eef_rot=eef_rot, capture_tare=tare)
        goal_ok, sim_over = self._eval_goal_on_sim_thread()

        # v1.5: shoulder (once per episode) + elbow room for the per-step dynamics guards.
        self._resolve_shoulder_on_sim_thread()
        elbow_room: Optional[float] = None
        if self._elbow_guard:
            try:
                elbow_room = self._read_elbow_room_on_sim_thread(joints)
            except Exception:
                elbow_room = None

        with self._lock:
            self._prev_elbow_room_rad = self._elbow_room_rad
            self._elbow_room_rad = elbow_room
            if tcp_mat is not None:
                self._prev_tcp_pose_4x4 = tcp_mat.copy() if reset_prev else self._tcp_pose_4x4.copy()
                self._tcp_pose_4x4 = tcp_mat.copy()
            elif reset_prev:
                self._prev_tcp_pose_4x4 = self._tcp_pose_4x4.copy()

            if lin_vel is None or ang_vel is None:
                lin_vel = (self._tcp_pose_4x4[:3, 3] - self._prev_tcp_pose_4x4[:3, 3]) / dt
                ang_vel = _rotvec(self._tcp_pose_4x4[:3, :3] @ self._prev_tcp_pose_4x4[:3, :3].T) / dt

            if width is not None:
                if finger_speed is None:
                    finger_speed = abs(width - self._gripper_width) / dt
                self._gripper_width = width
            if finger_speed is not None:
                self._finger_speed = finger_speed
            if joints is not None:
                self._joint_pos = [float(v) for v in joints.tolist()]
            if joint_vel is not None:
                self._joint_vel = joint_vel

            if self._is_holding:
                # Proprioceptive slip/release detection: empty closed fingers or fully open fingers.
                if (
                    self._gripper_width <= HOLD_MIN_WIDTH_M
                    or self._gripper_width >= HOLD_NEARLY_OPEN_RATIO * MAX_PANDA_GRIPPER_WIDTH
                ):
                    self._is_holding = False

            self._eef_pose = _pose4x4_to_7d(self._tcp_pose_4x4)
            self._eef_vel = [
                float(lin_vel[0]),
                float(lin_vel[1]),
                float(lin_vel[2]),
                float(ang_vel[0]),
                float(ang_vel[1]),
                float(ang_vel[2]),
            ]
            self._eef_speed_mps = float(np.linalg.norm(lin_vel))
            # During stationary gripper_close / gripper_open phases, rigid-body finger squeezing
            # creates large internal reaction forces on the wrist FT sensor that are not arm collisions.
            # Keep injected fault-test wrenches intact.
            if (
                self._active_exec is not None
                and self._active_exec.phase in ("preopen", "gripper_close", "gripper_open")
                and now_ns() >= self._injected_wrench_until_ns
            ):
                self._wrench_6d = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            else:
                self._wrench_6d = [float(v) for v in wrench_6d]
            if self._clock_mode == "eval_pause_idle":
                # Publish the timestamp atomically with the wrench. The step counter
                # advances after this read, and idle refreshes do not step physics.
                self._force_sample_sim_ns = (self._sim_step_count + int(stepped)) * self._step_ns
            self._goal_success = goal_ok
            self._sim_over = sim_over

    def _resolve_sensor_rot_arm_frame(
        self,
        m: Any,
        d: Any,
        sensor_id: int,
        fallback_rot: np.ndarray,
    ) -> np.ndarray:
        """Return 3x3 rotation transforming a MuJoCo sensor's local axes into the arm frame."""
        sim = self._sim
        to_start = np.asarray(getattr(sim, "to_start", np.eye(4)), dtype=np.float64)[:3, :3]
        if hasattr(m, "sensor_objid") and hasattr(d, "site_xmat"):
            try:
                obj_id = int(m.sensor_objid[sensor_id])
                r_world_site = np.asarray(d.site_xmat[obj_id], dtype=np.float64).reshape(3, 3)
                if np.isfinite(r_world_site).all():
                    return to_start @ r_world_site
            except Exception:
                pass
        site_id = getattr(sim, "site_id", None)
        if site_id is not None and hasattr(d, "site_xmat"):
            try:
                r_world_site = np.asarray(d.site_xmat[int(site_id)], dtype=np.float64).reshape(3, 3)
                if np.isfinite(r_world_site).all():
                    return to_start @ r_world_site
            except Exception:
                pass
        return fallback_rot

    def _read_raw_ft_wrench_on_sim_thread(
        self,
        *,
        eef_rot: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, bool]:
        """Read raw (untared) 6D FT wrench in arm frame; returns ``(wrench, has_ft_sensor)``."""
        wrench = np.zeros(6, dtype=np.float64)
        sim = self._sim
        if sim is None:
            return wrench, False

        fallback_rot = (
            np.asarray(eef_rot, dtype=np.float64).reshape(3, 3)
            if eef_rot is not None
            else self._tcp_pose_4x4[:3, :3]
        )

        # 1. Explicit wrench / FT sensor helper on sim (already in arm frame)
        explicit_ft: Optional[np.ndarray] = None
        for attr_name in ("wrench_6d", "eef_wrench", "ft_reading", "get_wrench"):
            fn = getattr(sim, attr_name, None)
            if callable(fn):
                try:
                    val = np.asarray(fn(), dtype=np.float64).reshape(6)
                    if np.isfinite(val).all():
                        explicit_ft = val.copy()
                        if float(np.linalg.norm(explicit_ft)) >= 1e-9:
                            return explicit_ft, True
                        break
                except Exception:
                    pass

        # 2a. Named force/torque sensors in robosuite Panda (e.g. gripper0_right_force_ee).
        # MuJoCo force/torque sensors report in their sensor site's local frame; rotate into arm frame!
        m = getattr(sim, "model", None)
        d = getattr(sim, "data", None)
        if m is not None and d is not None and hasattr(m, "sensor") and hasattr(d, "sensordata"):
            for f_name, t_name in (
                ("gripper0_right_force_ee", "gripper0_right_torque_ee"),
                ("eef_force", "eef_torque"),
            ):
                try:
                    fid = int(m.sensor(f_name).id)
                    fadr = int(m.sensor_adr[fid])
                    f_local = np.asarray(d.sensordata[fadr : fadr + 3], dtype=np.float64)
                    if not np.isfinite(f_local).all():
                        continue
                    # MuJoCo `mjSENS_FORCE`/`mjSENS_TORQUE` (`gripper0_right_force_ee`) reports the
                    # interaction force exerted BY the parent body (arm) ON the child body (gripper),
                    # which is the negation of the external reaction force exerted BY the environment
                    # ON the gripper. Negate so `wrench_6d` follows the reaction-force-on-hand
                    # convention (pushing downward into a table/bowl => Fz > 0 => retract +z upward).
                    rot_f = self._resolve_sensor_rot_arm_frame(m, d, fid, fallback_rot)
                    wrench[:3] = -(rot_f @ f_local)
                    try:
                        tid = int(m.sensor(t_name).id)
                        tadr = int(m.sensor_adr[tid])
                        t_local = np.asarray(d.sensordata[tadr : tadr + 3], dtype=np.float64)
                        if np.isfinite(t_local).all():
                            rot_t = self._resolve_sensor_rot_arm_frame(m, d, tid, rot_f)
                            wrench[3:] = -(rot_t @ t_local)
                    except Exception:
                        pass
                    return wrench, True
                except Exception:
                    continue

        if explicit_ft is not None:
            return explicit_ft, True

        return wrench, False

    def _read_wrench_6d_on_sim_thread(
        self,
        *,
        eef_rot: Optional[np.ndarray] = None,
        capture_tare: bool = False,
    ) -> np.ndarray:
        """Estimate real 6D contact/strain wrench in arm frame with gravity tare subtraction."""
        wrench = np.zeros(6, dtype=np.float64)
        sim = self._sim
        robot = self._robot

        # 1 & 2a. Read raw FT sensor in arm frame and subtract static gravity tare bias.
        raw_ft, has_ft = self._read_raw_ft_wrench_on_sim_thread(eef_rot=eef_rot)
        with self._lock:
            self._raw_ft_wrench_6d = raw_ft.copy()
            if capture_tare:
                self._ft_bias_6d = raw_ft.copy() if has_ft else np.zeros(6, dtype=np.float64)
            bias = self._ft_bias_6d.copy()

        if has_ft:
            wrench = raw_ft - bias

        # 2b. External MuJoCo contact forces on robot_geoms (only if no FT sensor was present).
        if not has_ft and sim is not None:
            m = getattr(sim, "model", None)
            d = getattr(sim, "data", None)
            if m is not None and d is not None and hasattr(d, "ncon") and hasattr(sim, "robot_geoms"):
                ncon = int(getattr(d, "ncon", 0))
                if ncon > 0:
                    try:
                        import mujoco  # lazy import only for live MuJoCo data

                        robot_geoms = set(int(g) for g in np.asarray(sim.robot_geoms).reshape(-1))
                        site_id = getattr(sim, "site_id", None)
                        p_site = (
                            np.asarray(d.site_xpos[site_id], dtype=np.float64)
                            if site_id is not None
                            else np.zeros(3, dtype=np.float64)
                        )
                        to_start = np.asarray(getattr(sim, "to_start", np.eye(4)), dtype=np.float64)[:3, :3]
                        cf = np.zeros(6, dtype=np.float64)
                        f_world_sum = np.zeros(3, dtype=np.float64)
                        t_world_sum = np.zeros(3, dtype=np.float64)
                        for i in range(ncon):
                            con = d.contact[i]
                            in1 = int(con.geom1) in robot_geoms
                            in2 = int(con.geom2) in robot_geoms
                            if in1 == in2:
                                continue
                            mujoco.mj_contactForce(m, d, i, cf)
                            frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
                            f_on_2 = frame.T @ cf[:3]
                            f_on_robot = f_on_2 if in2 else -f_on_2
                            r_vec = np.asarray(con.pos, dtype=np.float64) - p_site
                            f_world_sum += f_on_robot
                            t_world_sum += np.cross(r_vec, f_on_robot)
                        wrench[:3] = to_start @ f_world_sum
                        wrench[3:] = to_start @ t_world_sum
                    except Exception:
                        pass

        # 3. Joint actuator torque utilization & robot.straining() estimation
        strain_detected = False
        torque_ratio = 0.0
        if robot is not None:
            if hasattr(robot, "straining") and callable(robot.straining):
                try:
                    strain_detected = bool(robot.straining())
                except Exception:
                    strain_detected = False
            if (
                sim is not None
                and hasattr(sim, "data")
                and hasattr(sim.data, "ctrl")
                and hasattr(robot, "motors")
                and hasattr(robot, "torque_max")
            ):
                try:
                    ctrl = np.asarray(sim.data.ctrl, dtype=np.float64)
                    motors = np.asarray(robot.motors, dtype=np.int64)
                    tmax = np.maximum(np.asarray(robot.torque_max, dtype=np.float64), 1e-6)
                    ratios = np.abs(ctrl[motors]) / tmax
                    torque_ratio = float(np.max(ratios)) if ratios.size > 0 else 0.0
                except Exception:
                    torque_ratio = 0.0

        # Keep measured contact separate from the synthetic strain floor
        # published to the external safety guard.
        contact = wrench[:3].copy()
        est_strain_f = 0.0
        if strain_detected:
            est_strain_f = max(STRAIN_FORCE_N, 15.0 * max(1.0, torque_ratio))
        elif torque_ratio > 0.85:
            # Smoothly ramp excess torque utilization above 85% into contact force estimate.
            est_strain_f = STRAIN_FORCE_N * min(1.5, (torque_ratio - 0.85) / 0.14)

        if est_strain_f > float(np.linalg.norm(wrench[:3])):
            # Orient strain estimate along +z (table/contact resistance) if direction is unknown.
            if float(np.linalg.norm(wrench[:3])) > 1e-6:
                wrench[:3] = wrench[:3] * (est_strain_f / float(np.linalg.norm(wrench[:3])))
            else:
                wrench[2] = est_strain_f
            if torque_ratio > 0.85 and float(np.linalg.norm(wrench[3:])) < 1e-6:
                wrench[3] = 0.15 * est_strain_f

        # 4. Add any active injected fault spike (for tests & FlushGuard verification)
        ts = now_ns()
        with self._lock:
            if ts < self._injected_wrench_until_ns:
                wrench = wrench + self._injected_wrench_6d
                contact += self._injected_wrench_6d[:3]
            self._strain_detected = bool(strain_detected)
            self._contact_force_n = float(np.linalg.norm(contact))

        return wrench

    def _eval_goal_on_sim_thread(self) -> tuple[bool, bool]:
        """Evaluate ``(success, over)`` using real ``LiberoSim`` attributes (never ``sim.check_success()``)."""
        sim = self._sim
        if sim is None:
            return False, False
        ok = bool(getattr(sim, "success", False))
        if not ok:
            env = getattr(sim, "env", None)
            check_fn = getattr(env, "check_success", None)
            if callable(check_fn):
                try:
                    ok = bool(check_fn())
                    if ok and hasattr(sim, "success"):
                        sim.success = True
                except Exception:
                    ok = False
        over = bool(getattr(sim, "over", False)) or ok
        return ok, over

    def _capture_observations_on_sim_thread(self) -> None:
        """Capture RGB-D + ``robot_mask`` + real camera calibration on the sim thread."""
        ts = now_ns()
        new_frames: dict[str, RGBDFrame] = {}
        new_masks: dict[str, np.ndarray] = {}

        if self._view_provider is not None:
            views = self._view_provider()
            self._frame_seq += 1
            seq = self._frame_seq
            for cam_name, view in views.items():
                frame = depth_view_to_rgbd_frame(
                    view,
                    monotonic_ns=ts,
                    jpeg_quality=self._jpeg_quality,
                    lazy_jpeg=self._lazy_jpeg,
                    frame_seq=seq,
                )
                new_frames[cam_name] = frame
                rmask = getattr(view, "robot", None)
                if rmask is not None:
                    new_masks[cam_name] = np.asarray(rmask, dtype=bool).copy()
        elif self._sim is not None and hasattr(self._sim, "observe") and callable(self._sim.observe):
            obs = self._sim.observe(cams=list(self._camera_names), robot_mask=True)
            if isinstance(obs, dict):
                self._frame_seq += 1
                seq = self._frame_seq
                images = obs.get("images") or {}
                depths = obs.get("depth") or {}
                robots = obs.get("robot") or {}
                cameras = obs.get("cameras") or {}
                for cam_name in self._camera_names:
                    if cam_name not in images or cam_name not in depths:
                        continue
                    cam_dict = cameras.get(cam_name)
                    if cam_dict is None and hasattr(self._sim, "camera") and callable(self._sim.camera):
                        cam_dict = self._sim.camera(cam_name)
                    if cam_dict is None:
                        continue
                    cal = libero_camera_dict_to_calibration(cam_name, cam_dict)
                    rgb = np.ascontiguousarray(np.asarray(images[cam_name], dtype=np.uint8))
                    depth = np.ascontiguousarray(np.asarray(depths[cam_name], dtype=np.float32))
                    rmask_raw = robots.get(cam_name)
                    rmask = (
                        np.ascontiguousarray(np.asarray(rmask_raw, dtype=bool))
                        if rmask_raw is not None
                        else None
                    )
                    if rmask is not None:
                        new_masks[cam_name] = rmask.copy()
                    new_frames[cam_name] = _make_rgbd_frame(
                        cam_name=cam_name,
                        monotonic_ns=ts,
                        rgb=rgb.copy(),
                        depth=depth.copy(),
                        rgb_jpeg=b"" if self._lazy_jpeg else _encode_jpeg(rgb, self._jpeg_quality),
                        calibration=cal,
                        frame_seq=seq,
                        robot_mask=rmask,
                    )

        if new_frames:
            with self._frame_lock:
                self._latest_frames = new_frames
                if new_masks:
                    self._latest_robot_masks = new_masks

    # ------------------------------------------------------------------
    # State Snapshot & InFlightStatus Computation
    # ------------------------------------------------------------------
    def _compute_in_flight_locked(self) -> Optional[InFlightStatus]:
        active = self._active_exec
        if active is None:
            return None

        sim_t = self._sim_time_s
        elapsed_phase = max(0.0, sim_t - active.phase_start_sim_s)

        if active.phase in ("preopen", "traj") and active.traj is not None:
            preopen_s = PREOPEN_MAX_STEPS * self._control_dt if active.phase == "preopen" else 0.0
            traj_s = preopen_s + active.traj.duration_s
            rem_traj = max(0.0, traj_s - elapsed_phase)
            extra_s = 0.0
            if active.post_traj_action == "grasp_close":
                extra_s = GRIPPER_CLOSE_MAX_STEPS * self._control_dt
            elif active.post_traj_action == "place_release":
                extra_s = GRIPPER_OPEN_MAX_STEPS * self._control_dt
                rem_traj += (PLACE_DWELL_STEPS - active.settle_steps) * self._control_dt
                traj_s += PLACE_DWELL_STEPS * self._control_dt
            total_s = max(active.prior_duration_s + traj_s + extra_s, 1e-6)
            rem_total_s = rem_traj + extra_s
            prog = float(np.clip((total_s - rem_total_s) / total_s, 0.0, 1.0))
        else:
            rem_total_s = max(0.0, active.phase_duration_s - elapsed_phase)
            total_s = max(active.prior_duration_s + active.phase_duration_s, 1e-6)
            done_s = active.prior_duration_s + min(elapsed_phase, active.phase_duration_s)
            prog = float(np.clip(done_s / total_s, 0.0, 1.0))

        return InFlightStatus(
            cmd_id=active.cmd.cmd_id,
            remaining_time_ms=rem_total_s * 1000.0,
            planned_end_pose=list(active.planned_end_pose),
            eef_speed_mps=self._eef_speed_mps,
            name=active.cmd.name,
            tier=active.cmd.tier,
            epoch_id=active.cmd.epoch_id,
            progress=prog,
            started_ns=active.started_ns,
        )

    def _build_robot_state_locked(self, ts_ns: int) -> RobotState:
        return RobotState(
            monotonic_ns=ts_ns,
            eef_pose=list(self._eef_pose),
            eef_vel=list(self._eef_vel),
            eef_speed_mps=float(self._eef_speed_mps),
            gripper_width=float(self._gripper_width),
            wrench_6d=list(self._wrench_6d),
            force_sample_sim_ns=self._force_sample_sim_ns,
            joint_pos=list(self._joint_pos),
            joint_vel=list(self._joint_vel),
            in_flight_cmd=self._compute_in_flight_locked(),
            is_holding_object=bool(self._is_holding),
            motion_mode=self._motion_mode,
        )

    # ------------------------------------------------------------------
    # RobotHAL Public Read API (100% Lock-Cached, Zero Cross-Thread Sim Calls)
    # ------------------------------------------------------------------
    def get_state(self) -> RobotState:
        """Return the latest non-blocking proprioceptive ``RobotState``."""
        with self._lock:
            return self._build_robot_state_locked(now_ns())

    def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
        """Return the latest captured RGB-D frames per camera (no GT poses)."""
        with self._frame_lock:
            return dict(self._latest_frames)

    def get_robot_masks(self) -> dict[str, np.ndarray]:
        """Return the latest boolean ``(H, W)`` robot segmentation masks per camera."""
        with self._frame_lock:
            return {cam: mask.copy() for cam, mask in self._latest_robot_masks.items()}

    # ------------------------------------------------------------------
    # Motion Dispatch, Blending & Tier 2 Barrier Enforcement
    # ------------------------------------------------------------------
    def send_local_motion(self, cmd: ActionCommand, *, rim: bool = False) -> CommandResult:
        """Opt in to v3 feedback under the normal dispatch, epoch and reachability gates."""
        with self._lock:
            if self._active_exec or self._motion_mode in ("estop", "compliant_retract"):
                return CommandResult(cmd.cmd_id, cmd.epoch_id, "rejected_barrier", "busy")
            try:
                local = LocalMotion(cmd, self._tcp_pose_4x4[:3, 3], rim)
            except (ValueError, KeyError, TypeError, IndexError):
                return CommandResult(cmd.cmd_id, cmd.epoch_id, "aborted", "invalid local motion")
            # Reuse canonical HAL validation and trajectory preparation for each tier.
            base = cmd
            if cmd.name in ("arc", "push_pull"):
                name = "move_to" if cmd.name == "arc" else "compliant_insert"
                base = replace(cmd, name=name, args={"target_xyz": local.goal.tolist()})
            if base.tier != infer_command_tier(base.name) or not self.check_reachability(local.goal)[0]:
                return CommandResult(cmd.cmd_id, cmd.epoch_id, "rejected_barrier", "invalid tier or goal")
            result = self._dispatch_motion(base)
            active = self._active_exec
            if result.status == "accepted" and active is not None and active.phase in ("preopen", "traj"):
                active.cmd = cmd
                active.local = local
                self._latest_state = self._build_robot_state_locked(now_ns())
            return result

    def retarget(self, cmd_id: str, new_target_xyz: Sequence[float], *, max_shift_m: float = 0.05) -> bool:
        """Queue an in-place correction. Only the simulation thread rebuilds the trajectory."""
        try:
            target = np.array(new_target_xyz, dtype=float)
        except (TypeError, ValueError):
            return False
        if (target.shape != (3,) or not np.isfinite(target).all()
                or not math.isfinite(max_shift_m) or max_shift_m < 0
                or any(not lo <= x <= hi for x, (lo, hi) in zip(target, self._workspace_bounds))
                or not self.check_reachability(target)[0]):
            return False
        with self._lock:
            active = self._active_exec
            if (active is None or active.cmd.cmd_id != cmd_id or active.cmd.name != "move_to"
                    or active.cmd.tier != "T1_BLENDABLE" or active.phase != "traj" or active.traj is None
                    or active.cmd.epoch_id < self._min_epoch_id or self._sim_over
                    or self._motion_mode not in ("moving", "blending")
                    or np.linalg.norm(target - active.traj.end_xyz) > max_shift_m + 1e-12):
                return False
            active.pending_target = target
            return True

    def send_motion(self, cmd: ActionCommand) -> CommandResult:
        """Submit an ``ActionCommand`` (Tier 0, Tier 1 blending, or Tier 2 barrier)."""
        res = self._dispatch_motion(cmd)
        if (
            self.sync_step_wait_mode
            and res.status in ("accepted", "blended")
            and cmd.name not in ("keep_going", "done")
        ):
            return self.wait_for_cmd(cmd.cmd_id, timeout_s=15.0)
        return res

    def execute_sync(self, cmd: ActionCommand, timeout_s: float = 15.0) -> CommandResult:
        """Helper for Sync baseline mode: send command and block until full completion."""
        res = self._dispatch_motion(cmd)
        if res.status in ("accepted", "blended"):
            return self.wait_for_cmd(cmd.cmd_id, timeout_s=timeout_s)
        return res

    def _dispatch_motion(self, cmd: ActionCommand) -> CommandResult:
        ts = now_ns()
        eff_move_bounds = (
            self._move_bounds
            if self._move_bounds is not None
            else (self._workspace_bounds if self._clock_mode == "wallclock_realtime" else None)
        )
        ok, err_msg = validate_primitive_args(cmd.name, cmd.args, move_bounds=eff_move_bounds)
        if ok and cmd.name == "move_to" and cmd.args.get("stop_on_contact"):
            try:
                limit = float(cmd.args.get("stop_on_force_n", 10.0))
                ok = math.isfinite(limit) and limit > 0
            except (ValueError, TypeError, OverflowError):
                ok = False
            if not ok:
                err_msg = "stop_on_force_n must be finite and positive"
        if not ok:
            with self._lock:
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="aborted",
                    message=f"invalid primitive args: {err_msg}",
                    actual_eef_pose=list(self._eef_pose),
                    monotonic_ns=ts,
                )
                self._store_immediate_result_locked(res)
                return res

        canonical_tier = infer_command_tier(cmd.name)

        with self._lock:
            cur_pose = list(self._eef_pose)
            cur_pos = self._tcp_pose_4x4[:3, 3].copy()
            cur_rot = self._tcp_pose_4x4[:3, :3].copy()
            cur_speed = float(self._eef_speed_mps)

            # 1. Sim-thread health, atomic E-stop & stale-epoch gate
            if self._thread_error is not None:
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="aborted",
                    message=f"sim_thread_error: {self._thread_error}",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )
                self._store_immediate_result_locked(res)
                return res

            if self._motion_mode == "estop":
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="rejected_barrier",
                    message="hal_in_estop",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )
                self._store_immediate_result_locked(res)
                return res

            if int(cmd.epoch_id) < self._min_epoch_id:
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="rejected_stale_epoch",
                    message=f"hal_stale_epoch:{cmd.epoch_id}<{self._min_epoch_id}",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )
                self._store_immediate_result_locked(res)
                return res

            # 2. Tier 0 non-interrupting ops
            if cmd.name == "done":
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="completed",
                    message=str((cmd.args or {}).get("summary") or "task marked done"),
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )
                self._store_immediate_result_locked(res)
                return res

            # Reject new motions cleanly once the LIBERO episode has ended (sim.over == True).
            ep_over = bool(self._sim_over) or (
                not self.is_running
                and self._sim is not None
                and bool(getattr(self._sim, "over", False))
            )
            if ep_over:
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="aborted",
                    message="episode_over",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )
                self._store_immediate_result_locked(res)
                return res

            if cmd.name == "keep_going":
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="noop",
                    message="continuing current LIBERO motion",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )
                self._store_immediate_result_locked(res)
                return res

            if cmd.name == "wait":
                # NEVER cancel an active L2 compliant_retract or clear its _motion_mode on wait!
                if self._motion_mode == "compliant_retract":
                    res = CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="noop",
                        message="compliant_retract_in_progress",
                        actual_eef_pose=cur_pose,
                        monotonic_ns=ts,
                    )
                    self._store_immediate_result_locked(res)
                    return res
                duration_s = max(self._control_dt, float((cmd.args or {}).get("duration_s", 0.2)))
                self._abort_queued_blend_locked("superseded by wait")
                if self._active_exec is not None:
                    self._finish_active_cmd_locked("blended", "superseded by wait", launch_queued=False)
                if self._motion_mode == "soft_hold":
                    self._soft_hold_brake_steps = 0
                    self._motion_mode = "idle"
                self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
                self._cmd_events[cmd.cmd_id] = threading.Event()
                self._active_exec = _ActiveExecution(
                    cmd=cmd,
                    started_ns=ts,
                    sim_start_s=self._sim_time_s,
                    phase="wait",
                    phase_start_sim_s=self._sim_time_s,
                    phase_duration_s=duration_s,
                    planned_end_pose=cur_pose,
                )
                self._latest_state = self._build_robot_state_locked(ts)
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="accepted",
                    message=f"waiting {duration_s:.2f}s",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )

            # 3. Tier 2 Execution Barrier Check (0.03 m/s speed gate, active retract, & non-overlapping barriers)
            #    MUST run BEFORE clearing soft_hold/compliant_retract so a rejected T2 never cancels an active retract!
            if canonical_tier == "T2_BARRIER":
                if self._motion_mode == "compliant_retract" and (
                    self._retract_traj is not None or self._retract_settle_steps > 0
                ):
                    res = CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="rejected_barrier",
                        message=(
                            f"Tier 2 barrier rejected {cmd.name}: active compliant_retract in progress"
                        ),
                        actual_eef_pose=cur_pose,
                        monotonic_ns=ts,
                    )
                    self._store_immediate_result_locked(res)
                    return res
                if cur_speed > TIER2_BARRIER_MAX_SPEED_MPS:
                    res = CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="rejected_barrier",
                        message=(
                            f"Tier 2 barrier rejected {cmd.name}: eef_speed={cur_speed:.4f} m/s "
                            f"> {TIER2_BARRIER_MAX_SPEED_MPS:.2f} m/s"
                        ),
                        actual_eef_pose=cur_pose,
                        monotonic_ns=ts,
                    )
                    self._store_immediate_result_locked(res)
                    return res
                if self._active_exec is not None and self._active_exec.cmd.tier == "T2_BARRIER":
                    res = CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="rejected_barrier",
                        message=(
                            f"Tier 2 barrier rejected {cmd.name}: active barrier op "
                            f"{self._active_exec.cmd.name} still running"
                        ),
                        actual_eef_pose=cur_pose,
                        monotonic_ns=ts,
                    )
                    self._store_immediate_result_locked(res)
                    return res

            # 3b. v1.5 reachability preflight (workspace bounds + shoulder reach ball + optional IK hook).
            #     Runs BEFORE clearing soft_hold/compliant_retract so a rejected target never cancels them.
            reach_ok, reach_why = self._preflight_reachability(cmd, cur_pos)
            if not reach_ok:
                self._guard_counts[GUARD_MSG_UNREACHABLE] = self._guard_counts.get(GUARD_MSG_UNREACHABLE, 0) + 1
                self._last_guard_event = {
                    "guard": GUARD_MSG_UNREACHABLE,
                    "cmd_id": cmd.cmd_id,
                    "cmd_name": cmd.name,
                    "sim_step": int(self._sim_step_count),
                    "reason": reach_why,
                }
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="rejected_barrier",
                    message=f"{GUARD_MSG_UNREACHABLE}: {reach_why}",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )
                self._store_immediate_result_locked(res)
                return res

            # Clear non-estop hold/retract modes only after all gate checks pass for an accepted actuating motion.
            if self._motion_mode in ("soft_hold", "compliant_retract"):
                self._retract_traj = None
                self._retract_settle_steps = 0
                self._soft_hold_brake_steps = 0
                self._motion_mode = "idle"

            # 4. Tier 1 Smooth Waypoint Retargeting & Corner Blending (zero stop!)
            if canonical_tier == "T1_BLENDABLE" and self._active_exec is not None:
                active = self._active_exec
                if active.cmd.tier == "T1_BLENDABLE":
                    if self._should_blend_now_locked(active, cmd):
                        self._abort_queued_blend_locked(f"superseded_by:{cmd.cmd_id}")
                        prev_id = active.cmd.cmd_id
                        blend_zone = max(
                            float(active.cmd.blend_radius_m),
                            float(cmd.blend_radius_m),
                            CORNER_BLEND_MIN_RADIUS_M,
                        )
                        self._cmd_events[cmd.cmd_id] = threading.Event()
                        self._finish_active_cmd_locked(
                            "completed",
                            f"blended_into:{cmd.cmd_id}",
                            finish_ns=ts,
                            launch_queued=False,
                        )
                        self._launch_tier1_locked(
                            cmd, ts, was_blending=True, blend_zone_m=blend_zone
                        )
                        self._last_blend_handoff_gap_ms = 0.0
                        self._latest_state = self._build_robot_state_locked(ts)
                        return CommandResult(
                            cmd_id=cmd.cmd_id,
                            epoch_id=cmd.epoch_id,
                            status="blended",
                            message=f"blended_from:{prev_id}",
                            actual_eef_pose=cur_pose,
                            monotonic_ns=ts,
                        )
                    self._abort_queued_blend_locked(f"replaced_by:{cmd.cmd_id}")
                    self._cmd_events[cmd.cmd_id] = threading.Event()
                    self._queued_blend_cmd = cmd
                    return CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="blended",
                        message="queued_for_corner_blend",
                        actual_eef_pose=cur_pose,
                        monotonic_ns=ts,
                    )

                if active.cmd.tier == "T2_BARRIER":
                    self._abort_queued_blend_locked(f"replaced_by:{cmd.cmd_id}")
                    self._cmd_events[cmd.cmd_id] = threading.Event()
                    self._queued_blend_cmd = cmd
                    return CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="blended",
                        message="queued_after_barrier",
                        actual_eef_pose=cur_pose,
                        monotonic_ns=ts,
                    )

            # 5. Idle / Barrier Handoff Plan Construction
            self._abort_queued_blend_locked(f"superseded_by:{cmd.cmd_id}")
            if self._active_exec is not None:
                self._finish_active_cmd_locked(
                    "completed",
                    f"transitioned to {cmd.name}",
                    finish_ns=ts,
                    launch_queued=False,
                )

            args = cmd.args or {}
            target_rot = self._resolve_cmd_target_rot(args, cur_rot)
            self._cmd_events[cmd.cmd_id] = threading.Event()

            if cmd.name in ("move_to", "approach_object", "lift", "transport_to"):
                active_t1 = self._launch_tier1_locked(cmd, ts, was_blending=False)
                dur_ms = active_t1.traj.duration_s * 1000.0 if active_t1.traj else 0.0
                self._latest_state = self._build_robot_state_locked(ts)
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="accepted",
                    message=f"{cmd.name} queued ({dur_ms:.0f} ms)",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )

            if cmd.name == "grasp":
                width_m = float(args.get("width_m", 0.0))
                target_opening = float(np.clip(width_m / MAX_PANDA_GRIPPER_WIDTH, 0.0, 1.0))
                target_xyz = args.get("target_xyz")
                speed_mps = float(args.get("speed_mps", 0.14))

                if target_xyz is not None:
                    dest = _clamp_libero_xyz(np.asarray(target_xyz, dtype=np.float64))
                    dist = float(np.linalg.norm(dest - cur_pos))
                else:
                    dest = cur_pos.copy()
                    dist = 0.0

                end_pose = _pose4x4_to_7d(_make_pose4x4(dest, target_rot))
                if dist > 0.004:
                    xy_err = float(np.linalg.norm(dest[:2] - cur_pos[:2]))
                    if xy_err > 0.015 and float(cur_pos[2]) > float(dest[2]) + 0.025:
                        above = _clamp_libero_xyz(
                            np.array(
                                [dest[0], dest[1], max(float(cur_pos[2]), float(dest[2]) + 0.07)],
                                dtype=np.float64,
                            )
                        )
                        grasp_wps = [cur_pos, above, dest]
                    else:
                        grasp_wps = [cur_pos, dest]
                    traj = _SmoothPoseTrajectory(
                        waypoints=grasp_wps,
                        rot0=cur_rot,
                        rot1=target_rot,
                        v0=np.zeros(3, dtype=np.float64),
                        speed_mps=speed_mps,
                        use_tail=False,
                        standard_trapezoid=True,
                    )
                    preopen = not self._is_holding and self._gripper_width < 0.070
                    if preopen:
                        self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
                    self._active_exec = _ActiveExecution(
                        cmd=cmd,
                        started_ns=ts,
                        sim_start_s=self._sim_time_s,
                        phase="preopen" if preopen else "traj",
                        traj=traj,
                        phase_start_sim_s=self._sim_time_s,
                        phase_duration_s=traj.duration_s,
                        planned_end_pose=end_pose,
                        gripper_target_opening=target_opening,
                        post_traj_action="grasp_close",
                    )
                else:
                    self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
                    self._active_exec = _ActiveExecution(
                        cmd=cmd,
                        started_ns=ts,
                        sim_start_s=self._sim_time_s,
                        phase="gripper_close",
                        phase_start_sim_s=self._sim_time_s,
                        phase_duration_s=GRIPPER_CLOSE_MAX_STEPS * self._control_dt,
                        planned_end_pose=end_pose,
                        gripper_target_opening=target_opening,
                    )
                self._motion_mode = "moving"
                self._latest_state = self._build_robot_state_locked(ts)
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="accepted",
                    message="grasp executing",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )

            if cmd.name == "release":
                width_m = float(args.get("width_m", MAX_PANDA_GRIPPER_WIDTH))
                target_opening = float(np.clip(width_m / MAX_PANDA_GRIPPER_WIDTH, 0.0, 1.0))
                self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
                self._active_exec = _ActiveExecution(
                    cmd=cmd,
                    started_ns=ts,
                    sim_start_s=self._sim_time_s,
                    phase="gripper_open",
                    phase_start_sim_s=self._sim_time_s,
                    phase_duration_s=GRIPPER_OPEN_MAX_STEPS * self._control_dt,
                    planned_end_pose=cur_pose,
                    gripper_target_opening=target_opening,
                )
                self._motion_mode = "moving"
                self._latest_state = self._build_robot_state_locked(ts)
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="accepted",
                    message="release executing",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )

            if cmd.name == "place_on":
                tx, ty, tz = [float(v) for v in args["target_xyz"]]
                z_off = float(args.get("z_offset_m", 0.0))
                do_release = bool(args.get("release", True))
                width_m = float(args.get("width_m", MAX_PANDA_GRIPPER_WIDTH))
                target_opening = float(np.clip(width_m / MAX_PANDA_GRIPPER_WIDTH, 0.0, 1.0))
                speed_mps = float(args.get("speed_mps", 0.14 if do_release else 0.12))
                dest = _clamp_libero_xyz(np.array([tx, ty, tz + z_off], dtype=np.float64))
                end_pose = _pose4x4_to_7d(_make_pose4x4(dest, target_rot))
                if do_release and cur_pos[2] > dest[2]:
                    traj = _PlaceTrajectory(cur_pos, dest, cur_rot, target_rot, speed_mps)
                else:
                    traj = _SmoothPoseTrajectory(
                        [cur_pos, dest], cur_rot, target_rot, speed_mps=speed_mps, use_tail=False,
                    )
                self._active_exec = _ActiveExecution(
                    cmd=cmd,
                    started_ns=ts,
                    sim_start_s=self._sim_time_s,
                    phase="traj",
                    traj=traj,
                    phase_start_sim_s=self._sim_time_s,
                    phase_duration_s=traj.duration_s,
                    planned_end_pose=end_pose,
                    gripper_target_opening=target_opening,
                    post_traj_action="place_release" if do_release else None,
                )
                self._motion_mode = "moving"
                self._latest_state = self._build_robot_state_locked(ts)
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="accepted",
                    message="place_on executing",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )

            if cmd.name == "compliant_insert":
                speed_mps = float(np.clip(args.get("speed_mps", 0.06), 0.01, 0.10))
                if args.get("target_xyz") is not None:
                    dest = _clamp_libero_xyz(np.asarray(args["target_xyz"], dtype=np.float64))
                else:
                    dz = float(args.get("delta_z", -0.04))
                    dest = _clamp_libero_xyz(cur_pos + np.array([0.0, 0.0, dz], dtype=np.float64))
                force_limit_n = (
                    float(args["force_limit_n"])
                    if args.get("force_limit_n") is not None
                    else float(cmd.stop_on_force_n)
                )
                end_pose = _pose4x4_to_7d(_make_pose4x4(dest, target_rot))
                traj = _SmoothPoseTrajectory(
                    waypoints=[cur_pos, dest],
                    rot0=cur_rot,
                    rot1=target_rot,
                    v0=np.zeros(3, dtype=np.float64),
                    speed_mps=speed_mps,
                    use_tail=False,
                    standard_trapezoid=True,
                )
                self._active_exec = _ActiveExecution(
                    cmd=cmd,
                    started_ns=ts,
                    sim_start_s=self._sim_time_s,
                    phase="traj",
                    traj=traj,
                    phase_start_sim_s=self._sim_time_s,
                    phase_duration_s=traj.duration_s,
                    planned_end_pose=end_pose,
                    compliant_mode=True,
                    force_limit_n=force_limit_n,
                )
                self._motion_mode = "moving"
                self._latest_state = self._build_robot_state_locked(ts)
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="accepted",
                    message="compliant_insert executing",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )

            raise ValueError(f"Unhandled primitive {cmd.name!r}")

    def _should_blend_now_locked(self, active: _ActiveExecution, next_cmd: ActionCommand) -> bool:
        if active.cmd.tier != "T1_BLENDABLE" or active.phase != "traj" or active.traj is None:
            return False
        # Keep monitoring contact all the way to the surface before handing off.
        if active.guarded_descent:
            return False
        blend_zone = max(
            float(active.cmd.blend_radius_m),
            float(next_cmd.blend_radius_m),
            CORNER_BLEND_MIN_RADIUS_M,
        )
        cur_pos = self._tcp_pose_4x4[:3, 3]
        dist_to_target = float(np.linalg.norm(cur_pos - active.traj.end_xyz))
        rem_ms = max(
            0.0,
            (active.traj.duration_s - (self._sim_time_s - active.phase_start_sim_s)) * 1000.0,
        )
        return (dist_to_target <= blend_zone) or (rem_ms <= CORNER_BLEND_REM_MS)

    def _build_tier1_waypoints(
        self, name: str, cur_pos: np.ndarray, args: dict[str, Any]
    ) -> list[np.ndarray]:
        if name == "move_to":
            dest = _clamp_libero_xyz(np.asarray(args["target_xyz"], dtype=np.float64))
            return [cur_pos, dest]

        if name == "approach_object":
            tx, ty, tz = [float(v) for v in args["target_xyz"]]
            z_off = float(args.get("z_offset_m", args.get("clearance_m", 0.0)))
            dest = _clamp_libero_xyz(np.array([tx, ty, tz + z_off], dtype=np.float64))
            return [cur_pos, dest]

        if name == "lift":
            if args.get("target_z") is not None:
                tz = float(args["target_z"])
            else:
                tz = float(cur_pos[2]) + float(args.get("delta_z", 0.12))
            dest = _clamp_libero_xyz(np.array([cur_pos[0], cur_pos[1], tz], dtype=np.float64))
            return [cur_pos, dest]

        if name == "transport_to":
            dest = _clamp_libero_xyz(np.asarray(args["target_xyz"], dtype=np.float64))
            clearance_z = args.get("clearance_z")
            if clearance_z is not None:
                cz = float(np.clip(float(clearance_z), LIBERO_Z_LIMITS[0], LIBERO_Z_LIMITS[1]))
                if cz > max(float(cur_pos[2]), float(dest[2])) + 0.015:
                    wp1 = _clamp_libero_xyz(np.array([cur_pos[0], cur_pos[1], cz], dtype=np.float64))
                    wp2 = _clamp_libero_xyz(np.array([dest[0], dest[1], cz], dtype=np.float64))
                    return [cur_pos, wp1, wp2, dest]
            return [cur_pos, dest]

        raise ValueError(f"Unexpected Tier 1 primitive {name!r}")

    @staticmethod
    def _resolve_cmd_target_rot(args: Mapping[str, Any], cur_rot: np.ndarray) -> np.ndarray:
        """Resolve commanded tool orientation: explicit quat_xyzw > explicit yaw_rad > cur_rot."""
        q = args.get("quat_xyzw")
        if q is not None:
            q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
            if q_arr.size == 4 and np.all(np.isfinite(q_arr)):
                nrm = float(np.linalg.norm(q_arr))
                if nrm > 1e-6:
                    return Rotation.from_quat(q_arr / nrm).as_matrix()
        if args.get("yaw_rad") is not None:
            return _topdown_tool_rot(float(args["yaw_rad"]))
        return cur_rot.copy()

    def _launch_tier1_locked(
        self,
        cmd: ActionCommand,
        started_ns: int,
        *,
        was_blending: bool,
        blend_zone_m: Optional[float] = None,
    ) -> _ActiveExecution:
        cur_pos = self._tcp_pose_4x4[:3, 3].copy()
        cur_rot = self._tcp_pose_4x4[:3, :3].copy()
        cur_vel = np.asarray(self._eef_vel[:3], dtype=np.float64)
        args = cmd.args or {}
        target_rot = self._resolve_cmd_target_rot(args, cur_rot)
        speed_mps = float(args.get("speed_mps", DEFAULT_CRUISE_SPEED_MPS))
        waypoints = self._build_tier1_waypoints(cmd.name, cur_pos, args)
        eff_blend_r = float(cmd.blend_radius_m if blend_zone_m is None else blend_zone_m)
        traj = _SmoothPoseTrajectory(
            waypoints=waypoints,
            rot0=cur_rot,
            rot1=target_rot,
            v0=cur_vel if was_blending else np.zeros(3, dtype=np.float64),
            speed_mps=speed_mps,
            blend_radius_m=eff_blend_r,
            use_tail=True,
            standard_trapezoid=self._use_standard_trapezoid,
        )
        active = _ActiveExecution(
            cmd=cmd,
            started_ns=started_ns,
            sim_start_s=self._sim_time_s,
            phase="traj",
            traj=traj,
            phase_start_sim_s=self._sim_time_s,
            phase_duration_s=traj.duration_s,
            planned_end_pose=_pose4x4_to_7d(traj.end_pose_4x4),
        )
        self._active_exec = active
        self._motion_mode = "blending" if was_blending else "moving"
        return active

    def _abort_queued_blend_locked(self, reason: str) -> None:
        queued = self._queued_blend_cmd
        if queued is None:
            return
        self._queued_blend_cmd = None
        res = CommandResult(
            cmd_id=queued.cmd_id,
            epoch_id=queued.epoch_id,
            status="aborted",
            message=f"queued_blend_aborted:{reason}",
            actual_eef_pose=list(self._eef_pose),
            duration_ms=0.0,
            monotonic_ns=now_ns(),
        )
        self._cmd_results[queued.cmd_id] = res
        evt = self._cmd_events.get(queued.cmd_id)
        if evt is not None:
            evt.set()
        self._prune_cmd_history_locked()

    def _finish_active_cmd_locked(
        self,
        status: CommandStatus,
        message: str,
        *,
        finish_ns: Optional[int] = None,
        launch_queued: bool = True,
    ) -> None:
        active = self._active_exec
        if active is None:
            return
        self._active_exec = None
        if self._motion_mode in ("moving", "blending"):
            self._motion_mode = "idle"

        done_ns = now_ns() if finish_ns is None else int(finish_ns)
        dur_ms = (done_ns - active.started_ns) / 1_000_000.0
        res = CommandResult(
            cmd_id=active.cmd.cmd_id,
            epoch_id=active.cmd.epoch_id,
            status=status,
            message=message,
            actual_eef_pose=list(self._eef_pose),
            duration_ms=dur_ms,
            monotonic_ns=done_ns,
        )
        self._cmd_results[active.cmd.cmd_id] = res
        evt = self._cmd_events.get(active.cmd.cmd_id)
        if evt is not None:
            evt.set()
        self._prune_cmd_history_locked()

        if launch_queued and status == "completed" and self._queued_blend_cmd is not None:
            next_cmd = self._queued_blend_cmd
            self._queued_blend_cmd = None
            self._launch_tier1_locked(next_cmd, done_ns, was_blending=False)
            self._last_blend_handoff_gap_ms = 0.0

    def _store_immediate_result_locked(self, res: CommandResult) -> None:
        self._cmd_results[res.cmd_id] = res
        evt = threading.Event()
        evt.set()
        self._cmd_events[res.cmd_id] = evt
        self._prune_cmd_history_locked()

    def _prune_cmd_history_locked(self) -> None:
        """Keep ``_cmd_results`` and ``_cmd_events`` strictly bounded (<= 512 entries)."""
        if len(self._cmd_results) <= CMD_HISTORY_MAX_ENTRIES:
            return
        protected: set[str] = set()
        if self._active_exec is not None:
            protected.add(self._active_exec.cmd.cmd_id)
        if self._queued_blend_cmd is not None:
            protected.add(self._queued_blend_cmd.cmd_id)
        keys = list(self._cmd_results.keys())
        drop_count = len(keys) - CMD_HISTORY_KEEP_ENTRIES
        for k in keys[:drop_count]:
            if k in protected:
                continue
            self._cmd_results.pop(k, None)
            self._cmd_events.pop(k, None)

    def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult:
        """Block until a submitted command completes, blends away, or is aborted."""
        with self._lock:
            existing = self._cmd_results.get(cmd_id)
            if existing is not None:
                return existing
            evt = self._cmd_events.get(cmd_id)
            thread_err = self._thread_error

        if evt is None:
            st = self.get_state()
            return CommandResult(
                cmd_id=cmd_id,
                epoch_id=0,
                status="aborted",
                message=(
                    f"sim_thread_error: {thread_err}"
                    if thread_err is not None
                    else f"unknown cmd_id {cmd_id!r}"
                ),
                actual_eef_pose=st.eef_pose,
            )

        finished = evt.wait(timeout=max(0.0, float(timeout_s)))
        with self._lock:
            res = self._cmd_results.get(cmd_id)
            thread_err = self._thread_error
        if finished and res is not None:
            return res

        st = self.get_state()
        return CommandResult(
            cmd_id=cmd_id,
            epoch_id=st.in_flight_cmd.epoch_id if st.in_flight_cmd else 0,
            status="aborted",
            message=(
                f"sim_thread_error: {thread_err}"
                if thread_err is not None
                else f"wait_for_cmd timed out after {timeout_s:.2f}s"
            ),
            actual_eef_pose=st.eef_pose,
        )

    # ------------------------------------------------------------------
    # L1 / L2 / L3 Safety Flush Responses (Preempt <= 1 Step, Zero Cross-Thread Sim Calls!)
    # ------------------------------------------------------------------
    def soft_hold(self, reason: str = "", *, new_epoch: Optional[int] = None) -> RobotState:
        """L1 response: immediately abort active/queued motion and hold pose on next 20 Hz tick.

        Never downgrades an active L3 ``estop`` lock and never touches ``sim`` directly.
        """
        with self._lock:
            if new_epoch is not None:
                self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            if self._motion_mode == "estop":
                return self._build_robot_state_locked(now_ns())
            self._abort_queued_blend_locked(f"L1 soft_hold: {reason}")
            was_moving = self._active_exec is not None or self._eef_speed_mps > TIER2_BARRIER_MAX_SPEED_MPS
            if self._active_exec is not None:
                self._finish_active_cmd_locked(
                    "aborted", f"L1 soft_hold: {reason}", launch_queued=False
                )
            self._retract_traj = None
            self._retract_settle_steps = 0
            self._soft_hold_brake_steps = 2 if was_moving else 0
            cur_pos = self._tcp_pose_4x4[:3, 3].copy()
            cur_vel = np.asarray(self._eef_vel[:3], dtype=np.float64)
            # Small braking margin along current velocity for smooth deceleration.
            hold_pos = _clamp_libero_xyz(cur_pos + cur_vel * 0.025)
            self._hold_pose_4x4 = _make_pose4x4(hold_pos, self._tcp_pose_4x4[:3, :3].copy())
            self._preempt_clear_integral = True
            self._motion_mode = "soft_hold"
            self._latest_state = self._build_robot_state_locked(now_ns())
            return self._latest_state

    @staticmethod
    def _retract_force_vector(wrench: Optional[Sequence[float]]) -> Optional[np.ndarray]:
        """Measured reaction force ``[fx, fy, fz]`` if finite and ``>= RETRACT_MIN_WRENCH_N``."""
        if wrench is None:
            return None
        try:
            vals = [float(v) for v in list(wrench)[:3]]
        except (TypeError, ValueError):
            return None
        if len(vals) < 3:
            return None
        f = np.asarray(vals, dtype=np.float64)
        if not np.isfinite(f).all():
            return None
        if float(np.linalg.norm(f)) < RETRACT_MIN_WRENCH_N:
            return None
        return f

    def compute_retract_target(
        self,
        cur_pos: Sequence[float],
        distance_m: float,
        contact_wrench_6d: Optional[Sequence[float]] = None,
        fallback_wrench_6d: Optional[Sequence[float]] = None,
    ) -> tuple[np.ndarray, str]:
        """Wrench-normal directed retract target (pure; no sim access). Returns ``(xyz, mode)``.

        Moving *with* the reaction force on the hand pushes it straight away from the touched surface
        (wall in +x => ``fx < 0`` => retract -x; overhead cabinet => ``fz < 0`` => retract -z). Without a
        measurable force (``< 2 N``) the legacy ``[-0.3 d, 0, +d]`` back-and-up retreat is used.
        """
        dist = float(np.clip(distance_m, 0.01, 0.20))
        cur = np.asarray([float(v) for v in list(cur_pos)[:3]], dtype=np.float64)
        f = self._retract_force_vector(contact_wrench_6d)
        mode = "contact_wrench"
        if f is None:
            f = self._retract_force_vector(fallback_wrench_6d)
            mode = "measured_wrench"
        if f is not None:
            retreat = dist * f / float(np.linalg.norm(f))
        else:
            retreat = np.array([-0.3 * dist, 0.0, dist], dtype=np.float64)
            mode = "fallback_back_up"
        target = _clamp_libero_xyz(cur + retreat)
        target[2] = max(float(target[2]), RETRACT_MIN_Z)
        return target, mode

    def compliant_retract(
        self,
        distance_m: float = 0.05,
        reason: str = "",
        *,
        new_epoch: Optional[int] = None,
        contact_wrench_6d: Optional[list[float]] = None,
    ) -> RobotState:
        """L2 response: immediately abort motion and retract smoothly on the 20 Hz sim thread.

        The retreat follows the measured reaction force (``contact_wrench_6d`` from the flush event,
        else the latest tared ``wrench_6d``) so the hand leaves the touched surface along its normal,
        clamped inside the workspace and above the table (``z >= RETRACT_MIN_Z``). Never downgrades an
        active L3 ``estop`` lock and never touches ``sim`` from caller thread.
        """
        dist = float(np.clip(distance_m, 0.01, 0.20))
        with self._lock:
            if new_epoch is not None:
                self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            if self._motion_mode == "estop":
                return self._build_robot_state_locked(now_ns())
            self._abort_queued_blend_locked(f"L2 compliant_retract: {reason}")
            if self._active_exec is not None:
                self._finish_active_cmd_locked(
                    "aborted", f"L2 compliant_retract: {reason}", launch_queued=False
                )
            cur_pos = self._tcp_pose_4x4[:3, 3].copy()
            cur_rot = self._tcp_pose_4x4[:3, :3].copy()
            target_pos, retract_mode = self.compute_retract_target(
                cur_pos, dist, contact_wrench_6d, list(self._wrench_6d)
            )
            self._last_retract_info = {
                "mode": retract_mode,
                "start_xyz": [float(v) for v in cur_pos],
                "target_xyz": [float(v) for v in target_pos],
                "reason": str(reason),
            }
            self._retract_traj = _SmoothPoseTrajectory(
                waypoints=[cur_pos, target_pos],
                rot0=cur_rot,
                rot1=cur_rot,
                v0=np.zeros(3, dtype=np.float64),
                speed_mps=0.22,
                use_tail=False,
                standard_trapezoid=True,
            )
            self._retract_start_sim_s = self._sim_time_s
            self._retract_settle_steps = 0
            self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
            self._soft_hold_brake_steps = 0
            self._preempt_clear_integral = True
            self._motion_mode = "compliant_retract"
            self._latest_state = self._build_robot_state_locked(now_ns())
            return self._latest_state

    def hard_estop(self, reason: str = "", *, new_epoch: Optional[int] = None) -> RobotState:
        """L3 response: immediate non-downgradable brake lock until ``clear_estop()`` or ``reset()``."""
        with self._lock:
            if new_epoch is not None:
                self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            self._abort_queued_blend_locked(f"L3 hard_estop: {reason}")
            if self._active_exec is not None:
                self._finish_active_cmd_locked(
                    "aborted", f"L3 hard_estop: {reason}", launch_queued=False
                )
            self._retract_traj = None
            self._retract_settle_steps = 0
            self._soft_hold_brake_steps = 0
            self._hold_pose_4x4 = self._tcp_pose_4x4.copy()
            self._eef_vel = [0.0] * 6
            self._eef_speed_mps = 0.0
            self._preempt_clear_integral = True
            self._motion_mode = "estop"
            self._latest_state = self._build_robot_state_locked(now_ns())
            return self._latest_state

    def clear_estop(self) -> RobotState:
        """Release L3 ``estop`` lock back to ``idle`` without resetting the environment."""
        with self._lock:
            if self._motion_mode == "estop":
                self._motion_mode = "idle"
            self._latest_state = self._build_robot_state_locked(now_ns())
            return self._latest_state

    def inject_force_spike(self, wrench_6d: Sequence[float], duration_ms: float = 400.0) -> None:
        """Inject an external 6D wrench spike into the adapter's wrench readout (for testing)."""
        if len(wrench_6d) != 6:
            raise ValueError(f"wrench_6d must have length 6, got {len(wrench_6d)}")
        ts = now_ns()
        with self._lock:
            self._injected_wrench_6d = np.array([float(v) for v in wrench_6d], dtype=np.float64)
            self._injected_wrench_until_ns = ts + int(max(0.0, float(duration_ms)) * 1_000_000)
            self._wrench_6d = [
                float(self._wrench_6d[i] + self._injected_wrench_6d[i]) for i in range(6)
            ]
            self._latest_state = self._build_robot_state_locked(ts)

    def inject_object_teleport(
        self,
        label_or_body: str,
        dxyz_m: Sequence[float],
        *,
        near_xyz_m: Optional[Sequence[float]] = None,
    ) -> bool:
        """Displace a free body by an arm-frame offset in metres.

        When multiple free bodies match ``label_or_body`` (e.g. duplicate bowls),
        pass ``near_xyz_m`` (arm-frame metres) to disambiguate the intended body.
        """
        if not label_or_body.strip():
            return False
        near = None
        if near_xyz_m is not None:
            near = np.array(near_xyz_m, dtype=np.float64)
            if near.shape != (3,) or not np.isfinite(near).all():
                raise ValueError("near_xyz_m must contain three finite coordinates")
        return self._request_object_injection(label_or_body, dxyz_m, near_xyz=near)

    def inject_object_drop(self, dxyz_m: Sequence[float] = (0.0, 0.0, -0.04)) -> bool:
        """Release the grasped free body and displace it, without stepping physics."""
        return self._request_object_injection(None, dxyz_m)

    def _request_object_injection(
        self,
        label: Optional[str],
        dxyz_m: Sequence[float],
        *,
        near_xyz: Optional[np.ndarray] = None,
    ) -> bool:
        delta = np.array(dxyz_m, dtype=np.float64)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("dxyz_m must contain three finite displacements")
        if threading.current_thread() is self._thread:
            return self._inject_object_on_sim_thread(label, delta, near_xyz)
        future: Future[bool] = Future()
        with self._reset_req_lock:
            if not self.is_running or self._stop_event.is_set():
                return False
            self._pending_injections.append((label, delta, near_xyz, future))
        self._wake_event.set()
        try:
            return future.result(timeout=5.0)
        except CancelledError:
            return False
        except TimeoutError:
            future.cancel()  # A queued fault must not fire later in the episode.
            raise

    def _inject_object_on_sim_thread(
        self,
        label: Optional[str],
        delta: np.ndarray,
        near_xyz: Optional[np.ndarray] = None,
    ) -> bool:
        sim = self._sim
        if sim is None or (label is None and not self._is_holding):
            return False
        # LiberoSim exposes raw MuJoCo arrays, while forward() belongs to robosuite.
        backend = getattr(getattr(sim, "rs", None), "sim", None)
        if backend is None:
            backend = getattr(getattr(sim, "env", None), "sim", sim)
        model = getattr(sim, "model", None) or getattr(backend, "model", None)
        data = getattr(sim, "data", None) or getattr(backend, "data", None)
        forward = getattr(backend, "forward", None)
        if model is None or data is None or not callable(forward):
            return False

        def body_name(bid: int) -> str:
            if hasattr(model, "body"):
                return model.body(bid).name or ""
            return model.body_id2name(bid) or ""

        # mjJNT_FREE is 0. Never write a robot, articulated fixture or fixed body's pose.
        free = {int(model.jnt_bodyid[j]): j for j, kind in enumerate(model.jnt_type)
                if int(kind) == 0 and not body_name(int(model.jnt_bodyid[j])).startswith(
                    ("robot0_", "gripper0_", "mount0_"))}
        if not free:
            return False
        to_arm = np.asarray(getattr(sim, "to_start", np.eye(4)))
        if label is not None:
            key = "_".join(label.lower().split())
            names = {bid: body_name(bid).lower() for bid in free}
            matches = [bid for bid, name in names.items() if name == key]
            if not matches:
                matches = [bid for bid, name in names.items() if f"_{key}_" in f"_{name}_"]
            if len(matches) == 1:
                bid = matches[0]
            elif len(matches) > 1 and near_xyz is not None:
                def _near_dist(body: int) -> float:
                    q = int(model.jnt_qposadr[free[body]])
                    xyz = to_arm[:3, :3] @ data.qpos[q:q + 3] + to_arm[:3, 3]
                    return math.dist(xyz, near_xyz)

                bid = min(matches, key=_near_dist)
                if _near_dist(bid) > 0.15:
                    return False
            else:
                return False
        else:
            # LIBERO grasps are contact-based. Prefer finger contacts over a nearby
            # support object whose centre happens to be closer to the TCP.
            touched = set()
            for contact in getattr(data, "contact", ()):
                a, b = (int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
                for hand, obj in ((a, b), (b, a)):
                    if body_name(hand).startswith("gripper0_"):
                        touched.add(int(model.body_rootid[obj]))
            candidates = touched.intersection(free) or free

            def distance(body: int) -> float:
                q = int(model.jnt_qposadr[free[body]])
                xyz = to_arm[:3, :3] @ data.qpos[q:q + 3] + to_arm[:3, 3]
                return math.dist(xyz, self._eef_pose[:3])

            bid = min(candidates, key=distance)
            if bid not in touched and distance(bid) > 0.15:
                return False
            if hasattr(self._robot, "set_grip"):
                self._robot.set_grip(1.0)
            # Paused evaluation won't advance the gripper until the next motion.
            if hasattr(sim, "finger_qpos") and getattr(sim, "embodiment", None) != "droid":
                data.qpos[sim.finger_qpos] = (0.04, -0.04)
                data.qvel[sim.finger_dof] = 0.0

        joint = free[bid]
        q = int(model.jnt_qposadr[joint])
        v = int(model.jnt_dofadr[joint])
        data.qpos[q:q + 3] += to_arm[:3, :3].T @ delta
        data.qvel[v:v + 6] = 0.0
        forward()
        if label is None:
            with self._lock:
                self._is_holding = False
                self._target_grip_opening = 1.0
                self._gripper_width = MAX_PANDA_GRIPPER_WIDTH
                self._latest_state = self._build_robot_state_locked(now_ns())
        if self._enable_rendering:
            self._capture_observations_on_sim_thread()
        return True

    # ------------------------------------------------------------------
    # Goal Evaluation (Runner / Verifier ONLY)
    # ------------------------------------------------------------------
    def check_goal(self) -> tuple[bool, dict[str, Any]]:
        """Evaluate LIBERO episode success via cached sim-thread result (or direct check if stopped)."""
        if self._sim is None:
            return False, {"backend": "libero_detached", "success": False}
        if self.is_running:
            with self._lock:
                ok = bool(self._goal_success)
                steps = int(self._sim_step_count)
                over = bool(self._sim_over)
            return ok, {"backend": "libero", "success": ok, "steps": steps, "over": over}
        ok, over = self._eval_goal_on_sim_thread()
        with self._lock:
            self._goal_success = ok
            self._sim_over = over
            steps = int(self._sim_step_count)
        return ok, {"backend": "libero", "success": ok, "steps": steps, "over": over}

    # Context-manager convenience so tests & runners never leak background threads.
    def __enter__(self) -> "LiberoRuaHarnessAdapter":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
