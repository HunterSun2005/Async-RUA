"""Real-time 250 Hz wall-clock MuJoCo Hardware Abstraction Layer (RobotHAL).

Key properties:
- Runs physics continuously at 250 Hz (``dt = 0.004 s``) on an independent
  background thread paced by ``time.monotonic_ns()``. Simulation NEVER freezes
  while an LLM policy is thinking.
- Renders real EGL offscreen RGB-D frames for ``agentview`` (320x240) and
  ``wrist`` (160x120) at ~25 Hz on the same background thread to keep the EGL
  OpenGL context strictly thread-affine and leak-free.
- ``get_rgbd_frames()`` returns ONLY rendered RGB, metric float32 depth, JPEG
  bytes, ``CameraCalibration``, and ``monotonic_ns`` — NEVER ground-truth poses.
- Smooth velocity-profiled motion execution (cruise ~0.22 m/s, smooth landing
  deceleration tail keeping ``eef_speed_mps < 0.08`` during the final ~300 ms
  for Milestone 2 lookahead), Tier 1 C1 velocity blending, Tier 2 execution
  barrier operations, L1/L2/L3 safety stops, and fault injection hooks.
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import mujoco
import numpy as np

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
from async_rua.sim_wallclock.tasks import TABLE_RGBA, get_task_by_id

# Workspace clamps (metres) for the Cartesian EEF slide joints.
EEF_X_LIMITS: tuple[float, float] = (0.16, 0.76)
EEF_Y_LIMITS: tuple[float, float] = (-0.40, 0.40)
EEF_Z_LIMITS: tuple[float, float] = (0.012, 0.46)
DEFAULT_HOME_XYZ: tuple[float, float, float] = (0.35, 0.0, 0.28)
DEFAULT_HOME_YAW: float = 0.0
MAX_GRIPPER_WIDTH: float = 0.08

# Camera specs
AGENTVIEW_SPEC = {"name": "agentview", "width": 320, "height": 240, "fovy": 45.0}
WRIST_SPEC = {"name": "wrist", "width": 160, "height": 120, "fovy": 55.0}

# Control loop constants
PHYSICS_HZ: int = 250
PHYSICS_DT: float = 1.0 / PHYSICS_HZ  # 0.004 s
PHYSICS_STEP_NS: int = int(round(PHYSICS_DT * 1_000_000_000))  # 4_000_000 ns
DEFAULT_RENDER_EVERY_N_STEPS: int = 10  # 25 Hz RGB-D rendering
DEFAULT_CRUISE_SPEED_MPS: float = 0.22
CORNER_BLEND_MIN_RADIUS_M: float = 0.03
CORNER_BLEND_REM_MS: float = 280.0
GRIPPER_CLOSE_DURATION_S: float = 0.36
GRIPPER_OPEN_DURATION_S: float = 0.24
GRIPPER_SETTLE_DURATION_S: float = 0.12
CMD_HISTORY_MAX_ENTRIES: int = 512
CMD_HISTORY_KEEP_ENTRIES: int = 256


def _yaw_to_downward_quat_xyzw(yaw_rad: float) -> list[float]:
    """Convert gripper yaw around world +z to a downward-facing unit quaternion (qx, qy, qz, qw).

    At yaw=0 this equals [1, 0, 0, 0] (180 deg about X: tool pointing along -z).
    """
    half = 0.5 * float(yaw_rad)
    return [math.cos(half), math.sin(half), 0.0, 0.0]


def _clamp_xyz(xyz: np.ndarray) -> np.ndarray:
    return np.array(
        [
            float(np.clip(xyz[0], EEF_X_LIMITS[0], EEF_X_LIMITS[1])),
            float(np.clip(xyz[1], EEF_Y_LIMITS[0], EEF_Y_LIMITS[1])),
            float(np.clip(xyz[2], EEF_Z_LIMITS[0], EEF_Z_LIMITS[1])),
        ],
        dtype=np.float64,
    )


def _compute_lookat_xyaxes(
    cam_pos: tuple[float, float, float],
    target_pos: tuple[float, float, float],
    up_hint: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> str:
    """Compute MuJoCo camera ``xyaxes`` string looking from cam_pos to target_pos."""
    f = np.asarray(target_pos, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    f /= np.linalg.norm(f)
    up = np.asarray(up_hint, dtype=np.float64)
    x_axis = np.cross(f, up)
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 1e-6:
        x_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        x_axis /= x_norm
    y_axis = np.cross(x_axis, f)
    y_axis /= np.linalg.norm(y_axis)
    return (
        f"{x_axis[0]:.6f} {x_axis[1]:.6f} {x_axis[2]:.6f} "
        f"{y_axis[0]:.6f} {y_axis[1]:.6f} {y_axis[2]:.6f}"
    )


def _build_mjcf_xml(task_spec: TaskSpec) -> str:
    """Dynamically construct a clean MuJoCo MJCF XML string for ``task_spec``."""
    agent_xyaxes = _compute_lookat_xyaxes((0.90, 0.0, 0.72), (0.45, 0.0, 0.03))
    table_rgba = " ".join(f"{v:.3f}" for v in TABLE_RGBA)

    obj_bodies: list[str] = []
    weld_lines: list[str] = []

    for obj in task_spec.objects:
        name = str(obj["name"])
        kind = str(obj.get("kind", "movable"))
        shape = str(obj.get("shape", "box"))
        pos = obj["pos"]
        rgba = obj["rgba"]
        pos_str = f"{float(pos[0]):.5f} {float(pos[1]):.5f} {float(pos[2]):.5f}"
        rgba_str = " ".join(f"{float(v):.3f}" for v in rgba)
        is_movable = kind == "movable" and not bool(obj.get("static", False))

        if shape == "cylinder":
            radius = float(obj["radius"])
            half_h = float(obj["half_height"])
            geom_size = f"{radius:.5f} {half_h:.5f}"
            geom_type = "cylinder"
        else:
            sx, sy, sz = obj["size_xyz"]
            geom_size = f"{float(sx) * 0.5:.5f} {float(sy) * 0.5:.5f} {float(sz) * 0.5:.5f}"
            geom_type = "box"

        if is_movable:
            mass = float(obj.get("mass", 0.15 if shape == "cylinder" else 0.12))
            fric = obj.get(
                "friction",
                [1.2, 0.02, 0.01] if shape == "cylinder" else [0.95, 0.01, 0.004],
            )
            fric_str = " ".join(f"{float(v):.4f}" for v in fric)
            inertial_xml = ""
            if shape == "cylinder":
                # Slightly bottom-weighted inertia keeps standing cylinders stable under small nudges.
                inertial_xml = (
                    f'\n      <inertial pos="0 0 -0.004" mass="{mass:.4f}" '
                    f'diaginertia="0.00012 0.00012 0.00008"/>'
                )
                geom_mass_attr = ""
            else:
                geom_mass_attr = f'mass="{mass:.4f}" '
            obj_bodies.append(
                f"""    <body name="{name}" pos="{pos_str}">
      <freejoint name="{name}_free"/>{inertial_xml}
      <geom name="{name}_geom" type="{geom_type}" size="{geom_size}" rgba="{rgba_str}"
            {geom_mass_attr}friction="{fric_str}" condim="6"
            solref="0.015 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1"/>
    </body>"""
            )
            weld_lines.append(
                f'    <weld name="grasp_weld_{name}" body1="eef_base" body2="{name}" '
                f'active="false" solref="0.012 1" solimp="0.95 0.99 0.001"/>'
            )
        else:
            # Static zone pad or obstacle wall
            obj_bodies.append(
                f"""    <body name="{name}" pos="{pos_str}">
      <geom name="{name}_geom" type="{geom_type}" size="{geom_size}" rgba="{rgba_str}"
            friction="1.0 0.02 0.01" condim="6"
            solref="0.015 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1"/>
    </body>"""
            )

    objects_xml = "\n".join(obj_bodies)
    welds_xml = "\n".join(weld_lines)

    return f"""<mujoco model="async_rua_{task_spec.task_id}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{PHYSICS_DT:.6f}" integrator="implicitfast" gravity="0 0 -9.81"
          cone="elliptic" impratio="5"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.26 0.26 0.26" diffuse="0.20 0.20 0.20" specular="0.04 0.04 0.04"/>
  </visual>
  <asset>
    <material name="table_mat" rgba="{table_rgba}" specular="0.05" shininess="0.12"/>
    <material name="floor_mat" rgba="0.30 0.32 0.35 1" specular="0.05" shininess="0.1"/>
    <material name="eef_dark" rgba="0.22 0.24 0.28 1" specular="0.15" shininess="0.25"/>
    <material name="eef_metal" rgba="0.52 0.54 0.58 1" specular="0.2" shininess="0.3"/>
    <material name="finger_pad" rgba="0.14 0.15 0.18 1" specular="0.08" shininess="0.1"/>
  </asset>
  <worldbody>
    <light name="top_light" pos="0.45 0.0 1.45" dir="0 0 -1" diffuse="0.38 0.38 0.38"
           specular="0.04 0.04 0.04" castshadow="false"/>
    <light name="fill_light" pos="1.1 0.35 0.95" dir="-0.55 -0.25 -0.8" diffuse="0.16 0.16 0.16"
           specular="0.02 0.02 0.02" castshadow="false"/>

    <!-- Background floor far below table -->
    <geom name="bg_floor" type="plane" pos="0.45 0 -0.45" size="2.0 2.0 0.05"
          material="floor_mat" contype="0" conaffinity="0"/>

    <!-- Neutral light-gray tabletop resting with top face at z = 0.0 -->
    <geom name="table_top" type="box" pos="0.45 0.0 -0.025" size="0.55 0.55 0.025"
          material="table_mat" friction="1.0 0.02 0.01" condim="6"
          solref="0.015 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1"/>

    <!-- Fixed overhead/angled agentview camera -->
    <camera name="agentview" pos="0.90 0.0 0.72" xyaxes="{agent_xyaxes}" fovy="45"/>

    <!-- 3-axis Cartesian + yaw EEF + parallel 2-finger gripper assembly -->
    <body name="eef_base" pos="0 0 0" gravcomp="1">
      <joint name="eef_x" type="slide" axis="1 0 0" range="0.12 0.80" damping="22.0"/>
      <joint name="eef_y" type="slide" axis="0 1 0" range="-0.45 0.45" damping="22.0"/>
      <joint name="eef_z" type="slide" axis="0 0 1" range="0.006 0.50" damping="24.0"/>
      <joint name="eef_yaw" type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="2.5"/>
      <inertial pos="0 0 0.08" mass="0.80" diaginertia="0.004 0.004 0.004"/>

      <!-- TCP & 6D force/torque site -->
      <site name="eef_tcp" pos="0 0 0" size="0.004" rgba="0.2 0.2 0.2 0"/>
      <site name="eef_ft" pos="0 0 0.075" size="0.005" rgba="0.2 0.2 0.2 0"/>

      <!-- Wrist-mounted RGB-D camera looking down along -z -->
      <camera name="wrist" pos="0.036 0.0 0.086" xyaxes="0 1 0 -1 0 0" fovy="55"/>

      <!-- Compact sleek wrist stalk & palm (low saturation neutral gray) -->
      <geom name="eef_stalk" type="cylinder" pos="0 0 0.145" size="0.016 0.045"
            material="eef_metal" contype="0" conaffinity="0"/>
      <geom name="eef_palm" type="box" pos="0 0 0.082" size="0.022 0.048 0.015"
            material="eef_dark" contype="1" conaffinity="1"/>

      <!-- Left parallel finger (+y) -->
      <body name="finger_left" pos="0 0 0" gravcomp="1">
        <joint name="finger_left_joint" type="slide" axis="0 1 0" range="0.0 0.042" damping="4.0"/>
        <inertial pos="0 0.008 0.030" mass="0.06" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="finger_left_geom" type="box" pos="0 0.007 0.030" size="0.010 0.007 0.036"
              material="finger_pad" friction="1.1 0.01 0.002" condim="4"
              solref="0.015 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1"/>
      </body>

      <!-- Right parallel finger (-y) -->
      <body name="finger_right" pos="0 0 0" gravcomp="1">
        <joint name="finger_right_joint" type="slide" axis="0 -1 0" range="0.0 0.042" damping="4.0"/>
        <inertial pos="0 -0.008 0.030" mass="0.06" diaginertia="0.0002 0.0002 0.0002"/>
        <geom name="finger_right_geom" type="box" pos="0 -0.007 0.030" size="0.010 0.007 0.036"
              material="finger_pad" friction="1.1 0.01 0.002" condim="4"
              solref="0.015 1" solimp="0.95 0.99 0.001" contype="1" conaffinity="1"/>
      </body>
    </body>

    <!-- Task objects, zones, and obstacles -->
{objects_xml}
  </worldbody>

  <equality>
{welds_xml}
  </equality>

  <actuator>
    <position name="act_x" joint="eef_x" kp="2200" kv="92" forcerange="-90 90"/>
    <position name="act_y" joint="eef_y" kp="2200" kv="92" forcerange="-90 90"/>
    <position name="act_z" joint="eef_z" kp="2400" kv="96" forcerange="-90 90"/>
    <position name="act_yaw" joint="eef_yaw" kp="220" kv="18" forcerange="-20 20"/>
    <position name="act_finger_left" joint="finger_left_joint" kp="220" kv="14" forcerange="-15 15"/>
    <position name="act_finger_right" joint="finger_right_joint" kp="220" kv="14" forcerange="-15 15"/>
  </actuator>

  <sensor>
    <force name="eef_force" site="eef_ft"/>
    <torque name="eef_torque" site="eef_ft"/>
  </sensor>
</mujoco>
"""


def _build_rounded_path(waypoints: list[np.ndarray], samples_per_corner: int = 12) -> tuple[np.ndarray, np.ndarray, float]:
    """Build a C1-smooth arc-length sampled polyline from 2+ 3D waypoints."""
    if len(waypoints) < 2:
        pts = np.asarray(waypoints, dtype=np.float64).reshape(-1, 3)
        return pts, np.zeros(len(pts), dtype=np.float64), 0.0

    # Deduplicate near-identical consecutive waypoints.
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
        L = float(np.linalg.norm(pts[1] - pts[0]))
        return pts, np.array([0.0, L], dtype=np.float64), L

    # Round interior corners with quadratic Bezier arcs so transport arcs stay C1-smooth.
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


class _SmoothTrajectory:
    """Closed-form C1-continuous 3D trajectory with landing decel tail & Hermite blending.

    - Cruise speed ~``speed_mps`` (default 0.22 m/s).
    - Quadratic ease-out deceleration tail over final ``t_tail`` (~0.54 s) keeps
      ``eef_speed_mps < 0.08`` throughout the final ~300 ms before arrival.
    - When initialized with non-zero ``v0`` (Tier 1 blending), preserves exact
      initial 3D velocity vector via a decaying Hermite residual over ``t_blend``.
    """

    def __init__(
        self,
        waypoints: list[np.ndarray],
        yaw0: float,
        yaw1: float,
        *,
        v0: Optional[np.ndarray] = None,
        speed_mps: float = DEFAULT_CRUISE_SPEED_MPS,
        blend_radius_m: float = 0.0,
        use_tail: bool = True,
        standard_trapezoid: bool = False,
    ) -> None:
        self.pts, self.cum_s, self.total_len = _build_rounded_path(waypoints)
        self.yaw0 = float(yaw0)
        self.yaw1 = float(yaw1)
        self.speed_mps = float(np.clip(speed_mps, 0.02, 0.50))
        self.v0 = np.zeros(3, dtype=np.float64) if v0 is None else np.asarray(v0, dtype=np.float64).copy()
        self.standard_trapezoid = bool(standard_trapezoid)

        # Initial unit tangent direction along the nominal path.
        if self.total_len > 1e-6:
            d0 = self.pts[1] - self.pts[0]
            d0_norm = float(np.linalg.norm(d0))
            self._dir0 = d0 / max(d0_norm, 1e-9)
        else:
            self._dir0 = np.zeros(3, dtype=np.float64)

        # Projection of current velocity along new path for seamless forward blends.
        v_proj = float(np.clip(np.dot(self.v0, self._dir0), 0.0, self.speed_mps))
        if self.total_len < 0.03:
            v_proj = 0.0
        self.v_start = v_proj

        # Velocity profile phase durations:
        # - Lookahead mode (standard_trapezoid=False, use_tail=True): nom_tail=0.62s
        #   quadratic ease-out (tail integral = 1/3 * v_peak * t_tail) keeps
        #   eef_speed_mps < 0.08 m/s throughout the final ~350 ms lookahead window.
        # - Fair-Sync standard trapezoid mode (standard_trapezoid=True): crisp symmetric
        #   trapezoid decel (nom_tail=0.25s, avg a_decel ~0.9 m/s^2, tail integral =
        #   0.5 * v_peak * t_tail) with NO artificial lookahead landing tail.
        nom_acc = 0.16
        if self.standard_trapezoid:
            nom_tail = 0.25 if use_tail else 0.18
            tail_coeff = 0.5
        else:
            nom_tail = 0.62 if use_tail else 0.20
            tail_coeff = 1.0 / 3.0
        self._tail_coeff = tail_coeff

        l_min = 0.5 * (self.v_start + self.speed_mps) * nom_acc + tail_coeff * self.speed_mps * nom_tail

        yaw_diff = abs(((self.yaw1 - self.yaw0 + math.pi) % (2.0 * math.pi)) - math.pi)
        min_yaw_t = yaw_diff / 1.5  # rad/s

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
            self.t_acc = max(0.06, nom_acc * scale)
            min_tail_s = 0.12 if (self.standard_trapezoid or not use_tail) else 0.24
            self.t_tail = max(min_tail_s, nom_tail * scale)
            self.t_cruise = 0.0
            denom = 0.5 * self.t_acc + tail_coeff * self.t_tail
            # Adjust v_start if path is too short to decelerate from v_start cleanly.
            max_v_start = max(0.0, (self.total_len - 0.001) / max(0.5 * self.t_acc, 1e-6))
            self.v_start = min(self.v_start, max_v_start, self.speed_mps)
            self.v_peak = max(
                0.0,
                (self.total_len - 0.5 * self.v_start * self.t_acc) / max(denom, 1e-6),
            )
            self.v_peak = min(self.v_peak, self.speed_mps)
            covered = 0.5 * (self.v_start + self.v_peak) * self.t_acc + tail_coeff * self.v_peak * self.t_tail
            if covered > 1e-7:
                ratio = self.total_len / covered
                self.v_start *= ratio
                self.v_peak *= ratio
            self.lin_duration_s = self.t_acc + self.t_tail

        # Total trajectory duration accommodates yaw rotation WITHOUT mutating t_tail
        # (fixes yaw-dominated backward jump bug: linear s(t) stays clamped cleanly at
        # total_len for t in [lin_duration_s, duration_s] while yaw completes smoothly).
        self.duration_s = max(self.lin_duration_s, min_yaw_t, 0.06)

        # Orthogonal / initial velocity mismatch for C1 Hermite blending.
        self._v_mismatch = self.v0 - self.v_start * self._dir0
        v_mis_norm = float(np.linalg.norm(self._v_mismatch))
        if v_mis_norm > 1e-3 and self.duration_s > 0.12:
            desired_blend = 0.18 + min(0.10, float(blend_radius_m) * 2.5)
            self.t_blend = min(desired_blend, 0.55 * self.duration_s)
            self.is_blended = True
        else:
            self.t_blend = 0.0
            self.is_blended = float(np.linalg.norm(self.v0)) > 0.015

    @property
    def end_xyz(self) -> np.ndarray:
        return self.pts[-1].copy()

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
            # Symmetric raised-cosine trapezoid decel: v(u) = 0.5 * v_peak * (1 - cos(pi * u / t_tail))
            phase = math.pi * u / self.t_tail
            rem_s = 0.5 * self.v_peak * (u - (self.t_tail / math.pi) * math.sin(phase))
            s = self.total_len - rem_s
            ds = 0.5 * self.v_peak * (1.0 - math.cos(phase))
            return float(np.clip(s, 0.0, self.total_len)), max(0.0, ds)

        # Quadratic ease-out tail: v(u) = v_peak * (u / t_tail)^2 where u = lin_duration_s - t.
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

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Return ``(pos_xyz, vel_xyz, yaw_rad)`` at elapsed time ``t`` seconds."""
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

        # Smooth cosine yaw interpolation.
        u_yaw = t_clamped / max(self.duration_s, 1e-6)
        alpha_yaw = 0.5 * (1.0 - math.cos(math.pi * u_yaw))
        dyaw = ((self.yaw1 - self.yaw0 + math.pi) % (2.0 * math.pi)) - math.pi
        yaw = self.yaw0 + alpha_yaw * dyaw
        return _clamp_xyz(pos), vel, yaw


@dataclass
class _ActiveExecution:
    """Internal state for a currently executing primitive inside the 250 Hz loop."""

    cmd: ActionCommand
    started_ns: int
    sim_start_s: float
    phase: str  # "traj", "gripper_close", "gripper_open", "settle", "wait", "compliant"
    traj: Optional[_SmoothTrajectory] = None
    phase_start_sim_s: float = 0.0
    phase_duration_s: float = 0.0
    planned_end_pose: list[float] = field(default_factory=list)
    gripper_start_w: float = MAX_GRIPPER_WIDTH
    gripper_target_w: float = MAX_GRIPPER_WIDTH
    post_traj_action: Optional[str] = None  # "grasp_close" | "place_release" | None
    target_object_hint: str = ""
    compliant_mode: bool = False
    force_limit_n: float = 5.0
    retract_internal: bool = False


class MuJoCoWallClockHAL:
    """Real-time 250 Hz MuJoCo simulator implementing the ``RobotHAL`` Protocol."""

    def __init__(
        self,
        task_spec: Optional[TaskSpec] = None,
        *,
        task_id: str = "pick_red_cube_to_blue_zone",
        render_every_n_steps: int = DEFAULT_RENDER_EVERY_N_STEPS,
        jpeg_quality: int = 85,
        sync_step_wait_mode: bool = False,
        enable_rendering: bool = True,
        use_standard_trapezoid: bool = False,
    ) -> None:
        if "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "egl"

        self._task_spec: TaskSpec = (
            task_spec if task_spec is not None else get_task_by_id(task_id)
        )
        self._render_every_n_steps = max(1, int(render_every_n_steps))
        self._jpeg_quality = int(np.clip(jpeg_quality, 30, 98))
        self.sync_step_wait_mode: bool = bool(sync_step_wait_mode)
        self._enable_rendering = bool(enable_rendering)
        self._use_standard_trapezoid: bool = bool(use_standard_trapezoid)

        # Locks & thread lifecycle
        self._lock = threading.RLock()
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._started_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._startup_error: Optional[BaseException] = None

        # Pending reset request handoff (to keep EGL renderer lifecycle on the bg thread)
        self._reset_req_lock = threading.Lock()
        self._pending_reset_spec: Optional[TaskSpec] = None
        self._pending_reset_requested: bool = False
        self._pending_reset_done: Optional[threading.Event] = None

        # MuJoCo state & index caches
        self._model: mujoco.MjModel
        self._data: mujoco.MjData
        self._build_model_and_data(self._task_spec)

        # Controller state
        self._sim_step_count: int = 0
        self._motion_mode: MotionMode = "idle"
        self._min_epoch_id: int = 1
        self._hold_xyz: np.ndarray = np.array(DEFAULT_HOME_XYZ, dtype=np.float64)
        self._hold_yaw: float = DEFAULT_HOME_YAW
        self._target_gripper_width: float = MAX_GRIPPER_WIDTH
        self._held_object_name: Optional[str] = None
        self._active_exec: Optional[_ActiveExecution] = None
        self._queued_blend_cmd: Optional[ActionCommand] = None
        self._last_blend_handoff_gap_ms: Optional[float] = None
        self._retract_traj: Optional[_SmoothTrajectory] = None
        self._retract_start_sim_s: float = 0.0

        # Command completion tracking
        self._cmd_events: dict[str, threading.Event] = {}
        self._cmd_results: dict[str, CommandResult] = {}

        # Fault injection state
        self._injected_wrench_6d: np.ndarray = np.zeros(6, dtype=np.float64)
        self._injected_wrench_until_ns: int = 0
        self._cam_occlusion_until_ns: dict[str, int] = {"agentview": 0, "wrist": 0}

        # Cached latest state & frames
        self._latest_state: RobotState = self._sample_robot_state_locked(now_ns())
        self._latest_frames: dict[str, RGBDFrame] = {}
        self._frame_seq: int = 0

    # ------------------------------------------------------------------
    # Properties & Introspection
    # ------------------------------------------------------------------
    @property
    def sim_step_count(self) -> int:
        with self._lock:
            return self._sim_step_count

    @property
    def sim_time_s(self) -> float:
        with self._lock:
            return float(self._data.time)

    @property
    def task_spec(self) -> TaskSpec:
        return self._task_spec

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def min_epoch_id(self) -> int:
        with self._lock:
            return self._min_epoch_id

    @property
    def use_standard_trapezoid(self) -> bool:
        with self._lock:
            return self._use_standard_trapezoid

    def bump_min_epoch(self, new_epoch: int) -> int:
        """Atomically advance the HAL minimum accepted epoch_id (closes TOCTOU races)."""
        with self._lock:
            self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            return self._min_epoch_id

    def reset_min_epoch(self, epoch: int = 1) -> None:
        """Reset the HAL minimum accepted epoch_id (typically on episode reset)."""
        with self._lock:
            self._min_epoch_id = max(1, int(epoch))

    # ------------------------------------------------------------------
    # Model Construction & Reset Helpers
    # ------------------------------------------------------------------
    def _build_model_and_data(self, spec: TaskSpec) -> None:
        self._task_spec = spec
        xml = _build_mjcf_xml(spec)
        self._model = mujoco.MjModel.from_xml_string(xml)
        self._data = mujoco.MjData(self._model)

        # Resolve joint/actuator/body/camera/equality IDs once.
        m = self._model
        self._j_x = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "eef_x")
        self._j_y = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "eef_y")
        self._j_z = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "eef_z")
        self._j_yaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "eef_yaw")
        self._j_fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "finger_left_joint")
        self._j_fr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "finger_right_joint")

        self._qpos_x = int(m.jnt_qposadr[self._j_x])
        self._qpos_y = int(m.jnt_qposadr[self._j_y])
        self._qpos_z = int(m.jnt_qposadr[self._j_z])
        self._qpos_yaw = int(m.jnt_qposadr[self._j_yaw])
        self._qpos_fl = int(m.jnt_qposadr[self._j_fl])
        self._qpos_fr = int(m.jnt_qposadr[self._j_fr])

        self._qvel_x = int(m.jnt_dofadr[self._j_x])
        self._qvel_y = int(m.jnt_dofadr[self._j_y])
        self._qvel_z = int(m.jnt_dofadr[self._j_z])
        self._qvel_yaw = int(m.jnt_dofadr[self._j_yaw])
        self._qvel_fl = int(m.jnt_dofadr[self._j_fl])
        self._qvel_fr = int(m.jnt_dofadr[self._j_fr])

        self._act_x = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_x")
        self._act_y = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_y")
        self._act_z = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_z")
        self._act_yaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_yaw")
        self._act_fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_finger_left")
        self._act_fr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_finger_right")

        self._eef_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "eef_base")
        self._fl_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "finger_left")
        self._fr_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "finger_right")
        self._robot_body_ids = {self._eef_body_id, self._fl_body_id, self._fr_body_id}
        self._ft_site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "eef_ft")

        self._cam_ids = {
            "agentview": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "agentview"),
            "wrist": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist"),
        }

        self._object_specs: dict[str, dict[str, Any]] = {}
        self._object_body_ids: dict[str, int] = {}
        self._movable_freejoints: dict[str, tuple[int, int]] = {}
        self._movable_welds: dict[str, int] = {}

        for obj in spec.objects:
            name = str(obj["name"])
            self._object_specs[name] = obj
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            self._object_body_ids[name] = bid
            if obj.get("kind") == "movable" and not bool(obj.get("static", False)):
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
                qadr = int(m.jnt_qposadr[jid])
                vadr = int(m.jnt_dofadr[jid])
                self._movable_freejoints[name] = (qadr, vadr)
                # Apply gentle linear/angular damping so cylinders resist tipping and never roll infinitely.
                is_cyl = obj.get("shape") == "cylinder"
                lin_damp = float(obj.get("linear_damping", 0.05 if is_cyl else 0.02))
                ang_damp = float(obj.get("angular_damping", 0.015 if is_cyl else 0.004))
                m.dof_damping[vadr : vadr + 3] = lin_damp
                m.dof_damping[vadr + 3 : vadr + 6] = ang_damp
                eq_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_weld_{name}")
                self._movable_welds[name] = eq_id

        self._initialize_home_pose_locked()

    def _initialize_home_pose_locked(self) -> None:
        mujoco.mj_resetData(self._model, self._data)
        self._data.qpos[self._qpos_x] = DEFAULT_HOME_XYZ[0]
        self._data.qpos[self._qpos_y] = DEFAULT_HOME_XYZ[1]
        self._data.qpos[self._qpos_z] = DEFAULT_HOME_XYZ[2]
        self._data.qpos[self._qpos_yaw] = DEFAULT_HOME_YAW
        self._data.qpos[self._qpos_fl] = MAX_GRIPPER_WIDTH * 0.5
        self._data.qpos[self._qpos_fr] = MAX_GRIPPER_WIDTH * 0.5
        self._data.qvel[:] = 0.0

        self._data.ctrl[self._act_x] = DEFAULT_HOME_XYZ[0]
        self._data.ctrl[self._act_y] = DEFAULT_HOME_XYZ[1]
        self._data.ctrl[self._act_z] = DEFAULT_HOME_XYZ[2]
        self._data.ctrl[self._act_yaw] = DEFAULT_HOME_YAW
        self._data.ctrl[self._act_fl] = MAX_GRIPPER_WIDTH * 0.5
        self._data.ctrl[self._act_fr] = MAX_GRIPPER_WIDTH * 0.5

        for eq_id in self._movable_welds.values():
            self._data.eq_active[eq_id] = 0

        mujoco.mj_forward(self._model, self._data)

    # ------------------------------------------------------------------
    # RobotHAL Lifecycle: start / stop / reset
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start the independent 250 Hz real-time wall-clock physics & EGL render thread."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._started_event.clear()
        self._startup_error = None
        self._thread = threading.Thread(
            target=self._wallclock_loop,
            name=f"mujoco-wallclock-{self._task_spec.task_id}",
            daemon=True,
        )
        self._thread.start()
        if not self._started_event.wait(timeout=15.0):
            raise RuntimeError("Timed out waiting for MuJoCoWallClockHAL background thread startup")
        if self._startup_error is not None:
            err = self._startup_error
            self._thread.join(timeout=2.0)
            self._thread = None
            raise RuntimeError(f"MuJoCoWallClockHAL failed to initialize: {err}") from err

    def stop(self) -> None:
        """Stop the 250 Hz background thread and release all EGL rendering resources cleanly."""
        self._stop_event.set()
        # Wake any waiting reset caller if stop races with reset.
        with self._reset_req_lock:
            if self._pending_reset_done is not None:
                self._pending_reset_done.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        self._thread = None
        # Unblock any waiters on active or queued commands.
        with self._lock:
            self._abort_queued_blend_locked("HAL stopped")
            if self._active_exec is not None:
                self._finish_active_cmd_locked("aborted", "HAL stopped", launch_queued=False)

    def reset(
        self,
        task_spec: Optional[TaskSpec] = None,
        *,
        use_standard_trapezoid: Optional[bool] = None,
    ) -> RobotState:
        """Reset robot and environment for a new episode (thread-safe with EGL context)."""
        target_spec = task_spec if task_spec is not None else self._task_spec
        if use_standard_trapezoid is not None:
            with self._lock:
                self._use_standard_trapezoid = bool(use_standard_trapezoid)

        if self.is_running:
            done_evt = threading.Event()
            with self._reset_req_lock:
                self._pending_reset_spec = target_spec
                self._pending_reset_requested = True
                self._pending_reset_done = done_evt
            if not done_evt.wait(timeout=10.0):
                raise RuntimeError("Timed out waiting for background thread reset")
            return self.get_state()

        with self._lock:
            self._perform_reset_locked(target_spec)
        return self.get_state()

    def _perform_reset_locked(self, target_spec: TaskSpec) -> None:
        # Abort any in-flight or queued blend commands cleanly before resetting state.
        self._abort_queued_blend_locked("environment reset")
        if self._active_exec is not None:
            self._finish_active_cmd_locked("aborted", "environment reset", launch_queued=False)
        self._last_blend_handoff_gap_ms = None
        self._retract_traj = None
        self._held_object_name = None
        self._motion_mode = "idle"
        self._min_epoch_id = 1
        self._hold_xyz = np.array(DEFAULT_HOME_XYZ, dtype=np.float64)
        self._hold_yaw = DEFAULT_HOME_YAW
        self._target_gripper_width = MAX_GRIPPER_WIDTH
        self._injected_wrench_6d[:] = 0.0
        self._injected_wrench_until_ns = 0
        self._cam_occlusion_until_ns = {"agentview": 0, "wrist": 0}
        self._cmd_events.clear()
        self._cmd_results.clear()
        self._sim_step_count = 0

        self._build_model_and_data(target_spec)
        self._latest_state = self._sample_robot_state_locked(now_ns())

    # ------------------------------------------------------------------
    # Background 250 Hz Wall-Clock Physics + EGL Rendering Loop
    # ------------------------------------------------------------------
    def _create_renderers(self) -> dict[str, mujoco.Renderer]:
        if not self._enable_rendering:
            return {}
        return {
            "agentview": mujoco.Renderer(
                self._model,
                height=AGENTVIEW_SPEC["height"],
                width=AGENTVIEW_SPEC["width"],
            ),
            "wrist": mujoco.Renderer(
                self._model,
                height=WRIST_SPEC["height"],
                width=WRIST_SPEC["width"],
            ),
        }

    @staticmethod
    def _close_renderers(renderers: dict[str, mujoco.Renderer]) -> None:
        for r in renderers.values():
            try:
                r.close()
            except Exception:
                pass
        renderers.clear()

    def _wallclock_loop(self) -> None:
        renderers: dict[str, mujoco.Renderer] = {}
        try:
            with self._lock:
                renderers = self._create_renderers()
                ts0 = now_ns()
                self._latest_state = self._sample_robot_state_locked(ts0)
            if renderers:
                self._render_all_cameras(renderers)
        except BaseException as exc:
            self._startup_error = exc
            self._close_renderers(renderers)
            self._started_event.set()
            return

        self._started_event.set()

        next_tick_ns = now_ns() + PHYSICS_STEP_NS
        steps_since_render = 0

        try:
            while not self._stop_event.is_set():
                # 1. Service any pending reset request on this EGL-owning thread.
                reset_spec: Optional[TaskSpec] = None
                reset_done: Optional[threading.Event] = None
                with self._reset_req_lock:
                    if self._pending_reset_requested:
                        reset_spec = self._pending_reset_spec
                        reset_done = self._pending_reset_done
                        self._pending_reset_requested = False
                        self._pending_reset_spec = None
                        self._pending_reset_done = None
                if reset_done is not None and reset_spec is not None:
                    self._close_renderers(renderers)
                    with self._lock:
                        self._perform_reset_locked(reset_spec)
                        renderers = self._create_renderers()
                    if renderers:
                        self._render_all_cameras(renderers)
                    next_tick_ns = now_ns() + PHYSICS_STEP_NS
                    steps_since_render = 0
                    reset_done.set()
                    continue

                # 2. Execute 250 Hz physics ticks paced by wall clock (bounded catch-up).
                now = now_ns()
                max_catchup = 4
                ticks_run = 0
                while ticks_run == 0 or (now >= next_tick_ns and ticks_run < max_catchup):
                    with self._lock:
                        self._step_physics_locked()
                        self._sim_step_count += 1
                        steps_since_render += 1
                        self._latest_state = self._sample_robot_state_locked(now_ns())
                    next_tick_ns += PHYSICS_STEP_NS
                    ticks_run += 1
                    now = now_ns()

                # Prevent runaway drift if OS preempted thread for > 50 ms.
                if now - next_tick_ns > 50_000_000:
                    next_tick_ns = now + PHYSICS_STEP_NS

                # 3. Render RGB-D cameras at ~25 Hz on this same EGL thread.
                if renderers and steps_since_render >= self._render_every_n_steps:
                    steps_since_render = 0
                    self._render_all_cameras(renderers)

                # 4. Sleep until next 4 ms physics tick.
                remaining_ns = next_tick_ns - now_ns()
                if remaining_ns > 400_000:
                    # Wait on stop_event so stop() wakes immediately without waiting a full tick.
                    self._stop_event.wait(timeout=(remaining_ns - 250_000) / 1e9)
        finally:
            self._close_renderers(renderers)

    def _render_all_cameras(self, renderers: dict[str, mujoco.Renderer]) -> None:
        """Render agentview and wrist RGB-D + JPEG + CameraCalibration (never leaks GT poses)."""
        rendered: dict[str, RGBDFrame] = {}
        # Hold _lock briefly while updating scenes and copying camera extrinsics from data.
        with self._lock:
            capture_ns = now_ns()
            self._frame_seq += 1
            seq = self._frame_seq
            raw_renders: dict[str, tuple[np.ndarray, np.ndarray, CameraCalibration, bool]] = {}
            for spec in (AGENTVIEW_SPEC, WRIST_SPEC):
                cam_name = str(spec["name"])
                renderer = renderers.get(cam_name)
                if renderer is None:
                    continue
                cid = self._cam_ids[cam_name]
                width = int(spec["width"])
                height = int(spec["height"])
                occluded = capture_ns < self._cam_occlusion_until_ns.get(cam_name, 0)

                if occluded:
                    rgb = np.zeros((height, width, 3), dtype=np.uint8)
                    depth = np.zeros((height, width), dtype=np.float32)
                else:
                    renderer.disable_depth_rendering()
                    renderer.update_scene(self._data, camera=cam_name)
                    rgb = np.array(renderer.render(), dtype=np.uint8, copy=True)
                    renderer.enable_depth_rendering()
                    depth = np.array(renderer.render(), dtype=np.float32, copy=True)
                    renderer.disable_depth_rendering()

                cal = self._build_camera_calibration_locked(cam_name, cid, width, height)
                raw_renders[cam_name] = (rgb, depth, cal, occluded)

        # JPEG encode outside physics lock to minimize lock contention.
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
        for cam_name, (rgb, depth, cal, _occluded) in raw_renders.items():
            ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], encode_params)
            jpg_bytes = buf.tobytes() if ok else b""
            rendered[cam_name] = RGBDFrame(
                cam_name=cam_name,
                monotonic_ns=capture_ns,
                rgb=rgb,
                depth=depth,
                rgb_jpeg=jpg_bytes,
                calibration=cal,
                frame_seq=seq,
            )

        with self._frame_lock:
            self._latest_frames = rendered

    def _build_camera_calibration_locked(
        self, cam_name: str, cam_id: int, width: int, height: int
    ) -> CameraCalibration:
        fovy_deg = float(self._model.cam_fovy[cam_id])
        fy = 0.5 * float(height) / math.tan(math.radians(fovy_deg) * 0.5)
        fx = fy
        cx = (float(width) - 1.0) * 0.5
        cy = (float(height) - 1.0) * 0.5
        rot = self._data.cam_xmat[cam_id].reshape(3, 3)
        pos = self._data.cam_xpos[cam_id]
        extrinsic = [
            [float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2]), float(pos[0])],
            [float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2]), float(pos[1])],
            [float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2]), float(pos[2])],
            [0.0, 0.0, 0.0, 1.0],
        ]
        return CameraCalibration(
            name=cam_name,
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            extrinsic_c2w=extrinsic,
        )

    # ------------------------------------------------------------------
    # 250 Hz Controller & Physics Step
    # ------------------------------------------------------------------
    def _eef_pos_locked(self) -> np.ndarray:
        return np.array(
            [
                float(self._data.qpos[self._qpos_x]),
                float(self._data.qpos[self._qpos_y]),
                float(self._data.qpos[self._qpos_z]),
            ],
            dtype=np.float64,
        )

    def _eef_vel_locked(self) -> np.ndarray:
        return np.array(
            [
                float(self._data.qvel[self._qvel_x]),
                float(self._data.qvel[self._qvel_y]),
                float(self._data.qvel[self._qvel_z]),
            ],
            dtype=np.float64,
        )

    def _eef_yaw_locked(self) -> float:
        return float(self._data.qpos[self._qpos_yaw])

    def _gripper_width_locked(self) -> float:
        return float(self._data.qpos[self._qpos_fl] + self._data.qpos[self._qpos_fr])

    def _apply_ctrl_locked(
        self,
        pos_xyz: np.ndarray,
        yaw_rad: float,
        gripper_width: float,
        vel_ff: Optional[np.ndarray] = None,
    ) -> None:
        # Small velocity feedforward cancels PD damping lag (~9 ms) during tracking.
        cmd_xyz = pos_xyz.copy()
        if vel_ff is not None:
            cmd_xyz[0] += (92.0 / 2200.0) * 0.85 * float(vel_ff[0])
            cmd_xyz[1] += (92.0 / 2200.0) * 0.85 * float(vel_ff[1])
            cmd_xyz[2] += (96.0 / 2400.0) * 0.85 * float(vel_ff[2])
        cmd_xyz = _clamp_xyz(cmd_xyz)
        half_w = float(np.clip(gripper_width * 0.5, 0.0, 0.041))
        self._data.ctrl[self._act_x] = cmd_xyz[0]
        self._data.ctrl[self._act_y] = cmd_xyz[1]
        self._data.ctrl[self._act_z] = cmd_xyz[2]
        self._data.ctrl[self._act_yaw] = float(np.clip(yaw_rad, -math.pi, math.pi))
        self._data.ctrl[self._act_fl] = half_w
        self._data.ctrl[self._act_fr] = half_w

    def _step_physics_locked(self) -> None:
        sim_t = float(self._data.time)

        if self._motion_mode == "estop":
            # Lock current pose with zero velocity immediately.
            self._data.qvel[self._qvel_x] = 0.0
            self._data.qvel[self._qvel_y] = 0.0
            self._data.qvel[self._qvel_z] = 0.0
            self._data.qvel[self._qvel_yaw] = 0.0
            self._apply_ctrl_locked(self._hold_xyz, self._hold_yaw, self._target_gripper_width)
            mujoco.mj_step(self._model, self._data)
            return

        if self._motion_mode == "compliant_retract" and self._retract_traj is not None:
            elapsed = sim_t - self._retract_start_sim_s
            pos, _vel, yaw = self._retract_traj.evaluate(elapsed)
            self._hold_xyz = pos
            self._hold_yaw = yaw
            self._apply_ctrl_locked(pos, yaw, self._target_gripper_width, vel_ff=None)
            mujoco.mj_step(self._model, self._data)
            if elapsed >= self._retract_traj.duration_s:
                self._retract_traj = None
                # Clear injected external force spike once retract has completed.
                self._injected_wrench_6d[:] = 0.0
                self._injected_wrench_until_ns = 0
            return

        active = self._active_exec
        if active is not None:
            self._advance_active_exec_locked(active, sim_t)
        else:
            self._apply_ctrl_locked(self._hold_xyz, self._hold_yaw, self._target_gripper_width)

        mujoco.mj_step(self._model, self._data)

    def _should_blend_now_locked(self, active: _ActiveExecution, next_cmd: ActionCommand) -> bool:
        """Return True when ``active`` has reached the corner blend zone or <= 280 ms remaining."""
        if active.cmd.tier != "T1_BLENDABLE" or active.phase != "traj" or active.traj is None:
            return False
        blend_zone = max(
            float(active.cmd.blend_radius_m),
            float(next_cmd.blend_radius_m),
            CORNER_BLEND_MIN_RADIUS_M,
        )
        cur_pos = self._eef_pos_locked()
        dist_to_target = float(np.linalg.norm(cur_pos - active.traj.end_xyz))
        sim_t = float(self._data.time)
        rem_ms = max(0.0, (active.traj.duration_s - (sim_t - active.phase_start_sim_s)) * 1000.0)
        return (dist_to_target <= blend_zone) or (rem_ms <= CORNER_BLEND_REM_MS)

    def _abort_queued_blend_locked(self, reason: str) -> None:
        """Clear and abort any staged pending blend command so zero ghost commands run."""
        queued = self._queued_blend_cmd
        if queued is None:
            return
        self._queued_blend_cmd = None
        pos = self._eef_pos_locked()
        pose = [
            float(pos[0]),
            float(pos[1]),
            float(pos[2]),
            *_yaw_to_downward_quat_xyzw(self._eef_yaw_locked()),
        ]
        res = CommandResult(
            cmd_id=queued.cmd_id,
            epoch_id=queued.epoch_id,
            status="aborted",
            message=f"queued_blend_aborted:{reason}",
            actual_eef_pose=pose,
            duration_ms=0.0,
            monotonic_ns=now_ns(),
        )
        self._cmd_results[queued.cmd_id] = res
        evt = self._cmd_events.get(queued.cmd_id)
        if evt is not None:
            evt.set()
        self._prune_cmd_history_locked()

    def _prune_cmd_history_locked(self) -> None:
        """Keep command history bounded so long-running episodes never leak memory."""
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

    def _launch_tier1_locked(
        self,
        cmd: ActionCommand,
        started_ns: int,
        *,
        was_blending: bool,
        blend_zone_m: Optional[float] = None,
    ) -> _ActiveExecution:
        """Construct and activate a Tier 1 smooth trajectory from current EEF (pos, vel)."""
        cur_pos = self._eef_pos_locked()
        cur_vel = self._eef_vel_locked()
        cur_yaw = self._eef_yaw_locked()
        sim_t = float(self._data.time)
        args = cmd.args or {}
        target_yaw = float(args["yaw_rad"]) if args.get("yaw_rad") is not None else cur_yaw
        speed_mps = float(args.get("speed_mps", DEFAULT_CRUISE_SPEED_MPS))
        waypoints = self._build_tier1_waypoints(cmd.name, cur_pos, args)
        eff_blend_r = float(cmd.blend_radius_m if blend_zone_m is None else blend_zone_m)
        traj = _SmoothTrajectory(
            waypoints=waypoints,
            yaw0=cur_yaw,
            yaw1=target_yaw,
            v0=cur_vel if was_blending else np.zeros(3, dtype=np.float64),
            speed_mps=speed_mps,
            blend_radius_m=eff_blend_r,
            use_tail=True,
            standard_trapezoid=self._use_standard_trapezoid,
        )
        end_xyz = traj.end_xyz
        end_pose = [
            float(end_xyz[0]),
            float(end_xyz[1]),
            float(end_xyz[2]),
            *_yaw_to_downward_quat_xyzw(target_yaw),
        ]
        active = _ActiveExecution(
            cmd=cmd,
            started_ns=started_ns,
            sim_start_s=sim_t,
            phase="traj",
            traj=traj,
            phase_start_sim_s=sim_t,
            phase_duration_s=traj.duration_s,
            planned_end_pose=end_pose,
        )
        self._active_exec = active
        self._motion_mode = "blending" if was_blending else "moving"
        return active

    def _advance_active_exec_locked(self, active: _ActiveExecution, sim_t: float) -> None:
        if active.phase == "wait":
            self._apply_ctrl_locked(self._hold_xyz, self._hold_yaw, self._target_gripper_width)
            if sim_t - active.phase_start_sim_s >= active.phase_duration_s:
                self._finish_active_cmd_locked("completed", "wait finished")
            return

        if active.phase == "traj" and active.traj is not None:
            # Zero-stop corner handoff: on the exact 250 Hz tick EEF enters blend_zone
            # (or <= 280 ms remaining), transition straight into _queued_blend_cmd with
            # continuous non-zero velocity, skipping the slow landing/settle stop!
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

            elapsed = sim_t - active.phase_start_sim_s
            pos, vel, yaw = active.traj.evaluate(elapsed)
            self._hold_xyz = pos
            self._hold_yaw = yaw

            if active.traj.is_blended and elapsed < active.traj.t_blend:
                self._motion_mode = "blending"
            else:
                self._motion_mode = "moving"

            # Compliant insertion: real force-monitored local closed-loop descent.
            if active.compliant_mode:
                wrench = self._compute_wrench_6d_locked(now_ns())
                f_norm = float(np.linalg.norm(wrench[:3]))
                if f_norm >= active.force_limit_n:
                    # Gently relieve contact stress (+2 mm yield) and halt cleanly.
                    relieved = _clamp_xyz(self._eef_pos_locked() + np.array([0.0, 0.0, 0.002], dtype=np.float64))
                    self._hold_xyz = relieved
                    self._apply_ctrl_locked(self._hold_xyz, self._hold_yaw, self._target_gripper_width)
                    self._finish_active_cmd_locked(
                        "completed",
                        f"compliant_insert halted on contact ({f_norm:.2f} N >= {active.force_limit_n:.2f} N)",
                    )
                    return

            self._apply_ctrl_locked(
                pos,
                yaw,
                self._target_gripper_width,
                vel_ff=None if active.compliant_mode else vel,
            )

            if elapsed >= active.traj.duration_s:
                self._hold_xyz = active.traj.end_xyz
                self._hold_yaw = active.traj.yaw1
                if active.post_traj_action == "grasp_close":
                    active.phase = "gripper_close"
                    active.phase_start_sim_s = sim_t
                    active.phase_duration_s = GRIPPER_CLOSE_DURATION_S
                    active.gripper_start_w = self._gripper_width_locked()
                    active.traj = None
                elif active.post_traj_action == "place_release":
                    self._release_weld_locked()
                    active.phase = "gripper_open"
                    active.phase_start_sim_s = sim_t
                    active.phase_duration_s = GRIPPER_OPEN_DURATION_S
                    active.gripper_start_w = self._gripper_width_locked()
                    active.traj = None
                else:
                    # Wait briefly until actual EEF (pos & yaw) has settled safely below Tier 2 barrier speed.
                    pos_err = float(np.linalg.norm(self._eef_pos_locked() - self._hold_xyz))
                    yaw_err = abs(
                        ((self._eef_yaw_locked() - self._hold_yaw + math.pi) % (2.0 * math.pi))
                        - math.pi
                    )
                    spd = float(np.linalg.norm(self._eef_vel_locked()))
                    settle_spd = min(0.022, 0.8 * TIER2_BARRIER_MAX_SPEED_MPS)
                    if (
                        pos_err < 0.008 and yaw_err < 0.05 and spd <= settle_spd
                    ) or elapsed >= active.traj.duration_s + 0.35:
                        self._finish_active_cmd_locked("completed", f"{active.cmd.name} reached target")
            return

        if active.phase == "gripper_close":
            elapsed = sim_t - active.phase_start_sim_s
            frac = float(np.clip(elapsed / max(active.phase_duration_s, 1e-6), 0.0, 1.0))
            w_cmd = (1.0 - frac) * active.gripper_start_w + frac * active.gripper_target_w
            self._target_gripper_width = w_cmd
            self._motion_mode = "moving"
            self._apply_ctrl_locked(self._hold_xyz, self._hold_yaw, self._target_gripper_width)

            # Engage physical grasp weld once fingers have closed into contact envelope.
            if self._held_object_name is None and frac >= 0.45:
                grasped = self._try_engage_grasp_locked(active.target_object_hint)
                if grasped is not None:
                    # Snug fingers cleanly against object width so weld + friction agree.
                    obj_spec = self._object_specs[grasped]
                    obj_w = float(obj_spec["size_xyz"][1])
                    self._target_gripper_width = max(active.gripper_target_w, obj_w - 0.002)
                    active.gripper_target_w = self._target_gripper_width

            if elapsed >= active.phase_duration_s:
                if self._held_object_name is None:
                    grasped = self._try_engage_grasp_locked(active.target_object_hint)
                    if grasped is not None:
                        obj_w = float(self._object_specs[grasped]["size_xyz"][1])
                        self._target_gripper_width = max(active.gripper_target_w, obj_w - 0.002)
                msg = (
                    f"grasped {self._held_object_name}"
                    if self._held_object_name is not None
                    else "gripper closed (no object in grasp envelope)"
                )
                self._finish_active_cmd_locked("completed", msg)
            return

        if active.phase == "gripper_open":
            elapsed = sim_t - active.phase_start_sim_s
            frac = float(np.clip(elapsed / max(active.phase_duration_s, 1e-6), 0.0, 1.0))
            w_cmd = (1.0 - frac) * active.gripper_start_w + frac * active.gripper_target_w
            self._target_gripper_width = w_cmd
            self._motion_mode = "moving"
            self._apply_ctrl_locked(self._hold_xyz, self._hold_yaw, self._target_gripper_width)
            if elapsed >= active.phase_duration_s:
                active.phase = "settle"
                active.phase_start_sim_s = sim_t
                active.phase_duration_s = GRIPPER_SETTLE_DURATION_S
            return

        if active.phase == "settle":
            self._apply_ctrl_locked(self._hold_xyz, self._hold_yaw, self._target_gripper_width)
            if sim_t - active.phase_start_sim_s >= active.phase_duration_s:
                self._finish_active_cmd_locked("completed", f"{active.cmd.name} settled")
            return

    def _try_engage_grasp_locked(self, label_hint: str = "") -> Optional[str]:
        """Engage a MuJoCo equality weld if a movable object sits inside the grasp envelope."""
        tcp = self._eef_pos_locked()
        best_name: Optional[str] = None
        best_dist = float("inf")

        for name, bid in self._object_body_ids.items():
            if name not in self._movable_welds:
                continue
            obj_pos = self._data.xpos[bid]
            xy_dist = float(np.linalg.norm(obj_pos[:2] - tcp[:2]))
            z_dist = abs(float(obj_pos[2] - tcp[2]))
            if xy_dist <= 0.048 and z_dist <= 0.048:
                dist = float(np.linalg.norm(obj_pos - tcp))
                if label_hint and name == label_hint:
                    best_name = name
                    break
                if dist < best_dist:
                    best_dist = dist
                    best_name = name

        if best_name is None:
            return None

        eq_id = self._movable_welds[best_name]
        b1 = self._eef_body_id
        b2 = self._object_body_ids[best_name]
        R1 = self._data.xmat[b1].reshape(3, 3)
        p_rel = R1.T @ (self._data.xpos[b2] - self._data.xpos[b1])
        # Keep grasped object centered cleanly along y between the fingers if very close.
        q1_inv = np.zeros(4, dtype=np.float64)
        q_rel = np.zeros(4, dtype=np.float64)
        mujoco.mju_negQuat(q1_inv, self._data.xquat[b1])
        mujoco.mju_mulQuat(q_rel, q1_inv, self._data.xquat[b2])

        self._model.eq_data[eq_id, 0:3] = 0.0
        self._model.eq_data[eq_id, 3:6] = p_rel
        self._model.eq_data[eq_id, 6:10] = q_rel
        self._model.eq_data[eq_id, 10] = 1.0
        self._data.eq_active[eq_id] = 1
        self._held_object_name = best_name
        return best_name

    def _release_weld_locked(self) -> None:
        if self._held_object_name is not None:
            eq_id = self._movable_welds.get(self._held_object_name)
            if eq_id is not None:
                self._data.eq_active[eq_id] = 0
            self._held_object_name = None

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
        pos = self._eef_pos_locked()
        pose = [float(pos[0]), float(pos[1]), float(pos[2]), *_yaw_to_downward_quat_xyzw(self._eef_yaw_locked())]
        res = CommandResult(
            cmd_id=active.cmd.cmd_id,
            epoch_id=active.cmd.epoch_id,
            status=status,
            message=message,
            actual_eef_pose=pose,
            duration_ms=dur_ms,
            monotonic_ns=done_ns,
        )
        self._cmd_results[active.cmd.cmd_id] = res
        evt = self._cmd_events.get(active.cmd.cmd_id)
        if evt is not None:
            evt.set()
        self._prune_cmd_history_locked()

        # If a Tier 1 command was staged while a barrier op (e.g., grasp/release) was finishing,
        # launch it on the exact completion tick with 0 ms idle gap!
        if launch_queued and status == "completed" and self._queued_blend_cmd is not None:
            next_cmd = self._queued_blend_cmd
            self._queued_blend_cmd = None
            self._launch_tier1_locked(next_cmd, done_ns, was_blending=False)
            self._last_blend_handoff_gap_ms = 0.0

    # ------------------------------------------------------------------
    # Wrench & State Sampling
    # ------------------------------------------------------------------
    def _compute_wrench_6d_locked(self, ts_ns: int) -> np.ndarray:
        """Compute 6D contact wrench at ``eef_ft`` + any active injected force spike."""
        wrench = np.zeros(6, dtype=np.float64)
        held_body_id = (
            self._object_body_ids.get(self._held_object_name)
            if self._held_object_name is not None
            else None
        )
        tool_bodies = set(self._robot_body_ids)
        if held_body_id is not None:
            tool_bodies.add(held_body_id)

        p_ft = self._data.site_xpos[self._ft_site_id]
        cf = np.zeros(6, dtype=np.float64)

        for i in range(int(self._data.ncon)):
            con = self._data.contact[i]
            b1 = int(self._model.geom_bodyid[con.geom1])
            b2 = int(self._model.geom_bodyid[con.geom2])
            in1 = b1 in tool_bodies
            in2 = b2 in tool_bodies
            # Only external contacts between tool/held-object and environment count.
            if in1 == in2:
                continue
            mujoco.mj_contactForce(self._model, self._data, i, cf)
            frame = con.frame.reshape(3, 3)
            # Force in world frame exerted by geom1 on geom2
            f_world_on_2 = frame.T @ cf[:3]
            f_on_tool = f_world_on_2 if in2 else -f_world_on_2
            r = con.pos - p_ft
            wrench[:3] += f_on_tool
            wrench[3:] += np.cross(r, f_on_tool)

        if ts_ns < self._injected_wrench_until_ns:
            wrench += self._injected_wrench_6d
        return wrench

    def _compute_in_flight_locked(self, speed_mps: float) -> Optional[InFlightStatus]:
        active = self._active_exec
        if active is None:
            return None
        sim_t = float(self._data.time)
        elapsed_phase = max(0.0, sim_t - active.phase_start_sim_s)

        if active.phase == "traj" and active.traj is not None:
            rem_s = max(0.0, active.traj.duration_s - elapsed_phase)
            extra_s = 0.0
            if active.post_traj_action == "grasp_close":
                extra_s = GRIPPER_CLOSE_DURATION_S
            elif active.post_traj_action == "place_release":
                extra_s = GRIPPER_OPEN_DURATION_S + GRIPPER_SETTLE_DURATION_S
            total_s = max(active.traj.duration_s + extra_s, 1e-6)
            rem_total_s = rem_s + extra_s
            prog = float(np.clip((total_s - rem_total_s) / total_s, 0.0, 1.0))
        else:
            rem_total_s = max(0.0, active.phase_duration_s - elapsed_phase)
            if active.phase == "gripper_open":
                rem_total_s += GRIPPER_SETTLE_DURATION_S
            total_s = max(
                active.phase_duration_s
                + (GRIPPER_SETTLE_DURATION_S if active.phase == "gripper_open" else 0.0),
                1e-6,
            )
            prog = float(np.clip(1.0 - rem_total_s / total_s, 0.0, 1.0))

        return InFlightStatus(
            cmd_id=active.cmd.cmd_id,
            remaining_time_ms=rem_total_s * 1000.0,
            planned_end_pose=list(active.planned_end_pose),
            eef_speed_mps=speed_mps,
            name=active.cmd.name,
            tier=active.cmd.tier,
            epoch_id=active.cmd.epoch_id,
            progress=prog,
            started_ns=active.started_ns,
        )

    def _sample_robot_state_locked(self, ts_ns: int) -> RobotState:
        pos = self._eef_pos_locked()
        vel = self._eef_vel_locked()
        yaw = self._eef_yaw_locked()
        wyaw = float(self._data.qvel[self._qvel_yaw])
        speed = float(np.linalg.norm(vel))
        wrench = self._compute_wrench_6d_locked(ts_ns)
        in_flight = self._compute_in_flight_locked(speed)
        pose = [float(pos[0]), float(pos[1]), float(pos[2]), *_yaw_to_downward_quat_xyzw(yaw)]
        eef_vel = [float(vel[0]), float(vel[1]), float(vel[2]), 0.0, 0.0, wyaw]
        jpos = [
            float(pos[0]),
            float(pos[1]),
            float(pos[2]),
            yaw,
            float(self._data.qpos[self._qpos_fl]),
            float(self._data.qpos[self._qpos_fr]),
        ]
        jvel = [
            float(vel[0]),
            float(vel[1]),
            float(vel[2]),
            wyaw,
            float(self._data.qvel[self._qvel_fl]),
            float(self._data.qvel[self._qvel_fr]),
        ]
        return RobotState(
            monotonic_ns=ts_ns,
            eef_pose=pose,
            eef_vel=eef_vel,
            eef_speed_mps=speed,
            gripper_width=self._gripper_width_locked(),
            wrench_6d=[float(v) for v in wrench],
            joint_pos=jpos,
            joint_vel=jvel,
            in_flight_cmd=in_flight,
            is_holding_object=self._held_object_name is not None,
            motion_mode=self._motion_mode,
        )

    # ------------------------------------------------------------------
    # RobotHAL Public State & Observation API
    # ------------------------------------------------------------------
    def get_state(self) -> RobotState:
        """Return the latest non-blocking proprioceptive RobotState."""
        with self._lock:
            return self._sample_robot_state_locked(now_ns())

    def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
        """Return the latest rendered RGB-D frames per camera (never leaks GT poses)."""
        with self._frame_lock:
            return dict(self._latest_frames)

    # ------------------------------------------------------------------
    # RobotHAL Motion Dispatch & Wait API
    # ------------------------------------------------------------------
    def send_motion(self, cmd: ActionCommand) -> CommandResult:
        """Submit an ActionCommand (supports Tier 0, Tier 1 blending, and Tier 2 barriers)."""
        res = self._dispatch_motion(cmd)
        if (
            self.sync_step_wait_mode
            and res.status in ("accepted", "blended")
            and cmd.name not in ("keep_going", "done")
        ):
            return self.wait_for_cmd(cmd.cmd_id, timeout_s=15.0)
        return res

    def execute_sync(self, cmd: ActionCommand, timeout_s: float = 15.0) -> CommandResult:
        """Helper for Sync baseline mode: send command and block cleanly until full rest."""
        res = self._dispatch_motion(cmd)
        if res.status in ("accepted", "blended"):
            return self.wait_for_cmd(cmd.cmd_id, timeout_s=timeout_s)
        return res

    def _dispatch_motion(self, cmd: ActionCommand) -> CommandResult:
        ts = now_ns()
        ok, err_msg = validate_primitive_args(cmd.name, cmd.args)
        if not ok:
            res = CommandResult(
                cmd_id=cmd.cmd_id,
                epoch_id=cmd.epoch_id,
                status="aborted",
                message=f"invalid primitive args: {err_msg}",
                actual_eef_pose=self.get_state().eef_pose,
                monotonic_ns=ts,
            )
            with self._lock:
                self._cmd_results[cmd.cmd_id] = res
                evt = threading.Event()
                evt.set()
                self._cmd_events[cmd.cmd_id] = evt
            return res

        canonical_tier = infer_command_tier(cmd.name)

        with self._lock:
            cur_pos = self._eef_pos_locked()
            cur_vel = self._eef_vel_locked()
            cur_yaw = self._eef_yaw_locked()
            cur_speed = float(np.linalg.norm(cur_vel))
            cur_pose = [
                float(cur_pos[0]),
                float(cur_pos[1]),
                float(cur_pos[2]),
                *_yaw_to_downward_quat_xyzw(cur_yaw),
            ]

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

            # ---------------- Tier 0: Read-only / non-interrupting ----------------
            if cmd.name == "keep_going":
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="noop",
                    message="continuing current motion",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )
                self._store_immediate_result_locked(res)
                return res

            if cmd.name == "done":
                res = CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="completed",
                    message=str(cmd.args.get("summary") or "task marked done"),
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )
                self._store_immediate_result_locked(res)
                return res

            # Clear non-estop hold/retract modes when a new valid motion arrives.
            if self._motion_mode in ("soft_hold", "compliant_retract"):
                self._retract_traj = None
                self._motion_mode = "idle"

            if cmd.name == "wait":
                duration_s = float(cmd.args.get("duration_s", 0.2))
                self._abort_queued_blend_locked("superseded by wait")
                if self._active_exec is not None:
                    self._finish_active_cmd_locked("blended", "superseded by wait", launch_queued=False)
                self._hold_xyz = cur_pos
                self._hold_yaw = cur_yaw
                evt = threading.Event()
                self._cmd_events[cmd.cmd_id] = evt
                self._active_exec = _ActiveExecution(
                    cmd=cmd,
                    started_ns=ts,
                    sim_start_s=float(self._data.time),
                    phase="wait",
                    phase_start_sim_s=float(self._data.time),
                    phase_duration_s=duration_s,
                    planned_end_pose=cur_pose,
                )
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="accepted",
                    message=f"waiting {duration_s:.2f}s",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )

            # ---------------- Tier 2 Execution Barrier Check ----------------
            if canonical_tier == "T2_BARRIER":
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

            # ---------------- Tier 1 Staged Corner Blending & Immediate C1 Blend ----------------
            if canonical_tier == "T1_BLENDABLE" and self._active_exec is not None:
                active = self._active_exec
                if active.cmd.tier == "T1_BLENDABLE":
                    if self._should_blend_now_locked(active, cmd):
                        # Already inside blend zone or <= 280 ms remaining: immediately C1-blend!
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
                            cmd,
                            ts,
                            was_blending=True,
                            blend_zone_m=blend_zone,
                        )
                        self._last_blend_handoff_gap_ms = 0.0
                        return CommandResult(
                            cmd_id=cmd.cmd_id,
                            epoch_id=cmd.epoch_id,
                            status="blended",
                            message=f"blended_from:{prev_id}",
                            actual_eef_pose=cur_pose,
                            monotonic_ns=ts,
                        )
                    # Lookahead finished early: stage for exact-tick corner handoff on 250 Hz loop.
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
                    # Barrier op (e.g., grasp/release) finishing: stage Tier 1 next cmd for 0 ms handoff!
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

            # ---------------- Build Trajectory / Execution Plan (Idle or Barrier Handoff) ----------------
            self._abort_queued_blend_locked(f"superseded_by:{cmd.cmd_id}")
            if self._active_exec is not None:
                self._finish_active_cmd_locked(
                    "completed",
                    f"transitioned to {cmd.name}",
                    finish_ns=ts,
                    launch_queued=False,
                )

            sim_t = float(self._data.time)
            args = cmd.args or {}
            target_yaw = float(args["yaw_rad"]) if args.get("yaw_rad") is not None else cur_yaw
            evt = threading.Event()
            self._cmd_events[cmd.cmd_id] = evt

            if cmd.name in ("move_to", "approach_object", "lift", "transport_to"):
                active_t1 = self._launch_tier1_locked(cmd, ts, was_blending=False)
                dur_ms = active_t1.traj.duration_s * 1000.0 if active_t1.traj else 0.0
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
                obj_hint = str(args.get("object_label") or "")
                target_xyz = args.get("target_xyz")
                speed_mps = float(args.get("speed_mps", 0.14))

                if target_xyz is not None:
                    dest = _clamp_xyz(np.asarray(target_xyz, dtype=np.float64))
                    dist = float(np.linalg.norm(dest - cur_pos))
                else:
                    dest = cur_pos.copy()
                    dist = 0.0

                end_pose = [
                    float(dest[0]),
                    float(dest[1]),
                    float(dest[2]),
                    *_yaw_to_downward_quat_xyzw(target_yaw),
                ]
                if dist > 0.004:
                    # Open fingers before descending onto an object so fingers straddle cleanly.
                    if self._held_object_name is None and self._target_gripper_width < 0.072:
                        self._target_gripper_width = MAX_GRIPPER_WIDTH
                    # Align XY above target before vertical descent if coming from an offset,
                    # preventing diagonal finger clips against tall objects like cylinders.
                    xy_err = float(np.linalg.norm(dest[:2] - cur_pos[:2]))
                    if xy_err > 0.015 and float(cur_pos[2]) > float(dest[2]) + 0.025:
                        above = _clamp_xyz(np.array([dest[0], dest[1], max(float(cur_pos[2]), float(dest[2]) + 0.07)], dtype=np.float64))
                        grasp_wps = [cur_pos, above, dest]
                    else:
                        grasp_wps = [cur_pos, dest]
                    traj = _SmoothTrajectory(
                        waypoints=grasp_wps,
                        yaw0=cur_yaw,
                        yaw1=target_yaw,
                        v0=np.zeros(3, dtype=np.float64),
                        speed_mps=speed_mps,
                        use_tail=False,
                    )
                    self._active_exec = _ActiveExecution(
                        cmd=cmd,
                        started_ns=ts,
                        sim_start_s=sim_t,
                        phase="traj",
                        traj=traj,
                        phase_start_sim_s=sim_t,
                        phase_duration_s=traj.duration_s,
                        planned_end_pose=end_pose,
                        gripper_target_w=width_m,
                        post_traj_action="grasp_close",
                        target_object_hint=obj_hint,
                    )
                else:
                    self._hold_xyz = cur_pos
                    self._hold_yaw = cur_yaw
                    self._active_exec = _ActiveExecution(
                        cmd=cmd,
                        started_ns=ts,
                        sim_start_s=sim_t,
                        phase="gripper_close",
                        phase_start_sim_s=sim_t,
                        phase_duration_s=GRIPPER_CLOSE_DURATION_S,
                        planned_end_pose=end_pose,
                        gripper_start_w=self._gripper_width_locked(),
                        gripper_target_w=width_m,
                        target_object_hint=obj_hint,
                    )
                self._motion_mode = "moving"
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="accepted",
                    message="grasp executing",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )

            if cmd.name == "release":
                width_m = float(args.get("width_m", MAX_GRIPPER_WIDTH))
                self._release_weld_locked()
                self._hold_xyz = cur_pos
                self._hold_yaw = cur_yaw
                self._active_exec = _ActiveExecution(
                    cmd=cmd,
                    started_ns=ts,
                    sim_start_s=sim_t,
                    phase="gripper_open",
                    phase_start_sim_s=sim_t,
                    phase_duration_s=GRIPPER_OPEN_DURATION_S,
                    planned_end_pose=cur_pose,
                    gripper_start_w=self._gripper_width_locked(),
                    gripper_target_w=width_m,
                )
                self._motion_mode = "moving"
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
                width_m = float(args.get("width_m", MAX_GRIPPER_WIDTH))
                speed_mps = float(args.get("speed_mps", 0.12))
                dest = _clamp_xyz(np.array([tx, ty, tz + z_off], dtype=np.float64))
                end_pose = [
                    float(dest[0]),
                    float(dest[1]),
                    float(dest[2]),
                    *_yaw_to_downward_quat_xyzw(target_yaw),
                ]
                traj = _SmoothTrajectory(
                    waypoints=[cur_pos, dest],
                    yaw0=cur_yaw,
                    yaw1=target_yaw,
                    v0=np.zeros(3, dtype=np.float64),
                    speed_mps=speed_mps,
                    use_tail=False,
                )
                self._active_exec = _ActiveExecution(
                    cmd=cmd,
                    started_ns=ts,
                    sim_start_s=sim_t,
                    phase="traj",
                    traj=traj,
                    phase_start_sim_s=sim_t,
                    phase_duration_s=traj.duration_s,
                    planned_end_pose=end_pose,
                    gripper_target_w=width_m,
                    post_traj_action="place_release" if do_release else None,
                )
                self._motion_mode = "moving"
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
                    dest = _clamp_xyz(np.asarray(args["target_xyz"], dtype=np.float64))
                else:
                    dz = float(args.get("delta_z", -0.04))
                    dest = _clamp_xyz(cur_pos + np.array([0.0, 0.0, dz], dtype=np.float64))
                force_limit_n = (
                    float(args["force_limit_n"])
                    if args.get("force_limit_n") is not None
                    else float(cmd.stop_on_force_n)
                )
                end_pose = [
                    float(dest[0]),
                    float(dest[1]),
                    float(dest[2]),
                    *_yaw_to_downward_quat_xyzw(target_yaw),
                ]
                traj = _SmoothTrajectory(
                    waypoints=[cur_pos, dest],
                    yaw0=cur_yaw,
                    yaw1=target_yaw,
                    v0=np.zeros(3, dtype=np.float64),
                    speed_mps=speed_mps,
                    use_tail=False,
                )
                self._active_exec = _ActiveExecution(
                    cmd=cmd,
                    started_ns=ts,
                    sim_start_s=sim_t,
                    phase="traj",
                    traj=traj,
                    phase_start_sim_s=sim_t,
                    phase_duration_s=traj.duration_s,
                    planned_end_pose=end_pose,
                    compliant_mode=True,
                    force_limit_n=force_limit_n,
                )
                self._motion_mode = "moving"
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="accepted",
                    message="compliant_insert executing",
                    actual_eef_pose=cur_pose,
                    monotonic_ns=ts,
                )

            raise ValueError(f"Unhandled primitive {cmd.name!r}")

    def _build_tier1_waypoints(
        self, name: str, cur_pos: np.ndarray, args: dict[str, Any]
    ) -> list[np.ndarray]:
        if name == "move_to":
            dest = _clamp_xyz(np.asarray(args["target_xyz"], dtype=np.float64))
            return [cur_pos, dest]

        if name == "approach_object":
            tx, ty, tz = [float(v) for v in args["target_xyz"]]
            z_off = float(args.get("z_offset_m", args.get("clearance_m", 0.0)))
            dest = _clamp_xyz(np.array([tx, ty, tz + z_off], dtype=np.float64))
            return [cur_pos, dest]

        if name == "lift":
            if args.get("target_z") is not None:
                tz = float(args["target_z"])
            else:
                tz = float(cur_pos[2]) + float(args.get("delta_z", 0.12))
            dest = _clamp_xyz(np.array([cur_pos[0], cur_pos[1], tz], dtype=np.float64))
            return [cur_pos, dest]

        if name == "transport_to":
            dest = _clamp_xyz(np.asarray(args["target_xyz"], dtype=np.float64))
            clearance_z = args.get("clearance_z")
            if clearance_z is not None:
                cz = float(np.clip(float(clearance_z), EEF_Z_LIMITS[0], EEF_Z_LIMITS[1]))
                if cz > max(float(cur_pos[2]), float(dest[2])) + 0.015:
                    wp1 = _clamp_xyz(np.array([cur_pos[0], cur_pos[1], cz], dtype=np.float64))
                    wp2 = _clamp_xyz(np.array([dest[0], dest[1], cz], dtype=np.float64))
                    return [cur_pos, wp1, wp2, dest]
            return [cur_pos, dest]

        raise ValueError(f"Unexpected Tier 1 primitive {name!r}")

    def _store_immediate_result_locked(self, res: CommandResult) -> None:
        self._cmd_results[res.cmd_id] = res
        evt = threading.Event()
        evt.set()
        self._cmd_events[res.cmd_id] = evt
        self._prune_cmd_history_locked()

    def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult:
        """Block until a submitted command finishes, blends away, or is aborted."""
        with self._lock:
            existing = self._cmd_results.get(cmd_id)
            if existing is not None:
                return existing
            evt = self._cmd_events.get(cmd_id)

        if evt is None:
            st = self.get_state()
            return CommandResult(
                cmd_id=cmd_id,
                epoch_id=0,
                status="aborted",
                message=f"unknown cmd_id {cmd_id!r}",
                actual_eef_pose=st.eef_pose,
            )

        finished = evt.wait(timeout=max(0.0, float(timeout_s)))
        with self._lock:
            res = self._cmd_results.get(cmd_id)
        if finished and res is not None:
            return res

        st = self.get_state()
        return CommandResult(
            cmd_id=cmd_id,
            epoch_id=st.in_flight_cmd.epoch_id if st.in_flight_cmd else 0,
            status="aborted",
            message=f"wait_for_cmd timed out after {timeout_s:.2f}s",
            actual_eef_pose=st.eef_pose,
        )

    # ------------------------------------------------------------------
    # L1 / L2 / L3 Tiered Safety Flush Responses
    # ------------------------------------------------------------------
    def soft_hold(self, reason: str = "", *, new_epoch: Optional[int] = None) -> RobotState:
        """L1 response: smooth deceleration to zero velocity and hold current pose.

        Never downgrades an active L3 ``estop`` lock.
        """
        with self._lock:
            if new_epoch is not None:
                self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            if self._motion_mode == "estop":
                return self._sample_robot_state_locked(now_ns())
            self._abort_queued_blend_locked(f"L1 soft_hold: {reason}")
            if self._active_exec is not None:
                self._finish_active_cmd_locked("aborted", f"L1 soft_hold: {reason}", launch_queued=False)
            self._retract_traj = None
            cur_pos = self._eef_pos_locked()
            cur_vel = self._eef_vel_locked()
            # Small braking margin along current velocity for smooth deceleration.
            self._hold_xyz = _clamp_xyz(cur_pos + cur_vel * 0.03)
            self._hold_yaw = self._eef_yaw_locked()
            self._motion_mode = "soft_hold"
            self._apply_ctrl_locked(self._hold_xyz, self._hold_yaw, self._target_gripper_width)
            return self._sample_robot_state_locked(now_ns())

    def compliant_retract(
        self,
        distance_m: float = 0.05,
        reason: str = "",
        *,
        new_epoch: Optional[int] = None,
    ) -> RobotState:
        """L2 response: cancel motion, retract smoothly upward (+z) & slightly back (-x).

        Never downgrades an active L3 ``estop`` lock.
        """
        dist = float(np.clip(distance_m, 0.01, 0.20))
        with self._lock:
            if new_epoch is not None:
                self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            if self._motion_mode == "estop":
                return self._sample_robot_state_locked(now_ns())
            self._abort_queued_blend_locked(f"L2 compliant_retract: {reason}")
            if self._active_exec is not None:
                self._finish_active_cmd_locked("aborted", f"L2 compliant_retract: {reason}", launch_queued=False)
            cur_pos = self._eef_pos_locked()
            cur_yaw = self._eef_yaw_locked()
            retreat_vec = np.array([-0.3 * dist, 0.0, dist], dtype=np.float64)
            target_pos = _clamp_xyz(cur_pos + retreat_vec)
            self._retract_traj = _SmoothTrajectory(
                waypoints=[cur_pos, target_pos],
                yaw0=cur_yaw,
                yaw1=cur_yaw,
                v0=np.zeros(3, dtype=np.float64),
                speed_mps=0.22,
                use_tail=False,
            )
            self._retract_start_sim_s = float(self._data.time)
            self._hold_xyz = cur_pos
            self._hold_yaw = cur_yaw
            self._motion_mode = "compliant_retract"
            return self._sample_robot_state_locked(now_ns())

    def hard_estop(self, reason: str = "", *, new_epoch: Optional[int] = None) -> RobotState:
        """L3 response: immediate zero-velocity brake lock (non-downgradable until clear_estop/reset)."""
        with self._lock:
            if new_epoch is not None:
                self._min_epoch_id = max(self._min_epoch_id, int(new_epoch))
            self._abort_queued_blend_locked(f"L3 hard_estop: {reason}")
            if self._active_exec is not None:
                self._finish_active_cmd_locked("aborted", f"L3 hard_estop: {reason}", launch_queued=False)
            self._retract_traj = None
            cur_pos = self._eef_pos_locked()
            cur_yaw = self._eef_yaw_locked()
            self._hold_xyz = cur_pos
            self._hold_yaw = cur_yaw
            self._data.qvel[self._qvel_x] = 0.0
            self._data.qvel[self._qvel_y] = 0.0
            self._data.qvel[self._qvel_z] = 0.0
            self._data.qvel[self._qvel_yaw] = 0.0
            self._motion_mode = "estop"
            self._apply_ctrl_locked(cur_pos, cur_yaw, self._target_gripper_width)
            return self._sample_robot_state_locked(now_ns())

    def clear_estop(self) -> RobotState:
        """Release L3 estop lock back to idle (without resetting scene objects)."""
        with self._lock:
            if self._motion_mode == "estop":
                self._motion_mode = "idle"
            return self._sample_robot_state_locked(now_ns())

    # ------------------------------------------------------------------
    # Fault Injection Hooks (Milestone 2, v1.1 & Verifier)
    # ------------------------------------------------------------------
    def inject_object_drop(self) -> Optional[str]:
        """Mid-air drop fault: physically disable active grasp weld while gripper stays closed."""
        with self._lock:
            dropped = self._held_object_name
            if dropped is None:
                return None
            eq_id = self._movable_welds.get(dropped)
            if eq_id is not None:
                self._data.eq_active[eq_id] = 0
            self._held_object_name = None
            self._latest_state = self._sample_robot_state_locked(now_ns())
            return dropped

    def inject_object_teleport(
        self, label: str, delta_xyz: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        """Physically displace a movable object's freejoint qpos in MuJoCo."""
        with self._lock:
            if label not in self._movable_freejoints:
                valid = ", ".join(sorted(self._movable_freejoints))
                raise KeyError(f"Unknown movable object {label!r}. Movable objects: {valid}")
            # If the object is currently welded to the gripper, release weld before teleporting.
            if self._held_object_name == label:
                self._release_weld_locked()
            qadr, vadr = self._movable_freejoints[label]
            spec = self._object_specs[label]
            half_h = float(spec["size_xyz"][2]) * 0.5
            dx, dy, dz = float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])
            nx = float(np.clip(self._data.qpos[qadr + 0] + dx, 0.22, 0.70))
            ny = float(np.clip(self._data.qpos[qadr + 1] + dy, -0.34, 0.34))
            nz = max(half_h, float(self._data.qpos[qadr + 2] + dz))
            self._data.qpos[qadr + 0] = nx
            self._data.qpos[qadr + 1] = ny
            self._data.qpos[qadr + 2] = nz
            self._data.qvel[vadr : vadr + 6] = 0.0
            mujoco.mj_forward(self._model, self._data)
            return (nx, ny, nz)

    def inject_force_spike(self, wrench_6d: list[float], duration_ms: float = 400.0) -> None:
        """Inject an external 6D force/torque spike into the HAL wrench sensor."""
        if len(wrench_6d) != 6:
            raise ValueError(f"wrench_6d must have length 6, got {len(wrench_6d)}")
        ts = now_ns()
        with self._lock:
            self._injected_wrench_6d = np.array([float(v) for v in wrench_6d], dtype=np.float64)
            self._injected_wrench_until_ns = ts + int(max(0.0, float(duration_ms)) * 1_000_000)
            self._latest_state = self._sample_robot_state_locked(ts)

    def inject_camera_occlusion(self, cam_name: str, duration_ms: float = 500.0) -> None:
        """Black out / occlude a camera's rendered RGB-D feed at the sensor layer."""
        if cam_name not in self._cam_ids:
            raise ValueError(f"Unknown camera {cam_name!r}; expected one of {tuple(self._cam_ids)}")
        ts = now_ns()
        until_ns = ts + int(max(0.0, float(duration_ms)) * 1_000_000)
        with self._lock:
            self._cam_occlusion_until_ns[cam_name] = until_ns

        # Immediately update the cached frame so synchronous callers observe occlusion right away.
        with self._frame_lock:
            existing = self._latest_frames.get(cam_name)
            if existing is not None:
                h, w = existing.rgb.shape[:2]
                black_rgb = np.zeros((h, w, 3), dtype=np.uint8)
                zero_depth = np.zeros((h, w), dtype=np.float32)
                ok, buf = cv2.imencode(".jpg", black_rgb, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality])
                self._latest_frames[cam_name] = RGBDFrame(
                    cam_name=cam_name,
                    monotonic_ns=ts,
                    rgb=black_rgb,
                    depth=zero_depth,
                    rgb_jpeg=buf.tobytes() if ok else b"",
                    calibration=existing.calibration,
                    frame_seq=existing.frame_seq + 1,
                )

    # ------------------------------------------------------------------
    # Goal Evaluation (Runner / Verifier ONLY — never exposed via RGB-D)
    # ------------------------------------------------------------------
    def check_goal(self) -> tuple[bool, dict[str, Any]]:
        """Evaluate the active TaskSpec's goal predicate from MuJoCo body poses."""
        with self._lock:
            return self._eval_goal_locked(self._task_spec.goal)

    def _eval_goal_locked(self, goal: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        gtype = str(goal.get("type", ""))
        if gtype == "in_zone":
            obj_name = str(goal["object"])
            zone_name = str(goal["zone"])
            obj_pos = self._data.xpos[self._object_body_ids[obj_name]].copy()
            zone_pos = self._data.xpos[self._object_body_ids[zone_name]].copy()
            xy_dist = float(np.linalg.norm(obj_pos[:2] - zone_pos[:2]))
            xy_tol = float(goal.get("xy_tol", 0.065))
            min_z = float(goal.get("min_z", 0.012))
            max_z = float(goal.get("max_z", 0.075))
            req_rel = bool(goal.get("require_released", True))
            released_ok = (not req_rel) or (self._held_object_name != obj_name)
            vz = 0.0
            if obj_name in self._movable_freejoints:
                _, vadr = self._movable_freejoints[obj_name]
                vz = abs(float(self._data.qvel[vadr + 2]))
            settled_ok = vz < 0.12
            ok = (xy_dist <= xy_tol) and (min_z <= float(obj_pos[2]) <= max_z) and released_ok and settled_ok
            return ok, {
                "type": "in_zone",
                "object": obj_name,
                "zone": zone_name,
                "xy_dist_m": round(xy_dist, 4),
                "xy_tol_m": xy_tol,
                "obj_pos": [round(float(v), 4) for v in obj_pos],
                "zone_pos": [round(float(v), 4) for v in zone_pos],
                "released_ok": released_ok,
                "settled_ok": settled_ok,
                "success": ok,
            }

        if gtype == "stacked_on":
            top_name = str(goal["top_object"])
            bot_name = str(goal["bottom_object"])
            top_pos = self._data.xpos[self._object_body_ids[top_name]].copy()
            bot_pos = self._data.xpos[self._object_body_ids[bot_name]].copy()
            xy_dist = float(np.linalg.norm(top_pos[:2] - bot_pos[:2]))
            dz = float(top_pos[2] - bot_pos[2])
            xy_tol = float(goal.get("xy_tol", 0.040))
            min_dz = float(goal.get("min_dz", 0.036))
            max_dz = float(goal.get("max_dz", 0.062))
            req_rel = bool(goal.get("require_released", True))
            released_ok = (not req_rel) or (self._held_object_name != top_name)
            ok = (xy_dist <= xy_tol) and (min_dz <= dz <= max_dz) and released_ok
            return ok, {
                "type": "stacked_on",
                "top_object": top_name,
                "bottom_object": bot_name,
                "xy_dist_m": round(xy_dist, 4),
                "dz_m": round(dz, 4),
                "top_pos": [round(float(v), 4) for v in top_pos],
                "bottom_pos": [round(float(v), 4) for v in bot_pos],
                "released_ok": released_ok,
                "success": ok,
            }

        if gtype == "all_of":
            sub_results: list[dict[str, Any]] = []
            all_ok = True
            for sub in goal.get("subgoals", []):
                sub_ok, sub_info = self._eval_goal_locked(sub)
                all_ok = all_ok and sub_ok
                sub_results.append(sub_info)
            return all_ok, {"type": "all_of", "subgoals": sub_results, "success": all_ok}

        return False, {"error": f"Unknown goal type {gtype!r}"}

    # Context-manager convenience so tests & runners never leak EGL threads.
    def __enter__(self) -> "MuJoCoWallClockHAL":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
