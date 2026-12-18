"""Real ``rua_harness.kernel.host.Kernel`` subprocess bridge for Async-RUA v1.3 Mode A.

Replaces lossy AST lowering with a genuine isolated persistent Python sandbox
subprocess (Landlock + seccomp + persistent namespace across turns) whose
``robot.*`` RPC calls are translated directly onto Async-RUA's ``RobotHAL``,
``PerceptionSource``, ``EpochFlushGuard``, and ``EventRecorder``.

Key invariants:
- Persistent Python state (variables, ``def``, ``for``, ``if``, ``break``,
  ``try/except``, ``np``, ``math``, ``cv2``, ``random``) survives natively across
  turns inside the confined ``rua_harness.kernel.worker`` subprocess.
- Zero GT peeking: ``robot.look()``, ``robot.find()``, ``robot.measure()``,
  ``robot.image()``, ``robot.depth()``, ``robot.to_world()``, and
  ``robot.to_pixel()`` read strictly from ``PerceptionSource`` and rendered
  ``RGBDFrame``s.
- Exact Fast-RUA units: ``robot.gripper(opening)`` maps ``'open' -> 1.0 -> 0.08 m``,
  ``'close' -> 0.0 -> 0.0 m``, and normalized ``0..1 -> opening * finger_stroke_m``;
  ``robot.wait(steps)`` waits ``steps * 0.05 s``; ``robot.goto(..., dry_run=True)``
  performs a real workspace-bounds reachability check without moving.
- Fail-safe epoch flush interruption: if ``flush_guard.epoch_id != cell_epoch``
  before or during any motion/gripper/wait call, ``dispatch`` immediately raises
  ``CallFailed("Blocked", "ABORTED_BY_FLUSH(...)")`` so the remainder of the
  running Python cell (e.g. a trailing ``robot.gripper("open")``) NEVER executes.
"""

from __future__ import annotations

import ast
import asyncio
import importlib
import inspect
import itertools
import logging
import math
import re
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from async_rua.contracts.interfaces import (
    EventRecorder,
    FlushController,
    PerceptionSource,
    RobotHAL,
)
from async_rua.contracts.types import (
    ActionCommand,
    CameraCalibration,
    CommandResult,
    FlushEvent,
    RGBDFrame,
    RobotState,
    SceneObject,
    TIER2_BARRIER_MAX_SPEED_MPS,
    make_id,
    now_ns,
)
from async_rua.flush_guard.epoch_guard import DEFAULT_WORKSPACE_BOUNDS
from async_rua.perception_daemon import geometry_3d as _geometry_3d
from async_rua.perception_daemon.geometry_3d import (
    MIN_PIXELS,
    FusedObservation3D,
    LOW_Q,
    ROUND_RATIO,
    ViewDetection3D,
    back_project_depth_image,
    back_project_mask,
    estimate_3d_box_and_centroid,
    estimate_surrounding_ring_z,
    fuse_multiview_detections,
)
from async_rua.primitives.library import PRIMITIVE_REGISTRY

logger = logging.getLogger(__name__)


def ensure_rua_harness_on_path() -> Path:
    """Ensure `<repo_root>/harness/src` is importable on `sys.path` and return it."""
    harness_src = Path(__file__).resolve().parents[2] / "harness" / "src"
    if harness_src.is_dir():
        src_str = str(harness_src)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)
    return harness_src


ensure_rua_harness_on_path()

from rua_harness.benches import pose as rua_pose  # noqa: E402
from rua_harness.benches import results as BR  # noqa: E402
from rua_harness.kernel.host import CallFailed, CellResult, Kernel, Stop  # noqa: E402
from rua_harness.robot import results as RR  # noqa: E402
from rua_harness.vision import overlay as rua_overlay  # noqa: E402

#: Default single-arm proxy matching `harness/prompts/libero_concise/system.md`.
DEFAULT_SANDBOX_PROXY: str = "rua_harness.benches.libero.proxy"
#: Dual-arm RoboDojo proxy (supported when explicitly selected).
DUAL_ARM_SANDBOX_PROXY: str = "rua_harness.robot.proxy"

#: Fast-RUA control step duration (20 Hz LIBERO OSC_POSE = 0.05 s/step).
DEFAULT_STEP_S: float = 0.05
#: Default Panda parallel gripper full opening stroke (m).
DEFAULT_FINGER_STROKE_M: float = 0.08
#: Legal Fast-RUA speed bounds in m/s (`arm.py: MIN_SPEED=0.01, ARM_SPEED=0.25`).
MIN_SPEED_MPS: float = 0.01
MAX_SPEED_MPS: float = 0.25
#: Maximum control steps accepted by `robot.wait(n)` (matching `armhost.py:WAIT_MAX`).
MAX_WAIT_STEPS: int = 400
#: Maximum single `wait` primitive chunk accepted by `PRIMITIVE_REGISTRY["wait"]`.
_MAX_WAIT_PRIMITIVE_S: float = 10.0
#: Maximum cached `(Mask, RGBDFrame)` records retained per episode (matching `rgbd.py:KEEP_MASKS`).
_KEEP_MASKS: int = 400

_GRIP_WORDS: dict[str, float] = {"open": 1.0, "close": 0.0, "closed": 0.0}
_CAM_ALIASES: dict[str, str] = {
    "agent": "agentview",
    "agent_view": "agentview",
    "front": "agentview",
    "head": "agentview",
    "eye_in_hand": "wrist",
    "robot0_eye_in_hand": "wrist",
    "hand": "wrist",
    "left_wrist": "wrist",
    "right_wrist": "wrist",
}
_POSITIONAL_HINTS: frozenset[str] = frozenset(
    {"left", "right", "front", "near", "back", "far", "rear", "top", "upper", "bottom", "lower", "nearest", "closest"}
)
_STOP_WORDS: frozenset[str] = frozenset({"the", "a", "an", "of", "on", "in", "at", "to", "one", "object", "item"})
_COLOR_WORDS: frozenset[str] = frozenset(
    {"red", "blue", "green", "yellow", "orange", "purple", "white", "black", "brown", "pink", "gray", "grey", "cyan"}
)


def _fmt_pose(pose: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(v):.4f}" for v in pose) + "]"


def _wrap_rad(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _wrap_deg(deg: float) -> float:
    return math.degrees(_wrap_rad(math.radians(deg)))


def _quat_xyzw_to_rot(quat_xyzw: Sequence[float]) -> Optional[np.ndarray]:
    """Convert unit quaternion ``[qx, qy, qz, qw]`` to a 3x3 rotation matrix."""
    if len(quat_xyzw) < 4:
        return None
    qx, qy, qz, qw = (float(quat_xyzw[i]) for i in range(4))
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-8:
        return None
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qw * qz),
                2.0 * (qx * qz + qw * qy),
            ],
            [
                2.0 * (qx * qy + qw * qz),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qw * qx),
            ],
            [
                2.0 * (qx * qz - qw * qy),
                2.0 * (qy * qz + qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )


def _quat_xyzw_to_yaw_deg(quat_xyzw: Sequence[float], fallback_yaw_deg: float = 0.0) -> float:
    """Extract tool yaw (deg) from `[qx, qy, qz, qw]` using `pose.shown_angles` (`FOLD_DEG=10°`).

    Delegates to ``rua_harness.benches.pose.shown_angles(rot)`` so orientations within
    ``FOLD_DEG = 10.0°`` of vertical fold roll into yaw (avoiding ±180° yaw jumps from
    small 1-2° tilts off pitch=90°), while preserving exact yaw for non-vertical LIBERO
    and MuJoCo poses (including ``[cos(yaw/2), sin(yaw/2), 0, 0]``).
    """
    rot = _quat_xyzw_to_rot(quat_xyzw)
    if rot is None:
        return fallback_yaw_deg
    _, yaw_deg, _ = rua_pose.shown_angles(rot)
    return round(_wrap_deg(float(yaw_deg)), 1)


def _normalize_text(text: str) -> str:
    return " ".join(
        text.lower().replace("_", " ").replace("-", " ").replace("/", " ").split()
    )


def _parse_query_tokens(query: str) -> tuple[list[str], Optional[str]]:
    norm = _normalize_text(query)
    raw_tokens = [tok for tok in norm.split() if tok and tok not in _STOP_WORDS]
    hint: Optional[str] = None
    semantic: list[str] = []
    for tok in raw_tokens:
        if tok in _POSITIONAL_HINTS and hint is None:
            hint = tok
        else:
            semantic.append(tok)
    if not semantic and hint is not None:
        semantic = [hint]
    return semantic, hint


def _score_label_match(query_tokens: list[str], raw_query_norm: str, label: str) -> float:
    label_norm = _normalize_text(label)
    if not label_norm:
        return 0.0
    if raw_query_norm == label_norm:
        return 100.0
    query_joined = " ".join(query_tokens)
    if query_joined and query_joined == label_norm:
        return 98.0
    if query_joined and (query_joined in label_norm or label_norm in query_joined):
        return 82.0
    label_tokens = [t for t in label_norm.split() if t and t not in _STOP_WORDS]
    if not label_tokens or not query_tokens:
        return 0.0
    q_set = set(query_tokens)
    l_set = set(label_tokens)
    overlap = q_set & l_set
    if not overlap:
        # Substring token prefix check (e.g. "cyl" -> "cylinder", "cubes" -> "cube").
        fuzzy = 0
        for qt in q_set:
            if any(
                (len(qt) >= 3 and (qt in lt or lt in qt))
                for lt in l_set
                if len(lt) >= 3
            ):
                fuzzy += 1
        if fuzzy == 0:
            return 0.0
        overlap_ratio = fuzzy / max(len(q_set), 1)
    else:
        overlap_ratio = len(overlap) / max(len(q_set), 1)

    # Color mismatch guard: if the query explicitly asks for a color and the object
    # has a different explicit color, reject the match.
    q_colors = q_set & _COLOR_WORDS
    l_colors = l_set & _COLOR_WORDS
    if q_colors and l_colors and not (q_colors & l_colors):
        return 0.0

    jaccard = len(overlap) / max(len(q_set | l_set), 1)
    return 40.0 * overlap_ratio + 35.0 * jaccard


def _parse_opening(value: Any) -> float:
    """Parse Fast-RUA gripper opening: `'open' -> 1.0`, `'close' -> 0.0`, float in `[0.0, 1.0]`."""
    if isinstance(value, str):
        key = value.strip().lower()
        if key not in _GRIP_WORDS:
            raise CallFailed("ValueError", "an opening is 'open', 'close' or a number 0..1")
        return _GRIP_WORDS[key]
    if isinstance(value, bool):
        raise CallFailed("ValueError", "an opening is 'open', 'close' or a number 0..1")
    try:
        g = float(value)
    except (TypeError, ValueError):
        raise CallFailed("ValueError", "an opening is 'open', 'close' or a number 0..1") from None
    if not (math.isfinite(g) and 0.0 <= g <= 1.0):
        raise CallFailed("ValueError", "an opening is 'open', 'close' or a number 0..1")
    return g


def _parse_point(value: Any) -> np.ndarray:
    """Convert tuple/list/ndarray/Thing/Spot/Move/Status into a finite 3D numpy point."""
    if isinstance(value, RR.Thing):
        value = value.center
    elif isinstance(value, RR.Spot):
        if value.xyz is None:
            raise CallFailed("NotFound", f"the Spot has no world point: {value.warning}")
        value = value.xyz
    elif isinstance(value, (BR.Move, BR.Status, RR.Move, RR.Status, RR.ArmStatus)):
        value = value.at
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise CallFailed("ValueError", "a point is three numbers (x, y, z) in metres") from None
    if arr.size != 3 or not bool(np.all(np.isfinite(arr))):
        raise CallFailed("ValueError", "a point is three numbers (x, y, z) in metres")
    return arr


def _parse_vector(value: Any, name: str) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise CallFailed("ValueError", f"{name} is three numbers (dx, dy, dz) in metres") from None
    if arr.size != 3 or not bool(np.all(np.isfinite(arr))):
        raise CallFailed("ValueError", f"{name} is three numbers (dx, dy, dz) in metres")
    return arr


def _parse_axis(value: Any) -> np.ndarray:
    if isinstance(value, str):
        named = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
        key = value.strip().lower().lstrip("+-")
        if key not in named:
            raise CallFailed("ValueError", "arc(axis=...): 'x', 'y', 'z' or a direction (ax, ay, az)")
        v = np.asarray(named[key], dtype=np.float64)
        return -v if value.strip().startswith("-") else v
    v = _parse_vector(value, "axis")
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        raise CallFailed("ValueError", "arc(axis=...): the direction must not be zero")
    return v / n


def _parse_optional_float(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise CallFailed("ValueError", f"{name} must be a number")
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise CallFailed("ValueError", f"{name} must be a number") from None
    if not math.isfinite(f):
        raise CallFailed("ValueError", f"{name} must be finite")
    return f


def _encode_rgb_jpeg(rgb: np.ndarray, quality: int = 88) -> bytes:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return rua_overlay.jpeg(arr, quality=quality)
    return buf.tobytes()


def _decode_jpeg_rgb(data: bytes) -> Optional[np.ndarray]:
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _project_world_point(xyz: Sequence[float], cal: CameraCalibration) -> Optional[tuple[float, float]]:
    """Project a 3D world point into pixel (u, v) using OpenGL/MuJoCo camera extrinsics (-z forward, +y up)."""
    c2w = np.asarray(cal.extrinsic_c2w, dtype=np.float64)
    if c2w.shape != (4, 4):
        return None
    rot = c2w[:3, :3]
    origin = c2w[:3, 3]
    p_world = np.asarray([float(xyz[0]), float(xyz[1]), float(xyz[2])], dtype=np.float64)
    p_cam = rot.T @ (p_world - origin)
    depth = -float(p_cam[2])
    if depth <= 1e-4:
        return None
    u = float(cal.cx) + float(cal.fx) * (float(p_cam[0]) / depth)
    v = float(cal.cy) - float(cal.fy) * (float(p_cam[1]) / depth)
    if not (0.0 <= u < float(cal.width) and 0.0 <= v < float(cal.height)):
        return None
    return (u, v)


def _unproject_pixel(
    u: float,
    v: float,
    cal: CameraCalibration,
    *,
    depth_m: Optional[float] = None,
    plane_z: Optional[float] = None,
) -> Optional[tuple[float, float, float]]:
    """Unproject pixel (u, v) to a 3D world point via metric depth or z-plane intersection."""
    c2w = np.asarray(cal.extrinsic_c2w, dtype=np.float64)
    if c2w.shape != (4, 4):
        return None
    rot = c2w[:3, :3]
    origin = c2w[:3, 3]
    local_dir = np.array(
        [(float(u) - float(cal.cx)) / max(float(cal.fx), 1e-6),
         -(float(v) - float(cal.cy)) / max(float(cal.fy), 1e-6),
         -1.0],
        dtype=np.float64,
    )
    world_dir = rot @ local_dir
    if plane_z is not None:
        if abs(float(world_dir[2])) < 1e-8:
            return None
        t = (float(plane_z) - float(origin[2])) / float(world_dir[2])
        if t <= 0.0:
            return None
        p = origin + world_dir * t
        return (float(p[0]), float(p[1]), float(p[2]))
    if depth_m is None or not math.isfinite(depth_m) or depth_m <= 1e-4:
        return None
    # depth_m is distance along the camera optical axis (-z in OpenGL frame).
    p = origin + world_dir * float(depth_m)
    return (float(p[0]), float(p[1]), float(p[2]))


def _move_to_registry_min_speed() -> float:
    spec = PRIMITIVE_REGISTRY.get("move_to")
    if spec is not None:
        for arg in spec.args:
            if arg.name == "speed_mps" and arg.min_value is not None:
                return float(arg.min_value)
    return MIN_SPEED_MPS


# ---------------------------------------------------------------------------
# v1.5 End-of-cell lookahead: RPC classification & static cell analysis
# ---------------------------------------------------------------------------

#: Robot RPCs that move the arm/gripper or consume control steps (aliases included).
MUTATING_RPCS: frozenset[str] = frozenset(
    {"goto", "move", "move_to", "arc", "gripper", "grip", "home", "wait"}
)
#: Cheap read-only RPCs that may run after the lookahead fired without invalidating it
#: (their results can only restate what the lookahead preview — including near-landing RGB frames
#: for trailing `robot.look()` — already gave the model).
LOOKAHEAD_HARMLESS_RPCS: frozenset[str] = frozenset(
    {"state", "pose", "task", "things", "camera", "to_pixel", "look"}
)
#: Default lookahead window: fire when the final motion has at most this much time left.
DEFAULT_LOOKAHEAD_WINDOW_MS: float = 1200.0
#: EEF speed below which a T1 motion counts as "landing" (m/s).
DEFAULT_LOOKAHEAD_SPEED_MPS: float = 0.08
#: Minimum progress of a T2 barrier (gripper) primitive before lookahead may fire.
DEFAULT_LOOKAHEAD_T2_PROGRESS: float = 0.45

_LOOKAHEAD_SEQ = itertools.count(1)


def estimate_static_mutating_rpc_count(code: str) -> Optional[int]:
    """Count top-level straight-line ``robot.<mutating>(...)`` calls in ``code``.

    Returns ``None`` when the count cannot be known statically (syntax error, robot
    motions inside loops / conditionals / try blocks / function bodies / comprehensions,
    or motions issued through user-defined helpers), in which case lookahead falls back to
    firing on every motion and relies on post-lookahead RPC invalidation.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None

    count = 0
    compound = (
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.If,
        ast.Try,
        ast.With,
        ast.AsyncWith,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.Lambda,
        ast.ClassDef,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
        ast.IfExp,
    )
    try_star = getattr(ast, "TryStar", None)
    if try_star is not None:
        compound = compound + (try_star,)
    match_node = getattr(ast, "Match", None)
    if match_node is not None:
        compound = compound + (match_node,)

    def _visit(node: ast.AST, nested: bool) -> bool:
        nonlocal count
        for child in ast.iter_child_nodes(node):
            child_nested = nested or isinstance(child, compound)
            if isinstance(child, ast.Call):
                fn = child.func
                if (
                    isinstance(fn, ast.Attribute)
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "robot"
                    and fn.attr in MUTATING_RPCS
                ):
                    if child_nested:
                        return False
                    count += 1
                elif isinstance(fn, ast.Name) and fn.id not in _SAFE_BUILTIN_CALLS:
                    # User-defined helper (possibly from an earlier cell) may move the robot.
                    return False
            if not _visit(child, child_nested):
                return False
        return True

    if not _visit(tree, False):
        return None
    return count


_SAFE_BUILTIN_CALLS: frozenset[str] = frozenset(
    {
        "print", "len", "range", "min", "max", "abs", "round", "float", "int", "str",
        "list", "tuple", "dict", "set", "sorted", "sum", "any", "all", "zip", "enumerate",
        "isinstance", "bool", "repr", "format", "map", "filter", "reversed", "hasattr",
        "getattr", "type",
    }
)


# ---------------------------------------------------------------------------
# v1.5 Held-object masking & spatial disambiguation (graceful runtime imports)
# ---------------------------------------------------------------------------


def _resolve_perception_helper(name: str) -> Optional[Callable[..., Any]]:
    """Find an optional `v15-perception` helper at call time (works before/after it merges)."""
    fn = getattr(_geometry_3d, name, None)
    if callable(fn):
        return fn
    for mod_name in ("async_rua.perception_daemon", "async_rua.perception_daemon.object_registry"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    return None


def local_held_object_mask(
    frame: RGBDFrame,
    state: RobotState,
    *,
    radius_m: float = 0.075,
    below_m: float = 0.14,
    above_m: float = 0.04,
    floor_z: float = 0.035,
) -> Optional[np.ndarray]:
    """Fallback held-object mask: pixels whose depth hits a TCP-centred vertical capsule.

    The capsule spans ``[max(eef_z - below_m, floor_z), eef_z + above_m]`` within
    ``radius_m`` of the TCP axis, so an object hanging from the fingers is masked while the
    tabletop / plate surfaces underneath (below ``floor_z``) never are.
    """
    if frame is None or frame.depth is None or len(state.eef_pose) < 3:
        return None
    try:
        world, valid = back_project_depth_image(np.asarray(frame.depth), frame.calibration)
    except Exception:
        return None
    ex, ey, ez = (float(state.eef_pose[0]), float(state.eef_pose[1]), float(state.eef_pose[2]))
    dx = world[..., 0] - np.float32(ex)
    dy = world[..., 1] - np.float32(ey)
    wz = world[..., 2]
    z_lo = max(ez - float(below_m), float(floor_z))
    z_hi = ez + float(above_m)
    if z_hi <= z_lo:
        return None
    held = valid & ((dx * dx + dy * dy) <= np.float32(radius_m * radius_m)) & (wz >= z_lo) & (wz <= z_hi)
    if not bool(np.any(held)):
        return held
    held = cv2.dilate(held.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & valid
    return held


_REL_STOP = r"(?= and | on | in | to | from | onto | into |,|\.|$)"
_REL_BETWEEN_RE = re.compile(r"\bbetween (?:the )?(.+?) and (?:the )?(.+?)" + _REL_STOP)
_REL_NEXT_RE = re.compile(r"\b(?:next to|beside|near|nearest to|close to|by) (?:the )?(.+?)" + _REL_STOP)
_REL_ON_RE = re.compile(r"^(?:sitting |placed |resting )?(?:on top of|on|atop) (?:the )?(.+?)" + _REL_STOP)
_REL_SPLIT_RE = re.compile(
    r"\s+(?=(?:between|next to|beside|near|nearest to|close to|on top of|atop|on the)\b)"
)
_INSTR_CUT_RE = re.compile(
    r"\s+and\s+(?:then\s+)?(?:place|put|pick|move|push|open|close|turn|stack|lift|drop|set|insert)\b|,|;|\."
)
_DIRECTION_WORDS: dict[str, str] = {
    "left": "left",
    "leftmost": "left",
    "right": "right",
    "rightmost": "right",
    "front": "front",
    "back": "back",
    "rear": "back",
    "far": "back",
    "center": "center",
    "centre": "center",
    "middle": "center",
}


def split_relational_query(query: str) -> tuple[str, Optional[str]]:
    """Split ``"black bowl between the plate and the ramekin"`` into head & relation clause."""
    norm = _normalize_text(query)
    parts = _REL_SPLIT_RE.split(norm, maxsplit=1)
    if len(parts) == 2 and parts[0].strip():
        return parts[0].strip(), parts[1].strip()
    return norm, None


def _instruction_context_for(head: str, instruction: str) -> Optional[str]:
    """Return the descriptive clause right after (or the adjective right before) ``head``."""
    instr = _normalize_text(instruction)
    head_tokens = [t for t in head.split() if t not in _STOP_WORDS]
    if not instr or not head_tokens:
        return None
    noun = head_tokens[-1]
    best: Optional[str] = None
    for m in re.finditer(r"\b" + re.escape(noun) + r"s?\b", instr):
        before = instr[: m.start()].split()
        after = instr[m.end():].strip()
        cut = _INSTR_CUT_RE.search(" " + after)
        clause = (" " + after)[: cut.start()].strip() if cut else after
        prev = before[-1] if before else ""
        prev2 = before[-2] if len(before) >= 2 else ""
        pieces: list[str] = []
        for w in (prev, prev2):
            if w in _DIRECTION_WORDS:
                pieces.append(w)
        if clause:
            pieces.append(clause)
        if pieces:
            best = " ".join(pieces)
            break
    return best


def _has_spatial_cue(text: Optional[str]) -> bool:
    if not text:
        return False
    if _REL_BETWEEN_RE.search(text) or _REL_NEXT_RE.search(text) or _REL_ON_RE.search(text):
        return True
    return any(w in _DIRECTION_WORDS for w in text.split())


def _xy(item: Any) -> tuple[float, float]:
    p = item.pos_xyz
    return float(p[0]), float(p[1])


def _ref_objects(phrase: str, all_objects: Sequence[Any], exclude_ids: set[int]) -> list[Any]:
    tokens, _ = _parse_query_tokens(phrase)
    norm = _normalize_text(phrase)
    scored = []
    for obj in all_objects:
        if id(obj) in exclude_ids:
            continue
        s = _score_label_match(tokens, norm, str(getattr(obj, "label", "")))
        if s > 0.0:
            scored.append((s, obj))
    if not scored:
        return []
    best = max(s for s, _ in scored)
    return [o for s, o in scored if s >= best - 10.0]


def local_rank_by_spatial_relation(
    candidates: Sequence[Any],
    relation_text: str,
    all_objects: Sequence[Any],
) -> Optional[list[Any]]:
    """Rank ``candidates`` (anything with ``pos_xyz``) by a LIBERO spatial relation.

    Supports ``between A and B``, ``next to / near / beside X``, ``on X`` and the benchmark
    directions ``left = -y``, ``right = +y``, ``front = +x``, ``back = -x``, ``center``.
    Returns ``None`` when the relation cannot be grounded (unknown reference objects).
    """
    cands = list(candidates)
    if len(cands) <= 1 or not relation_text:
        return None
    rel = _normalize_text(relation_text)
    cand_ids = {id(c) for c in cands}
    pool = list(all_objects) if all_objects else []

    m = _REL_BETWEEN_RE.search(rel)
    if m:
        refs_a = _ref_objects(m.group(1), pool, cand_ids)
        refs_b = _ref_objects(m.group(2), pool, cand_ids)
        if refs_a and refs_b:
            def _between_cost(c: Any) -> float:
                cx, cy = _xy(c)
                best = math.inf
                for a in refs_a:
                    for b in refs_b:
                        if a is b:
                            continue
                        ax, ay = _xy(a)
                        bx, by = _xy(b)
                        best = min(best, math.hypot(cx - 0.5 * (ax + bx), cy - 0.5 * (ay + by)))
                return best
            return sorted(cands, key=_between_cost)

    m = _REL_NEXT_RE.search(rel)
    if m:
        refs = _ref_objects(m.group(1), pool, cand_ids)
        if refs:
            return sorted(
                cands,
                key=lambda c: min(math.hypot(_xy(c)[0] - _xy(r)[0], _xy(c)[1] - _xy(r)[1]) for r in refs),
            )

    m = _REL_ON_RE.search(rel)
    if m:
        refs = _ref_objects(m.group(1), pool, cand_ids)
        if refs:
            def _on_cost(c: Any) -> float:
                cz = float(c.pos_xyz[2])
                best = math.inf
                for r in refs:
                    d = math.hypot(_xy(c)[0] - _xy(r)[0], _xy(c)[1] - _xy(r)[1])
                    if cz < float(r.pos_xyz[2]):
                        d += 0.25
                    best = min(best, d)
                return best
            return sorted(cands, key=_on_cost)

    words = rel.split()
    direction = next((_DIRECTION_WORDS[w] for w in words if w in _DIRECTION_WORDS), None)
    if direction == "left":
        return sorted(cands, key=lambda c: float(c.pos_xyz[1]))
    if direction == "right":
        return sorted(cands, key=lambda c: -float(c.pos_xyz[1]))
    if direction == "front":
        return sorted(cands, key=lambda c: -float(c.pos_xyz[0]))
    if direction == "back":
        return sorted(cands, key=lambda c: float(c.pos_xyz[0]))
    if direction == "center":
        ref_pool = pool or cands
        mx = sum(_xy(o)[0] for o in ref_pool) / len(ref_pool)
        my = sum(_xy(o)[1] for o in ref_pool) / len(ref_pool)
        return sorted(cands, key=lambda c: math.hypot(_xy(c)[0] - mx, _xy(c)[1] - my))
    return None


@dataclass(slots=True)
class SandboxCellOutcome:
    """Result & real-time telemetry returned by `AsyncKernelSession.run_cell()`."""

    output: str
    error: Optional[str]
    stopped: bool = False
    restarted: bool = False
    flushed: bool = False
    flush_event: Optional[FlushEvent] = None
    pictures: list[tuple[str, bytes]] = field(default_factory=list)
    picture_captions: list[str] = field(default_factory=list)
    commands_dispatched: int = 0
    idle_gaps_ms: list[float] = field(default_factory=list)
    goal_reached: bool = False
    estop_latched: bool = False
    elapsed_s: float = 0.0
    calls: list[dict[str, Any]] = field(default_factory=list)
    #: v1.5 end-of-cell lookahead telemetry for this cell.
    lookahead_fires: int = 0
    lookahead_valid_seq: Optional[int] = None
    post_lookahead_rpc_called: bool = False
    mutating_rpcs: int = 0


class AsyncRobotDispatch:
    """Translates every ``rua_harness`` ``robot.*`` RPC onto Async-RUA HAL + Perception + FlushGuard."""

    def __init__(
        self,
        *,
        hal: RobotHAL,
        perception: PerceptionSource,
        flush_guard: FlushController,
        recorder: Optional[EventRecorder] = None,
        task_instruction: str = "",
        task_name: Optional[str] = None,
        step_s: float = DEFAULT_STEP_S,
        finger_stroke_m: float = DEFAULT_FINGER_STROKE_M,
        step_limit: Optional[int] = None,
        home_xyz: Optional[tuple[float, float, float]] = None,
        home_angles: tuple[float, float, float] = (90.0, 0.0, 0.0),
        dual_arm: bool = False,
        poll_interval_s: float = 0.01,
        motion_timeout_s: float = 12.0,
        barrier_settle_timeout_s: float = 1.5,
        jpeg_quality: int = 88,
        table_z: float = 0.0,
        on_motion_lookahead: Optional[Callable[[dict[str, Any]], None]] = None,
        on_lookahead_invalidated: Optional[Callable[[dict[str, Any]], None]] = None,
        lookahead_window_ms: float = DEFAULT_LOOKAHEAD_WINDOW_MS,
        lookahead_speed_mps: float = DEFAULT_LOOKAHEAD_SPEED_MPS,
        lookahead_t2_progress: float = DEFAULT_LOOKAHEAD_T2_PROGRESS,
        lookahead_max_per_cell: int = 3,
        held_object_masking: bool = True,
    ) -> None:
        self.hal = hal
        self.perception = perception
        self.flush_guard = flush_guard
        self.recorder = recorder
        self.task_instruction = str(task_instruction)
        self.task_name = task_name
        self.step_s = float(step_s)
        self.finger_stroke_m = float(finger_stroke_m)
        self.step_limit = step_limit
        self.dual_arm = bool(dual_arm)
        self.poll_interval_s = max(0.002, float(poll_interval_s))
        self.motion_timeout_s = max(0.5, float(motion_timeout_s))
        self.barrier_settle_timeout_s = max(0.1, float(barrier_settle_timeout_s))
        self.jpeg_quality = int(jpeg_quality)
        self.table_z = float(table_z)
        self.held_object_masking = bool(held_object_masking)

        # v1.5 end-of-cell lookahead hooks (callbacks run on the kernel RPC thread: they
        # must be thread-safe and non-blocking, e.g. `loop.call_soon_threadsafe(...)`).
        self.on_motion_lookahead = on_motion_lookahead
        self.on_lookahead_invalidated = on_lookahead_invalidated
        self.lookahead_window_ms = max(0.0, float(lookahead_window_ms))
        self.lookahead_speed_mps = max(0.0, float(lookahead_speed_mps))
        self.lookahead_t2_progress = float(lookahead_t2_progress)
        self.lookahead_max_per_cell = max(0, int(lookahead_max_per_cell))

        if home_xyz is not None:
            self.home_xyz = (float(home_xyz[0]), float(home_xyz[1]), float(home_xyz[2]))
        else:
            try:
                st0 = self.hal.get_state()
                self.home_xyz = (
                    float(st0.eef_pose[0]),
                    float(st0.eef_pose[1]),
                    float(st0.eef_pose[2]),
                )
            except Exception:
                self.home_xyz = (0.35, 0.0, 0.28)
        self.home_angles = (float(home_angles[0]), float(home_angles[1]), float(home_angles[2]))

        # Episode-persistent robot state
        self._asked_angles: tuple[float, float, float] = self.home_angles
        self._grip_goal: float = 1.0
        self._holding: Optional[bool] = False
        self._steps_used: int = 0
        self._last_cmd_finish_ns: Optional[int] = None
        self._things_by_id: dict[int, RR.Thing] = {}
        self._obj_id_to_thing_id: dict[str, int] = {}
        self._next_thing_id: int = 1
        self._next_mask_id: int = 1
        self._masks_by_id: dict[int, RR.Mask] = {}
        self._mask_records: OrderedDict[int, tuple[RR.Mask, Optional[RGBDFrame]]] = OrderedDict()

        # Per-cell transient state (reset in `begin_cell`)
        self._cell_epoch: int = int(self.flush_guard.epoch_id)
        self.pending_pictures: list[tuple[str, bytes]] = []
        self.pending_picture_captions: list[str] = []
        self._cell_commands_dispatched: int = 0
        self._cell_idle_gaps_ms: list[float] = []
        self._cell_flushed: bool = False
        self._cell_flush_event: Optional[FlushEvent] = None
        self._cell_goal_reached: bool = False
        self._cell_estop_latched: bool = False
        self._cell_stop_reason: Optional[str] = None

        # Per-cell lookahead state (reset in `begin_cell`)
        self._cell_lookahead_enabled: bool = False
        self._cell_expected_mutating_rpcs: Optional[int] = None
        self._cell_mutating_rpcs: int = 0
        self._cell_lookahead_fires: int = 0
        self._cell_lookahead_active: Optional[dict[str, Any]] = None
        self._lookahead_eligible_depth: int = 0
        self._lookahead_suppress: int = 0
        self._motion_t0: float = 0.0
        self.post_lookahead_rpc_called: bool = False

    # ------------------------------------------------------------------
    # Cell lifecycle & recorder helpers
    # ------------------------------------------------------------------

    def begin_cell(
        self,
        epoch_id: int,
        *,
        lookahead: bool = False,
        expected_mutating_rpcs: Optional[int] = None,
    ) -> None:
        """Reset per-cell buffers and pin this cell to `epoch_id`.

        ``lookahead=True`` arms end-of-cell lookahead for this cell; when
        ``expected_mutating_rpcs`` is known (straight-line cell) it only fires on the last
        statically-known motion, otherwise on any motion (invalidated by later RPCs).
        """
        self._cell_lookahead_enabled = bool(lookahead) and self.on_motion_lookahead is not None
        self._cell_expected_mutating_rpcs = (
            int(expected_mutating_rpcs) if expected_mutating_rpcs is not None else None
        )
        self._cell_mutating_rpcs = 0
        self._cell_lookahead_fires = 0
        self._cell_lookahead_active = None
        self._lookahead_eligible_depth = 0
        self._lookahead_suppress = 0
        self.post_lookahead_rpc_called = False
        self._cell_epoch = int(epoch_id)
        self.pending_pictures = []
        self.pending_picture_captions = []
        self._cell_commands_dispatched = 0
        self._cell_idle_gaps_ms = []
        self._cell_flushed = False
        self._cell_flush_event = None
        self._cell_goal_reached = False
        self._cell_estop_latched = False
        self._cell_stop_reason = None

    def _steps_left(self) -> Optional[int]:
        if self.step_limit is None:
            return None
        return max(0, int(self.step_limit) - int(self._steps_used))

    def _hal_sim_steps(self) -> Optional[int]:
        val = getattr(self.hal, "sim_step_count", None)
        if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            return int(val)
        return None

    def _compute_steps_used(self, sim_steps_before: Optional[int], elapsed_s: float) -> int:
        sim_steps_after = self._hal_sim_steps()
        if (
            sim_steps_before is not None
            and sim_steps_after is not None
            and sim_steps_after >= sim_steps_before
        ):
            delta = sim_steps_after - sim_steps_before
            if delta > 0:
                return delta
        return max(1, int(round(elapsed_s / self.step_s)))

    def _record(self, stream: Any, event_type: str, payload: dict[str, Any]) -> None:
        if self.recorder is not None:
            try:
                self.recorder.record(stream, event_type, int(self.flush_guard.epoch_id), payload)
            except Exception:
                logger.exception("Recorder failed for %s/%s", stream, event_type)

    # ------------------------------------------------------------------
    # v1.5 End-of-cell skydive lookahead
    # ------------------------------------------------------------------

    @property
    def lookahead_active_seq(self) -> Optional[int]:
        """Sequence number of the still-valid lookahead fired in this cell (if any)."""
        act = self._cell_lookahead_active
        return int(act["seq"]) if act is not None else None

    def _invalidate_lookahead(self, reason: str, *, post_rpc: bool) -> None:
        act = self._cell_lookahead_active
        if act is None:
            return
        self._cell_lookahead_active = None
        if post_rpc:
            self.post_lookahead_rpc_called = True
        payload = {
            "seq": int(act["seq"]),
            "cmd_id": act.get("cmd_id"),
            "reason": reason,
            "post_lookahead_rpc": bool(post_rpc),
        }
        self._record("scheduler", "lookahead_invalidated", payload)
        cb = self.on_lookahead_invalidated
        if cb is not None:
            try:
                cb(payload)
            except Exception:
                logger.exception("on_lookahead_invalidated callback failed")

    def _maybe_fire_lookahead(self, cmd: ActionCommand, state: RobotState) -> None:
        """Fire `on_motion_lookahead` once the cell's (likely) final motion is landing."""
        if not self._cell_lookahead_enabled or self.on_motion_lookahead is None:
            return
        if self._lookahead_eligible_depth <= 0 or self._lookahead_suppress > 0:
            return
        if self._cell_lookahead_active is not None or self.post_lookahead_rpc_called:
            return
        if self.pending_pictures:
            return
        if self._cell_lookahead_fires >= self.lookahead_max_per_cell:
            return
        if cmd.name not in ("move_to", "grasp", "release"):
            return
        exp = self._cell_expected_mutating_rpcs
        if exp is not None and self._cell_mutating_rpcs < exp:
            return
        if int(self.flush_guard.epoch_id) != self._cell_epoch:
            return

        infl = state.in_flight_cmd
        tier = str(cmd.tier)
        if infl is not None and infl.cmd_id == cmd.cmd_id:
            remaining_ms = float(infl.remaining_time_ms)
            planned = [float(v) for v in infl.planned_end_pose]
            progress = float(infl.progress)
            tier = str(infl.tier or tier)
        else:
            eef = np.asarray(state.eef_pose[:3], dtype=np.float64)
            elapsed = max(0.0, time.monotonic() - self._motion_t0)
            if cmd.name == "move_to":
                tgt = np.asarray(cmd.args.get("target_xyz", eef), dtype=np.float64).reshape(-1)[:3]
                dist = float(np.linalg.norm(tgt - eef))
                spd = max(float(state.eef_speed_mps), 0.02)
                remaining_ms = 1000.0 * dist / spd
                planned = [float(v) for v in tgt] + [float(v) for v in state.eef_pose[3:7]]
                total = elapsed + remaining_ms / 1000.0
                progress = elapsed / total if total > 1e-6 else 1.0
            else:
                nominal_s = 0.5
                remaining_ms = max(0.0, nominal_s - elapsed) * 1000.0
                planned = [float(v) for v in state.eef_pose]
                progress = min(1.0, elapsed / nominal_s)

        speed = float(state.eef_speed_mps)
        landing = speed < self.lookahead_speed_mps or (
            tier == "T2_BARRIER" and progress >= self.lookahead_t2_progress
        )
        if remaining_ms > self.lookahead_window_ms or not landing:
            return

        self._cell_lookahead_fires += 1
        lookahead_pics: list[tuple[str, bytes]] = []
        try:
            frames = self.hal.get_rgbd_frames()
            cam_order = [c for c in ("agentview", "wrist") if c in frames]
            cam_order += [c for c in sorted(frames) if c not in cam_order]
            for cname in cam_order:
                fr = frames[cname]
                jpg = fr.rgb_jpeg
                if not jpg and fr.rgb is not None:
                    jpg = _encode_jpeg(fr.rgb, quality=self.jpeg_quality)
                if jpg:
                    lookahead_pics.append((cname, bytes(jpg)))
        except Exception:
            lookahead_pics = []

        hint: dict[str, Any] = {
            "seq": next(_LOOKAHEAD_SEQ),
            "cmd_id": cmd.cmd_id,
            "name": cmd.name,
            "tier": tier,
            "epoch_id": int(self._cell_epoch),
            "remaining_time_ms": round(float(remaining_ms), 2),
            "planned_end_pose": [round(float(v), 4) for v in planned],
            "eef_pose": [round(float(v), 4) for v in state.eef_pose],
            "eef_speed_mps": round(speed, 4),
            "progress": round(float(progress), 3),
            "gripper_width": round(float(state.gripper_width), 4),
            "is_holding_object": bool(state.is_holding_object),
            "rpc_index": int(self._cell_mutating_rpcs),
            "expected_mutating_rpcs": exp,
            "fired_ns": now_ns(),
            "lookahead_picture_cams": [c for c, _ in lookahead_pics],
        }
        self._cell_lookahead_active = hint
        self._record("scheduler", "lookahead_fired", dict(hint))
        cb_hint = dict(hint)
        if lookahead_pics:
            cb_hint["lookahead_pictures"] = lookahead_pics
        try:
            self.on_motion_lookahead(cb_hint)
        except Exception:
            logger.exception("on_motion_lookahead callback failed")

    def _invalidate_if_final_motion_failed(self, cmd: ActionCommand, ok: bool, reason: str) -> None:
        act = self._cell_lookahead_active
        if act is not None and act.get("cmd_id") == cmd.cmd_id and not ok:
            self._invalidate_lookahead(reason, post_rpc=False)
    # ------------------------------------------------------------------
    # Safety, Epoch Flush & Episode Termination Guards
    # ------------------------------------------------------------------

    def _is_estop_latched(self, state: Optional[RobotState] = None) -> bool:
        if bool(getattr(self.flush_guard, "estop_latched", False)):
            return True
        if state is not None and state.motion_mode == "estop":
            return True
        return False

    def _is_episode_over(self) -> bool:
        fn = getattr(self.hal, "is_episode_over", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return False
        return False

    def _check_goal_reached(self) -> bool:
        try:
            ok, _ = self.hal.check_goal()
            return bool(ok)
        except Exception:
            return False

    def _check_stop_only(self, state: Optional[RobotState] = None) -> None:
        """Raise `Stop` if L3 e-stop is latched, goal succeeded, or simulator ended."""
        if self._is_estop_latched(state):
            self._cell_estop_latched = True
            evt = getattr(self.flush_guard, "last_flush_event", None)
            if evt is not None:
                self._cell_flushed = True
                self._cell_flush_event = evt
            self._cell_stop_reason = "L3_HARD_ESTOP latched; episode halted"
            raise Stop(self._cell_stop_reason)

        if self._check_goal_reached():
            self._cell_goal_reached = True
            self._cell_stop_reason = "the environment reports SUCCESS: the task is complete"
            raise Stop(self._cell_stop_reason)

        if self._is_episode_over():
            if self._check_goal_reached():
                self._cell_goal_reached = True
                self._cell_stop_reason = "the environment reports SUCCESS: the task is complete"
            else:
                self._cell_stop_reason = "the episode is over"
            raise Stop(self._cell_stop_reason)

    def _check_interrupt_or_stop(self, state: Optional[RobotState] = None) -> None:
        """Abort cell immediately on L3/goal/episode-over (`Stop`) or L1/L2 flush (`Blocked`)."""
        self._check_stop_only(state=state)

        cur_epoch = int(self.flush_guard.epoch_id)
        if cur_epoch != self._cell_epoch:
            evt = getattr(self.flush_guard, "last_flush_event", None)
            self._cell_flushed = True
            self._cell_flush_event = evt
            level = evt.level if evt is not None else "L1_SOFT_HOLD"
            reason = evt.reason if evt is not None else f"epoch_changed({self._cell_epoch}->{cur_epoch})"
            if evt is not None and evt.actual_eef_pose:
                pose = evt.actual_eef_pose
            elif state is not None:
                pose = state.eef_pose
            else:
                pose = self.hal.get_state().eef_pose
            msg = (
                f"ABORTED_BY_FLUSH(level={level}, reason={reason}, "
                f"actual_pose={_fmt_pose(pose)})"
            )
            if level == "L3_HARD_ESTOP":
                self._cell_estop_latched = True
                self._cell_stop_reason = msg
                raise Stop(msg)
            raise CallFailed("Blocked", msg)

    def _default_stop_on_force_n(self) -> float:
        """Read the flush guard's configured L2 force limit (defaulting to 8.0 N)."""
        for attr in ("l2_force_limit_n", "_default_l2_force_limit_n", "_l2_force_limit_n"):
            val = getattr(self.flush_guard, attr, None)
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(val)
                and val > 0.0
            ):
                return float(val)
        return 8.0

    def _get_workspace_bounds(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        bounds = getattr(self.flush_guard, "workspace_bounds", None)
        if bounds is None:
            bounds = getattr(self.flush_guard, "_workspace_bounds", None)
        if isinstance(bounds, dict):
            return (
                (float(bounds["x"][0]), float(bounds["x"][1])),
                (float(bounds["y"][0]), float(bounds["y"][1])),
                (float(bounds["z"][0]), float(bounds["z"][1])),
            )
        if isinstance(bounds, (tuple, list)) and len(bounds) == 3:
            return (
                (float(bounds[0][0]), float(bounds[0][1])),
                (float(bounds[1][0]), float(bounds[1][1])),
                (float(bounds[2][0]), float(bounds[2][1])),
            )
        return DEFAULT_WORKSPACE_BOUNDS

    def _check_target_reachable(self, target_xyz: np.ndarray) -> tuple[bool, str]:
        """Real workspace-bounds / reachability check used by `dry_run=True` and pre-motion guard."""
        if target_xyz.size != 3 or not bool(np.all(np.isfinite(target_xyz))):
            return False, "non_finite_target_xyz"
        check_ws = getattr(self.flush_guard, "check_workspace_bounds", None)
        if callable(check_ws):
            ok, reason = check_ws([float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])])
            if not ok:
                return False, str(reason)
        else:
            (x_min, x_max), (y_min, y_max), (z_min, z_max) = self._get_workspace_bounds()
            x, y, z = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
            if not (x_min <= x <= x_max and y_min <= y <= y_max and z_min <= z <= z_max):
                return (
                    False,
                    f"workspace_boundary_breach: xyz=({x:.3f}, {y:.3f}, {z:.3f}) "
                    f"outside x[{x_min}, {x_max}] y[{y_min}, {y_max}] z[{z_min}, {z_max}]",
                )
        hal_reach = getattr(self.hal, "check_reach", None)
        if callable(hal_reach):
            try:
                ok_r, why_r = hal_reach([float(v) for v in target_xyz])
                if not ok_r:
                    return False, str(why_r or "out_of_reach")
            except Exception:
                pass
        return True, "ok"

    def _wait_for_cmd_interruptible(
        self,
        cmd: ActionCommand,
        timeout_s: Optional[float] = None,
    ) -> CommandResult:
        """Wait for `cmd` on HAL while polling flush_guard epoch & safety every 10 ms."""
        limit = self.motion_timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + limit
        while True:
            state = self.hal.get_state()
            self.flush_guard.check_safety(state, active_cmd=cmd)
            self._check_interrupt_or_stop(state=state)
            self._maybe_fire_lookahead(cmd, state)

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="aborted",
                    message=f"motion timed out after {limit:.2f}s",
                    actual_eef_pose=list(state.eef_pose),
                    monotonic_ns=now_ns(),
                )

            slice_s = min(self.poll_interval_s, remaining)
            res = self.hal.wait_for_cmd(cmd.cmd_id, timeout_s=slice_s)
            if res.status == "aborted" and "timed out" in (res.message or "").lower():
                continue

            post_state = self.hal.get_state()
            self.flush_guard.check_safety(post_state, active_cmd=cmd)
            self._check_interrupt_or_stop(state=post_state)
            return res

    def _dispatch_and_wait(
        self,
        cmd: ActionCommand,
        *,
        timeout_s: Optional[float] = None,
    ) -> tuple[CommandResult, float]:
        """Validate, dispatch, wait interruptibly, and record idle gaps + execution events."""
        state = self.hal.get_state()
        self.flush_guard.check_safety(state, active_cmd=cmd)
        self._check_interrupt_or_stop(state=state)

        ok, val_reason = self.flush_guard.validate_command(cmd, state)
        if not ok:
            # If compliant retract is finishing, allow brief settle before failing.
            if "compliant_retract" in val_reason:
                settle_deadline = time.monotonic() + 0.5
                while time.monotonic() < settle_deadline:
                    time.sleep(self.poll_interval_s)
                    state = self.hal.get_state()
                    self.flush_guard.check_safety(state, active_cmd=cmd)
                    self._check_interrupt_or_stop(state=state)
                    ok, val_reason = self.flush_guard.validate_command(cmd, state)
                    if ok:
                        break
            if not ok:
                self._check_interrupt_or_stop(state=state)
                if "stale_epoch" in val_reason:
                    raise CallFailed("Blocked", f"ABORTED_BY_FLUSH(reason={val_reason})")
                raise CallFailed("NotExecuted", val_reason)

        dispatch_ns = now_ns()
        if self._last_cmd_finish_ns is not None and cmd.name not in ("wait", "keep_going", "done"):
            gap_ms = max(0.0, (dispatch_ns - self._last_cmd_finish_ns) / 1_000_000.0)
            self._cell_idle_gaps_ms.append(round(gap_ms, 3))

        self._record(
            "execution",
            "cmd_dispatched",
            {
                "cmd_id": cmd.cmd_id,
                "name": cmd.name,
                "tier": cmd.tier,
                "args": cmd.args,
                "source": "sandbox_kernel",
            },
        )
        t0 = time.monotonic()
        self._motion_t0 = t0
        init_res = self.hal.send_motion(cmd)
        if cmd.name not in ("keep_going", "done"):
            self._cell_commands_dispatched += 1

        if init_res.status == "rejected_stale_epoch":
            self._check_interrupt_or_stop()
            raise CallFailed("Blocked", f"ABORTED_BY_FLUSH(reason={init_res.message or 'rejected_stale_epoch'})")
        if init_res.status in ("aborted", "rejected_barrier"):
            self._check_interrupt_or_stop()
            self._record(
                "execution",
                "cmd_aborted",
                {"cmd_id": cmd.cmd_id, "name": cmd.name, "status": init_res.status, "message": init_res.message},
            )
            raise CallFailed("NotExecuted", init_res.message or init_res.status)

        if init_res.status in ("accepted", "blended"):
            final_res = self._wait_for_cmd_interruptible(cmd, timeout_s=timeout_s)
        else:
            final_res = init_res

        elapsed_s = time.monotonic() - t0
        finish_ns = now_ns()
        if cmd.name not in ("wait", "keep_going", "done"):
            self._last_cmd_finish_ns = finish_ns

        ev_type = "cmd_completed" if final_res.status in ("completed", "noop") else "cmd_aborted"
        self._record(
            "execution",
            ev_type,
            {
                "cmd_id": cmd.cmd_id,
                "name": cmd.name,
                "tier": cmd.tier,
                "status": final_res.status,
                "message": final_res.message,
                "duration_ms": round(elapsed_s * 1000.0, 2),
            },
        )
        return final_res, elapsed_s

    # ------------------------------------------------------------------
    # Top-level RPC Dispatcher
    # ------------------------------------------------------------------

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        """Kernel RPC callback translating `robot.<name>(*args, **kwargs)`."""
        self._check_stop_only()
        aliases = {
            "move": "goto",
            "move_to": "goto",
            "grip": "gripper",
            "pose": "state",
        }
        canonical = aliases.get(name, name)
        handler = getattr(self, f"_rpc_{canonical}", None)
        if handler is None:
            raise CallFailed("RobotError", f"robot has no '{name}'")
        if self._cell_lookahead_active is not None and canonical not in LOOKAHEAD_HARMLESS_RPCS:
            # The motion that fired the lookahead was NOT the last effective step of the cell.
            self._invalidate_lookahead(f"post_lookahead_rpc:{canonical}", post_rpc=True)
        if canonical in MUTATING_RPCS:
            self._cell_mutating_rpcs += 1
        try:
            out = handler(*args, **kwargs)
        except (CallFailed, Stop):
            raise
        except RR.NotFound as exc:
            raise CallFailed("NotFound", str(exc)) from None
        except TypeError as exc:
            if "argument" in str(exc) or "positional" in str(exc) or "keyword" in str(exc):
                raise CallFailed("TypeError", f"robot.{name}: {exc}") from None
            raise
        self._check_stop_only()
        return out

    # ------------------------------------------------------------------
    # Motion RPCs: goto, arc, gripper, home, wait
    # ------------------------------------------------------------------

    def _make_move_result(
        self,
        *,
        arm: str,
        reached: bool,
        moved: bool,
        target: tuple[float, float, float],
        target_angles: tuple[float, float, float],
        at: tuple[float, float, float],
        angles: tuple[float, float, float],
        err_mm: float = 0.0,
        err_deg: float = 0.0,
        steps: int = 0,
        blocked: bool = False,
        dry_run: bool = False,
        why: str = "",
        notes: Optional[list[str]] = None,
    ) -> Any:
        note_list = list(notes or [])
        if self.dual_arm:
            mv = RR.Move(
                arm=arm,
                reached=reached,
                moved=moved,
                target=target,
                target_angles=target_angles,
                at=at,
                angles=angles,
                err_mm=err_mm,
                err_deg=err_deg,
                steps=steps,
                path="line",
                blocked=blocked,
                dry_run=dry_run,
                notes=note_list if note_list else ([why] if why else []),
                steps_left=self._steps_left(),
            )
        else:
            mv = BR.Move(
                reached=reached,
                moved=moved,
                target=target,
                target_angles=target_angles,
                at=at,
                angles=angles,
                err_mm=err_mm,
                err_deg=err_deg,
                steps=steps,
                blocked=blocked,
                dry_run=dry_run,
                why=why,
                notes=note_list,
                steps_left=self._steps_left(),
            )
        mv.pos = at
        return mv

    def _rpc_goto(
        self,
        *pos_args: Any,
        xyz: Any = None,
        by: Any = None,
        pitch: Any = None,
        yaw: Any = None,
        roll: Any = None,
        grip: Any = None,
        speed: Any = None,
        dry_run: bool = False,
        path: str = "auto",
        contact: bool = False,
        gentle: bool = False,
    ) -> Any:
        del path, contact, gentle
        arm = "arm"
        if len(pos_args) == 1:
            if isinstance(pos_args[0], str) and pos_args[0].lower() in ("left", "right"):
                arm = pos_args[0].lower()
            else:
                xyz = pos_args[0]
        elif len(pos_args) >= 2:
            if isinstance(pos_args[0], str) and pos_args[0].lower() in ("left", "right"):
                arm = pos_args[0].lower()
                xyz = pos_args[1]
            else:
                raise CallFailed("TypeError", "goto() takes at most 1 positional argument (xyz)")

        cur_state = self.hal.get_state()
        cur_pos = np.asarray(cur_state.eef_pose[:3], dtype=np.float64)
        cur_at = tuple(round(float(v), 4) for v in cur_pos)
        cur_yaw_deg = _quat_xyzw_to_yaw_deg(cur_state.eef_pose[3:7], self._asked_angles[1])
        cur_angles = (self._asked_angles[0], cur_yaw_deg, self._asked_angles[2])

        target = cur_pos.copy() if xyz is None else _parse_point(xyz)
        if by is not None:
            target = target + _parse_vector(by, "by")

        p_val = _parse_optional_float(pitch, "pitch")
        y_val = _parse_optional_float(yaw, "yaw")
        r_val = _parse_optional_float(roll, "roll")
        target_angles = (
            self._asked_angles[0] if p_val is None else p_val,
            self._asked_angles[1] if y_val is None else _wrap_deg(y_val),
            self._asked_angles[2] if r_val is None else _wrap_deg(r_val),
        )

        speed_val = _parse_optional_float(speed, "speed")
        if speed_val is not None and not (MIN_SPEED_MPS <= speed_val <= MAX_SPEED_MPS):
            raise CallFailed(
                "ValueError",
                f"speed must be between {MIN_SPEED_MPS:g} and {MAX_SPEED_MPS:g} m/s, got {speed_val:g}",
            )

        grip_norm = _parse_opening(grip) if grip is not None else None

        target_tuple = tuple(round(float(v), 4) for v in target)
        reachable, reach_reason = self._check_target_reachable(target)
        est_dist = float(np.linalg.norm(target - cur_pos))
        eff_speed = speed_val if speed_val is not None else 0.22
        est_steps = max(1, int(math.ceil((est_dist / max(eff_speed, 0.01)) / self.step_s)))

        if dry_run:
            return self._make_move_result(
                arm=arm,
                reached=reachable,
                moved=False,
                target=target_tuple,
                target_angles=target_angles,
                at=cur_at,
                angles=cur_angles,
                steps=est_steps if reachable else 0,
                dry_run=True,
                why="" if reachable else reach_reason,
                notes=[] if reachable else [reach_reason],
            )

        if not reachable:
            mv_fail = self._make_move_result(
                arm=arm,
                reached=False,
                moved=False,
                target=target_tuple,
                target_angles=target_angles,
                at=cur_at,
                angles=cur_angles,
                dry_run=False,
                why=reach_reason,
                notes=[reach_reason],
            )
            raise CallFailed("NotExecuted", str(mv_fail))

        # Check epoch/flush BEFORE any motion or approach grip change.
        self._check_interrupt_or_stop(state=cur_state)

        # Optional `grip=` pre-motion opening/narrowing (matching Fast-RUA `goto(..., grip=...)`).
        if grip_norm is not None and grip_norm > 0.05:
            desired_w = grip_norm * self.finger_stroke_m
            if abs(cur_state.gripper_width - desired_w) > 0.008:
                self._lookahead_suppress += 1
                try:
                    if self.dual_arm:
                        self._rpc_gripper(arm, grip_norm)
                    else:
                        self._rpc_gripper(grip_norm)
                finally:
                    self._lookahead_suppress -= 1

        yaw_rad = _wrap_rad(math.radians(target_angles[1]))
        cmd_args: dict[str, Any] = {
            "target_xyz": [float(target[0]), float(target[1]), float(target[2])],
            "yaw_rad": float(yaw_rad),
        }
        if speed_val is not None:
            cmd_args["speed_mps"] = max(float(speed_val), _move_to_registry_min_speed())

        cmd = ActionCommand(
            cmd_id=make_id("cmd"),
            epoch_id=self._cell_epoch,
            tier="T1_BLENDABLE",
            name="move_to",
            args=cmd_args,
            blend_radius_m=0.0,
            stop_on_force_n=self._default_stop_on_force_n(),
            rationale="sandbox_goto",
        )
        sim_steps_before = self._hal_sim_steps()
        # A trailing `grip=close` makes the gripper (not this move) the final motion.
        move_is_final_candidate = grip_norm is None or grip_norm > 0.05
        if move_is_final_candidate:
            self._lookahead_eligible_depth += 1
        try:
            res, elapsed_s = self._dispatch_and_wait(cmd)
        finally:
            if move_is_final_candidate:
                self._lookahead_eligible_depth -= 1

        if grip_norm is not None and grip_norm <= 0.05:
            if self.dual_arm:
                self._rpc_gripper(arm, grip_norm)
            else:
                self._rpc_gripper(grip_norm)

        post_state = self.hal.get_state()
        post_pos = np.asarray(post_state.eef_pose[:3], dtype=np.float64)
        post_at = tuple(round(float(v), 4) for v in post_pos)
        post_yaw = _quat_xyzw_to_yaw_deg(post_state.eef_pose[3:7], target_angles[1])
        post_angles = (target_angles[0], post_yaw, target_angles[2])

        err_m = float(np.linalg.norm(post_pos - target))
        err_deg = abs(_wrap_deg(post_yaw - target_angles[1]))
        steps_used = self._compute_steps_used(sim_steps_before, elapsed_s)
        self._steps_used += steps_used
        self._asked_angles = target_angles

        reached = res.status in ("completed", "noop") and err_m <= 0.025
        blocked = res.status == "aborted"
        self._invalidate_if_final_motion_failed(cmd, reached, f"final_motion_not_reached:{res.status}")
        notes: list[str] = []
        if res.message and not reached:
            notes.append(res.message)

        return self._make_move_result(
            arm=arm,
            reached=reached,
            moved=True,
            target=target_tuple,
            target_angles=target_angles,
            at=post_at,
            angles=post_angles,
            err_mm=round(err_m * 1000.0, 1),
            err_deg=round(err_deg, 1),
            steps=steps_used,
            blocked=blocked,
            dry_run=False,
            notes=notes,
        )

    def _rpc_arc(
        self,
        center: Any,
        angle: Any,
        *,
        axis: Any = (0.0, 0.0, 1.0),
        grip: Any = None,
        speed: Any = None,
        dry_run: bool = False,
    ) -> Any:
        c = _parse_point(center)
        a = _parse_axis(axis)
        turn = _parse_optional_float(angle, "angle")
        if turn is None or turn == 0.0 or abs(turn) > 180.0:
            raise CallFailed("ValueError", "arc: angle must be in [-180, 180] degrees (non-zero)")

        st = self.hal.get_state()
        p0 = np.asarray(st.eef_pose[:3], dtype=np.float64)
        rad = math.radians(turn)
        v = p0 - c
        # Rodrigues' rotation formula about unit axis `a` passing through `c`.
        v_rot = v * math.cos(rad) + np.cross(a, v) * math.sin(rad) + a * float(np.dot(a, v)) * (1.0 - math.cos(rad))
        p1 = c + v_rot
        new_yaw = self._asked_angles[1] + turn * float(a[2])
        return self._rpc_goto(
            p1,
            yaw=new_yaw,
            grip=grip,
            speed=speed,
            dry_run=dry_run,
        )

    def _rpc_gripper(self, *pos_args: Any, opening: Any = None) -> Any:
        arm = "arm"
        if len(pos_args) == 1:
            opening = pos_args[0]
        elif len(pos_args) >= 2:
            if isinstance(pos_args[0], str) and pos_args[0].lower() in ("left", "right"):
                arm = pos_args[0].lower()
                opening = pos_args[1]
            else:
                raise CallFailed("TypeError", "gripper() takes 1 positional argument (opening)")
        if opening is None:
            raise CallFailed("TypeError", "gripper() missing required argument 'opening'")

        norm_opening = _parse_opening(opening)
        target_width_m = round(norm_opening * self.finger_stroke_m, 6)

        # Tier 2 Execution Barrier: wait for EEF to settle <= 0.03 m/s while checking epoch/safety!
        settle_deadline = time.monotonic() + self.barrier_settle_timeout_s
        while True:
            state = self.hal.get_state()
            self.flush_guard.check_safety(state)
            self._check_interrupt_or_stop(state=state)
            barrier_fn = getattr(self.flush_guard, "check_barrier", None)
            barrier_ok = True
            if callable(barrier_fn):
                barrier_ok, _ = barrier_fn(state)
            if state.eef_speed_mps <= TIER2_BARRIER_MAX_SPEED_MPS and barrier_ok:
                break
            if time.monotonic() >= settle_deadline:
                break
            time.sleep(self.poll_interval_s)

        state = self.hal.get_state()
        self._check_interrupt_or_stop(state=state)

        # Choose T2 primitive cleanly: `grasp` handles widths [0.0, 0.08] & engages weld;
        # `release` handles opening [0.02, 0.08] & releases weld.
        is_closing = (
            norm_opening <= 0.05
            or target_width_m < 0.02
            or (norm_opening < 0.5 and target_width_m < state.gripper_width - 0.002)
        )
        force_limit_n = self._default_stop_on_force_n()
        if is_closing:
            cmd = ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self._cell_epoch,
                tier="T2_BARRIER",
                name="grasp",
                args={"width_m": float(target_width_m)},
                blend_radius_m=0.0,
                stop_on_force_n=force_limit_n,
                rationale=f"sandbox_gripper({norm_opening:.3f})",
            )
        else:
            open_w = max(0.02, min(self.finger_stroke_m, float(target_width_m)))
            cmd = ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self._cell_epoch,
                tier="T2_BARRIER",
                name="release",
                args={"width_m": float(open_w)},
                blend_radius_m=0.0,
                stop_on_force_n=force_limit_n,
                rationale=f"sandbox_gripper({norm_opening:.3f})",
            )

        sim_steps_before = self._hal_sim_steps()
        self._lookahead_eligible_depth += 1
        try:
            grip_cmd_res, elapsed_s = self._dispatch_and_wait(cmd)
        finally:
            self._lookahead_eligible_depth -= 1
        self._invalidate_if_final_motion_failed(
            cmd,
            grip_cmd_res.status in ("completed", "noop"),
            f"final_gripper_not_completed:{grip_cmd_res.status}",
        )
        # Allow PD-damped fingers to finish settling to their commanded width (up to 0.25 s),
        # polling epoch & safety every 10 ms so `Grip.width_m` reflects the true settled gap.
        post_state = self.hal.get_state()
        if is_closing and not post_state.is_holding_object:
            prev_w = float(post_state.gripper_width)
            settle_end = time.monotonic() + 0.25
            while time.monotonic() < settle_end:
                if abs(prev_w - target_width_m) <= 0.0015:
                    break
                time.sleep(self.poll_interval_s)
                post_state = self.hal.get_state()
                self.flush_guard.check_safety(post_state)
                self._check_interrupt_or_stop(state=post_state)
                cur_w = float(post_state.gripper_width)
                if abs(cur_w - prev_w) < 0.0003:
                    break
                prev_w = cur_w

        actual_width = float(post_state.gripper_width)
        actual_opening = round(min(1.0, max(0.0, actual_width / max(self.finger_stroke_m, 1e-6))), 3)
        holding: bool = bool(post_state.is_holding_object) if is_closing else False
        if is_closing and not holding:
            self._invalidate_if_final_motion_failed(cmd, False, "final_grasp_missed")

        self._grip_goal = norm_opening
        self._holding = holding
        steps_used = self._compute_steps_used(sim_steps_before, elapsed_s)
        self._steps_used += steps_used

        if self.dual_arm:
            grip_res: Any = RR.Grip(
                arm=arm,
                opening=actual_opening,
                width_m=round(actual_width, 4),
                holding=holding,
                steps=steps_used,
                goal=round(norm_opening, 3),
                steps_left=self._steps_left(),
            )
        else:
            grip_res = BR.Grip(
                opening=actual_opening,
                width_m=round(actual_width, 4),
                holding=holding,
                goal=round(norm_opening, 3),
                steps=steps_used,
                steps_left=self._steps_left(),
            )
        grip_res.width = round(actual_width, 4)
        grip_res.requested_width_m = round(target_width_m, 4)
        return grip_res

    def _rpc_wait(self, n: Any) -> Any:
        if isinstance(n, bool):
            raise CallFailed("ValueError", f"wait(n): n is a whole number of steps, 1..{MAX_WAIT_STEPS}")
        try:
            steps = int(n)
            if isinstance(n, float) and (not math.isfinite(n) or abs(n - steps) > 1e-6):
                raise ValueError()
        except (TypeError, ValueError):
            raise CallFailed("ValueError", f"wait(n): n is a whole number of steps, 1..{MAX_WAIT_STEPS}") from None
        if not (0 < steps <= MAX_WAIT_STEPS):
            raise CallFailed("ValueError", f"wait(n): n is a whole number of steps, 1..{MAX_WAIT_STEPS}")

        self._check_interrupt_or_stop()
        total_s = steps * self.step_s
        remaining_s = total_s
        while remaining_s > 1e-4:
            chunk_s = min(remaining_s, _MAX_WAIT_PRIMITIVE_S)
            cmd = ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self._cell_epoch,
                tier="T0_READONLY",
                name="wait",
                args={"duration_s": float(chunk_s)},
                blend_radius_m=0.0,
                stop_on_force_n=self._default_stop_on_force_n(),
                rationale=f"sandbox_wait({steps})",
            )
            t0 = time.monotonic()
            res, _ = self._dispatch_and_wait(cmd, timeout_s=chunk_s + 2.0)
            elapsed = time.monotonic() - t0
            # MockRobotHAL returns `status="noop"` immediately without sleeping; wait out the step duration.
            if res.status == "noop" and elapsed < chunk_s:
                target_end = t0 + chunk_s
                while time.monotonic() < target_end:
                    st = self.hal.get_state()
                    self.flush_guard.check_safety(st)
                    self._check_interrupt_or_stop(state=st)
                    time.sleep(min(self.poll_interval_s, max(0.0, target_end - time.monotonic())))
            remaining_s -= chunk_s

        self._steps_used += steps
        if self.dual_arm:
            return RR.Waited(steps=steps, steps_left=self._steps_left(), step_s=self.step_s)
        return BR.Waited(steps=steps, step_s=self.step_s, steps_left=self._steps_left())

    def _rpc_home(self, arm: str = "both") -> Any:
        self._check_interrupt_or_stop()
        st = self.hal.get_state()
        cur_z = float(st.eef_pose[2])
        steps_total = 0
        # Lift safely first if currently low, matching Fast-RUA `home()` semantics.
        safe_z = max(self.home_xyz[2], 0.22)
        if cur_z < safe_z - 0.04:
            self._lookahead_suppress += 1
            try:
                mv_up = self._rpc_goto([float(st.eef_pose[0]), float(st.eef_pose[1]), safe_z])
            finally:
                self._lookahead_suppress -= 1
            steps_total += int(mv_up.steps)

        mv_home = self._rpc_goto(
            list(self.home_xyz),
            pitch=self.home_angles[0],
            yaw=self.home_angles[1],
            roll=self.home_angles[2],
        )
        steps_total += int(mv_home.steps)
        self._asked_angles = self.home_angles

        post = self.hal.get_state()
        home_mm = round(
            1000.0
            * math.dist(
                (float(post.eef_pose[0]), float(post.eef_pose[1]), float(post.eef_pose[2])),
                self.home_xyz,
            ),
            1,
        )
        post_yaw = _quat_xyzw_to_yaw_deg(post.eef_pose[3:7], self.home_angles[1])
        home_deg = round(abs(_wrap_deg(post_yaw - self.home_angles[1])), 1)
        if self.dual_arm:
            key = arm if arm in ("left", "right") else "right"
            return RR.Homing(arms={key: (home_mm, home_deg)}, steps=steps_total, steps_left=self._steps_left())
        return BR.Homing(
            home_mm=home_mm,
            home_deg=home_deg,
            steps=steps_total,
            blocked=bool(mv_home.blocked),
            steps_left=self._steps_left(),
        )

    # ------------------------------------------------------------------
    # Camera & Perception Helpers (STRICTLY ZERO GT!)
    # ------------------------------------------------------------------

    def _get_sam3_segmenter(self) -> Optional[Any]:
        """Return the active SAM3-capable segmenter (`segment_prompt`) attached to `perception`, if any."""
        for attr in ("segmenter", "_segmenter"):
            seg = getattr(self.perception, attr, None)
            if seg is not None and callable(getattr(seg, "segment_prompt", None)):
                return seg
        return None

    def _get_rgbd_frames_safe(self) -> dict[str, RGBDFrame]:
        try:
            frames = self.hal.get_rgbd_frames()
            if frames:
                return dict(frames)
        except Exception:
            pass
        # Fallback to PerceptionDaemon's buffered RGB-D frames if HAL returned none.
        bufs = getattr(self.perception, "_frame_buffers", None)
        if isinstance(bufs, dict) and bufs:
            lock = getattr(self.perception, "_lock", None)
            try:
                if lock is not None:
                    with lock:
                        return {cam: dq[-1][1] for cam, dq in bufs.items() if dq}
                return {cam: dq[-1][1] for cam, dq in bufs.items() if dq}
            except Exception:
                pass
        return {}

    def _resolve_measure_cams(self, cams: Any, frames: dict[str, RGBDFrame]) -> list[str]:
        available = list(frames.keys())
        if cams in ("auto", "all", None):
            preferred = [c for c in ("agentview", "wrist") if c in available]
            return preferred + [c for c in available if c not in preferred]
        if isinstance(cams, str):
            return [self._resolve_cam_name(cams, available)] if available else [cams]
        if isinstance(cams, (list, tuple)):
            out: list[str] = []
            for c in cams:
                name = self._resolve_cam_name(c, available) if available else str(c)
                if name not in out:
                    out.append(name)
            if not out:
                raise CallFailed("ValueError", "measure: cams must name at least one camera")
            return out
        raise CallFailed("ValueError", "measure: cams must be 'auto', a camera name, or a list of camera names")

    @staticmethod
    def _missing_thing(label: str, why_missing: str, *, thing_id: int = 0) -> RR.Thing:
        missing = RR.Thing(
            id=int(thing_id),
            label=label,
            found=False,
            why_missing=why_missing,
        )
        missing.pos = None
        missing.bottom = None
        missing.bbox = None
        return missing

    @staticmethod
    def _grip_yaw_from_box(
        bbox_xyz: Sequence[float],
        quat_xyzw: Sequence[float],
    ) -> tuple[bool, Optional[float]]:
        bx, by = float(bbox_xyz[0]), float(bbox_xyz[1])
        length = max(bx, by)
        width = min(bx, by)
        is_round = (width > 0.0 and (length / max(width, 1e-6)) < ROUND_RATIO) or abs(bx - by) < 0.012
        if is_round:
            return True, None
        qz = float(quat_xyzw[2]) if len(quat_xyzw) >= 4 else 0.0
        qw = float(quat_xyzw[3]) if len(quat_xyzw) >= 4 else 1.0
        yaw_local_deg = math.degrees(2.0 * math.atan2(qz, qw))
        closing_yaw = yaw_local_deg if bx >= by else yaw_local_deg + 90.0
        while closing_yaw <= -90.0:
            closing_yaw += 180.0
        while closing_yaw > 90.0:
            closing_yaw -= 180.0
        return False, round(closing_yaw, 1)

    def _register_mask(
        self,
        *,
        cam_name: str,
        label: str,
        score: float,
        pixels: np.ndarray,
        frame: Optional[RGBDFrame],
        box: Optional[tuple[int, int, int, int]] = None,
        centroid: Optional[tuple[float, float]] = None,
        prompt: Optional[dict[str, Any]] = None,
    ) -> RR.Mask:
        mask_bool = np.asarray(pixels, dtype=bool)
        area = int(np.count_nonzero(mask_bool))
        ys, xs = np.nonzero(mask_bool)
        if len(xs) > 0:
            calc_box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            calc_centroid = (round(float(xs.mean()), 1), round(float(ys.mean()), 1))
        else:
            calc_box = (0, 0, 0, 0)
            calc_centroid = (0.0, 0.0)
        eff_box = (
            (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
            if (box is not None and len(box) == 4)
            else calc_box
        )
        eff_centroid = (
            (round(float(centroid[0]), 1), round(float(centroid[1]), 1))
            if (centroid is not None and len(centroid) == 2)
            else calc_centroid
        )
        robot_share = 0.0
        if frame is not None and frame.robot_mask is not None and area > 0:
            rm = np.asarray(frame.robot_mask, dtype=bool)
            if rm.shape == mask_bool.shape:
                robot_share = round(float(np.count_nonzero(mask_bool & rm)) / float(area), 3)

        mask_id = self._next_mask_id
        self._next_mask_id += 1
        mask = RR.Mask(
            id=mask_id,
            cam=cam_name,
            label=label,
            score=round(float(score), 3),
            pixels=mask_bool,
            box=eff_box,
            centroid=eff_centroid,
            area=area,
            seq=self._steps_used,
            robot_share=robot_share,
            prompt=dict(prompt or {}),
        )
        # Convenience alias matching Async-RUA callers (survives HostUnpickler).
        mask.bbox = eff_box
        self._masks_by_id[mask_id] = mask
        self._mask_records[mask_id] = (mask, frame)
        while len(self._mask_records) > _KEEP_MASKS:
            old_id, _ = self._mask_records.popitem(last=False)
            self._masks_by_id.pop(old_id, None)
        return mask

    def _build_thing_from_3d(
        self,
        *,
        label: str,
        pos_xyz: Sequence[float],
        bbox_xyz: Sequence[float],
        quat_xyzw: Sequence[float],
        masks_map: dict[str, RR.Mask],
        views: Sequence[str],
        other_candidates: Sequence[str] = (),
        warning: Optional[str] = None,
        notes: Sequence[str] = (),
        keep_id: Optional[int] = None,
    ) -> RR.Thing:
        cx, cy, cz = (float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2]))
        bx, by, bz = (float(bbox_xyz[0]), float(bbox_xyz[1]), float(bbox_xyz[2]))
        top_z = round(cz + 0.5 * bz, 4)
        bottom_z = round(cz - 0.5 * bz, 4)
        length = round(max(bx, by), 4)
        width = round(min(bx, by), 4)
        height = round(bz, 4)
        is_round, grip_yaw = self._grip_yaw_from_box((bx, by, bz), quat_xyzw)

        if keep_id is not None and int(keep_id) > 0:
            thing_id = int(keep_id)
        else:
            thing_id = self._next_thing_id
            self._next_thing_id += 1

        center_xyz = (round(cx, 4), round(cy, 4), round(cz, 4))
        view_list = list(views) if views else list(masks_map.keys())
        thing = RR.Thing(
            id=thing_id,
            label=label,
            found=True,
            center_xyz=center_xyz,
            top=top_z,
            size=(length, width, height),
            grip_yaw=grip_yaw,
            on="table" if abs(bottom_z - self.table_z) < 0.015 else f"z {bottom_z:.3f}",
            on_z=bottom_z,
            views=view_list,
            warning=warning,
            candidates=list(other_candidates[:4]),
            masks=RR.Views(masks_map),
            seq=self._steps_used,
            round=is_round,
            notes=list(notes),
            step=self._steps_used,
        )
        thing.pos = center_xyz
        thing.bottom = bottom_z
        thing.bbox = (round(bx, 4), round(by, 4), round(bz, 4))
        self._things_by_id[thing_id] = thing
        return thing

    def _sort_fused_by_hint(
        self,
        fused: list[FusedObservation3D],
        pos_hint: Optional[str],
        near_xyz: Optional[Sequence[float]] = None,
    ) -> list[FusedObservation3D]:
        if len(fused) <= 1:
            return fused
        ordered = list(fused)
        if near_xyz is not None:
            ref = (float(near_xyz[0]), float(near_xyz[1]), float(near_xyz[2]))
            ordered.sort(key=lambda o: (math.dist(o.pos_xyz, ref), -o.conf))
            return ordered
        if pos_hint is not None:
            if pos_hint == "left":
                ordered.sort(key=lambda o: (float(o.pos_xyz[1]), -o.conf))
            elif pos_hint == "right":
                ordered.sort(key=lambda o: (-float(o.pos_xyz[1]), -o.conf))
            elif pos_hint in ("front", "near"):
                ordered.sort(key=lambda o: (-float(o.pos_xyz[0]), -o.conf))
            elif pos_hint in ("back", "far", "rear"):
                ordered.sort(key=lambda o: (float(o.pos_xyz[0]), -o.conf))
            elif pos_hint in ("top", "upper"):
                ordered.sort(key=lambda o: (-float(o.pos_xyz[2]), -o.conf))
            elif pos_hint in ("bottom", "lower"):
                ordered.sort(key=lambda o: (float(o.pos_xyz[2]), -o.conf))
            elif pos_hint in ("nearest", "closest"):
                eef = self.hal.get_state().eef_pose[:3]
                eef_pt = (float(eef[0]), float(eef[1]), float(eef[2]))
                ordered.sort(key=lambda o: (math.dist(o.pos_xyz, eef_pt), -o.conf))
            else:
                ordered.sort(key=lambda o: (-o.conf, -len(o.views), -o.num_points))
            return ordered
        ordered.sort(key=lambda o: (-o.conf, -len(o.views), -o.num_points))
        return ordered

    # ------------------------------------------------------------------
    # v1.5 Held-object masking & spatial disambiguation helpers
    # ------------------------------------------------------------------

    def _holding_state(self) -> Optional[RobotState]:
        """Current `RobotState` when the gripper holds an object (and masking is enabled)."""
        if not self.held_object_masking:
            return None
        try:
            st = self.hal.get_state()
        except Exception:
            return None
        return st if bool(st.is_holding_object) else None

    def _held_object_mask(self, frame: Optional[RGBDFrame], state: RobotState) -> Optional[np.ndarray]:
        """Pixels of `frame` occupied by the held object (perception helper or local fallback)."""
        if frame is None or frame.depth is None:
            return None
        shape = tuple(np.asarray(frame.depth).shape[:2])
        mask: Any = None
        fn = _resolve_perception_helper("build_held_object_mask")
        if fn is not None:
            try:
                sig_params = inspect.signature(fn).parameters
                accepts_table_z = "table_z" in sig_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                )
                if accepts_table_z:
                    mask = fn(frame, state, table_z=self.table_z)
                else:
                    mask = fn(frame, state)
            except Exception:
                logger.debug("build_held_object_mask failed; using local fallback", exc_info=True)
                mask = local_held_object_mask(frame, state, floor_z=self.table_z + 0.035)
        else:
            mask = local_held_object_mask(frame, state, floor_z=self.table_z + 0.035)
        if mask is None:
            return None
        try:
            arr = np.asarray(mask, dtype=bool)
        except (TypeError, ValueError):
            return None
        if arr.shape != shape or not bool(np.any(arr)):
            return None
        return arr

    @staticmethod
    def _backproject_target(
        pixels: np.ndarray,
        frame: RGBDFrame,
        held_mask: Optional[np.ndarray],
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Back-project `pixels` excluding robot pixels and (for tabletop targets) held-object pixels.

        Returns ``(points, effective_robot_mask)``. When excluding the held object would remove
        most of the target (i.e. the target IS the held object), the held mask is ignored.
        """
        base = frame.robot_mask
        pix = np.asarray(pixels, dtype=bool)
        if held_mask is None or held_mask.shape != pix.shape or not bool(np.any(held_mask & pix)):
            return back_project_mask(pix, frame.depth, frame.calibration, robot_mask=base), base
        base_arr = np.asarray(base, dtype=bool) if base is not None else None
        if base_arr is not None and base_arr.shape != pix.shape:
            return back_project_mask(pix, frame.depth, frame.calibration, robot_mask=base), base
        eff = held_mask if base_arr is None else (base_arr | held_mask)
        free = pix if base_arr is None else (pix & ~base_arr)
        total = int(np.count_nonzero(free))
        kept = int(np.count_nonzero(free & ~held_mask))
        if kept >= max(MIN_PIXELS, int(0.25 * total)):
            pts = back_project_mask(pix, frame.depth, frame.calibration, robot_mask=eff)
            if len(pts) > 0:
                return pts, eff
        return back_project_mask(pix, frame.depth, frame.calibration, robot_mask=base), base

    @staticmethod
    def _coerce_ranked(out: Any, cands: Sequence[Any]) -> Optional[list[Any]]:
        """Map an external disambiguator result onto `cands` (objects, (obj, score) pairs or indices)."""
        if not isinstance(out, (list, tuple)) or not out:
            return None
        by_id = {id(c): c for c in cands}
        by_obj_id = {str(getattr(c, "obj_id", "")): c for c in cands if getattr(c, "obj_id", None)}
        ranked: list[Any] = []
        for item in out:
            obj = item[0] if isinstance(item, tuple) and item else item
            cand = None
            if isinstance(obj, (int, np.integer)) and not isinstance(obj, bool) and 0 <= int(obj) < len(cands):
                cand = cands[int(obj)]
            elif id(obj) in by_id:
                cand = by_id[id(obj)]
            elif str(getattr(obj, "obj_id", "")) in by_obj_id:
                cand = by_obj_id[str(getattr(obj, "obj_id", ""))]
            if cand is not None and all(cand is not r for r in ranked):
                ranked.append(cand)
        if not ranked:
            return None
        ranked.extend(c for c in cands if all(c is not r for r in ranked))
        return ranked

    def _rank_by_spatial_context(
        self,
        cands: Sequence[Any],
        *,
        query: str,
        head: str,
        relation: Optional[str],
        all_objects: Sequence[Any],
        allow_external: bool = True,
    ) -> Optional[list[Any]]:
        """Rank same-label candidates by the query's relation clause or the task instruction.

        ``"black bowl between the plate and the ramekin"`` (or plain ``"black bowl"`` with that
        phrase in the task instruction) ranks the matching bowl first. Prefers
        `disambiguate_scene_objects` from `async_rua.perception_daemon` when available.
        """
        if len(cands) <= 1:
            return None
        rel_text: Optional[str] = relation if _has_spatial_cue(relation) else None
        if rel_text is None:
            ctx = _instruction_context_for(head, self.task_instruction)
            rel_text = ctx if _has_spatial_cue(ctx) else None
        if rel_text is None:
            return None

        if allow_external and all(isinstance(c, SceneObject) for c in cands):
            ext = _resolve_perception_helper("disambiguate_scene_objects")
            if ext is not None:
                full_query = f"{head} {rel_text}".strip()
                try:
                    out = ext(list(cands), full_query, all_objects=list(all_objects))
                    ranked = self._coerce_ranked(out, list(cands))
                    if ranked:
                        return ranked
                except Exception:
                    logger.debug("disambiguate_scene_objects failed; using local fallback", exc_info=True)
        return local_rank_by_spatial_relation(cands, rel_text, all_objects)

    def _resolve_mask_entry(
        self,
        item: Any,
        frames: dict[str, RGBDFrame],
    ) -> tuple[
        Optional[RR.Mask],
        Optional[np.ndarray],
        str,
        Optional[RGBDFrame],
        str,
        float,
    ]:
        cached_mask: Optional[RR.Mask] = None
        cached_frame: Optional[RGBDFrame] = None
        mask_obj: Optional[RR.Mask] = None
        pixels: Optional[np.ndarray] = None
        cam_name = "agentview"
        label = "mask"
        score = 1.0

        if isinstance(item, RR.Mask):
            mask_obj = item
            rec = self._mask_records.get(int(item.id))
            if rec is not None:
                cached_mask, cached_frame = rec
            if item.pixels is not None:
                pixels = np.asarray(item.pixels, dtype=bool)
            elif cached_mask is not None and cached_mask.pixels is not None:
                pixels = np.asarray(cached_mask.pixels, dtype=bool)
            cam_name = item.cam or (cached_mask.cam if cached_mask is not None else "agentview")
            label = item.label or (cached_mask.label if cached_mask is not None else f"mask#{item.id}")
            score = float(item.score)
        elif isinstance(item, dict):
            raw_id = item.get("mask_id", item.get("id"))
            if raw_id is not None and not isinstance(raw_id, bool):
                try:
                    rec = self._mask_records.get(int(raw_id))
                    if rec is not None:
                        cached_mask, cached_frame = rec
                except (TypeError, ValueError):
                    pass
            if item.get("pixels") is not None:
                pixels = np.asarray(item["pixels"], dtype=bool)
            elif cached_mask is not None and cached_mask.pixels is not None:
                pixels = np.asarray(cached_mask.pixels, dtype=bool)
            cam_name = str(item.get("cam") or (cached_mask.cam if cached_mask is not None else "agentview"))
            label = str(item.get("label") or (cached_mask.label if cached_mask is not None else f"mask#{raw_id}"))
            score = float(item.get("score", cached_mask.score if cached_mask is not None else 1.0))
            mask_obj = cached_mask
        elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            rec = self._mask_records.get(int(item))
            if rec is None:
                raise CallFailed("ValueError", f"measure: unknown mask_id {int(item)}")
            cached_mask, cached_frame = rec
            mask_obj = cached_mask
            pixels = np.asarray(cached_mask.pixels, dtype=bool) if cached_mask.pixels is not None else None
            cam_name = cached_mask.cam
            label = cached_mask.label
            score = float(cached_mask.score)

        frame = cached_frame
        if frame is None and frames:
            if cam_name in frames:
                frame = frames[cam_name]
            else:
                mapped = _CAM_ALIASES.get(cam_name.strip().lower(), cam_name.strip().lower())
                if mapped in frames:
                    cam_name = mapped
                    frame = frames[mapped]
        return mask_obj, pixels, cam_name, frame, label, score

    def _measure_mask_items(
        self,
        items: Sequence[Any],
        frames: dict[str, RGBDFrame],
        objects: Sequence[SceneObject],
        *,
        cams: Any = "auto",
        keep_id: Optional[int] = None,
    ) -> RR.Thing:
        resolved = [self._resolve_mask_entry(it, frames) for it in items]
        if not resolved:
            return self._missing_thing("mask", "empty mask list", thing_id=keep_id or 0)
        hold_state = self._holding_state()

        # If multiple masks share a camera (e.g. a MaskList returned by `find(cam, ...)`),
        # measure the top-ranked mask rather than merging distinct objects from one view.
        if len(resolved) > 1:
            seen_cams = {entry[2] for entry in resolved}
            if len(seen_cams) < len(resolved):
                resolved = resolved[:1]

        primary_label = resolved[0][4]
        clouds: list[np.ndarray] = []
        cam_origins: list[np.ndarray] = []
        ring_zs: list[float] = []
        masks_map: dict[str, RR.Mask] = {}
        had_depth_frame = False

        for mask_obj, pixels, cam_name, frame, label, score in resolved:
            if frame is not None and frame.depth is not None and pixels is not None:
                if pixels.ndim == 2 and pixels.shape == tuple(frame.depth.shape[:2]):
                    had_depth_frame = True
                    held = self._held_object_mask(frame, hold_state) if hold_state is not None else None
                    pts, eff_robot_mask = self._backproject_target(pixels, frame, held)
                    if len(pts) > 0:
                        clouds.append(pts)
                        cam_origins.append(
                            np.asarray(frame.calibration.extrinsic_c2w, dtype=np.float64)[:3, 3]
                        )
                        rz = estimate_surrounding_ring_z(
                            pixels,
                            frame.depth,
                            frame.calibration,
                            robot_mask=eff_robot_mask,
                        )
                        if rz is not None and math.isfinite(rz):
                            ring_zs.append(float(rz))
                        if mask_obj is not None:
                            masks_map[cam_name] = mask_obj
                        else:
                            masks_map[cam_name] = self._register_mask(
                                cam_name=cam_name,
                                label=label,
                                score=score,
                                pixels=pixels,
                                frame=frame,
                            )

        if clouds:
            all_pts = np.concatenate(clouds, axis=0)
            z_lo_raw = float(np.percentile(all_pts[:, 2], LOW_Q))
            eff_table_z = self.table_z
            if ring_zs:
                eff_table_z = min(eff_table_z, min(ring_zs))
            elif z_lo_raw < eff_table_z:
                eff_table_z = z_lo_raw

            is_holding = False
            gripper_xy: Optional[tuple[float, float]] = None
            try:
                st = self.hal.get_state()
                is_holding = bool(st.is_holding_object)
                if len(st.eef_pose) >= 2:
                    gripper_xy = (float(st.eef_pose[0]), float(st.eef_pose[1]))
            except Exception:
                pass

            pos_xyz, bbox_xyz, quat_xyzw = estimate_3d_box_and_centroid(
                all_pts,
                camera_origins=cam_origins,
                ring_zs=ring_zs,
                table_z=eff_table_z,
                is_flat_hint=primary_label.endswith(("_zone", "_pad")),
                is_holding_object=is_holding,
                gripper_xy=gripper_xy,
            )
            warning = (
                f"only {len(all_pts)} depth points: measure again closer or from another camera"
                if len(all_pts) < 30
                else None
            )
            return self._build_thing_from_3d(
                label=primary_label,
                pos_xyz=pos_xyz,
                bbox_xyz=bbox_xyz,
                quat_xyzw=quat_xyzw,
                masks_map=masks_map,
                views=list(masks_map.keys()),
                warning=warning,
                keep_id=keep_id,
            )

        if had_depth_frame:
            return self._missing_thing(
                primary_label,
                "the outline has no valid depth readings off the robot",
                thing_id=keep_id or 0,
            )

        # Pure mock fallback (only when NO RGB-D frame/depth exists at all).
        matches = self._match_scene_objects(primary_label, objects)
        if matches:
            return self._scene_object_to_thing(matches[0], frames, matches[1:], cams=cams)
        return self._missing_thing(
            primary_label,
            f"no tracked object or depth frame matching mask '{primary_label}'",
            thing_id=keep_id or 0,
        )

    def _measure_text_with_sam3(
        self,
        query: str,
        sam3: Any,
        frames: dict[str, RGBDFrame],
        objects: Sequence[SceneObject],
        *,
        cams: Any = "auto",
        near_xyz: Optional[Sequence[float]] = None,
        keep_id: Optional[int] = None,
    ) -> RR.Thing:
        cam_names = self._resolve_measure_cams(cams, frames)
        cam_frames = [(c, frames[c]) for c in cam_names if c in frames and frames[c].depth is not None]
        if not cam_frames:
            return self._missing_thing(
                query,
                "no live RGB-D frames available for on-demand SAM3 measurement",
                thing_id=keep_id or 0,
            )

        sem_tokens, pos_hint = _parse_query_tokens(query)
        head, relation = split_relational_query(query)
        if relation is not None:
            sem_tokens, pos_hint = _parse_query_tokens(head)
        robot_state: Optional[RobotState] = None
        try:
            robot_state = self.hal.get_state()
        except Exception:
            pass
        hold_state = (
            robot_state
            if (self.held_object_masking and robot_state is not None and robot_state.is_holding_object)
            else None
        )

        def _run_prompt(
            prompt_text: str,
        ) -> tuple[list[FusedObservation3D], list[tuple[str, RGBDFrame, Any, np.ndarray]]]:
            def _seg_one(cam_name: str, frame: RGBDFrame) -> tuple[str, RGBDFrame, list[Any]]:
                dets = sam3.segment_prompt(
                    frame,
                    text=prompt_text,
                    min_score=0.25,
                    max_results=8,
                )
                return cam_name, frame, dets

            per_cam_results: list[tuple[str, RGBDFrame, list[Any]]] = []
            try:
                if len(cam_frames) > 1:
                    with ThreadPoolExecutor(max_workers=len(cam_frames)) as pool:
                        futs = [pool.submit(_seg_one, c, fr) for c, fr in cam_frames]
                        for fut in futs:
                            per_cam_results.append(fut.result())
                else:
                    per_cam_results.append(_seg_one(cam_frames[0][0], cam_frames[0][1]))
            except (ConnectionError, RuntimeError) as exc:
                raise CallFailed("RobotError", f"SAM3 measure failed: {exc}") from None

            view_dets: list[ViewDetection3D] = []
            raw_entries: list[tuple[str, RGBDFrame, Any, np.ndarray]] = []
            for cam_name, frame, dets in per_cam_results:
                cam_origin = np.asarray(frame.calibration.extrinsic_c2w, dtype=np.float64)[:3, 3]
                held = self._held_object_mask(frame, hold_state) if hold_state is not None else None
                for det in dets:
                    pts, eff_robot_mask = self._backproject_target(det.mask, frame, held)
                    if len(pts) == 0:
                        continue
                    ring_z = estimate_surrounding_ring_z(
                        det.mask,
                        frame.depth,
                        frame.calibration,
                        robot_mask=eff_robot_mask,
                    )
                    view_dets.append(
                        ViewDetection3D(
                            cam_name=cam_name,
                            label=query.strip(),
                            score=det.score,
                            color_rgb=det.color_rgb,
                            points_world=pts,
                            camera_origin=cam_origin,
                            ring_z=ring_z,
                            area_px=det.area,
                        )
                    )
                    raw_entries.append((cam_name, frame, det, np.median(pts, axis=0)))

            if not view_dets:
                return [], []

            ring_vals = [
                float(d.ring_z)
                for d in view_dets
                if d.ring_z is not None and math.isfinite(d.ring_z)
            ]
            if ring_vals:
                eff_table_z = min(self.table_z, min(ring_vals))
            else:
                z_los = [float(np.percentile(d.points_world[:, 2], LOW_Q)) for d in view_dets]
                eff_table_z = min(self.table_z, min(z_los))

            fused = fuse_multiview_detections(
                view_dets,
                table_z=eff_table_z,
                robot_state=robot_state,
                existing_objects=objects,
            )
            return fused, raw_entries

        prompt_used = head if relation is not None else query.strip()
        fused, raw_entries = _run_prompt(prompt_used)
        if not fused and pos_hint is not None:
            sem_query = " ".join(sem_tokens).strip()
            if sem_query and sem_query.lower() != prompt_used.lower():
                prompt_used = sem_query
                fused, raw_entries = _run_prompt(prompt_used)

        if not fused:
            return self._missing_thing(
                query.strip(),
                f"SAM3 outlined no '{query.strip()}' in {', '.join(c for c, _ in cam_frames)}",
                thing_id=keep_id or 0,
            )

        ordered = self._sort_fused_by_hint(fused, pos_hint, near_xyz=near_xyz)
        if near_xyz is None and pos_hint is None and len(ordered) > 1:
            ranked = self._rank_by_spatial_context(
                ordered, query=query, head=head, relation=relation, all_objects=objects, allow_external=False
            )
            if ranked:
                ordered = ranked
        chosen = ordered[0]
        others = ordered[1:]

        masks_map: dict[str, RR.Mask] = {}
        chosen_pos = np.asarray(chosen.pos_xyz, dtype=np.float64)
        for cname in chosen.views:
            cam_cands = [e for e in raw_entries if e[0] == cname]
            if not cam_cands:
                continue
            _, fr, det, _ = min(
                cam_cands,
                key=lambda e: float(np.linalg.norm(e[3] - chosen_pos)),
            )
            masks_map[cname] = self._register_mask(
                cam_name=cname,
                label=query.strip(),
                score=det.score,
                pixels=det.mask,
                frame=fr,
                box=det.bbox_2d,
                prompt={"text": prompt_used},
            )

        cand_lines = [
            f"'{c.label}' at ({c.pos_xyz[0]:.3f}, {c.pos_xyz[1]:.3f}, {c.pos_xyz[2]:.3f})"
            for c in others[:4]
        ]
        return self._build_thing_from_3d(
            label=query.strip(),
            pos_xyz=chosen.pos_xyz,
            bbox_xyz=chosen.bbox_xyz,
            quat_xyzw=chosen.quat_xyzw,
            masks_map=masks_map,
            views=list(chosen.views),
            other_candidates=cand_lines,
            keep_id=keep_id,
        )

    def _resolve_cam_name(self, cam: Any, available: Sequence[str]) -> str:
        if not isinstance(cam, str) or not cam.strip():
            raise CallFailed("ValueError", f"camera name must be a string, got {cam!r}")
        raw = cam.strip()
        if raw in available:
            return raw
        mapped = _CAM_ALIASES.get(raw.lower(), raw.lower())
        if mapped in available:
            return mapped
        if available:
            raise CallFailed("ValueError", f"camera must be one of {', '.join(available)}, not {cam!r}")
        raise CallFailed("ValueError", f"no camera frames available for {cam!r}")

    def _match_scene_objects(
        self,
        query: str,
        objects: Sequence[SceneObject],
    ) -> list[SceneObject]:
        """Match perceived `SceneObject`s by semantic label + positional hints (`left`/`right`/`front`/`back`)."""
        if not objects:
            return []
        head, relation = split_relational_query(query)
        match_query = head if relation is not None else query
        raw_norm = _normalize_text(match_query)
        sem_tokens, pos_hint = _parse_query_tokens(match_query)
        if not sem_tokens and not raw_norm:
            return list(objects)

        scored: list[tuple[float, int, float, SceneObject]] = []
        for obj in objects:
            score = _score_label_match(sem_tokens, raw_norm, obj.label)
            if score <= 0.0:
                continue
            status_rank = 2 if obj.status == "tracked" else (1 if obj.status == "occluded" else 0)
            scored.append((score, status_rank, float(obj.conf), obj))

        if not scored:
            return []

        best_score = max(s[0] for s in scored)
        top_tier = [item for item in scored if item[0] >= best_score - 10.0]

        if pos_hint is not None and len(top_tier) > 1:
            # LIBERO / Fast-RUA benchmark directions (libero_concise/system.md lines 52-54):
            # "left" = -y, "right" = +y, "front" = +x, "back" = -x.
            if pos_hint == "left":
                top_tier.sort(key=lambda it: (float(it[3].pos_xyz[1]), -it[0]))
            elif pos_hint == "right":
                top_tier.sort(key=lambda it: (-float(it[3].pos_xyz[1]), -it[0]))
            elif pos_hint in ("front", "near"):
                top_tier.sort(key=lambda it: (-float(it[3].pos_xyz[0]), -it[0]))
            elif pos_hint in ("back", "far", "rear"):
                top_tier.sort(key=lambda it: (float(it[3].pos_xyz[0]), -it[0]))
            elif pos_hint in ("top", "upper"):
                top_tier.sort(key=lambda it: (-float(it[3].pos_xyz[2]), -it[0]))
            elif pos_hint in ("bottom", "lower"):
                top_tier.sort(key=lambda it: (float(it[3].pos_xyz[2]), -it[0]))
            elif pos_hint in ("nearest", "closest"):
                eef = self.hal.get_state().eef_pose[:3]
                top_tier.sort(
                    key=lambda it: (
                        math.dist(it[3].pos_xyz, (float(eef[0]), float(eef[1]), float(eef[2]))),
                        -it[0],
                    )
                )
        else:
            top_tier.sort(key=lambda it: (-it[1], -it[0], -it[2], int(it[3].age_ms)))
            if len(top_tier) > 1:
                ranked = self._rank_by_spatial_context(
                    [it[3] for it in top_tier],
                    query=query,
                    head=head,
                    relation=relation,
                    all_objects=objects,
                )
                if ranked:
                    order = {id(o): i for i, o in enumerate(ranked)}
                    top_tier.sort(key=lambda it: order.get(id(it[3]), len(order)))

        rest = [item for item in scored if item not in top_tier]
        rest.sort(key=lambda it: (-it[0], -it[1], -it[2]))
        return [it[3] for it in top_tier] + [it[3] for it in rest]

    def _build_mask_for_object(
        self,
        obj: SceneObject,
        cam_name: str,
        frame: Optional[RGBDFrame],
    ) -> RR.Mask:
        h, w = (int(frame.rgb.shape[0]), int(frame.rgb.shape[1])) if frame is not None else (240, 320)
        mask_bool = np.zeros((h, w), dtype=bool)
        cx, cy = w * 0.5, h * 0.5
        x0, y0, x1, y1 = int(cx) - 8, int(cy) - 8, int(cx) + 8, int(cy) + 8

        if frame is not None:
            px_center = _project_world_point(obj.pos_xyz, frame.calibration)
            bx, by, bz = obj.bbox_xyz
            hx, hy, hz = 0.5 * max(bx, 0.02), 0.5 * max(by, 0.02), 0.5 * max(bz, 0.01)
            corners = [
                (obj.pos_xyz[0] + dx, obj.pos_xyz[1] + dy, obj.pos_xyz[2] + dz)
                for dx in (-hx, hx)
                for dy in (-hy, hy)
                for dz in (-hz, hz)
            ]
            pts = [p for c in corners if (p := _project_world_point(c, frame.calibration)) is not None]
            if px_center is not None:
                pts.append(px_center)
                cx, cy = px_center
            if pts:
                us = [p[0] for p in pts]
                vs = [p[1] for p in pts]
                x0 = max(0, int(math.floor(min(us))))
                y0 = max(0, int(math.floor(min(vs))))
                x1 = min(w - 1, int(math.ceil(max(us))))
                y1 = min(h - 1, int(math.ceil(max(vs))))
                if px_center is None:
                    cx = 0.5 * (x0 + x1)
                    cy = 0.5 * (y0 + y1)
        x0 = max(0, min(w - 1, x0))
        y0 = max(0, min(h - 1, y0))
        x1 = max(x0, min(w - 1, x1))
        y1 = max(y0, min(h - 1, y1))
        mask_bool[y0 : y1 + 1, x0 : x1 + 1] = True
        return self._register_mask(
            cam_name=cam_name,
            label=obj.label,
            score=float(obj.conf),
            pixels=mask_bool,
            frame=frame,
            box=(x0, y0, x1, y1),
            centroid=(float(cx), float(cy)),
        )

    def _scene_object_to_thing(
        self,
        obj: SceneObject,
        frames: dict[str, RGBDFrame],
        other_candidates: Sequence[SceneObject] = (),
        cams: Any = "auto",
    ) -> RR.Thing:
        cx, cy, cz = (float(obj.pos_xyz[0]), float(obj.pos_xyz[1]), float(obj.pos_xyz[2]))
        bx, by, bz = (float(obj.bbox_xyz[0]), float(obj.bbox_xyz[1]), float(obj.bbox_xyz[2]))
        top_z = round(cz + 0.5 * bz, 4)
        # Do NOT clamp upward to table_z=0.0: LIBERO tables can sit at negative arm-frame z (e.g. -0.011 m).
        bottom_z = round(cz - 0.5 * bz, 4)
        length = round(max(bx, by), 4)
        width = round(min(bx, by), 4)
        height = round(bz, 4)
        is_round = abs(bx - by) < 0.012
        grip_yaw: Optional[float] = None if is_round else (0.0 if bx >= by else 90.0)

        if cams == "auto" or cams is None:
            cam_names = list(frames.keys())
        elif isinstance(cams, str):
            cam_names = [self._resolve_cam_name(cams, list(frames.keys()))] if frames else [cams]
        else:
            cam_names = [self._resolve_cam_name(c, list(frames.keys())) for c in cams] if frames else list(cams)

        visible_cams: list[str] = []
        masks_map: dict[str, RR.Mask] = {}
        for cname in cam_names:
            fr = frames.get(cname)
            if fr is not None and _project_world_point(obj.pos_xyz, fr.calibration) is not None:
                visible_cams.append(cname)
                masks_map[cname] = self._build_mask_for_object(obj, cname, fr)
        if not visible_cams:
            visible_cams = cam_names[:1] if cam_names else ["agentview"]

        thing_id = self._obj_id_to_thing_id.get(obj.obj_id)
        if thing_id is None:
            thing_id = self._next_thing_id
            self._next_thing_id += 1
            self._obj_id_to_thing_id[obj.obj_id] = thing_id

        cand_lines = [
            f"'{c.label}' at ({c.pos_xyz[0]:.3f}, {c.pos_xyz[1]:.3f}, {c.pos_xyz[2]:.3f})"
            for c in other_candidates[:4]
        ]
        warning = None
        if obj.status != "tracked":
            warning = f"status={obj.status} (age={obj.age_ms} ms)"

        center_xyz = (round(cx, 4), round(cy, 4), round(cz, 4))
        thing = RR.Thing(
            id=thing_id,
            label=obj.label,
            found=True,
            center_xyz=center_xyz,
            top=top_z,
            size=(length, width, height),
            grip_yaw=grip_yaw,
            on="table" if abs(bottom_z - self.table_z) < 0.015 else f"z {bottom_z:.3f}",
            on_z=bottom_z,
            views=visible_cams,
            warning=warning,
            candidates=cand_lines,
            masks=RR.Views(masks_map),
            seq=self._steps_used,
            round=is_round,
            step=self._steps_used,
        )
        # Extra convenience attributes expected by Fast-RUA/Async-RUA callers (survives HostUnpickler).
        thing.pos = center_xyz
        thing.bottom = bottom_z
        thing.bbox = (round(bx, 4), round(by, 4), round(bz, 4))
        self._things_by_id[thing_id] = thing
        return thing

    # ------------------------------------------------------------------
    # Perception & Reading RPCs
    # ------------------------------------------------------------------

    def _rpc_look(
        self,
        cams: Any = "all",
        *,
        grid: bool = False,
        marks: Any = None,
        masks: Any = None,
        crop: Any = None,
        zoom: Any = None,
        tile: bool = False,
        note: Optional[str] = None,
    ) -> RR.Picture:
        frames = self._get_rgbd_frames_safe()
        snap_rgb_jpegs: dict[str, bytes] = {}
        try:
            snap = self.perception.get_snapshot(self._cell_epoch)
            if snap and snap.rgb_frames:
                snap_rgb_jpegs = dict(snap.rgb_frames)
        except Exception:
            pass

        available = sorted(set(frames.keys()) | set(snap_rgb_jpegs.keys()))
        if not available:
            raise CallFailed("RobotError", "look: no camera frames are currently available")

        if cams in ("all", None):
            # Prefer agentview first, then wrist, then any others.
            preferred = [c for c in ("agentview", "wrist") if c in available]
            names = preferred + [c for c in available if c not in preferred]
        elif isinstance(cams, str):
            names = [self._resolve_cam_name(cams, available)]
        else:
            names = [self._resolve_cam_name(c, available) for c in cams]

        if not names:
            raise CallFailed("ValueError", "look: name at least one camera")
        if crop is not None and len(names) > 1:
            raise CallFailed("ValueError", "look: crop applies to one camera at a time")

        need_overlay = bool(grid or marks or masks or crop is not None or zoom is not None or tile)
        rendered_arrays: list[tuple[str, np.ndarray]] = []
        rendered_jpegs: list[tuple[str, bytes]] = []
        notes: list[str] = []

        for cam in names:
            frame = frames.get(cam)
            raw_jpeg = snap_rgb_jpegs.get(cam) or (frame.rgb_jpeg if frame is not None else b"")
            if need_overlay:
                rgb = frame.rgb if frame is not None else _decode_jpeg_rgb(raw_jpeg)
                if rgb is None:
                    notes.append(f"no decodable RGB image for {cam}")
                    continue
                outlines = self._extract_outlines(masks, cam)
                cal = frame.calibration if frame is not None else None
                project_fn = (
                    (lambda p, c=cal: _project_world_point(_parse_point(p), c))
                    if cal is not None
                    else None
                )
                try:
                    img_out, more = rua_overlay.render(
                        rgb,
                        cam=cam,
                        grid=bool(grid),
                        marks=marks,
                        outlines=outlines,
                        crop=crop,
                        zoom=zoom,
                        project=project_fn,
                    )
                except Exception as exc:
                    raise CallFailed("ValueError", str(exc)) from None
                rendered_arrays.append((cam, img_out))
                rendered_jpegs.append((cam, _encode_rgb_jpeg(img_out, quality=self.jpeg_quality)))
                notes.extend(more)
            else:
                if raw_jpeg:
                    rendered_jpegs.append((cam, raw_jpeg))
                elif frame is not None:
                    rendered_jpegs.append((cam, _encode_rgb_jpeg(frame.rgb, quality=self.jpeg_quality)))
                else:
                    notes.append(f"no {cam} picture available")

        if not rendered_jpegs:
            raise CallFailed("RobotError", "look: none of the requested camera pictures is available")

        extras = [w for w, on in (("grid", grid), ("marks", marks), ("outlines", masks), ("crop", crop)) if on]
        extra_str = f" ({', '.join(extras)})" if extras else ""
        note_str = f" — {note}" if note else ""

        if tile and len(rendered_arrays) > 1:
            tiled = rua_overlay.side_by_side([im for _, im in rendered_arrays])
            tiled_jpeg = _encode_rgb_jpeg(tiled, quality=self.jpeg_quality)
            cam_tag = "+".join(c for c, _ in rendered_arrays)
            self.pending_pictures.append((cam_tag, tiled_jpeg))
            self.pending_picture_captions.append(f"look: {cam_tag}{extra_str} (side by side){note_str}")
        else:
            for cam, jpg in rendered_jpegs:
                self.pending_pictures.append((cam, jpg))
                self.pending_picture_captions.append(f"look: {cam}{extra_str}{note_str}")

        what = ", ".join(c for c, _ in rendered_jpegs) + extra_str + (
            ", side by side" if tile and len(rendered_arrays) > 1 else ""
        )
        return RR.Picture(cams=[c for c, _ in rendered_jpegs], what=what, notes=notes)

    @staticmethod
    def _extract_outlines(masks: Any, cam: str) -> list[tuple[np.ndarray, str]]:
        if masks is None:
            return []
        out: list[tuple[np.ndarray, str]] = []
        for item in RR.mask_items(masks):
            if isinstance(item, RR.Mask):
                if item.cam == cam:
                    out.append((item.pixels, f"#{item.id} {item.label}"))
            elif isinstance(item, RR.Thing):
                m = item.masks.get(cam)
                if m is not None:
                    out.append((m.pixels, f"T{item.id} {item.label}"))
        return out

    def _rpc_measure(self, target: Any, *, cams: Any = "auto") -> RR.Thing:
        objects, _ = self.perception.get_scene_objects()
        frames = self._get_rgbd_frames_safe()
        sam3 = self._get_sam3_segmenter()

        # Case 1: Re-measuring a previously measured Thing.
        if isinstance(target, RR.Thing):
            if sam3 is not None and frames:
                lbl = (target.label or "").strip()
                is_semantic = bool(
                    lbl
                    and not lbl.startswith(("at (", "box (", "point@"))
                    and "+/" not in lbl
                )
                if is_semantic:
                    return self._measure_text_with_sam3(
                        lbl,
                        sam3,
                        frames,
                        objects,
                        cams=cams,
                        near_xyz=target.center_xyz,
                        keep_id=target.id,
                    )
                if target.center_xyz is not None:
                    cam_names = self._resolve_measure_cams(cams, frames)
                    click_masks: list[RR.Mask] = []
                    for cname in cam_names:
                        fr = frames.get(cname)
                        if fr is None or fr.depth is None:
                            continue
                        px = _project_world_point(target.center_xyz, fr.calibration)
                        if px is None:
                            continue
                        try:
                            dets = sam3.segment_prompt(
                                fr,
                                points=[px],
                                labels=[1],
                                min_score=0.0,
                                max_results=3,
                            )
                        except (ConnectionError, RuntimeError) as exc:
                            raise CallFailed("RobotError", f"SAM3 measure failed: {exc}") from None
                        if not dets:
                            continue
                        h, w = fr.rgb.shape[:2]
                        xi = min(max(int(round(px[0])), 0), w - 1)
                        yi = min(max(int(round(px[1])), 0), h - 1)
                        covering = [d for d in dets if bool(d.mask[yi, xi])]
                        chosen_det = covering[0] if covering else dets[0]
                        click_masks.append(
                            self._register_mask(
                                cam_name=cname,
                                label=target.label,
                                score=chosen_det.score,
                                pixels=chosen_det.mask,
                                frame=fr,
                                box=chosen_det.bbox_2d,
                                prompt={"points": [px], "labels": [1]},
                            )
                        )
                    if click_masks:
                        return self._measure_mask_items(
                            click_masks,
                            frames,
                            objects,
                            cams=cams,
                            keep_id=target.id,
                        )
                    return self._missing_thing(
                        target.label,
                        f"nothing outlined where Thing#{target.id} was",
                        thing_id=target.id,
                    )

            matches = self._match_scene_objects(target.label, objects)
            if matches and target.center_xyz is not None:
                prev = target.center_xyz
                matches.sort(key=lambda o: math.dist(o.pos_xyz, prev))
            if matches:
                return self._scene_object_to_thing(matches[0], frames, matches[1:], cams=cams)
            return self._missing_thing(
                target.label,
                f"no tracked object matching '{target.label}'",
                thing_id=target.id,
            )

        # Case 2: Measuring a Mask, mask_id, mask dict, or sequence of Masks — ALWAYS back-project real pixels!
        if isinstance(target, RR.Mask):
            return self._measure_mask_items([target], frames, objects, cams=cams)

        if isinstance(target, dict) and any(k in target for k in ("pixels", "mask_id", "id")):
            return self._measure_mask_items([target], frames, objects, cams=cams)

        if isinstance(target, (int, np.integer)) and not isinstance(target, bool):
            return self._measure_mask_items([int(target)], frames, objects, cams=cams)

        if isinstance(target, (list, tuple)) and target and all(
            isinstance(m, RR.Mask)
            or (isinstance(m, dict) and any(k in m for k in ("pixels", "mask_id", "id")))
            for m in target
        ):
            return self._measure_mask_items(target, frames, objects, cams=cams)

        # Case 3: Measuring by pixel `(cam, (x, y))`.
        if (
            isinstance(target, (list, tuple))
            and len(target) == 2
            and isinstance(target[0], str)
            and isinstance(target[1], (list, tuple))
            and len(target[1]) == 2
        ):
            if sam3 is not None and frames:
                cam_name = self._resolve_cam_name(target[0], list(frames.keys()))
                frame = frames[cam_name]
                try:
                    px_x, px_y = float(target[1][0]), float(target[1][1])
                except (TypeError, ValueError, IndexError):
                    raise CallFailed(
                        "ValueError", "measure((cam, (x, y))): (x, y) must be two numbers"
                    ) from None
                if not (math.isfinite(px_x) and math.isfinite(px_y)):
                    raise CallFailed(
                        "ValueError", "measure((cam, (x, y))): (x, y) must be finite numbers"
                    )
                try:
                    dets = sam3.segment_prompt(
                        frame,
                        points=[(px_x, px_y)],
                        labels=[1],
                        min_score=0.0,
                        max_results=3,
                    )
                except (ConnectionError, RuntimeError) as exc:
                    raise CallFailed("RobotError", f"SAM3 measure failed: {exc}") from None
                if dets:
                    h, w = frame.rgb.shape[:2]
                    xi = min(max(int(round(px_x)), 0), w - 1)
                    yi = min(max(int(round(px_y)), 0), h - 1)
                    covering = [d for d in dets if bool(d.mask[yi, xi])]
                    chosen_det = covering[0] if covering else dets[0]
                    mask_obj = self._register_mask(
                        cam_name=cam_name,
                        label=chosen_det.label,
                        score=chosen_det.score,
                        pixels=chosen_det.mask,
                        frame=frame,
                        box=chosen_det.bbox_2d,
                        prompt={"points": [(px_x, px_y)], "labels": [1]},
                    )
                    return self._measure_mask_items([mask_obj], frames, objects, cams=cams)
                return self._missing_thing(
                    f"at ({px_x:.0f}, {px_y:.0f})",
                    f"SAM3 outlines no object at ({px_x:.0f}, {px_y:.0f}) in {cam_name}",
                )

            spot = self._rpc_to_world(target[0], target[1])
            if spot.xyz is not None and objects:
                nearest = min(objects, key=lambda o: math.dist(o.pos_xyz, spot.xyz))
                if math.dist(nearest.pos_xyz, spot.xyz) <= 0.12:
                    return self._scene_object_to_thing(nearest, frames, cams=cams)
            if spot.xyz is not None:
                thing_id = self._next_thing_id
                self._next_thing_id += 1
                thing = RR.Thing(
                    id=thing_id,
                    label=f"point@{target[0]}",
                    found=True,
                    center_xyz=spot.xyz,
                    top=spot.xyz[2],
                    size=(0.04, 0.04, 0.04),
                    grip_yaw=None,
                    on="table",
                    on_z=self.table_z,
                    views=[str(target[0])],
                    round=True,
                )
                thing.pos = spot.xyz
                thing.bottom = self.table_z
                thing.bbox = (0.04, 0.04, 0.04)
                self._things_by_id[thing_id] = thing
                return thing
            return self._missing_thing(str(target), "depth unavailable at pixel")

        # Case 4: Semantic string query.
        if not isinstance(target, str) or not target.strip():
            raise CallFailed(
                "ValueError",
                "measure(target): target must be a description, Mask, Thing, or (cam, (x, y))",
            )

        if sam3 is not None and frames:
            raw_norm = _normalize_text(target)
            sem_tokens, pos_hint = _parse_query_tokens(target)
            cur_ns = now_ns()
            fresh_exact = [
                obj
                for obj in objects
                if obj.status == "tracked"
                and float(obj.conf) >= 0.5
                and int(obj.age_ms) <= 2000
                and (int(obj.last_seen_ns) == 0 or (cur_ns - int(obj.last_seen_ns)) <= 2_500_000_000)
                and _score_label_match(sem_tokens, raw_norm, obj.label) >= 98.0
            ]
            if len(fresh_exact) == 1 and pos_hint is None:
                return self._scene_object_to_thing(fresh_exact[0], frames, cams=cams)
            return self._measure_text_with_sam3(target, sam3, frames, objects, cams=cams)

        matches = self._match_scene_objects(target, objects)
        if not matches:
            avail = ", ".join(sorted({o.label for o in objects})) or "none"
            return self._missing_thing(
                target,
                f"no perceived object matching '{target}' (currently visible: {avail})",
            )

        return self._scene_object_to_thing(matches[0], frames, matches[1:], cams=cams)

    def _rpc_find(
        self,
        cam: Any = "agentview",
        text: Any = None,
        *,
        at: Any = None,
        points: Any = None,
        labels: Any = None,
        box: Any = None,
    ) -> RR.MaskList:
        frames = self._get_rgbd_frames_safe()
        available = list(frames.keys()) or ["agentview"]

        # Convenience: allow `robot.find("red_cube")` if first arg isn't a camera name.
        if text is None and at is None and points is None and box is None and isinstance(cam, str):
            low = cam.strip().lower()
            if cam not in available and low not in _CAM_ALIASES:
                text = cam
                cam = available[0]

        cam_name = self._resolve_cam_name(cam, available)
        frame = frames.get(cam_name)
        sam3 = self._get_sam3_segmenter()

        # On-demand SAM3 segmentation directly on the live rendered RGB frame!
        if sam3 is not None and frame is not None:
            if text is not None and any(v is not None for v in (at, points, labels, box)):
                raise CallFailed(
                    "ValueError",
                    "find: give text, or at= / points= / box= (not text together with them)",
                )
            text_arg: Optional[str] = None
            pts_arg: Optional[list[tuple[float, float]]] = None
            lbls_arg: Optional[list[int]] = None
            box_arg: Optional[tuple[float, float, float, float]] = None
            prompt_meta: dict[str, Any] = {}

            if text is not None:
                if not isinstance(text, str) or not text.strip():
                    raise CallFailed("ValueError", "find: text must be a non-empty string")
                text_arg = text.strip()
                prompt_meta["text"] = text_arg
            else:
                if at is not None:
                    if points is not None:
                        raise CallFailed("ValueError", "find: give at= or points=, not both")
                    try:
                        ax, ay = float(at[0]), float(at[1])
                    except (TypeError, ValueError, IndexError):
                        raise CallFailed("ValueError", "find: at=(x, y) must be two pixel numbers") from None
                    if not (math.isfinite(ax) and math.isfinite(ay)):
                        raise CallFailed("ValueError", "find: at=(x, y) must be finite numbers")
                    pts_arg = [(ax, ay)]
                    lbls_arg = [1]
                elif points is not None:
                    try:
                        pts_arr = np.asarray(points, dtype=np.float64)
                    except (TypeError, ValueError):
                        pts_arr = np.zeros((0,), dtype=np.float64)
                    if pts_arr.shape == (2,):
                        pts_arr = pts_arr[None, :]
                    if (
                        pts_arr.ndim != 2
                        or pts_arr.shape[1] != 2
                        or len(pts_arr) == 0
                        or not bool(np.all(np.isfinite(pts_arr)))
                    ):
                        raise CallFailed("ValueError", "find: points must be [(x, y), ...] pixel coordinates")
                    pts_arg = [(float(p[0]), float(p[1])) for p in pts_arr]
                    if labels is not None:
                        try:
                            lbls_arg = [int(v) for v in labels]
                        except (TypeError, ValueError):
                            raise CallFailed("ValueError", "find: labels must be 1 or 0 per point") from None
                        if len(lbls_arg) != len(pts_arg) or any(v not in (0, 1) for v in lbls_arg):
                            raise CallFailed(
                                "ValueError",
                                "find: labels are one 1 (on the object) or 0 (not on it) per point",
                            )
                    else:
                        lbls_arg = [1] * len(pts_arg)
                elif labels is not None:
                    raise CallFailed("ValueError", "find: labels require points")

                if box is not None:
                    try:
                        b_arr = np.asarray(box, dtype=np.float64).reshape(-1)
                    except (TypeError, ValueError):
                        b_arr = np.zeros((0,), dtype=np.float64)
                    if (
                        b_arr.size != 4
                        or not bool(np.all(np.isfinite(b_arr)))
                        or float(b_arr[2]) <= float(b_arr[0])
                        or float(b_arr[3]) <= float(b_arr[1])
                    ):
                        raise CallFailed(
                            "ValueError", "find: box must be (x0, y0, x1, y1) with x1 > x0 and y1 > y0"
                        )
                    box_arg = (float(b_arr[0]), float(b_arr[1]), float(b_arr[2]), float(b_arr[3]))

                if pts_arg is None and box_arg is None:
                    raise CallFailed(
                        "ValueError",
                        "find: give text, at=(x, y), points=[(x, y), ...] or box=(x0, y0, x1, y1)",
                    )
                if pts_arg is not None:
                    prompt_meta["points"] = pts_arg
                    prompt_meta["labels"] = lbls_arg
                if box_arg is not None:
                    prompt_meta["box"] = box_arg

            try:
                dets = sam3.segment_prompt(
                    frame,
                    text=text_arg,
                    points=pts_arg,
                    labels=lbls_arg,
                    box=box_arg,
                    min_score=0.25 if text_arg is not None else 0.0,
                    max_results=8,
                )
            except ValueError as exc:
                raise CallFailed("ValueError", str(exc)) from None
            except (ConnectionError, RuntimeError) as exc:
                raise CallFailed("RobotError", f"SAM3 find failed: {exc}") from None

            masks = [
                self._register_mask(
                    cam_name=cam_name,
                    label=det.label,
                    score=det.score,
                    pixels=det.mask,
                    frame=frame,
                    box=det.bbox_2d,
                    prompt=prompt_meta,
                )
                for det in dets
            ]
            return RR.MaskList(masks)

        # Fallback (no Sam3Segmenter active, e.g. ColorDepthSegmenter or MockPerceptionSource).
        objects, _ = self.perception.get_scene_objects()
        eff_at = at
        if eff_at is None and points is not None:
            try:
                pts_arr = np.asarray(points, dtype=np.float64)
                if pts_arr.shape == (2,):
                    eff_at = (float(pts_arr[0]), float(pts_arr[1]))
                elif pts_arr.ndim == 2 and pts_arr.shape[1] == 2 and len(pts_arr) > 0:
                    pos_idx = 0
                    if labels is not None:
                        for i, v in enumerate(labels):
                            if int(v) == 1:
                                pos_idx = i
                                break
                    eff_at = (float(pts_arr[pos_idx, 0]), float(pts_arr[pos_idx, 1]))
            except (TypeError, ValueError):
                pass

        matched: list[SceneObject]
        if isinstance(text, str) and text.strip():
            matched = self._match_scene_objects(text, objects)
        elif eff_at is not None and frame is not None:
            spot = self._rpc_to_world(cam_name, eff_at)
            if spot.xyz is not None and objects:
                matched = sorted(objects, key=lambda o: math.dist(o.pos_xyz, spot.xyz))[:1]
            else:
                matched = []
        else:
            matched = list(objects)

        masks = []
        for obj in matched:
            m = self._build_mask_for_object(obj, cam_name, frame)
            if box is not None and len(box) == 4:
                bx0, by0, bx1, by1 = (float(v) for v in box)
                cx, cy = m.centroid
                if not (min(bx0, bx1) <= cx <= max(bx0, bx1) and min(by0, by1) <= cy <= max(by0, by1)):
                    continue
            masks.append(m)
        return RR.MaskList(masks)

    def _rpc_to_world(
        self,
        cam: str,
        xy: Any,
        *,
        z: Optional[float] = None,
        pair: Any = None,
    ) -> RR.Spot:
        del pair
        frames = self._get_rgbd_frames_safe()
        cam_name = self._resolve_cam_name(cam, list(frames.keys()))
        frame = frames[cam_name]
        try:
            u, v = float(xy[0]), float(xy[1])
        except (TypeError, ValueError, IndexError):
            raise CallFailed("ValueError", "to_world(cam, (x, y)): xy must be two numbers") from None

        z_val = _parse_optional_float(z, "z")
        if z_val is not None:
            pt = _unproject_pixel(u, v, frame.calibration, plane_z=z_val)
            source = f"z={z_val:.3f}"
        else:
            h, w = frame.depth.shape[:2]
            ix = int(min(max(round(u), 0), w - 1))
            iy = int(min(max(round(v), 0), h - 1))
            d = float(frame.depth[iy, ix])
            pt = _unproject_pixel(u, v, frame.calibration, depth_m=d)
            source = "depth"

        if pt is None:
            return RR.Spot(xyz=None, cam=cam_name, px=(u, v), source=source, warning="no valid depth at pixel")
        rounded = (round(pt[0], 4), round(pt[1], 4), round(pt[2], 4))
        return RR.Spot(xyz=rounded, cam=cam_name, px=(u, v), source=source)

    def _rpc_to_pixel(self, xyz: Any, cam: str = "agentview") -> Optional[tuple[float, float]]:
        frames = self._get_rgbd_frames_safe()
        cam_name = self._resolve_cam_name(cam, list(frames.keys()))
        pt = _parse_point(xyz)
        px = _project_world_point(pt, frames[cam_name].calibration)
        if px is None:
            return None
        return (round(px[0], 1), round(px[1], 1))

    def _rpc_image(self, cam: str = "agentview") -> np.ndarray:
        frames = self._get_rgbd_frames_safe()
        if frames:
            cam_name = self._resolve_cam_name(cam, list(frames.keys()))
            return np.asarray(frames[cam_name].rgb, dtype=np.uint8).copy()
        snap = self.perception.get_snapshot(self._cell_epoch)
        cam_name = self._resolve_cam_name(cam, list(snap.rgb_frames.keys()))
        rgb = _decode_jpeg_rgb(snap.rgb_frames[cam_name])
        if rgb is None:
            raise CallFailed("RobotError", f"image({cam!r}): unavailable")
        return rgb

    def _rpc_depth(self, cam: str = "agentview") -> np.ndarray:
        frames = self._get_rgbd_frames_safe()
        cam_name = self._resolve_cam_name(cam, list(frames.keys()))
        return np.asarray(frames[cam_name].depth, dtype=np.float32).copy()

    def _rpc_camera(self, cam: str = "agentview") -> RR.CameraInfo:
        frames = self._get_rgbd_frames_safe()
        cam_name = self._resolve_cam_name(cam, list(frames.keys()))
        cal = frames[cam_name].calibration
        c2w = np.asarray(cal.extrinsic_c2w, dtype=np.float64)
        pos = (round(float(c2w[0, 3]), 4), round(float(c2w[1, 3]), 4), round(float(c2w[2, 3]), 4))
        rot = [[float(c2w[r, c]) for c in range(3)] for r in range(3)]
        k = [[float(cal.fx), 0.0, float(cal.cx)], [0.0, float(cal.fy), float(cal.cy)], [0.0, 0.0, 1.0]]
        return RR.CameraInfo(
            name=cam_name,
            width=int(cal.width),
            height=int(cal.height),
            focal_px=float(cal.fx),
            center_px=(float(cal.cx), float(cal.cy)),
            position=pos,
            rotation=rot,
            fy_px=float(cal.fy),
            k=k,
        )

    def _rpc_things(self) -> RR.ThingList:
        return RR.ThingList(self._things_by_id.values())

    def _rpc_task(self) -> Any:
        if self.dual_arm:
            return RR.TaskInfo(
                instruction=self.task_instruction,
                step=self._steps_used,
                step_limit=self.step_limit,
                start={"right": (self.home_xyz, self.home_angles)},
                task_name=self.task_name,
            )
        return BR.TaskInfo(
            instruction=self.task_instruction,
            step=self._steps_used,
            step_limit=self.step_limit,
            start_at=self.home_xyz,
            start_angles=self.home_angles,
            task_name=self.task_name,
        )

    def _rpc_state(self) -> Any:
        st = self.hal.get_state()
        at = tuple(round(float(v), 4) for v in st.eef_pose[:3])
        yaw_deg = _quat_xyzw_to_yaw_deg(st.eef_pose[3:7], self._asked_angles[1])
        angles = (self._asked_angles[0], yaw_deg, self._asked_angles[2])
        width = float(st.gripper_width)
        opening = round(min(1.0, max(0.0, width / max(self.finger_stroke_m, 1e-6))), 2)
        home_mm = round(1000.0 * math.dist(at, self.home_xyz), 1)
        home_deg = round(abs(_wrap_deg(yaw_deg - self.home_angles[1])), 1)
        holding = bool(st.is_holding_object)

        if self.dual_arm:
            arm_st = RR.ArmStatus(
                arm="right",
                at=at,
                angles=angles,
                gripper=opening,
                goal=self._grip_goal,
                holding=holding,
                joints=tuple(float(j) for j in st.joint_pos),
                home_dist_m=round(home_mm / 1000.0, 4),
                home_turn_deg=home_deg,
            )
            status: Any = RR.Status(
                step=self._steps_used,
                step_limit=self.step_limit,
                arms={"right": arm_st, "left": arm_st},
            )
        else:
            status = BR.Status(
                step=self._steps_used,
                step_limit=self.step_limit,
                at=at,
                angles=angles,
                gripper=opening,
                width_m=round(width, 4),
                goal=self._grip_goal,
                holding=holding,
                home_mm=home_mm,
                home_deg=home_deg,
            )
        status.pos = at
        status.eef_pose = [round(float(v), 4) for v in st.eef_pose]
        return status


class AsyncKernelSession:
    """Manages one real persistent ``rua_harness.kernel.host.Kernel`` sandbox subprocess."""

    def __init__(
        self,
        dispatch: AsyncRobotDispatch,
        *,
        proxy: str = DEFAULT_SANDBOX_PROXY,
        python: Optional[str] = None,
        workspace_dir: Optional[Path] = None,
        cpu_s: float = 120.0,
        idle_s: float = 150.0,
        total_s: float = 1800.0,
        log: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.dispatch = dispatch
        self.proxy = str(proxy)
        self.dispatch.dual_arm = self.proxy == DUAL_ARM_SANDBOX_PROXY
        self.python = python or sys.executable
        self._explicit_workspace = Path(workspace_dir) if workspace_dir is not None else None
        self._tmpdir: Optional[tempfile.TemporaryDirectory[str]] = None
        self._workspace: Optional[Path] = None
        self.cpu_s = float(cpu_s)
        self.idle_s = float(idle_s)
        self.total_s = float(total_s)
        self.log = log
        self._kernel: Optional[Kernel] = None
        self._run_lock = asyncio.Lock()
        self._sync_lock = threading.Lock()

    @property
    def sandbox_note(self) -> str:
        return self._kernel.sandbox_note if self._kernel is not None else ""

    @property
    def is_running(self) -> bool:
        return (
            self._kernel is not None
            and self._kernel.proc is not None
            and self._kernel.proc.poll() is None
        )

    def start(self) -> None:
        """Boot the confined `rua_harness` worker subprocess."""
        if self.is_running:
            return
        if self._explicit_workspace is not None:
            self._workspace = self._explicit_workspace.resolve()
            self._workspace.mkdir(parents=True, exist_ok=True)
        else:
            if self._tmpdir is None:
                self._tmpdir = tempfile.TemporaryDirectory(prefix="async_rua_kernel_")
            self._workspace = Path(self._tmpdir.name) / "ws"
            self._workspace.mkdir(parents=True, exist_ok=True)

        self._kernel = Kernel(
            self._workspace,
            self.dispatch.dispatch,
            cpu_s=self.cpu_s,
            idle_s=self.idle_s,
            total_s=self.total_s,
            python=self.python,
            proxy=self.proxy,
            log=self.log,
        )
        self._kernel.start()

    def close(self) -> None:
        """Terminate the worker subprocess cleanly and remove any temporary workspace."""
        if self._kernel is not None:
            try:
                self._kernel.close()
            finally:
                self._kernel = None
        if self._tmpdir is not None:
            try:
                self._tmpdir.cleanup()
            finally:
                self._tmpdir = None
        self._workspace = None

    def __enter__(self) -> "AsyncKernelSession":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    async def __aenter__(self) -> "AsyncKernelSession":
        await asyncio.to_thread(self.start)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await asyncio.to_thread(self.close)

    def run_cell_sync(self, code: str, epoch_id: int, *, lookahead: bool = False) -> SandboxCellOutcome:
        """Execute one Python cell synchronously inside the persistent sandbox subprocess.

        ``lookahead=True`` arms end-of-cell lookahead in the dispatch for this cell.
        """
        with self._sync_lock:
            if self._kernel is None:
                self.start()
            assert self._kernel is not None
            expected = estimate_static_mutating_rpc_count(code) if lookahead else None
            self.dispatch.begin_cell(epoch_id, lookahead=lookahead, expected_mutating_rpcs=expected)
            try:
                cell_res: CellResult = self._kernel.run(code)
            finally:
                valid_seq = self.dispatch.lookahead_active_seq
                # Disarm so no stale callback can fire between cells.
                self.dispatch._cell_lookahead_enabled = False
            return SandboxCellOutcome(
                output=cell_res.output,
                error=cell_res.error,
                stopped=bool(cell_res.stopped),
                restarted=bool(cell_res.restarted),
                flushed=bool(self.dispatch._cell_flushed),
                flush_event=self.dispatch._cell_flush_event,
                pictures=list(self.dispatch.pending_pictures),
                picture_captions=list(self.dispatch.pending_picture_captions),
                commands_dispatched=int(self.dispatch._cell_commands_dispatched),
                idle_gaps_ms=list(self.dispatch._cell_idle_gaps_ms),
                goal_reached=bool(self.dispatch._cell_goal_reached),
                estop_latched=bool(self.dispatch._cell_estop_latched),
                elapsed_s=float(cell_res.elapsed),
                calls=list(cell_res.calls),
                lookahead_fires=int(self.dispatch._cell_lookahead_fires),
                lookahead_valid_seq=valid_seq,
                post_lookahead_rpc_called=bool(self.dispatch.post_lookahead_rpc_called),
                mutating_rpcs=int(self.dispatch._cell_mutating_rpcs),
            )

    async def run_cell(self, code: str, epoch_id: int, *, lookahead: bool = False) -> SandboxCellOutcome:
        """Execute one Python cell off the asyncio event loop inside the persistent sandbox."""
        async with self._run_lock:
            return await asyncio.to_thread(self.run_cell_sync, code, epoch_id, lookahead=lookahead)
