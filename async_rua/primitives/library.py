"""Structured primitive library, argument validation, and Section 1 prompt renderer.

Defines all Tier 0 (read-only), Tier 1 (blendable motion), and Tier 2 (execution
barrier) primitives shared across the Async-RUA HAL, FlushController, ContextManager,
and LLM scheduler.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

from async_rua.contracts import ActionCommand, CommandTier, TIER2_BARRIER_MAX_SPEED_MPS, make_id

# Conservative workspace safety bounds for validating target_xyz arguments (metres).
SAFE_X_RANGE: tuple[float, float] = (0.15, 0.78)
SAFE_Y_RANGE: tuple[float, float] = (-0.42, 0.42)
SAFE_Z_RANGE: tuple[float, float] = (0.005, 0.48)
XYZBounds = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
DEFAULT_XYZ_BOUNDS: XYZBounds = (SAFE_X_RANGE, SAFE_Y_RANGE, SAFE_Z_RANGE)


@dataclass(frozen=True, slots=True)
class PrimitiveArgSpec:
    """Declarative specification for a single primitive argument."""

    name: str
    type_name: str
    required: bool = False
    default: Any = None
    description: str = ""
    min_value: Optional[float] = None
    max_value: Optional[float] = None


@dataclass(frozen=True, slots=True)
class PrimitiveSpec:
    """Declarative specification for a robot control primitive."""

    name: str
    tier: CommandTier
    description: str
    args: tuple[PrimitiveArgSpec, ...] = ()
    default_blend_radius_m: float = 0.0
    default_stop_on_force_n: float = 8.0
    example_json: str = ""


PRIMITIVE_REGISTRY: dict[str, PrimitiveSpec] = {
    # ---------------- Tier 0: Read-only / non-motion ----------------
    "keep_going": PrimitiveSpec(
        name="keep_going",
        tier="T0_READONLY",
        description="Continue the currently executing motion without interrupting or modifying it.",
        args=(
            PrimitiveArgSpec(
                name="note",
                type_name="str",
                required=False,
                default="",
                description="Optional short progress note.",
            ),
        ),
        default_blend_radius_m=0.0,
        default_stop_on_force_n=8.0,
        example_json='{"name": "keep_going", "tier": "T0_READONLY", "args": {}}',
    ),
    "wait": PrimitiveSpec(
        name="wait",
        tier="T0_READONLY",
        description="Hold the current end-effector pose steady for duration_s seconds.",
        args=(
            PrimitiveArgSpec(
                name="duration_s",
                type_name="float",
                required=False,
                default=0.2,
                description="Hold duration in seconds.",
                min_value=0.0,
                max_value=10.0,
            ),
        ),
        default_blend_radius_m=0.0,
        default_stop_on_force_n=8.0,
        example_json='{"name": "wait", "tier": "T0_READONLY", "args": {"duration_s": 0.2}}',
    ),
    "done": PrimitiveSpec(
        name="done",
        tier="T0_READONLY",
        description="Declare the manipulation task complete and hold the current pose.",
        args=(
            PrimitiveArgSpec(
                name="summary",
                type_name="str",
                required=False,
                default="",
                description="Optional completion summary.",
            ),
        ),
        default_blend_radius_m=0.0,
        default_stop_on_force_n=8.0,
        example_json='{"name": "done", "tier": "T0_READONLY", "args": {"summary": "cube placed"}}',
    ),
    # ---------------- Tier 1: Blendable free-space motions ----------------
    "move_to": PrimitiveSpec(
        name="move_to",
        tier="T1_BLENDABLE",
        description=(
            "Move the end-effector smoothly to target_xyz [x, y, z] in metres. "
            "Supports smooth velocity blending from an in-flight Tier 1 motion."
        ),
        args=(
            PrimitiveArgSpec(
                name="target_xyz",
                type_name="list[float]",
                required=True,
                description="Target TCP world position [x, y, z] in metres.",
            ),
            PrimitiveArgSpec(
                name="yaw_rad",
                type_name="float",
                required=False,
                default=None,
                description="Optional target gripper yaw around +z in radians.",
                min_value=-math.pi,
                max_value=math.pi,
            ),
            PrimitiveArgSpec(
                name="speed_mps",
                type_name="float",
                required=False,
                default=0.22,
                description="Cruise speed in m/s.",
                min_value=0.01,
                max_value=0.50,
            ),
        ),
        default_blend_radius_m=0.02,
        default_stop_on_force_n=8.0,
        example_json='{"name": "move_to", "tier": "T1_BLENDABLE", "args": {"target_xyz": [0.44, -0.13, 0.14]}}',
    ),
    "approach_object": PrimitiveSpec(
        name="approach_object",
        tier="T1_BLENDABLE",
        description=(
            "Move smoothly to a pre-grasp/approach waypoint above or near an object "
            "at [target_xyz[0], target_xyz[1], target_xyz[2] + z_offset_m]."
        ),
        args=(
            PrimitiveArgSpec(
                name="target_xyz",
                type_name="list[float]",
                required=True,
                description="Target object or approach world position [x, y, z] in metres.",
            ),
            PrimitiveArgSpec(
                name="z_offset_m",
                type_name="float",
                required=False,
                default=0.0,
                description="Optional vertical offset added to target_xyz[2] (e.g. 0.08 for pre-grasp).",
                min_value=-0.10,
                max_value=0.35,
            ),
            PrimitiveArgSpec(
                name="object_label",
                type_name="str",
                required=False,
                default="",
                description="Optional semantic label of the target object.",
            ),
            PrimitiveArgSpec(
                name="yaw_rad",
                type_name="float",
                required=False,
                default=None,
                description="Optional gripper yaw around +z in radians.",
                min_value=-math.pi,
                max_value=math.pi,
            ),
            PrimitiveArgSpec(
                name="speed_mps",
                type_name="float",
                required=False,
                default=0.22,
                description="Approach cruise speed in m/s.",
                min_value=0.01,
                max_value=0.50,
            ),
        ),
        default_blend_radius_m=0.02,
        default_stop_on_force_n=8.0,
        example_json=(
            '{"name": "approach_object", "tier": "T1_BLENDABLE", '
            '"args": {"target_xyz": [0.44, -0.13, 0.024], "z_offset_m": 0.08, "object_label": "red_cube"}}'
        ),
    ),
    "lift": PrimitiveSpec(
        name="lift",
        tier="T1_BLENDABLE",
        description=(
            "Lift the end-effector vertically upward by delta_z metres (default 0.12) "
            "or directly to target_z metres."
        ),
        args=(
            PrimitiveArgSpec(
                name="delta_z",
                type_name="float",
                required=False,
                default=0.12,
                description="Relative upward displacement in metres (ignored if target_z is set).",
                min_value=0.005,
                max_value=0.40,
            ),
            PrimitiveArgSpec(
                name="target_z",
                type_name="float",
                required=False,
                default=None,
                description="Optional absolute target height z in metres.",
                min_value=0.03,
                max_value=0.46,
            ),
            PrimitiveArgSpec(
                name="speed_mps",
                type_name="float",
                required=False,
                default=0.20,
                description="Vertical lift speed in m/s.",
                min_value=0.01,
                max_value=0.50,
            ),
        ),
        default_blend_radius_m=0.02,
        default_stop_on_force_n=8.0,
        example_json='{"name": "lift", "tier": "T1_BLENDABLE", "args": {"delta_z": 0.14}}',
    ),
    "transport_to": PrimitiveSpec(
        name="transport_to",
        tier="T1_BLENDABLE",
        description=(
            "Transport the end-effector (and any held object) smoothly to target_xyz. "
            "Set clearance_z above any obstacle height to fly an elevated obstacle-clearing arc."
        ),
        args=(
            PrimitiveArgSpec(
                name="target_xyz",
                type_name="list[float]",
                required=True,
                description="Destination world position [x, y, z] in metres.",
            ),
            PrimitiveArgSpec(
                name="clearance_z",
                type_name="float",
                required=False,
                default=None,
                description="Optional safe transit height z (metres) for obstacle clearance.",
                min_value=0.05,
                max_value=0.46,
            ),
            PrimitiveArgSpec(
                name="yaw_rad",
                type_name="float",
                required=False,
                default=None,
                description="Optional target yaw around +z in radians.",
                min_value=-math.pi,
                max_value=math.pi,
            ),
            PrimitiveArgSpec(
                name="speed_mps",
                type_name="float",
                required=False,
                default=0.22,
                description="Transport cruise speed in m/s.",
                min_value=0.01,
                max_value=0.50,
            ),
        ),
        default_blend_radius_m=0.025,
        default_stop_on_force_n=8.0,
        example_json=(
            '{"name": "transport_to", "tier": "T1_BLENDABLE", '
            '"args": {"target_xyz": [0.555, 0.02, 0.12], "clearance_z": 0.21}}'
        ),
    ),
    # ---------------- Tier 2: Execution-barrier contact/gripper ops ----------------
    "grasp": PrimitiveSpec(
        name="grasp",
        tier="T2_BARRIER",
        description=(
            "Execution-barrier grasp: optionally descend gently to target_xyz, then close "
            "the parallel fingers to width_m (default 0.0) to securely grip the target object."
        ),
        args=(
            PrimitiveArgSpec(
                name="target_xyz",
                type_name="list[float]",
                required=False,
                default=None,
                description="Optional grasp centre [x, y, z] to descend to before closing fingers.",
            ),
            PrimitiveArgSpec(
                name="width_m",
                type_name="float",
                required=False,
                default=0.0,
                description="Target finger opening in metres (0.0 = closed).",
                min_value=0.0,
                max_value=0.08,
            ),
            PrimitiveArgSpec(
                name="object_label",
                type_name="str",
                required=False,
                default="",
                description="Optional target object label hint.",
            ),
            PrimitiveArgSpec(
                name="speed_mps",
                type_name="float",
                required=False,
                default=0.14,
                description="Gentle descent speed in m/s when target_xyz is given.",
                min_value=0.01,
                max_value=0.30,
            ),
        ),
        default_blend_radius_m=0.0,
        default_stop_on_force_n=7.0,
        example_json=(
            '{"name": "grasp", "tier": "T2_BARRIER", '
            '"args": {"target_xyz": [0.44, -0.13, 0.024], "width_m": 0.0, "object_label": "red_cube"}}'
        ),
    ),
    "release": PrimitiveSpec(
        name="release",
        tier="T2_BARRIER",
        description="Execution-barrier release: open gripper fingers to width_m (default 0.08) and let any held object settle.",
        args=(
            PrimitiveArgSpec(
                name="width_m",
                type_name="float",
                required=False,
                default=0.08,
                description="Target open finger width in metres.",
                min_value=0.02,
                max_value=0.08,
            ),
        ),
        default_blend_radius_m=0.0,
        default_stop_on_force_n=8.0,
        example_json='{"name": "release", "tier": "T2_BARRIER", "args": {"width_m": 0.08}}',
    ),
    "place_on": PrimitiveSpec(
        name="place_on",
        tier="T2_BARRIER",
        description=(
            "Execution-barrier placement: descend gently to target_xyz (+ optional z_offset_m) "
            "and open the gripper to deposit the held object cleanly onto a zone or another block."
        ),
        args=(
            PrimitiveArgSpec(
                name="target_xyz",
                type_name="list[float]",
                required=True,
                description="Placement TCP world pose [x, y, z] in metres.",
            ),
            PrimitiveArgSpec(
                name="z_offset_m",
                type_name="float",
                required=False,
                default=0.0,
                description="Optional vertical offset added to target_xyz[2].",
                min_value=-0.05,
                max_value=0.20,
            ),
            PrimitiveArgSpec(
                name="release",
                type_name="bool",
                required=False,
                default=True,
                description="Whether to open the gripper upon arrival (default True).",
            ),
            PrimitiveArgSpec(
                name="width_m",
                type_name="float",
                required=False,
                default=0.08,
                description="Gripper open width upon release in metres.",
                min_value=0.02,
                max_value=0.08,
            ),
            PrimitiveArgSpec(
                name="speed_mps",
                type_name="float",
                required=False,
                default=0.12,
                description="Gentle placement descent speed in m/s.",
                min_value=0.01,
                max_value=0.25,
            ),
        ),
        default_blend_radius_m=0.0,
        default_stop_on_force_n=7.0,
        example_json=(
            '{"name": "place_on", "tier": "T2_BARRIER", '
            '"args": {"target_xyz": [0.46, 0.13, 0.040], "release": true}}'
        ),
    ),
    "compliant_insert": PrimitiveSpec(
        name="compliant_insert",
        tier="T2_BARRIER",
        description=(
            "Execution-barrier compliant insertion: move slowly toward target_xyz (or by delta_z) "
            "with tight contact-force guarding (default stop_on_force_n=5.0 N)."
        ),
        args=(
            PrimitiveArgSpec(
                name="target_xyz",
                type_name="list[float]",
                required=False,
                default=None,
                description="Optional insertion target [x, y, z] in metres.",
            ),
            PrimitiveArgSpec(
                name="delta_z",
                type_name="float",
                required=False,
                default=-0.04,
                description="Relative z insertion step if target_xyz is omitted.",
                min_value=-0.20,
                max_value=0.10,
            ),
            PrimitiveArgSpec(
                name="speed_mps",
                type_name="float",
                required=False,
                default=0.06,
                description="Slow compliant insertion speed in m/s (<= 0.10).",
                min_value=0.01,
                max_value=0.10,
            ),
            PrimitiveArgSpec(
                name="force_limit_n",
                type_name="float",
                required=False,
                default=None,
                description="Optional contact force halt threshold in N (overrides stop_on_force_n).",
                min_value=0.5,
                max_value=150.0,
            ),
        ),
        default_blend_radius_m=0.0,
        default_stop_on_force_n=5.0,
        example_json=(
            '{"name": "compliant_insert", "tier": "T2_BARRIER", '
            '"args": {"delta_z": -0.03, "speed_mps": 0.05}}'
        ),
    ),
}


def infer_command_tier(name: str) -> CommandTier:
    """Return the canonical CommandTier for a primitive name."""
    spec = PRIMITIVE_REGISTRY.get(name)
    if spec is None:
        valid = ", ".join(sorted(PRIMITIVE_REGISTRY))
        raise ValueError(f"Unknown primitive {name!r}. Valid primitives: {valid}")
    return spec.tier


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def _validate_xyz(xyz: Any, arg_name: str, bounds: XYZBounds) -> tuple[bool, str]:
    if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
        return False, f"{arg_name} must be a 3-element [x, y, z] list"
    if not all(_is_finite_number(v) for v in xyz):
        return False, f"{arg_name} elements must be finite numbers"
    for i, axis in enumerate("xyz"):
        value = float(xyz[i])
        lo, hi = bounds[axis] if isinstance(bounds, dict) else bounds[i]
        if not lo <= value <= hi:
            return False, f"{arg_name}[{i}]={value:.3f} outside safe {axis} range {(lo, hi)}"
    return True, "ok"


def validate_primitive_args(
    name: str, args: Optional[dict[str, Any]], *, move_bounds: Optional[XYZBounds] = None
) -> tuple[bool, str]:
    """Validate primitive name and argument dict against ``PRIMITIVE_REGISTRY``.

    Returns ``(True, "ok")`` if valid, or ``(False, reason)`` otherwise.
    """
    spec = PRIMITIVE_REGISTRY.get(name)
    if spec is None:
        return False, f"Unknown primitive {name!r}"
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return False, f"args for {name!r} must be a dict"

    for arg_spec in spec.args:
        present = arg_spec.name in args and args[arg_spec.name] is not None
        if arg_spec.required and not present:
            return False, f"Missing required argument {arg_spec.name!r} for {name!r}"
        if not present:
            continue
        val = args[arg_spec.name]
        if arg_spec.type_name == "list[float]":
            bounds = move_bounds if name == "move_to" and move_bounds is not None else DEFAULT_XYZ_BOUNDS
            ok, msg = _validate_xyz(val, arg_spec.name, bounds)
            if not ok:
                return False, msg
        elif arg_spec.type_name == "float":
            if not _is_finite_number(val):
                return False, f"{arg_spec.name!r} for {name!r} must be a finite number"
            fval = float(val)
            if arg_spec.min_value is not None and fval < arg_spec.min_value:
                return False, f"{arg_spec.name!r}={fval} below minimum {arg_spec.min_value}"
            if arg_spec.max_value is not None and fval > arg_spec.max_value:
                return False, f"{arg_spec.name!r}={fval} above maximum {arg_spec.max_value}"
        elif arg_spec.type_name == "bool":
            if not isinstance(val, bool):
                return False, f"{arg_spec.name!r} for {name!r} must be a bool"
        elif arg_spec.type_name == "str":
            if not isinstance(val, str):
                return False, f"{arg_spec.name!r} for {name!r} must be a str"

    # Optional alias check for clearance_m on approach_object
    if name == "approach_object" and "clearance_m" in args and args["clearance_m"] is not None:
        if not _is_finite_number(args["clearance_m"]):
            return False, "'clearance_m' for 'approach_object' must be a finite number"
        cval = float(args["clearance_m"])
        if not (-0.10 <= cval <= 0.35):
            return False, f"'clearance_m'={cval} outside [-0.10, 0.35]"

    return True, "ok"


def make_command(
    name: str,
    epoch_id: int,
    args: Optional[dict[str, Any]] = None,
    *,
    blend_radius_m: Optional[float] = None,
    stop_on_force_n: Optional[float] = None,
    rationale: str = "",
    cmd_id: Optional[str] = None,
) -> ActionCommand:
    """Validate and construct a properly typed ``ActionCommand`` for a primitive."""
    tier = infer_command_tier(name)
    spec = PRIMITIVE_REGISTRY[name]
    arg_dict = dict(args or {})
    ok, reason = validate_primitive_args(name, arg_dict)
    if not ok:
        raise ValueError(f"Invalid arguments for primitive {name!r}: {reason}")
    return ActionCommand(
        cmd_id=cmd_id or make_id("cmd"),
        epoch_id=int(epoch_id),
        tier=tier,
        name=name,
        args=arg_dict,
        blend_radius_m=(
            spec.default_blend_radius_m if blend_radius_m is None else float(blend_radius_m)
        ),
        stop_on_force_n=(
            spec.default_stop_on_force_n if stop_on_force_n is None else float(stop_on_force_n)
        ),
        rationale=rationale,
    )


def render_primitives_doc() -> str:
    """Render deterministic Section 1 static prompt documentation for all primitives.

    Output is 100% deterministic (no timestamps or random IDs) so the KV-cache
    static prefix hash remains constant across every turn of an episode.
    """
    lines: list[str] = [
        "# Async-RUA Control Primitives",
        "Coordinate frame: world frame in metres (x forward [0.28..0.62], y left/right [-0.26..0.26], z up above table z=0.0).",
        "Safety tiers:",
        "- T0_READONLY: Safe to emit at any time; does not interrupt in-flight motion.",
        "- T1_BLENDABLE: Free-space motions that can smoothly velocity-blend into the next trajectory.",
        f"- T2_BARRIER: Contact/gripper operations requiring execution barrier (low EEF speed <= {TIER2_BARRIER_MAX_SPEED_MPS:.2f} m/s or rest).",
        "",
        "## Available Primitives",
    ]
    tier_order: tuple[CommandTier, ...] = ("T0_READONLY", "T1_BLENDABLE", "T2_BARRIER")
    for tier in tier_order:
        lines.append(f"### {tier}")
        for name, spec in PRIMITIVE_REGISTRY.items():
            if spec.tier != tier:
                continue
            arg_parts: list[str] = []
            for a in spec.args:
                req = "required" if a.required else f"default={a.default!r}"
                arg_parts.append(f"{a.name}: {a.type_name} ({req})")
            sig = ", ".join(arg_parts)
            lines.append(f"- `{name}({sig})` [{spec.tier}]: {spec.description}")
            if spec.example_json:
                lines.append(f"  Example: {spec.example_json}")
        lines.append("")
    lines.append(
        "Emit valid JSON matching the active `epoch_id` with `name`, `tier`, `args`, and brief `rationale`."
    )
    return "\n".join(lines)
