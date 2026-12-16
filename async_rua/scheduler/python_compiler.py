"""Safe pure-AST Fast-RUA `python(code)` compiler and OpenAI tool schemas (Async-RUA v1.2).

Supports two vLLM tool-calling protocols:
- Mode A (`fast_rua_python`): Matches released Fast-RUA checkpoints (`9B-SFT`,
  `27B-RL`, `27B-Real`) which emit OpenAI `python(code)` and `finish(status, summary)`
  tool calls (see `harness/src/rua_harness/runtime/episode.py:39-59`). Compiles
  `python(code)` cells into typed `ActionCommand` sequences using pure `ast.parse`
  evaluation with **zero `exec()` / `eval()`**.
- Mode B (`native_tools`): Exposes OpenAI JSON tool schemas (`NATIVE_ASYNC_TOOLS`)
  generated directly from `async_rua.primitives.library.PRIMITIVE_REGISTRY`.
"""

from __future__ import annotations

import ast
import math
import re
import textwrap
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from async_rua.contracts.types import ActionCommand, CommandTier, SceneObject, make_id
from async_rua.primitives.library import PRIMITIVE_REGISTRY, PrimitiveSpec

# ----------------------------------------------------------------------
# OpenAI Tool Schemas (Mode A: Fast-RUA python/finish, Mode B: Native)
# ----------------------------------------------------------------------

FAST_RUA_PYTHON_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Run Python code in your persistent session (`robot`, `np` and `math` are defined; "
                "variables stay between calls). Returns what the code printed, the value of a final "
                "expression, and any error. Pictures from robot.look() follow the result."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to run."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": (
                "End the episode now; the scene is judged as it is. The episode ends by itself the moment "
                "the task is complete, so only call this when nothing you can still do would raise the "
                "score."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["no_budget", "stuck", "keep_partial"],
                        "description": (
                            "no_budget: what is left cannot cover another attempt; stuck: no way "
                            "forward; keep_partial: more attempts would risk the partial result."
                        ),
                    },
                    "summary": {
                        "type": "string",
                        "description": "What was achieved and what is missing.",
                    },
                },
                "required": ["status", "summary"],
            },
        },
    },
]


def _primitive_spec_to_openai_tool(spec: PrimitiveSpec) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required: list[str] = []

    for arg in spec.args:
        prop: dict[str, Any]
        if arg.type_name == "list[float]":
            prop = {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": arg.description,
            }
        elif arg.type_name == "float":
            prop = {"type": "number", "description": arg.description}
            if arg.min_value is not None:
                prop["minimum"] = arg.min_value
            if arg.max_value is not None:
                prop["maximum"] = arg.max_value
        elif arg.type_name == "int":
            prop = {"type": "integer", "description": arg.description}
            if arg.min_value is not None:
                prop["minimum"] = int(arg.min_value)
            if arg.max_value is not None:
                prop["maximum"] = int(arg.max_value)
        elif arg.type_name == "bool":
            prop = {"type": "boolean", "description": arg.description}
        else:
            prop = {"type": "string", "description": arg.description}

        if arg.default is not None and not arg.required:
            prop["default"] = arg.default
        properties[arg.name] = prop
        if arg.required:
            required.append(arg.name)

    if spec.tier == "T1_BLENDABLE":
        properties["blend_radius_m"] = {
            "type": "number",
            "minimum": 0.0,
            "maximum": 0.15,
            "default": spec.default_blend_radius_m,
            "description": "Corner velocity-blending radius in metres.",
        }
    if spec.tier in ("T1_BLENDABLE", "T2_BARRIER"):
        properties["stop_on_force_n"] = {
            "type": "number",
            "minimum": 0.5,
            "maximum": 50.0,
            "default": spec.default_stop_on_force_n,
            "description": "Contact force guard threshold in Newtons.",
        }

    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": f"[{spec.tier}] {spec.description}",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def build_native_async_tools() -> list[dict[str, Any]]:
    """Build OpenAI `tools` JSON schemas for all Tier 0/1/2 primitives in `PRIMITIVE_REGISTRY`."""
    return [_primitive_spec_to_openai_tool(spec) for spec in PRIMITIVE_REGISTRY.values()]


NATIVE_ASYNC_TOOLS: list[dict[str, Any]] = build_native_async_tools()

# ----------------------------------------------------------------------
# Security Policy & Safe Pure-AST Structures
# ----------------------------------------------------------------------


class UnsafeCodeError(ValueError):
    """Raised when a Python code cell contains disallowed/unsafe AST constructs."""


_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "numpy",
        "time",
        "statistics",
        "itertools",
        "collections",
        "functools",
        "json",
        "re",
    }
)

_FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__file__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "super",
        "exit",
        "quit",
        "breakpoint",
        "memoryview",
        "os",
        "sys",
        "subprocess",
        "shutil",
        "shlex",
        "socket",
        "ctypes",
        "importlib",
        "builtins",
        "pathlib",
        "pickle",
        "pty",
        "signal",
        "urllib",
        "http",
        "runpy",
        "tempfile",
        "glob",
        "inspect",
        "gc",
        "threading",
        "multiprocessing",
        "asyncio",
        "code",
        "codeop",
        "webbrowser",
    }
)

_READONLY_ROBOT_METHODS: frozenset[str] = frozenset(
    {
        "look",
        "find",
        "measure",
        "to_world",
        "to_pixel",
        "state",
        "image",
        "depth",
        "camera",
    }
)

_READONLY_BUILTINS: frozenset[str] = frozenset({"print", "help", "repr", "assert"})

_MAX_AST_NODES: int = 2000
_MAX_LOOP_ITERS: int = 32
_MAX_EXPONENT: float = 32.0
_DEFAULT_HOME_XYZ: list[float] = [0.35, 0.0, 0.30]
_GRIPPER_CLOSE_THRESHOLD_M: float = 0.04


class _UnknownValue:
    """Sentinel representing an expression whose concrete value cannot be resolved statically."""


_UNKNOWN = _UnknownValue()


@dataclass(frozen=True, slots=True)
class _SafeVec:
    """Lightweight pure-Python numeric vector standing in for `np.array(...)`."""

    values: tuple[float, ...]

    def to_list(self) -> list[float]:
        return list(self.values)

    def __len__(self) -> int:
        return len(self.values)

    def __iter__(self):
        return iter(self.values)

    def __getitem__(self, idx: Any) -> Any:
        res = self.values[idx]
        return _SafeVec(res) if isinstance(res, tuple) else res


@dataclass(frozen=True, slots=True)
class _SceneThing:
    """Read-only proxy for a `SceneObject` bound via `robot.measure(...)`."""

    label: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    top: float
    bottom: float

    @property
    def pos(self) -> tuple[float, float, float]:
        return self.center

    @property
    def pos_xyz(self) -> tuple[float, float, float]:
        return self.center

    @property
    def xyz(self) -> tuple[float, float, float]:
        return self.center

    @property
    def bbox_xyz(self) -> tuple[float, float, float]:
        return self.size

    @property
    def on_z(self) -> float:
        return self.bottom

    @property
    def x(self) -> float:
        return self.center[0]

    @property
    def y(self) -> float:
        return self.center[1]

    @property
    def z(self) -> float:
        return self.center[2]

    @property
    def grip_yaw(self) -> float:
        return 0.0


@dataclass(frozen=True, slots=True)
class _MoveResultProxy:
    """Optimistic read-only stand-in for `m = robot.goto(...)` return attributes."""

    ok: bool = True
    reached: bool = True
    blocked: bool = False
    at: tuple[float, float, float] = (0.35, 0.0, 0.30)


@dataclass(frozen=True, slots=True)
class _GripResultProxy:
    """Optimistic read-only stand-in for `g = robot.gripper(...)` return attributes."""

    holding: bool = True
    width_m: float = 0.0


@dataclass(frozen=True, slots=True)
class _RobotStateProxy:
    """Read-only stand-in for `st = robot.state()`."""

    at: tuple[float, float, float] = (0.35, 0.0, 0.30)
    gripper: float = 1.0
    holding: bool = False


def validate_python_cell_safety(tree: ast.AST) -> tuple[bool, str]:
    """Statically verify an AST contains zero dangerous imports, calls, or dunder escapes."""
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > _MAX_AST_NODES:
            return False, f"AST exceeds max allowed node count ({_MAX_AST_NODES})"

        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal, ast.Delete)):
            return False, f"Disallowed statement type: {type(node).__name__}"

        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in _ALLOWED_IMPORTS:
                    return False, f"Disallowed import: {alias.name!r}"

        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False, "Relative imports are disallowed"
            mod = (node.module or "").split(".", 1)[0]
            if mod not in _ALLOWED_IMPORTS:
                return False, f"Disallowed import from: {node.module!r}"

        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or (node.id.startswith("__") and node.id.endswith("__")):
                return False, f"Disallowed identifier: {node.id!r}"

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return False, f"Disallowed private/dunder attribute access: {node.attr!r}"

    return True, "ok"


# ----------------------------------------------------------------------
# Scene Object Lookup & Safe Math Helpers
# ----------------------------------------------------------------------


def _norm_label(label: str) -> str:
    return re.sub(r"[\s\-]+", "_", label.strip().lower())


def _find_scene_object(scene_objects: Sequence[SceneObject], query: str) -> Optional[SceneObject]:
    norm = _norm_label(query)
    if not norm:
        return None
    exact = [o for o in scene_objects if _norm_label(o.label) == norm]
    if exact:
        exact.sort(key=lambda o: (0 if o.status == "tracked" else 1, -float(o.conf)))
        return exact[0]
    sub = [
        o
        for o in scene_objects
        if norm in _norm_label(o.label) or _norm_label(o.label) in norm
    ]
    if sub:
        sub.sort(key=lambda o: (0 if o.status == "tracked" else 1, -float(o.conf)))
        return sub[0]
    return None


def _scene_object_to_thing(obj: SceneObject) -> _SceneThing:
    x, y, z = float(obj.pos_xyz[0]), float(obj.pos_xyz[1]), float(obj.pos_xyz[2])
    bx, by, bz = float(obj.bbox_xyz[0]), float(obj.bbox_xyz[1]), float(obj.bbox_xyz[2])
    return _SceneThing(
        label=obj.label,
        center=(x, y, z),
        size=(bx, by, bz),
        top=round(z + 0.5 * bz, 5),
        bottom=round(max(0.0, z - 0.5 * bz), 5),
    )


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _coerce_xyz(val: Any, scene_objects: Sequence[SceneObject]) -> Optional[list[float]]:
    if isinstance(val, _SceneThing):
        return [float(v) for v in val.center]
    if isinstance(val, _SafeVec) and len(val) >= 3:
        return [float(val.values[0]), float(val.values[1]), float(val.values[2])]
    if isinstance(val, (list, tuple)) and len(val) >= 3 and all(_is_number(v) for v in val[:3]):
        return [float(val[0]), float(val[1]), float(val[2])]
    if isinstance(val, str):
        found = _find_scene_object(scene_objects, val)
        if found is not None:
            return [float(v) for v in found.pos_xyz]
    return None


def _coerce_vec_op(lhs: Any, rhs: Any, op: Callable[[float, float], float]) -> Any:
    if isinstance(lhs, _SafeVec) and isinstance(rhs, _SafeVec):
        if len(lhs) != len(rhs):
            return _UNKNOWN
        return _SafeVec(tuple(op(a, b) for a, b in zip(lhs.values, rhs.values)))
    if isinstance(lhs, _SafeVec) and _is_number(rhs):
        r = float(rhs)
        return _SafeVec(tuple(op(a, r) for a in lhs.values))
    if _is_number(lhs) and isinstance(rhs, _SafeVec):
        l = float(lhs)
        return _SafeVec(tuple(op(l, b) for b in rhs.values))
    return _UNKNOWN


def _safe_np_array(arg: Any) -> Any:
    if isinstance(arg, _SafeVec):
        return arg
    if isinstance(arg, (list, tuple)) and all(_is_number(v) for v in arg):
        return _SafeVec(tuple(float(v) for v in arg))
    return _UNKNOWN


def _safe_np_norm(arg: Any) -> Any:
    if isinstance(arg, _SafeVec):
        vals = arg.values
    elif isinstance(arg, (list, tuple)) and all(_is_number(v) for v in arg):
        vals = tuple(float(v) for v in arg)
    else:
        return _UNKNOWN
    return math.sqrt(sum(v * v for v in vals))


def _safe_np_clip(x: Any, lo: Any, hi: Any) -> Any:
    if _is_number(x) and _is_number(lo) and _is_number(hi):
        return max(float(lo), min(float(hi), float(x)))
    if isinstance(x, _SafeVec) and _is_number(lo) and _is_number(hi):
        flo, fhi = float(lo), float(hi)
        return _SafeVec(tuple(max(flo, min(fhi, v)) for v in x.values))
    return _UNKNOWN


_SAFE_MATH_FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "atan2": math.atan2,
    "radians": math.radians,
    "degrees": math.degrees,
    "hypot": math.hypot,
    "fabs": math.fabs,
    "floor": math.floor,
    "ceil": math.ceil,
    "copysign": math.copysign,
}

_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_SAFE_NP_FUNCS: dict[str, Callable[..., Any]] = {
    "array": _safe_np_array,
    "asarray": _safe_np_array,
    "clip": _safe_np_clip,
    "deg2rad": math.radians,
    "rad2deg": math.degrees,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "arctan2": math.atan2,
    "atan2": math.atan2,
    "abs": abs,
    "fabs": math.fabs,
    "hypot": math.hypot,
    "min": lambda x: min(x) if isinstance(x, (list, tuple, _SafeVec)) else x,
    "max": lambda x: max(x) if isinstance(x, (list, tuple, _SafeVec)) else x,
    "mean": lambda x: (sum(x) / len(x)) if isinstance(x, (list, tuple, _SafeVec)) and len(x) else 0.0,
    "sum": lambda x: sum(x) if isinstance(x, (list, tuple, _SafeVec)) else x,
}

def _safe_range(*a: Any) -> list[int]:
    if not (1 <= len(a) <= 3):
        return []
    r = range(*(int(v) for v in a))
    # Slice the lazy `range` object BEFORE materializing to prevent OOM/DoS on e.g. `range(10**9)`.
    return list(r[:_MAX_LOOP_ITERS])


def _wrap_yaw_rad(rad: float) -> float:
    """Wrap angle in radians cleanly into `[-math.pi, math.pi]`."""
    wrapped = ((float(rad) + math.pi) % (2.0 * math.pi)) - math.pi
    return max(-math.pi, min(math.pi, round(wrapped, 6)))


_SAFE_BUILTINS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "len": len,
    "float": float,
    "int": int,
    "bool": bool,
    "str": str,
    "list": lambda x=(): list(x),
    "tuple": lambda x=(): tuple(x),
    "sum": sum,
    "range": _safe_range,
}


# ----------------------------------------------------------------------
# Pure-AST Compiler Engine
# ----------------------------------------------------------------------


class _PureASTCompiler:
    """Evaluates safe expressions and lowers Fast-RUA robot calls to `ActionCommand`s."""

    def __init__(
        self,
        *,
        epoch_id: int,
        scene_objects: Sequence[SceneObject],
        default_blend_radius_m: float,
    ) -> None:
        self.epoch_id = int(epoch_id)
        self.scene_objects = list(scene_objects)
        self.default_blend_radius_m = float(default_blend_radius_m)
        self.env: dict[str, Any] = {}
        self.module_aliases: dict[str, str] = {
            "math": "math",
            "np": "numpy",
            "numpy": "numpy",
            "time": "time",
        }
        self.commands: list[ActionCommand] = []
        self._last_xyz: Optional[list[float]] = None

    def compile_module(self, tree: ast.Module) -> list[ActionCommand]:
        for stmt in tree.body:
            self._exec_stmt(stmt)
        return self.commands

    def _exec_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                root = alias.name.split(".", 1)[0]
                asname = alias.asname or root
                self.module_aliases[asname] = root
            return

        if isinstance(stmt, ast.ImportFrom):
            mod = (stmt.module or "").split(".", 1)[0]
            for alias in stmt.names:
                name = alias.name
                asname = alias.asname or name
                if mod == "math":
                    if name in _SAFE_MATH_CONSTS:
                        self.env[asname] = _SAFE_MATH_CONSTS[name]
                    elif name in _SAFE_MATH_FUNCS:
                        self.env[asname] = _SAFE_MATH_FUNCS[name]
                elif mod == "time" and name == "sleep":
                    self.env[asname] = ("__time_sleep__",)
            return

        if isinstance(stmt, ast.Assign):
            val = self._eval_expr(stmt.value)
            for target in stmt.targets:
                self._assign_target(target, val)
            return

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                val = self._eval_expr(stmt.value)
                self._assign_target(stmt.target, val)
            return

        if isinstance(stmt, ast.AugAssign):
            cur = self._eval_expr(stmt.target)
            rhs = self._eval_expr(stmt.value)
            new_val = self._apply_binop(stmt.op, cur, rhs)
            self._assign_target(stmt.target, new_val)
            return

        if isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value)
            return

        if isinstance(stmt, ast.If):
            cond = self._eval_expr(stmt.test)
            branch = stmt.body if (cond is _UNKNOWN or bool(cond)) else stmt.orelse
            for sub in branch:
                self._exec_stmt(sub)
            return

        if isinstance(stmt, ast.For):
            iterable = self._eval_expr(stmt.iter)
            if isinstance(iterable, (list, tuple, _SafeVec)):
                for item in list(iterable)[:_MAX_LOOP_ITERS]:
                    self._assign_target(stmt.target, item)
                    for sub in stmt.body:
                        self._exec_stmt(sub)
            return

        if isinstance(stmt, ast.Try):
            for sub in stmt.body:
                self._exec_stmt(sub)
            for sub in stmt.finalbody:
                self._exec_stmt(sub)
            return

        if isinstance(stmt, (ast.Pass, ast.Continue, ast.Break, ast.Return)):
            return

    def _assign_target(self, target: ast.AST, value: Any) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (list, tuple, _SafeVec)) and len(value) == len(target.elts):
                for elt, item in zip(target.elts, value):
                    self._assign_target(elt, item)
            else:
                for elt in target.elts:
                    self._assign_target(elt, _UNKNOWN)
            return
        if isinstance(target, ast.Subscript):
            container = self._eval_expr(target.value)
            idx = self._eval_expr(target.slice)
            if isinstance(container, list) and isinstance(idx, int) and -len(container) <= idx < len(container):
                container[idx] = value
            elif isinstance(container, dict) and not isinstance(idx, _UnknownValue):
                container[idx] = value

    def _eval_expr(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            if node.id in _SAFE_MATH_CONSTS:
                return _SAFE_MATH_CONSTS[node.id]
            return _UNKNOWN

        if isinstance(node, ast.List):
            return [self._eval_expr(e) for e in node.elts]

        if isinstance(node, ast.Tuple):
            return tuple(self._eval_expr(e) for e in node.elts)

        if isinstance(node, ast.Dict):
            out: dict[Any, Any] = {}
            for k_node, v_node in zip(node.keys, node.values):
                if k_node is None:
                    continue
                k = self._eval_expr(k_node)
                if not isinstance(k, _UnknownValue):
                    out[k] = self._eval_expr(v_node)
            return out

        if isinstance(node, ast.UnaryOp):
            operand = self._eval_expr(node.operand)
            if operand is _UNKNOWN:
                return _UNKNOWN
            if isinstance(node.op, ast.USub):
                if isinstance(operand, _SafeVec):
                    return _SafeVec(tuple(-v for v in operand.values))
                return -operand if _is_number(operand) else _UNKNOWN
            if isinstance(node.op, ast.UAdd):
                return +operand if _is_number(operand) else operand
            if isinstance(node.op, ast.Not):
                return not bool(operand)
            return _UNKNOWN

        if isinstance(node, ast.BinOp):
            lhs = self._eval_expr(node.left)
            rhs = self._eval_expr(node.right)
            return self._apply_binop(node.op, lhs, rhs)

        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                last: Any = True
                for v_node in node.values:
                    last = self._eval_expr(v_node)
                    if last is _UNKNOWN:
                        return _UNKNOWN
                    if not bool(last):
                        return last
                return last
            if isinstance(node.op, ast.Or):
                last = False
                for v_node in node.values:
                    last = self._eval_expr(v_node)
                    if last is _UNKNOWN:
                        return _UNKNOWN
                    if bool(last):
                        return last
                return last
            return _UNKNOWN

        if isinstance(node, ast.Compare):
            left = self._eval_expr(node.left)
            if left is _UNKNOWN:
                return _UNKNOWN
            for op, comp_node in zip(node.ops, node.comparators):
                right = self._eval_expr(comp_node)
                if right is _UNKNOWN:
                    return _UNKNOWN
                if not self._apply_compare(op, left, right):
                    return False
                left = right
            return True

        if isinstance(node, ast.IfExp):
            cond = self._eval_expr(node.test)
            if cond is _UNKNOWN:
                return _UNKNOWN
            return self._eval_expr(node.body if bool(cond) else node.orelse)

        if isinstance(node, ast.Subscript):
            container = self._eval_expr(node.value)
            if container is _UNKNOWN:
                return _UNKNOWN
            if isinstance(node.slice, ast.Slice):
                lo = self._eval_expr(node.slice.lower) if node.slice.lower else None
                hi = self._eval_expr(node.slice.upper) if node.slice.upper else None
                st = self._eval_expr(node.slice.step) if node.slice.step else None
                if any(v is _UNKNOWN for v in (lo, hi, st)):
                    return _UNKNOWN
                try:
                    return container[slice(lo, hi, st)]
                except Exception:
                    return _UNKNOWN
            idx = self._eval_expr(node.slice)
            if idx is _UNKNOWN:
                return _UNKNOWN
            try:
                return container[idx]
            except Exception:
                return _UNKNOWN

        if isinstance(node, ast.Attribute):
            # Module constants such as `math.pi`, `np.pi`.
            if isinstance(node.value, ast.Name):
                mod = self.module_aliases.get(node.value.id)
                if mod == "math" and node.attr in _SAFE_MATH_CONSTS:
                    return _SAFE_MATH_CONSTS[node.attr]
                if mod == "numpy" and node.attr in _SAFE_MATH_CONSTS:
                    return _SAFE_MATH_CONSTS[node.attr]
            obj = self._eval_expr(node.value)
            if isinstance(obj, (_SceneThing, _MoveResultProxy, _GripResultProxy, _RobotStateProxy)):
                if hasattr(obj, node.attr):
                    return getattr(obj, node.attr)
            return _UNKNOWN

        if isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for v in node.values:
                if isinstance(v, ast.Constant):
                    parts.append(str(v.value))
                elif isinstance(v, ast.FormattedValue):
                    ev = self._eval_expr(v.value)
                    parts.append("" if ev is _UNKNOWN else str(ev))
            return "".join(parts)

        if isinstance(node, ast.Call):
            return self._eval_call(node)

        return _UNKNOWN

    def _apply_binop(self, op: ast.operator, lhs: Any, rhs: Any) -> Any:
        if lhs is _UNKNOWN or rhs is _UNKNOWN:
            return _UNKNOWN

        if isinstance(lhs, _SafeVec) or isinstance(rhs, _SafeVec):
            if isinstance(op, ast.Add):
                return _coerce_vec_op(lhs, rhs, lambda a, b: a + b)
            if isinstance(op, ast.Sub):
                return _coerce_vec_op(lhs, rhs, lambda a, b: a - b)
            if isinstance(op, ast.Mult):
                return _coerce_vec_op(lhs, rhs, lambda a, b: a * b)
            if isinstance(op, ast.Div):
                try:
                    return _coerce_vec_op(lhs, rhs, lambda a, b: a / b)
                except ZeroDivisionError:
                    return _UNKNOWN
            return _UNKNOWN

        if isinstance(op, ast.Add):
            if _is_number(lhs) and _is_number(rhs):
                return lhs + rhs
            if isinstance(lhs, list) and isinstance(rhs, list):
                return lhs + rhs
            if isinstance(lhs, tuple) and isinstance(rhs, tuple):
                return lhs + rhs
            if isinstance(lhs, str) and isinstance(rhs, str):
                return lhs + rhs
            return _UNKNOWN
        if isinstance(op, ast.Sub) and _is_number(lhs) and _is_number(rhs):
            return lhs - rhs
        if isinstance(op, ast.Mult) and _is_number(lhs) and _is_number(rhs):
            return lhs * rhs
        if isinstance(op, ast.Div) and _is_number(lhs) and _is_number(rhs):
            return (lhs / rhs) if float(rhs) != 0.0 else _UNKNOWN
        if isinstance(op, ast.FloorDiv) and _is_number(lhs) and _is_number(rhs):
            return (lhs // rhs) if float(rhs) != 0.0 else _UNKNOWN
        if isinstance(op, ast.Mod) and _is_number(lhs) and _is_number(rhs):
            return (lhs % rhs) if float(rhs) != 0.0 else _UNKNOWN
        if isinstance(op, ast.Pow) and _is_number(lhs) and _is_number(rhs):
            if abs(float(rhs)) > _MAX_EXPONENT:
                return _UNKNOWN
            try:
                res = lhs**rhs
                return res if _is_number(res) else _UNKNOWN
            except Exception:
                return _UNKNOWN
        return _UNKNOWN

    @staticmethod
    def _apply_compare(op: ast.cmpop, left: Any, right: Any) -> bool:
        try:
            if isinstance(op, ast.Eq):
                return bool(left == right)
            if isinstance(op, ast.NotEq):
                return bool(left != right)
            if isinstance(op, ast.Lt):
                return bool(left < right)
            if isinstance(op, ast.LtE):
                return bool(left <= right)
            if isinstance(op, ast.Gt):
                return bool(left > right)
            if isinstance(op, ast.GtE):
                return bool(left >= right)
            if isinstance(op, ast.In):
                return bool(left in right)
            if isinstance(op, ast.NotIn):
                return bool(left not in right)
            if isinstance(op, ast.Is):
                return left is right
            if isinstance(op, ast.IsNot):
                return left is not right
        except Exception:
            return False
        return False

    def _eval_call(self, call: ast.Call) -> Any:
        pos_args = [self._eval_expr(a) for a in call.args]
        kw_args: dict[str, Any] = {}
        for kw in call.keywords:
            if kw.arg is not None:
                kw_args[kw.arg] = self._eval_expr(kw.value)

        func = call.func

        # 1. Direct function calls: finish(...), sleep(...), print(...), math/builtin helpers.
        if isinstance(func, ast.Name):
            fname = func.id
            if fname in ("finish", "done"):
                self._emit_done(pos_args, kw_args)
                return None
            if fname in _READONLY_BUILTINS:
                return None
            bound = self.env.get(fname)
            if bound == ("__time_sleep__",):
                self._emit_wait(pos_args, kw_args, is_sleep=True)
                return None
            if callable(bound):
                return self._invoke_safe_callable(bound, pos_args)
            if fname in _SAFE_BUILTINS:
                return self._invoke_safe_callable(_SAFE_BUILTINS[fname], pos_args)
            return _UNKNOWN

        # 2. Method / module attribute calls.
        if isinstance(func, ast.Attribute):
            # Nested numpy.linalg.norm(...)
            if (
                isinstance(func.value, ast.Attribute)
                and isinstance(func.value.value, ast.Name)
                and self.module_aliases.get(func.value.value.id) == "numpy"
                and func.value.attr == "linalg"
                and func.attr == "norm"
            ):
                return _safe_np_norm(pos_args[0]) if pos_args else _UNKNOWN

            if isinstance(func.value, ast.Name):
                root = func.value.id
                attr = func.attr

                # `robot.*` API calls.
                if root == "robot":
                    return self._handle_robot_call(attr, pos_args, kw_args)

                # `time.sleep(...)`
                if self.module_aliases.get(root) == "time" and attr == "sleep":
                    self._emit_wait(pos_args, kw_args, is_sleep=True)
                    return None

                # `math.*`
                if self.module_aliases.get(root) == "math" and attr in _SAFE_MATH_FUNCS:
                    return self._invoke_safe_callable(_SAFE_MATH_FUNCS[attr], pos_args)

                # `np.*` / `numpy.*`
                if self.module_aliases.get(root) == "numpy" and attr in _SAFE_NP_FUNCS:
                    return self._invoke_safe_callable(_SAFE_NP_FUNCS[attr], pos_args)

            # Safe list/vec `.tolist()`
            target_obj = self._eval_expr(func.value)
            if isinstance(target_obj, _SafeVec) and func.attr == "tolist":
                return target_obj.to_list()
            if isinstance(target_obj, dict) and func.attr == "get" and pos_args:
                key = pos_args[0]
                default = pos_args[1] if len(pos_args) > 1 else None
                return target_obj.get(key, default) if not isinstance(key, _UnknownValue) else default

        return _UNKNOWN

    @staticmethod
    def _invoke_safe_callable(fn: Callable[..., Any], pos_args: list[Any]) -> Any:
        if any(a is _UNKNOWN for a in pos_args):
            return _UNKNOWN
        try:
            return fn(*pos_args)
        except Exception:
            return _UNKNOWN

    # ------------------------------------------------------------------
    # Lowering `robot.*` calls -> Typed Async-RUA ActionCommands
    # ------------------------------------------------------------------

    def _handle_robot_call(
        self, method: str, pos_args: list[Any], kw_args: dict[str, Any]
    ) -> Any:
        if method in _READONLY_ROBOT_METHODS:
            if method == "measure" and pos_args and isinstance(pos_args[0], str):
                found = _find_scene_object(self.scene_objects, pos_args[0])
                if found is not None:
                    return _scene_object_to_thing(found)
            if method == "state":
                at = tuple(self._last_xyz) if self._last_xyz else (0.35, 0.0, 0.30)
                return _RobotStateProxy(at=at)  # type: ignore[arg-type]
            return _UNKNOWN

        if method in ("goto", "move_to"):
            return self._emit_move_to(pos_args, kw_args)

        if method in ("approach", "approach_object"):
            return self._emit_approach(pos_args, kw_args)

        if method == "lift":
            return self._emit_lift(pos_args, kw_args)

        if method in ("transport", "transport_to"):
            return self._emit_transport(pos_args, kw_args)

        if method in ("gripper", "grip"):
            return self._emit_gripper(pos_args, kw_args)

        if method in ("close", "grasp"):
            return self._emit_grasp(pos_args, kw_args)

        if method in ("open", "release"):
            return self._emit_release(pos_args, kw_args)

        if method in ("place", "place_on"):
            return self._emit_place_on(pos_args, kw_args)

        if method == "home":
            return self._emit_home()

        if method == "wait":
            self._emit_wait(pos_args, kw_args, is_sleep=False)
            return None

        if method in ("finish", "done"):
            self._emit_done(pos_args, kw_args)
            return None

        return _UNKNOWN

    def _extract_xyz_from_call(
        self, pos_args: list[Any], kw_args: dict[str, Any]
    ) -> tuple[Optional[list[float]], Optional[str]]:
        label: Optional[str] = None
        if isinstance(kw_args.get("object_label"), str):
            label = kw_args["object_label"]

        # Check explicit 3-float positional form: `robot.goto(x, y, z)`.
        if len(pos_args) >= 3 and all(_is_number(v) for v in pos_args[:3]):
            return [float(pos_args[0]), float(pos_args[1]), float(pos_args[2])], label

        raw_target: Any = None
        for key in ("target_xyz", "xyz", "pos", "position", "target"):
            if key in kw_args and kw_args[key] is not None and kw_args[key] is not _UNKNOWN:
                raw_target = kw_args[key]
                break
        if raw_target is None and pos_args and pos_args[0] is not None and pos_args[0] is not _UNKNOWN:
            raw_target = pos_args[0]

        if isinstance(raw_target, _SceneThing) and not label:
            label = raw_target.label
        elif isinstance(raw_target, str) and not label:
            label = raw_target

        xyz = _coerce_xyz(raw_target, self.scene_objects) if raw_target is not None else None
        if xyz is None and label:
            xyz = _coerce_xyz(label, self.scene_objects)
        return xyz, label

    def _extract_common_motion_kwargs(
        self, kw_args: dict[str, Any]
    ) -> tuple[dict[str, Any], float, float]:
        extra: dict[str, Any] = {}
        speed = kw_args.get("speed_mps", kw_args.get("speed"))
        if _is_number(speed):
            extra["speed_mps"] = round(float(speed), 4)
        if _is_number(kw_args.get("yaw_rad")):
            extra["yaw_rad"] = _wrap_yaw_rad(float(kw_args["yaw_rad"]))
        elif _is_number(kw_args.get("yaw")):
            extra["yaw_rad"] = _wrap_yaw_rad(math.radians(float(kw_args["yaw"])))

        blend = kw_args.get("blend_radius_m")
        blend_radius_m = float(blend) if _is_number(blend) else self.default_blend_radius_m
        force = kw_args.get("stop_on_force_n")
        stop_on_force_n = float(force) if _is_number(force) else 8.0
        return extra, blend_radius_m, stop_on_force_n

    def _emit_move_to(self, pos_args: list[Any], kw_args: dict[str, Any]) -> _MoveResultProxy:
        if kw_args.get("dry_run") is True:
            return _MoveResultProxy(ok=True, reached=True, blocked=False)

        xyz, _ = self._extract_xyz_from_call(pos_args, kw_args)
        by_vec = _coerce_xyz(kw_args.get("by"), self.scene_objects) if "by" in kw_args else None
        extra, blend_radius_m, stop_on_force_n = self._extract_common_motion_kwargs(kw_args)

        if xyz is not None and by_vec is not None:
            xyz = [xyz[0] + by_vec[0], xyz[1] + by_vec[1], xyz[2] + by_vec[2]]
        elif xyz is None and by_vec is not None:
            if self._last_xyz is not None:
                xyz = [
                    self._last_xyz[0] + by_vec[0],
                    self._last_xyz[1] + by_vec[1],
                    self._last_xyz[2] + by_vec[2],
                ]
            elif abs(by_vec[0]) < 1e-9 and abs(by_vec[1]) < 1e-9 and by_vec[2] > 0.0:
                self.commands.append(
                    ActionCommand(
                        cmd_id=make_id("cmd"),
                        epoch_id=self.epoch_id,
                        tier="T1_BLENDABLE",
                        name="lift",
                        args={"delta_z": round(float(by_vec[2]), 5), **extra},
                        blend_radius_m=blend_radius_m,
                        stop_on_force_n=stop_on_force_n,
                        rationale="compiled_from_python:robot.goto(by)",
                    )
                )
                return _MoveResultProxy()
            else:
                return _MoveResultProxy()

        if xyz is None:
            return _MoveResultProxy()

        # Optional `grip=` argument on Fast-RUA `robot.goto(..., grip='open')`:
        # opening starts before/with the approach; closing executes after reaching.
        grip_kw = kw_args.get("grip")
        pre_grip = grip_kw is not None and grip_kw is not _UNKNOWN and not self._is_close_opening(grip_kw)
        post_grip = grip_kw is not None and grip_kw is not _UNKNOWN and self._is_close_opening(grip_kw)
        if pre_grip:
            self._emit_gripper([grip_kw], {})

        rounded_xyz = [round(float(v), 5) for v in xyz]
        self._last_xyz = list(rounded_xyz)
        self.commands.append(
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self.epoch_id,
                tier="T1_BLENDABLE",
                name="move_to",
                args={"target_xyz": rounded_xyz, **extra},
                blend_radius_m=blend_radius_m,
                stop_on_force_n=stop_on_force_n,
                rationale="compiled_from_python:robot.goto",
            )
        )
        if post_grip:
            self._emit_gripper([grip_kw], {})
        return _MoveResultProxy(at=(rounded_xyz[0], rounded_xyz[1], rounded_xyz[2]))

    def _emit_approach(self, pos_args: list[Any], kw_args: dict[str, Any]) -> _MoveResultProxy:
        xyz, label = self._extract_xyz_from_call(pos_args, kw_args)
        if xyz is None:
            return _MoveResultProxy()
        extra, blend_radius_m, stop_on_force_n = self._extract_common_motion_kwargs(kw_args)
        args: dict[str, Any] = {"target_xyz": [round(float(v), 5) for v in xyz], **extra}

        z_off = kw_args.get("z_offset_m", kw_args.get("offset_z", kw_args.get("clearance_m")))
        if z_off is None and len(pos_args) >= 2 and _is_number(pos_args[1]) and not (
            len(pos_args) >= 3 and all(_is_number(v) for v in pos_args[:3])
        ):
            z_off = pos_args[1]
        if _is_number(z_off):
            args["z_offset_m"] = round(float(z_off), 5)
        if label:
            args["object_label"] = label

        eff_z = args["target_xyz"][2] + float(args.get("z_offset_m", 0.0))
        self._last_xyz = [args["target_xyz"][0], args["target_xyz"][1], eff_z]
        self.commands.append(
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self.epoch_id,
                tier="T1_BLENDABLE",
                name="approach_object",
                args=args,
                blend_radius_m=blend_radius_m,
                stop_on_force_n=stop_on_force_n,
                rationale="compiled_from_python:robot.approach",
            )
        )
        return _MoveResultProxy(at=(self._last_xyz[0], self._last_xyz[1], self._last_xyz[2]))

    def _emit_lift(self, pos_args: list[Any], kw_args: dict[str, Any]) -> _MoveResultProxy:
        extra, blend_radius_m, stop_on_force_n = self._extract_common_motion_kwargs(kw_args)
        args: dict[str, Any] = dict(extra)
        if _is_number(kw_args.get("target_z")):
            tz = round(float(kw_args["target_z"]), 5)
            args["target_z"] = tz
            if self._last_xyz is not None:
                self._last_xyz[2] = tz
        else:
            dz = kw_args.get("delta_z", kw_args.get("height", kw_args.get("dz")))
            if dz is None and pos_args and _is_number(pos_args[0]):
                dz = pos_args[0]
            delta_z = round(float(dz), 5) if _is_number(dz) else 0.12
            args["delta_z"] = delta_z
            if self._last_xyz is not None:
                self._last_xyz[2] = round(self._last_xyz[2] + delta_z, 5)

        self.commands.append(
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self.epoch_id,
                tier="T1_BLENDABLE",
                name="lift",
                args=args,
                blend_radius_m=blend_radius_m,
                stop_on_force_n=stop_on_force_n,
                rationale="compiled_from_python:robot.lift",
            )
        )
        at = tuple(self._last_xyz) if self._last_xyz else (0.35, 0.0, 0.30)
        return _MoveResultProxy(at=at)  # type: ignore[arg-type]

    def _emit_transport(self, pos_args: list[Any], kw_args: dict[str, Any]) -> _MoveResultProxy:
        xyz, _ = self._extract_xyz_from_call(pos_args, kw_args)
        if xyz is None:
            return _MoveResultProxy()
        extra, blend_radius_m, stop_on_force_n = self._extract_common_motion_kwargs(kw_args)
        args: dict[str, Any] = {"target_xyz": [round(float(v), 5) for v in xyz], **extra}
        if _is_number(kw_args.get("clearance_z")):
            args["clearance_z"] = round(float(kw_args["clearance_z"]), 5)
        self._last_xyz = list(args["target_xyz"])
        self.commands.append(
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self.epoch_id,
                tier="T1_BLENDABLE",
                name="transport_to",
                args=args,
                blend_radius_m=blend_radius_m,
                stop_on_force_n=stop_on_force_n,
                rationale="compiled_from_python:robot.transport_to",
            )
        )
        return _MoveResultProxy(at=(self._last_xyz[0], self._last_xyz[1], self._last_xyz[2]))

    @staticmethod
    def _is_close_opening(val: Any) -> bool:
        if isinstance(val, bool):
            return not val
        if isinstance(val, str):
            norm = val.strip().lower()
            if norm in ("close", "closed", "grasp", "shut"):
                return True
            if norm in ("open", "opened", "release"):
                return False
            return False
        if _is_number(val):
            return float(val) < _GRIPPER_CLOSE_THRESHOLD_M
        return False

    def _emit_gripper(self, pos_args: list[Any], kw_args: dict[str, Any]) -> _GripResultProxy:
        opening = kw_args.get("opening", kw_args.get("width_m", kw_args.get("width")))
        if opening is None and pos_args:
            opening = pos_args[0]
        if opening is None or opening is _UNKNOWN:
            return _GripResultProxy()

        if self._is_close_opening(opening):
            width_m = float(opening) if _is_number(opening) else 0.0
            width_m = round(max(0.0, min(0.08, width_m)), 4)
            self.commands.append(
                ActionCommand(
                    cmd_id=make_id("cmd"),
                    epoch_id=self.epoch_id,
                    tier="T2_BARRIER",
                    name="grasp",
                    args={"width_m": width_m},
                    blend_radius_m=0.0,
                    stop_on_force_n=7.0,
                    rationale="compiled_from_python:robot.gripper(close)",
                )
            )
            return _GripResultProxy(holding=True, width_m=width_m)

        if _is_number(opening):
            fval = float(opening)
            # Support both metres (0.04..0.08) and Fast-RUA normalized (0.08..1.0].
            width_m = fval if fval <= 0.08 else fval * 0.08
            width_m = round(max(0.02, min(0.08, width_m)), 4)
        else:
            width_m = 0.08
        self.commands.append(
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self.epoch_id,
                tier="T2_BARRIER",
                name="release",
                args={"width_m": width_m},
                blend_radius_m=0.0,
                stop_on_force_n=8.0,
                rationale="compiled_from_python:robot.gripper(open)",
            )
        )
        return _GripResultProxy(holding=False, width_m=width_m)

    def _emit_grasp(self, pos_args: list[Any], kw_args: dict[str, Any]) -> _GripResultProxy:
        xyz, label = self._extract_xyz_from_call(pos_args, kw_args)
        width_raw = kw_args.get("width_m", kw_args.get("width"))
        width_m = round(max(0.0, min(0.08, float(width_raw))), 4) if _is_number(width_raw) else 0.0
        args: dict[str, Any] = {"width_m": width_m}
        if xyz is not None:
            args["target_xyz"] = [round(float(v), 5) for v in xyz]
            self._last_xyz = list(args["target_xyz"])
        if label:
            args["object_label"] = label
        self.commands.append(
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self.epoch_id,
                tier="T2_BARRIER",
                name="grasp",
                args=args,
                blend_radius_m=0.0,
                stop_on_force_n=7.0,
                rationale="compiled_from_python:robot.close",
            )
        )
        return _GripResultProxy(holding=True, width_m=width_m)

    def _emit_release(self, pos_args: list[Any], kw_args: dict[str, Any]) -> _GripResultProxy:
        width_raw = kw_args.get("width_m", kw_args.get("width"))
        if width_raw is None and pos_args and _is_number(pos_args[0]):
            width_raw = pos_args[0]
        if _is_number(width_raw):
            fval = float(width_raw)
            width_m = round(max(0.02, min(0.08, fval if fval <= 0.08 else fval * 0.08)), 4)
        else:
            width_m = 0.08
        self.commands.append(
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self.epoch_id,
                tier="T2_BARRIER",
                name="release",
                args={"width_m": width_m},
                blend_radius_m=0.0,
                stop_on_force_n=8.0,
                rationale="compiled_from_python:robot.open",
            )
        )
        return _GripResultProxy(holding=False, width_m=width_m)

    def _emit_place_on(self, pos_args: list[Any], kw_args: dict[str, Any]) -> _MoveResultProxy:
        xyz, _ = self._extract_xyz_from_call(pos_args, kw_args)
        if xyz is None:
            return _MoveResultProxy()
        args: dict[str, Any] = {"target_xyz": [round(float(v), 5) for v in xyz]}
        z_off = kw_args.get("z_offset_m", kw_args.get("offset_z"))
        if _is_number(z_off):
            args["z_offset_m"] = round(float(z_off), 5)
        if isinstance(kw_args.get("release"), bool):
            args["release"] = kw_args["release"]
        else:
            args["release"] = True
        if _is_number(kw_args.get("width_m")):
            args["width_m"] = round(float(kw_args["width_m"]), 4)
        speed = kw_args.get("speed_mps", kw_args.get("speed"))
        if _is_number(speed):
            args["speed_mps"] = round(float(speed), 4)
        self._last_xyz = list(args["target_xyz"])
        self.commands.append(
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self.epoch_id,
                tier="T2_BARRIER",
                name="place_on",
                args=args,
                blend_radius_m=0.0,
                stop_on_force_n=7.0,
                rationale="compiled_from_python:robot.place",
            )
        )
        return _MoveResultProxy(at=(self._last_xyz[0], self._last_xyz[1], self._last_xyz[2]))

    def _emit_home(self) -> _MoveResultProxy:
        self._last_xyz = list(_DEFAULT_HOME_XYZ)
        self.commands.append(
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self.epoch_id,
                tier="T1_BLENDABLE",
                name="move_to",
                args={"target_xyz": list(_DEFAULT_HOME_XYZ)},
                blend_radius_m=self.default_blend_radius_m,
                stop_on_force_n=8.0,
                rationale="compiled_from_python:robot.home",
            )
        )
        return _MoveResultProxy(at=(_DEFAULT_HOME_XYZ[0], _DEFAULT_HOME_XYZ[1], _DEFAULT_HOME_XYZ[2]))

    def _emit_wait(self, pos_args: list[Any], kw_args: dict[str, Any], *, is_sleep: bool) -> None:
        raw_dur = kw_args.get("duration_s", kw_args.get("seconds"))
        if raw_dur is None and pos_args:
            raw_dur = pos_args[0]

        if _is_number(raw_dur):
            if not is_sleep and isinstance(raw_dur, int) and raw_dur >= 5:
                # Fast-RUA `robot.wait(n)` uses control steps (0.05 s each).
                dur_s = float(raw_dur) * 0.05
            else:
                dur_s = float(raw_dur)
            dur_s = round(max(0.0, min(10.0, dur_s)), 4)
        else:
            dur_s = 0.2

        self.commands.append(
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self.epoch_id,
                tier="T0_READONLY",
                name="wait",
                args={"duration_s": dur_s},
                blend_radius_m=0.0,
                stop_on_force_n=8.0,
                rationale="compiled_from_python:time.sleep" if is_sleep else "compiled_from_python:robot.wait",
            )
        )

    def _emit_done(self, pos_args: list[Any], kw_args: dict[str, Any]) -> None:
        args: dict[str, Any] = {}
        status = kw_args.get("status")
        summary = kw_args.get("summary")

        if status is None and summary is None:
            if len(pos_args) >= 2 and isinstance(pos_args[0], str) and isinstance(pos_args[1], str):
                status, summary = pos_args[0], pos_args[1]
            elif len(pos_args) == 1 and isinstance(pos_args[0], str):
                summary = pos_args[0]
        elif summary is None and pos_args and isinstance(pos_args[0], str):
            summary = pos_args[0]

        if isinstance(summary, str):
            args["summary"] = summary
        if isinstance(status, str):
            args["status"] = status

        self.commands.append(
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=self.epoch_id,
                tier="T0_READONLY",
                name="done",
                args=args,
                blend_radius_m=0.0,
                stop_on_force_n=8.0,
                rationale="compiled_from_python:finish",
            )
        )


# ----------------------------------------------------------------------
# Public Compilation Entrypoints
# ----------------------------------------------------------------------


def compile_python_cell_to_commands(
    code: str,
    *,
    epoch_id: int,
    scene_objects: Sequence[SceneObject] = (),
    default_blend_radius_m: float = 0.03,
    raise_on_unsafe: bool = False,
) -> list[ActionCommand]:
    """Safely compile a Fast-RUA `python(code)` cell into `ActionCommand`s using pure AST.

    - Zero `exec()` / `eval()` execution.
    - Rejects unsafe imports, builtins (`__import__`, `eval`, `exec`, `open`),
      system modules (`os`, `sys`, `subprocess`), and dunder escapes (returns `[]`
      by default, or raises `UnsafeCodeError` when `raise_on_unsafe=True`).
    - Returns `[]` cleanly on empty or syntactically malformed Python code.
    """
    if not isinstance(code, str):
        return []
    cleaned = textwrap.dedent(code).strip()
    if not cleaned:
        return []

    try:
        tree = ast.parse(cleaned, mode="exec")
    except SyntaxError:
        return []

    safe, reason = validate_python_cell_safety(tree)
    if not safe:
        if raise_on_unsafe:
            raise UnsafeCodeError(f"Rejected unsafe python cell: {reason}")
        return []

    compiler = _PureASTCompiler(
        epoch_id=epoch_id,
        scene_objects=scene_objects,
        default_blend_radius_m=default_blend_radius_m,
    )
    return compiler.compile_module(tree)


def compile_fast_rua_tool_call(
    name: str,
    arguments: dict[str, Any],
    *,
    epoch_id: int,
    scene_objects: Sequence[SceneObject] = (),
    default_blend_radius_m: float = 0.03,
    raise_on_unsafe: bool = False,
) -> list[ActionCommand]:
    """Compile a Mode A Fast-RUA tool call (`python` or `finish`) into `ActionCommand`s."""
    norm = name.strip().lower()
    if norm == "python":
        code = arguments.get("code", "")
        if not isinstance(code, str):
            return []
        return compile_python_cell_to_commands(
            code,
            epoch_id=epoch_id,
            scene_objects=scene_objects,
            default_blend_radius_m=default_blend_radius_m,
            raise_on_unsafe=raise_on_unsafe,
        )

    if norm in ("finish", "done"):
        args: dict[str, Any] = {}
        if "summary" in arguments and arguments["summary"] is not None:
            args["summary"] = str(arguments["summary"])
        if "status" in arguments and arguments["status"] is not None:
            args["status"] = str(arguments["status"])
        return [
            ActionCommand(
                cmd_id=make_id("cmd"),
                epoch_id=int(epoch_id),
                tier="T0_READONLY",
                name="done",
                args=args,
                blend_radius_m=0.0,
                stop_on_force_n=8.0,
                rationale="compiled_from_fast_rua_finish_tool",
            )
        ]

    return []
