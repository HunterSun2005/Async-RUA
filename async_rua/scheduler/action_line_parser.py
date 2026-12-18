"""Bounded, literal-only Action-Line decoder. No execution or dynamic name lookup."""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any

from async_rua.contracts.types import CommandTier
from async_rua.contracts.types_v3 import RefSpec
from .python_compiler import validate_python_cell_safety


class ActionLineParseError(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


@dataclass(slots=True)
class ParsedActionLine:
    name: str
    tier: CommandTier
    ref: RefSpec | None
    args: dict[str, Any]
    raw: str


# Ordered fields also define the only permitted keyword arguments.
_FIELDS = {
    "replan": "", "keep": "", "look": "cam roi", "probe": "ref q",
    "wait": "ms", "done": "status", "approach": "ref dz yaw servo",
    "move": "ref off yaw q", "lift": "dz", "carry": "ref dz clear",
    "arc": "ref deg axis", "grasp": "ref mode w", "place": "ref dz release",
    "insert": "ref depth f", "push_pull": "ref dxyz f", "release": "w", "py": "code",
}
_T0 = {"keep", "look", "probe", "wait", "done", "replan"}
_T1 = {"approach", "move", "lift", "carry", "arc"}
_REQUIRED = {"look": "cam", "wait": "ms", "arc": "deg", "insert": "depth",
             "push_pull": "dxyz", "py": "code"}
_ENUMS = {"cam": {"agent", "agentview", "wrist"}, "axis": {"x", "y", "z"},
          "mode": {"rim", "center", "handle"}, "frame": {"base", "obj", "feature", "tool"}}


def _check(ok: object, reason: str) -> None:
    if not ok:
        raise ActionLineParseError(reason)


def _number(node: ast.expr) -> float | int:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = sign * node.value
        _check(abs(value) <= 1e12 and math.isfinite(value), "invalid number")
        return value
    raise ActionLineParseError("expected numeric literal")


def _vector(node: ast.expr, length: int) -> tuple[float, ...]:
    if isinstance(node, ast.Tuple) and len(node.elts) == length:
        return tuple(_number(n) for n in node.elts)
    raise ActionLineParseError(f"expected {length}-tuple")


def _word(node: ast.expr, key: str) -> str:
    if isinstance(node, ast.Name) and re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", node.id):
        value = node.id
    elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.isprintable():
        value = node.value
    else:
        raise ActionLineParseError(f"invalid {key}")
    _check(value.strip() and (key not in _ENUMS or value in _ENUMS[key]), f"invalid {key}")
    return value


def _anchor(node: ast.expr) -> RefSpec:
    anchor = "center"
    if isinstance(node, ast.Attribute):
        anchor = node.attr
        _check(re.fullmatch("[a-z][a-z0-9_]*", anchor), "invalid anchor")
        node = node.value
    if isinstance(node, ast.Name) and re.fullmatch("o[0-9]+", node.id):
        return RefSpec("anchor", obj_id=node.id, anchor=anchor)
    raise ActionLineParseError("expected object anchor")


def _ref(node: ast.expr) -> RefSpec:
    if isinstance(node, ast.Name):
        if node.id == "here":
            return RefSpec("here")
        if re.fullmatch("g[0-9]+", node.id):
            return RefSpec("geom", geom_id=node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        base = _anchor(node.left)
        offset, frame = node.right, "base"
        if isinstance(offset, ast.BinOp) and isinstance(offset.op, ast.MatMult):
            frame = _word(offset.right, "frame")
            offset = offset.left
        return RefSpec("offset", base.obj_id, base.anchor, _vector(offset, 3), frame)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name, args, kw = node.func.id, node.args, node.keywords
        if name == "mid" and len(args) == 2 and not kw:
            return RefSpec("geom", mid=(_anchor(args[0]), _anchor(args[1])))
        if name == "xyz" and len(args) == 3 and not kw:
            return RefSpec("absolute", xyz_mm=tuple(_number(n) for n in args))
        if name == "px" and len(args) in (3, 4):
            _check(not kw or (len(args) == 3 and len(kw) == 1 and kw[0].arg in ("f", "frame_seq")),
                   "invalid pixel frame")
            nums = [_number(n) for n in args[1:] + [k.value for k in kw]]
            _check(all(type(n) is int and n >= 0 for n in nums), "invalid pixel index")
            return RefSpec("pixel", cam=_word(args[0], "cam"), u=nums[0], v=nums[1],
                           frame_seq=nums[2] if len(nums) == 3 else None)
        raise ActionLineParseError("invalid geometry expression")
    return _anchor(node)


def _argument(name: str, key: str, node: ast.expr) -> Any:
    if key == "ref":
        return _ref(node)
    if key in ("off", "dxyz", "roi") or (key == "q" and name == "move"):
        value = _vector(node, 3 if key in ("off", "dxyz") else 4)
        if key == "q":
            _check(math.isclose(math.hypot(*value), 1, abs_tol=0.01), "non-unit quaternion")
        return value
    if key == "code":
        _check(isinstance(node, ast.Constant), "py requires a quoted expression")
        code = _word(node, key)
        tree = ast.parse(code, mode="eval")
        safe, reason = validate_python_cell_safety(tree)
        _check(safe, reason)
        _check(not any(isinstance(n, (ast.Lambda, ast.comprehension, ast.IfExp, ast.NamedExpr))
                       for n in ast.walk(tree)), "control flow in py")
        return code  # opaque payload for a separately supplied sandbox
    if key in _ENUMS or key in ("q", "status"):
        return _word(node, key)
    value = _number(node)
    if key in ("servo", "release"):
        _check(value in (0, 1), f"invalid {key} flag")
    if key in ("depth", "f", "ms") or (key == "dz" and name == "lift"):
        _check(value > 0, f"invalid {key}")
    if key == "w":
        _check(0 <= value <= 80, "invalid width")
    return value


def parse_action_line(text: str) -> ParsedActionLine:
    line = text.strip(" \t\r")
    _check(0 < len(line) <= 512 and not any(c in line for c in "\n\r#;\\"),
           "expected one complete action")
    try:
        call = ast.parse(line, mode="eval").body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise ActionLineParseError("expected primitive call")
        name = call.func.id
        _check(name in _FIELDS and re.match(r"[a-z_]+\s*\(", line), "unknown primitive")
        keys = _FIELDS[name].split()
        _check(len(call.args) <= len(keys), "too many arguments")
        nodes = dict(zip(keys, call.args))
        for kw in call.keywords:
            _check(kw.arg in keys and kw.arg not in nodes, f"unexpected or duplicate {kw.arg}")
            nodes[kw.arg] = kw.value
        if "ref" in keys and name != "probe":
            _check("ref" in nodes, "missing reference")
        if name in _REQUIRED:
            _check(_REQUIRED[name] in nodes, f"missing {_REQUIRED[name]}")
        if name == "probe":
            _check(nodes, "probe needs a reference or query")
        args = {k: _argument(name, k, n) for k, n in nodes.items()}
        tier = "T0_READONLY" if name in _T0 else "T1_BLENDABLE" if name in _T1 else "T2_BARRIER"
        return ParsedActionLine(name, tier, args.pop("ref", None), args, line)
    except (SyntaxError, RecursionError, OverflowError, UnicodeError) as exc:
        raise ActionLineParseError("invalid or truncated statement") from exc


class StreamingActionLineAccumulator:
    """One instance per SSE response. Call finish only on a clean completion."""

    def __init__(self, max_lines: int = 3):
        _check(1 <= max_lines <= 6, "action limit must be 1..6")
        self.max_lines = max_lines
        self._partial = ""
        self._count = 0
        self._replan = False
        self._closed = False

    def feed(self, chunk: str, *, complete: bool = False) -> list[ParsedActionLine]:
        _check(not self._closed, "turn closed")
        self._closed = True  # fail closed if any line is malformed
        lines = (self._partial + chunk).split("\n")
        self._partial = "" if complete else lines.pop()
        _check(len(self._partial) <= 512, "line too long")
        parsed = []
        for line in lines:
            if not line.strip(" \t\r"):
                continue
            action = parse_action_line(line)
            if action.name == "replan":
                _check(not self._count and not self._replan, "replan must be first")
                self._replan = True
            else:
                self._count += 1
                _check(self._count <= self.max_lines, "too many actions")
            parsed.append(action)
        if complete:
            _check(self._count, "empty turn")
        self._closed = complete
        return parsed

    def finish(self) -> list[ParsedActionLine]:
        return self.feed("", complete=True)


def parse_action_lines(text: str, *, max_lines: int = 3) -> list[ParsedActionLine]:
    return StreamingActionLineAccumulator(max_lines).feed(text, complete=True)
