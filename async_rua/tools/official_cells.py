"""Interpret a small closed subset of the released LIBERO decision language.

No dataset code is compiled or executed. Only the supplied local simulator can
perform motion. Move and Grip conditions use results from that simulation.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from collections import deque
from dataclasses import dataclass

import numpy as np

_POINT = r"\(([-.\d]+), ([-.\d]+), ([-.\d]+)\)"
_THING = re.compile(
    r"Thing#(\d+) '([^'\n]+)' +(?:⚠ [^\n]*? +)?center " + _POINT +
    r" +top ([-.\d]+) +size ([.\d]+)×([.\d]+)×([.\d]+).*?grip_yaw (any|[-.\d]+)"
)
_MISSING = re.compile(r"Thing(?:#(\d+))? '([^'\n]+)' +NOT FOUND:")
_SPOT = re.compile("Spot " + _POINT + r" from (\w+) \((\d+), (\d+)\)")
_MASK = re.compile(r"Mask#(\d+) (\w+) '([^'\n]+)' score ")
_MOTION = {"goto", "arc", "gripper", "wait", "state"}
_NUMERIC = {"math.atan2": math.atan2, "math.radians": math.radians, "math.degrees": math.degrees,
            "math.sin": math.sin, "math.cos": math.cos, "math.hypot": math.hypot,
            "math.sqrt": math.sqrt, "abs": abs, "round": round}
_REDUCE = {"sum": sum, "min": min, "max": max}
_DISPLAY = object()


class Unsupported(ValueError):
    """Source decision cannot be reconstructed without guessing."""


@dataclass(frozen=True)
class _UnprintedMasks:
    """An indexed query may be resolved by a printed Thing, never by an assumed list length."""
    label: str

    def __bool__(self):
        raise Unsupported("unknown Mask count")


def _calls(node):
    return [ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)]


def _executable_prefix(tree, output):
    """Only recover conclusively unexecuted commands and display failures."""
    match = re.search(r"Traceback \(cell lines\):\n  line (\d+):[^\n]*\n([^\n]+)", output)
    if match:
        line, reason = int(match[1]), match[2]
        for i, stmt in enumerate(tree.body):
            if stmt.lineno <= line <= stmt.end_lineno:
                calls = _calls(stmt)
                if (reason.startswith("ValueError: look(masks=") and "robot.look" in calls
                        and set(calls) <= {"robot.look", "list"} or
                        reason == "KeyError: 0" and "robot.measure" in calls
                        and set(calls) <= {"print", "robot.measure"} or
                        reason.startswith("NotExecuted: Move: NOT executed") and calls == ["robot.goto"]):
                    return tree.body[:i]
    raise Unsupported("source cell raised an exception")


def _display_only(stmt):
    """Missing terminal replies cannot supply coordinates or choose a motion branch."""
    if not isinstance(stmt, (ast.Expr, ast.For, ast.If)):
        return False
    if any(isinstance(n, (ast.Assign, ast.AugAssign, ast.NamedExpr)) for n in ast.walk(stmt)):
        return False
    calls = _calls(stmt)
    return bool(calls) and set(calls) <= {"print", "robot.look", "robot.to_world", "robot.measure"}


def measurements(output):
    for match in sorted([*_THING.finditer(output), *_MISSING.finditer(output)], key=lambda m: m.start()):
        if match.re is _MISSING:
            yield dict(id=match[1], label=match[2], found=False)
            continue
        oid, label, x, y, z, top, w, d, h, yaw = match.groups()
        yield dict(id=oid, label=label, found=True, center=tuple(_number(float(v)) for v in (x, y, z)),
                   top=_number(float(top)), size=tuple(_number(float(v)) for v in (w, d, h)),
                   grip_yaw=None if yaw == "any" else _number(float(yaw)))


def _number(value):
    if not isinstance(value, (int, float, np.number)) or not -1e6 <= value <= 1e6:
        raise Unsupported("invalid number")
    return value


def _vector(value):
    if not isinstance(value, (tuple, list, np.ndarray)) or not 1 <= len(value) <= 4:
        raise Unsupported("invalid vector")
    return np.array([_number(v) for v in value], dtype=float)


def _condition(value):
    if value is _DISPLAY:
        raise Unsupported("display result used as condition")
    return bool(value)


def _pixel(point):
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise Unsupported("invalid pixel")
    return tuple(_number(v) for v in point)


def _measurement_assignment(stmt):
    if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
        return None
    value = stmt.value
    if isinstance(value, ast.IfExp) and isinstance(value.test, ast.Constant) and value.test.value is False:
        value = value.orelse
    if (isinstance(value, ast.Call) and ast.unparse(value.func) == "robot.measure"
            and not value.keywords and len(value.args) == 1):
        return stmt.targets[0].id, value.args[0]


def _printed_center(statements, output, env):
    """Recognize measure -> array(center) -> computed grasp -> print, with no motion in between."""
    if len(statements) < 4 or not (assignment := _measurement_assignment(statements[0])):
        return None
    name, arg = assignment
    if not isinstance(arg, ast.Name) or arg.id != name or not isinstance(env.get(name), dict):
        return None
    if not env[name].get("found") or name not in env[name]["label"].split():
        return None
    center, grasp, display = statements[1:4]
    if not all(isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
               for s in (center, grasp)):
        return None
    bc, point = center.targets[0].id, grasp.targets[0].id
    if (len({name, bc, point}) != 3 or ast.unparse(center.value) != f"np.array({name}.center)" or _calls(grasp)
            or not any(isinstance(n, ast.Name) and n.id == bc for n in ast.walk(grasp.value))
            or ast.unparse(display) != f"print('{name} center', {bc}, 'grasp', {point})"):
        return None
    matches = re.findall(r"^" + re.escape(name) + r" center \[([-.\d]+) +([-.\d]+) +([-.\d]+)\] grasp "
                         + _POINT + r"$", output, re.M)
    if len(matches) != 1:
        return None
    values = tuple(_number(float(v)) for v in matches[0])
    return name, values[:3], values[3:]


class Decisions:
    """Keep variables across cells, but never carry observation queues across cells."""

    def __init__(self, motion, observe):
        self.motion = motion
        self.observe = observe
        self.env = {}
        self.pending = {}
        self.recoveries = []

    def run(self, turn, *, recover_missing=False):
        code = turn["code"]
        if not 0 < len(code) <= 16384:
            raise Unsupported("cell length")
        output = turn["output"] or ""
        tree = ast.parse(code)
        if "Traceback (cell lines)" in output:
            tree.body = _executable_prefix(tree, output)
            self.recoveries.append("source_exception_prefix")
        calls = set(_calls(tree))
        if (turn["output"] is None and calls & {"robot.goto", "robot.arc", "robot.gripper", "robot.wait"}
                and calls & {"robot.to_world", "robot.measure", "robot.find"}):
            # Ignore only terminal display calls. Keep loop assignments if later code uses them.
            kept = []
            for i, stmt in enumerate(tree.body):
                later = {n.id for tail in tree.body[i+1:] for n in ast.walk(tail) if isinstance(n, ast.Name)}
                if _display_only(stmt) and not any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                                                   and n.id in later for n in ast.walk(stmt)):
                    self.recoveries.append("terminal_display")
                    continue
                if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                        and _calls(stmt) in (["robot.measure"], ["robot.find"])
                        and all(_display_only(tail) or not any(isinstance(n, ast.Name) and n.id == stmt.targets[0].id
                                                              for n in ast.walk(tail))
                                for tail in tree.body[i+1:])):
                    self.recoveries.append("terminal_unused_measurement")
                    continue
                kept.append(stmt)
            tree.body = kept
        self.things = deque(measurements(output))
        self._consumed = []
        self.spots = deque(_SPOT.finditer(output))
        self.masks = {}
        for mask, camera, label in _MASK.findall(output):
            self.masks.setdefault((camera, label), []).append(dict(mask=mask, label=label))
        self.empty_find = output.count("[] (nothing found")
        self.budget = 2048
        find_count = sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                         and n.func.attr == "find" for n in ast.walk(tree))
        if self.empty_find and find_count != len(self.masks) + self.empty_find:
            raise Unsupported("ambiguous empty Mask output")
        body = tree.body
        if recover_missing and not self.things and (printed := _printed_center(body, output, self.env)):
            name, center, expected = printed
            # Partial data must not create an observation, ID, size or pose.
            self.env.pop(name)
            self._assign(body[1].targets[0], _vector(center))
            self._block(body[2:4])
            point = self.env[body[2].targets[0].id]
            if len(_vector(point)) != 3 or not np.allclose(point, expected, rtol=0, atol=1e-7):
                raise Unsupported("printed grasp mismatch")
            self.recoveries.append("printed_center_and_grasp")
            body = body[4:]
        for stmt in body:
            if recover_missing and not self.things and (assignment := _measurement_assignment(stmt)):
                var, arg = assignment
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and output:
                    if var in self.pending or var in ("robot", "np", "math"):
                        raise Unsupported("ambiguous missing measurement")
                    # Drop stale coordinates. Only a fresh, unambiguous
                    # measure(name) can consume the pending label.
                    self.env.pop(var, None)
                    self.pending[var] = arg.value
                    self.recoveries.append("label_for_remeasurement")
                    continue
            self._block([stmt])
        if self.things or self.spots:
            raise Unsupported("unmatched observation output")

    def _assign(self, target, value):
        if isinstance(target, ast.Name) and target.id not in ("robot", "np", "math"):
            if target.id in self.pending:
                raise Unsupported("unresolved measurement")
            self.env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (tuple, list, np.ndarray)):
            for item, part in zip(target.elts, value, strict=True):
                self._assign(item, part)
        else:
            raise Unsupported("assignment target")

    def _block(self, statements, *, in_loop=False):
        for stmt in statements:
            if isinstance(stmt, ast.Assign):
                value = self._read(stmt.value)
                for target in stmt.targets:
                    self._assign(target, value)
            elif isinstance(stmt, ast.Expr):
                self._read(stmt.value)
            elif isinstance(stmt, ast.If):
                if self._block(stmt.body if _condition(self._read(stmt.test)) else stmt.orelse,
                               in_loop=in_loop):
                    return True
            elif isinstance(stmt, ast.Break) and in_loop:
                return True
            elif isinstance(stmt, ast.For) and not stmt.orelse:
                seq = self._read(stmt.iter)
                if not isinstance(seq, (list, tuple)) or len(seq) > 32:
                    raise Unsupported("loop bounds")
                for item in seq:
                    self._assign(stmt.target, item)
                    if self._block(stmt.body, in_loop=True):
                        break
            else:
                raise Unsupported(type(stmt).__name__)
        return False

    def _comprehension(self, node):
        if len(node.generators) != 1:
            raise Unsupported("comprehension bounds")
        gen = node.generators[0]
        seq = self._read(gen.iter)
        if gen.ifs or gen.is_async or not isinstance(seq, (tuple, list, np.ndarray)) or len(seq) > 32:
            raise Unsupported("comprehension bounds")
        before = self.env.copy()
        items = []
        try:
            for item in seq:
                self._assign(gen.target, item)
                items.append(self._read(node.elt))
        finally:
            self.env = before
        return tuple(items)

    def _read(self, node):
        self.budget -= 1
        if self.budget < 0:
            raise Unsupported("cell operation budget")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (str, type(None))):
                return node.value
            return _number(node.value)
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise Unsupported(f"unknown variable {node.id}")
            return self.env[node.id]
        if isinstance(node, (ast.Tuple, ast.List)):
            items = []
            for el in node.elts:
                if isinstance(el, ast.Starred):
                    seq = self._read(el.value)
                    if not isinstance(seq, (tuple, list, np.ndarray)):
                        raise Unsupported("starred value")
                    items.extend(seq)
                else:
                    items.append(self._read(el))
                if len(items) > 64:
                    raise Unsupported("sequence length")
            return tuple(items)
        if isinstance(node, ast.ListComp):
            return self._comprehension(node)
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Attribute) and ast.unparse(node.value) == "np.r_":
                parts = self._read(node.slice)
                return _vector([x for p in parts for x in (p if isinstance(p, np.ndarray) else [p])])
            obj = self._read(node.value)
            if isinstance(obj, _UnprintedMasks):
                index = self._read(node.slice)
                if type(index) is not int or not 0 <= index < 32:
                    raise Unsupported("invalid Mask index")
                return dict(label=obj.label, query_index=index)
            if not isinstance(obj, (tuple, list, np.ndarray)):
                raise Unsupported("subscript")
            index = node.slice
            if isinstance(index, ast.Slice):
                return obj[slice(*(self._read(x) if x else None for x in (index.lower, index.upper, index.step)))]
            return obj[self._read(index)]
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "robot" and node.attr == "task":
                return _DISPLAY
            obj = self._read(node.value)
            if isinstance(obj, dict) and node.attr in obj:
                return obj[node.attr]
            if node.attr == "masks" and isinstance(obj, dict) and "id" in obj:
                return (_DISPLAY,)  # outlines for look() only
            raise Unsupported(f"unknown field {node.attr}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_number(self._read(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Lt):
            return _number(self._read(node.left)) < _number(self._read(node.comparators[0]))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
            return _pixel(self._read(node.left)) == _pixel(self._read(node.comparators[0]))
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            left, right = self._read(node.left), self._read(node.right)
            if isinstance(node.op, ast.Add) and isinstance(left, tuple) and isinstance(right, tuple):
                if len(left) + len(right) > 64:
                    raise Unsupported("sequence length")
                return left + right
            op = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}[type(node.op)]
            if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
                def operand(v):
                    return _vector(v) if isinstance(v, (list, tuple, np.ndarray)) else _number(v)
                return _vector(op(operand(left), operand(right)))
            return _number(op(_number(left), _number(right)))
        if isinstance(node, ast.IfExp):
            return self._read(node.body if _condition(self._read(node.test)) else node.orelse)
        if isinstance(node, ast.BoolOp):
            for sub in node.values:
                value = self._read(sub)
                if _condition(value) == isinstance(node.op, ast.Or):
                    break
            return value
        if isinstance(node, ast.Call):
            return self._call(node)
        raise Unsupported(type(node).__name__)

    def _call(self, node):
        fn = node.func
        if ast.unparse(fn) == "np.linalg.norm" and len(node.args) == 1 and not node.keywords:
            return float(np.linalg.norm(_vector(self._read(node.args[0]))))
        if ast.unparse(node) == "help(robot.to_world)":
            return _DISPLAY
        # Preserve the original printed-Thing selector. No source lambda is
        # evaluated, and the numeric min/max path below never accepts a key.
        if (ast.unparse(fn) == "min" and len(node.args) == 1 and len(node.keywords) == 1
                and node.keywords[0].arg == "key" and ast.unparse(node.keywords[0].value) == "lambda t: t.top"):
            things = self._read(node.args[0])
            if (not isinstance(things, (tuple, list)) or not things
                    or not all(isinstance(t, dict) and "top" in t for t in things)):
                raise Unsupported("expected measured Things")
            return min(things, key=lambda t: _number(t["top"]))
        if isinstance(fn, ast.Name):
            name = fn.id
        elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            name = fn.value.id + "." + fn.attr
        else:
            raise Unsupported("indirect call")
        if name in _NUMERIC or name in _REDUCE or name == "range":
            if node.keywords:
                raise Unsupported("numeric keyword")
            if name in _REDUCE and len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp):
                gen = node.args[0]
                if any(call not in _NUMERIC and call != "range" for call in _calls(gen)):
                    raise Unsupported("non-numeric generator")
                args = [self._comprehension(gen)]
            else:
                args = [self._read(arg) for arg in node.args]
            try:
                if name == "range":
                    if not 1 <= len(args) <= 3 or any(type(x) is not int for x in args):
                        raise Unsupported("range arguments")
                    seq = range(*args)
                    if len(seq) > 32:
                        raise Unsupported("loop bounds")
                    return tuple(seq)
                if name in _REDUCE:
                    if len(args) == 1 and isinstance(args[0], (list, tuple, np.ndarray)):
                        args = args[0]
                    elif name == "sum" or len(args) < 2:
                        raise Unsupported("numeric sequence")
                    return _number(_REDUCE[name](_number(x) for x in args))
                return _number(_NUMERIC[name](*(_number(x) for x in args)))
            except Unsupported:
                raise
            except (TypeError, ValueError, OverflowError) as exc:
                raise Unsupported(f"invalid {name} arguments") from exc
        if (name == "robot.measure" and len(node.args) == 1 and not node.keywords
                and isinstance(node.args[0], ast.Name) and node.args[0].id in self.pending):
            label = self.pending.pop(node.args[0].id)
            if sum(t["label"] == label for t in self.things) != 1:
                raise Unsupported("ambiguous remeasurement")
            args = [label]
        else:
            args = [self._read(arg) for arg in node.args]
        kw = {arg.arg: self._read(arg.value) for arg in node.keywords}
        if None in kw or len(kw) != len(node.keywords):
            raise Unsupported("invalid keyword")
        if name == "print":
            # A print of a previously measured object is not a fresh measurement.
            for arg, value in zip(node.args, args):
                if (isinstance(arg, ast.Name) and isinstance(value, dict) and "found" in value
                        and self.things and value == self.things[0]
                        and not any(t is value for t in self._consumed)):
                    self.things.popleft()
                    self.recoveries.append("reprinted_thing")
            return None
        if name in ("np.array", "float", "len", "tuple", "list") and len(args) == 1 and not kw:
            return {"np.array": _vector, "float": lambda x: float(_number(x)), "len": len,
                    "tuple": tuple, "list": list}[name](args[0])
        if not name.startswith("robot."):
            raise Unsupported(name)
        op = fn.attr
        if op in _MOTION:
            return self.motion(op, args, kw)
        if op == "find":
            camera = args[0] if args else kw.get("cam")
            label = args[1] if len(args) > 1 else kw.get("label")
            if "at" in kw:
                label = f"at {_pixel(kw['at'])}"
            elif "points" in kw:
                labels = kw.get("labels", [1]*len(kw["points"]))
                label = f"{labels.count(1)}+/{labels.count(0)}- points"
                if "box" in kw:
                    box = kw["box"]
                    label += f" + box {_pixel(box[:2])}-{_pixel(box[2:])}"
            masks = self.masks.pop((camera, label), None)
            if masks:
                return tuple(masks)
            if self.empty_find:
                self.empty_find -= 1
                return ()
            if label and any(t["label"] == label for t in self.things):
                self.recoveries.append("printed_thing_for_mask")
                return _UnprintedMasks(label)
            raise Unsupported("missing Mask output")
        if op == "measure":
            if not self.things:
                raise Unsupported("missing Thing output")
            thing = self.things.popleft()
            self._consumed.append(thing)
            target = args[0] if args else kw.get("target")
            if isinstance(target, tuple) and len(target) == 2 and isinstance(target[0], str):
                target = f"at {_pixel(target[1])}"
            if isinstance(target, tuple) and target and all(isinstance(m, dict) for m in target):
                target = target[0]
            if isinstance(target, dict) and "id" in target and target["id"] != thing["id"]:
                raise Unsupported("Thing ID mismatch")
            label = target.get("label") if isinstance(target, dict) else target
            if label != thing["label"]:
                raise Unsupported("Thing label mismatch")
            if thing["found"]:
                self.observe(thing)
            return thing
        if op == "to_world":
            if not self.spots:
                raise Unsupported("missing Spot output")
            spot = self.spots.popleft()
            if len(args) < 2 or args[0] != spot[4] or _pixel(args[1]) != (int(spot[5]), int(spot[6])):
                raise Unsupported("Spot camera or pixel mismatch")
            return dict(xyz=tuple(_number(float(v)) for v in spot.groups()[:3]))
        if op in ("look", "to_pixel", "camera"):
            return _DISPLAY
        raise Unsupported(name)
