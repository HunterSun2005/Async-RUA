"""Mine executed RPCs, validate Action-Line turns and optionally replay through the P1 engine.

An RPC has name and named args in SI units. A snapshot's rpc_index is the
number of completed RPCs. Resolve only against the latest snapshot available
at that point, never the scene after a grasp or release.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

from async_rua.contracts.mocks import MockRobotHAL
from async_rua.contracts.types import CommandResult
from async_rua.flush_guard.epoch_guard_v3 import EpochFlushGuardV3
from async_rua.scheduler.action_line_parser import parse_action_line, parse_action_lines
from async_rua.scheduler.streaming_engine import LateBinder, StreamingEngineV3
from async_rua.tools import dataset_output, estimate_tokens, read_jsonl, scene_objects, write_row
from async_rua.tools.import_official import SOURCE


@dataclass
class TranspiledEpisode:
    trace: dict
    lines: list[str] = field(default_factory=list)
    snapshot_indices: list[int] = field(default_factory=list)
    token_estimates: list[int] = field(default_factory=list)
    transpile_valid: bool = False
    py_escape_rate: float = 0.
    replay_verified: bool = False
    error: str = ""

    @property
    def turns(self):
        return ["\n".join(self.lines[i:i+3]) for i in range(0, len(self.lines), 3)]

    def to_dict(self):
        return {**self.trace, **{k: v for k, v in vars(self).items() if k != "trace"},
                "turns": self.turns}


def canonical_turns(lines, snapshot_indices, rpcs):
    """Return half-open ranges. Teacher RPC turns do not constrain the live planner."""
    if len(lines) != len(snapshot_indices):
        raise ValueError("line/snapshot index mismatch")
    result = []
    start = 0
    for i, line in enumerate(lines):
        action = parse_action_line(line)
        if action.name == "py":
            raise ValueError("Python action in verified path")
        if i > start and action.tier == "T0_READONLY":
            result.append((start, i))
            start = i
        if action.tier in ("T0_READONLY", "T2_BARRIER") or i+1-start == 3:
            result.append((start, i+1))
            start = i+1
    if start < len(lines):
        result.append((start, len(lines)))
    return result


def _mm(vec):
    return "(" + ",".join(str(round(1000*x)) for x in vec) + ")"


def _nearest(point, objects):
    candidates = []
    for obj in objects:
        if obj.status in ("held", "stale"):
            continue
        for name, anchor in {"center": obj.pos_xyz, **obj.anchors}.items():
            priority = 0 if name in ("rim", "handle", "top") else 1
            candidates.append((math.dist(point, anchor), priority, obj.short_id, name, anchor, obj))
    return min(candidates, default=None)


def resolve_anchor(point, objects):
    nearest = _nearest(point, objects)
    if not nearest or nearest[0] > .040 + 1e-12:
        return "xyz" + _mm(point)
    distance, _, oid, name, anchor, _ = nearest
    ref = f"{oid}.{name}"
    if distance >= .010 - 1e-12:
        ref += "+" + _mm(x-y for x, y in zip(point, anchor))
    return ref


def _surface_ref(point, objects):
    """Keep vertical release offsets separate so carry and place stay late-bound."""
    nearest = _nearest(point, objects)
    if not nearest or nearest[0] > .040 + 1e-12:
        return "xyz" + _mm(point), 0
    _, _, oid, name, anchor, _ = nearest
    ref = f"{oid}.{name}"
    if math.dist(point[:2], anchor[:2]) >= .010 - 1e-12:
        ref += "+" + _mm((point[0]-anchor[0], point[1]-anchor[1], 0))
    return ref, round((point[2]-anchor[2])*1000)


def _mode(point, objects):
    nearest = _nearest(point, objects)
    if nearest and nearest[0] <= .040 + 1e-12:
        name = nearest[3]
        if name == "handle":
            return "handle"
        if name.startswith("rim"):
            return "rim"
    # Diagonal grasps on a large bowl can be far from all four cardinal anchors.
    # Geometry still determines the grasp mode even when the ref must be xyz().
    for obj in objects:
        if "bowl" not in obj.label.lower() or obj.status in ("held", "stale"):
            continue
        x, y, z = obj.pos_xyz
        w, d, h = obj.bbox_xyz
        rim = obj.rim_z if obj.rim_z is not None else z+h/2
        if min(w, d) > 0 and abs(point[2]-rim) <= .03:
            radius = math.hypot(2*(point[0]-x)/w, 2*(point[1]-y)/d)
            if .65 <= radius <= 1.35:
                return "rim"
    return "center"


def _arc_axis(axis):
    if isinstance(axis, str):
        if axis not in ("x", "y", "z"):
            raise ValueError("invalid arc axis")
        return axis, 1
    nonzero = [j for j, n in enumerate(axis) if n]
    if len(axis) != 3 or len(nonzero) != 1 or not all(map(math.isfinite, axis)):
        raise ValueError("unsupported arc axis")
    j, = nonzero
    return "xyz"[j], 1 if axis[j] > 0 else -1


def _arc_point(start, center, axis, degrees):
    j = "xyz".index(axis)
    a, b = (j+1) % 3, (j+2) % 3
    x, y = start[a]-center[a], start[b]-center[b]
    angle = math.radians(degrees)
    point = list(start[:3])
    point[a] = center[a] + x*math.cos(angle) - y*math.sin(angle)
    point[b] = center[b] + x*math.sin(angle) + y*math.cos(angle)
    return point


def _contact_motion(trace, i, args, snap, indices, *, allow_short_contact_noop: bool = False):
    """Use two adjacent *observations*, never an interrupted controller goal."""
    rpc = trace["rpcs"][i]
    stop = rpc.get("stop") or {}
    if (trace.get("success") is not True or trace.get("source_success") is False
            or not (trace.get("suite", "").startswith("libero") or trace.get("source") in (SOURCE, "official"))
            or rpc["name"] not in ("goto", "push", "pull", "push_pull", "arc")
            or not (stop.get("blocked") or stop.get("stalled") or rpc.get("status") in ("blocked", "stalled"))
            or any(stop.get(k) for k in ("jammed", "stretched", "at_limit"))
            or args.get("grip_change") or snap + 1 >= len(indices)
            or not (indices[snap] <= i < indices[snap+1] <= i + 1)):
        return None
    if indices[snap] < i:
        motion_names = {"goto", "push", "pull", "push_pull", "arc", "gripper"}
        if any(trace["rpcs"][j].get("name") in motion_names for j in range(indices[snap], i)):
            return None
    before, after = trace["snapshots"][snap:snap+2]
    holding = before.get("holding")
    if (type(holding) is not bool or after.get("holding") is not holding
            or rpc.get("holding", holding) is not holding
            or (holding and before.get("pinched_body") is not None and after.get("pinched_body") is not None
                and before["pinched_body"] != after["pinched_body"])):
        return None
    start, end = (s.get("eef_pose", [])[:3] for s in (before, after))
    if len(start) != 3 or len(end) != 3 or not all(map(math.isfinite, (*start, *end))):
        return None
    delta = [y-x for x, y in zip(start, end)]
    if math.dist(start, end) < .005 - 1e-12:
        if not allow_short_contact_noop:
            return None
        return "noop", dict(xyz=end), dict(index=i, kind="contact_stop_noop", start_xyz=start,
                                end_xyz=end, delta_xyz=delta, action="noop")
    adjustment = dict(index=i, kind="contact_stop", start_xyz=start, end_xyz=end, delta_xyz=delta)
    if "center" in args and (rpc["name"] == "arc" or "deg" in args or "angle" in args):
        axis, _ = _arc_axis(args.get("axis", "z"))
        center = args["center"]
        j = "xyz".index(axis)
        a, b = (j+1) % 3, (j+2) % 3
        x, y = start[a]-center[a], start[b]-center[b]
        u, v = end[a]-center[a], end[b]-center[b]
        deg = math.degrees(math.atan2(x*v-y*u, x*u+y*v))
        if min(math.hypot(x, y), math.hypot(u, v)) >= .005 and abs(deg) > 1e-6:
            adjustment.update(action="arc", center=center, axis=axis, deg=deg)
            return "arc", dict(center=center, axis=axis, deg=deg, xyz=end), adjustment
    adjustment.update(action="push_pull")
    return "push_pull", dict(delta_xyz=delta, xyz=end), adjustment


def _push_line(args):
    mm = ",".join(_fmt_compact_number(x*1000, 3) for x in args["delta_xyz"])
    return f"push_pull(here,dxyz=({mm}))"


def _motions(trace, *, indexed=False, adjustments=None, allow_short_contact_noop: bool = False):
    """Normalize relative motion using the TCP immediately before the RPC."""
    snapshots = trace["snapshots"]
    indices = [s.get("rpc_index", j) for j, s in enumerate(snapshots)]
    if not indices or indices[0] != 0 or indices != sorted(indices):
        raise ValueError("missing or unordered launch snapshot")
    snap = 0
    tcp = snapshots[0].get("eef_pose", [])[:3]
    measured = None
    for i, rpc in enumerate(trace["rpcs"]):
        while snap+1 < len(snapshots) and indices[snap+1] <= i:
            snap += 1
            tcp = snapshots[snap].get("eef_pose", tcp)[:3]
        name = rpc["name"]
        args = dict(rpc.get("args", {}))
        args.update(rpc.get("kwargs", {}))
        if args.get("dry_run") or rpc.get("status") in ("not_executed", "rejected"):
            continue
        status = rpc.get("status", "completed")
        if status in ("interrupted", "blocked", "stalled"):
            contact = _contact_motion(trace, i, args, snap, indices,
                                      allow_short_contact_noop=allow_short_contact_noop)
            if contact:
                name, args, correction = contact
                tcp = args["xyz"]
                if adjustments is not None:
                    adjustments.append(correction)
                if name == "noop":
                    status = "ok"
                    continue
                status = "ok"
        if status not in ("completed", "noop", "ok"):
            raise ValueError(f"unsettled RPC {i}")
        if name == "measure":
            measured = snap
            continue
        if name in ("find", "look", "to_world", "to_pixel", "state", "pose", "things",
                    "camera", "task", "image", "depth"):
            continue
        if name == "goto":
            if "target_xyz" in args:
                args["xyz"] = args["target_xyz"]
            if "xyz" not in args:
                args["xyz"] = [x+d for x, d in zip(tcp, args["by"], strict=True)]
            tcp = args["xyz"]
            if len(tcp) != 3 or not all(map(math.isfinite, tcp)):
                raise ValueError("invalid xyz")
        if name == "gripper":
            value = args.get("opening", args.get("action"))
            if isinstance(value, (float, int)) and 0 <= value <= 1:
                name = "close" if value < .5 else "open"
            elif value in ("close", "closed", "open"):
                name = "open" if value == "open" else "close"
            else:
                raise ValueError("invalid gripper opening")
        motion = name, args, snap, measured, rpc.get("holding")
        yield (i, *motion) if indexed else motion
        measured = None


def _waypoint(args):
    """Keep a single controller target, including sub-mm relative moves and the tool rotation."""
    # Contacts can diverge after rounding a relative target to six decimal
    # places in mm. Use the round-trip representation for fractional values.
    mm = (float(x) * 1000 for x in args["xyz"])
    point = ",".join(str(int(v)) if v.is_integer() else repr(v) for v in mm)
    return f"move(xyz({point}),{_orientation(args)})"


def _orientation(args):
    if args["pitch"] == 90 and args["roll"] == 0:
        orientation = f'yaw={round(args["yaw"]*10)}'
    else:
        from scipy.spatial.transform import Rotation

        angles = [args["yaw"], args["pitch"], args["roll"]]
        quat = Rotation.from_euler("ZYX", angles, degrees=True).as_quat()
        orientation = "q=(" + ",".join(f"{x:.9f}" for x in quat) + ")"
    return orientation


def _ast_number(node: ast.expr) -> float | int:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return sign * node.value
    raise ValueError("expected numeric literal")


def _fmt_compact_number(value: float | int, decimals: int = 1) -> str:
    if type(value) is int:
        return str(value)
    rounded = round(float(value), decimals)
    if abs(rounded) < 0.5 * 10 ** (-decimals):
        rounded = 0.0
    if float(rounded).is_integer():
        return str(int(rounded))
    text = f"{rounded:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def compact_action_line(line: str, *, xyz_decimals: int = 1, quat_decimals: int = 4) -> str:
    """Round long float literals in SFT Action-Lines (0.1 mm coords, 4-dp unit quats)."""
    clean = line.strip(" \t\r")
    parsed = parse_action_line(clean)
    call = ast.parse(clean, mode="eval").body
    if not isinstance(call, ast.Call) or not any(
        isinstance(n, ast.Constant) and type(n.value) is float for n in ast.walk(call)
    ):
        return clean
    if parsed.name == "py":
        return clean

    spans: dict[tuple[int, int], str] = {}

    def put(node: ast.expr, text: str) -> None:
        assert node.col_offset is not None and node.end_col_offset is not None
        spans[(node.col_offset, node.end_col_offset)] = text

    q_node: ast.expr | None = None
    if parsed.name == "move":
        for kw in call.keywords:
            if kw.arg == "q":
                q_node = kw.value
                break
        if q_node is None and len(call.args) >= 4:
            q_node = call.args[3]
        if isinstance(q_node, ast.Tuple) and len(q_node.elts) == 4:
            vals = [float(_ast_number(e)) for e in q_node.elts]
            norm = math.hypot(*vals)
            unit = [v / norm for v in vals]
            for elt, v in zip(q_node.elts, unit):
                put(elt, _fmt_compact_number(v, quat_decimals))

    for node in ast.walk(call):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "xyz":
            for arg in node.args:
                val = _ast_number(arg)
                if type(val) is float:
                    put(arg, _fmt_compact_number(val, xyz_decimals))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            rhs = node.right
            if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.MatMult):
                rhs = rhs.left
            if isinstance(rhs, ast.Tuple):
                for elt in rhs.elts:
                    val = _ast_number(elt)
                    if type(val) is float:
                        put(elt, _fmt_compact_number(val, xyz_decimals))

    for arg_node in [*call.args, *(kw.value for kw in call.keywords)]:
        if arg_node is q_node:
            continue
        if isinstance(arg_node, ast.Tuple):
            for elt in arg_node.elts:
                try:
                    val = _ast_number(elt)
                except ValueError:
                    continue
                if type(val) is float:
                    put(elt, _fmt_compact_number(val, xyz_decimals))
        else:
            try:
                val = _ast_number(arg_node)
            except ValueError:
                continue
            if type(val) is float:
                put(arg_node, _fmt_compact_number(val, min(2, xyz_decimals + 1)))

    if not spans:
        return clean
    out = clean
    last_start = len(out) + 1
    for (start, end), text in sorted(spans.items(), key=lambda item: item[0][0], reverse=True):
        if end > last_start:
            raise ValueError(f"overlapping float spans in {clean!r}")
        out = out[:start] + text + out[end:]
        last_start = start
    parse_action_line(out)
    return out


def _mine(episode, *, preserve_waypoints=False, allow_short_contact_noop=False):
    trace = episode.trace
    snapshots = trace["snapshots"]
    corrections = []
    motions = list(_motions(trace, adjustments=corrections,
                            allow_short_contact_noop=allow_short_contact_noop))
    if corrections:
        previous = [a for a in trace.get("adjustments", [])
                    if a["kind"] not in ("contact_stop", "contact_stop_noop")]
        episode.trace = dict(trace, adjustments=previous + corrections)
    holding = snapshots[0].get("holding", False)

    def emit(line, index):
        parse_action_lines(line)
        episode.lines.append(line)
        episode.snapshot_indices.append(index)

    def probe(point, measured, index):
        if measured is not None:
            nearest = _nearest(point, scene_objects(snapshots[measured]))
            if nearest and nearest[0] > .015 + 1e-12:
                emit(f"probe({nearest[2]}.{nearest[3]})", index)

    i = 0
    while i < len(motions):
        name, args, snap, measured, outcome = motions[i]
        objects = scene_objects(snapshots[snap])
        if preserve_waypoints and name == "goto":
            emit(_waypoint(args), snap)
            if outcome is not None:
                holding = outcome
            i += 1
            continue
        point = args.get("xyz")
        yaw = f',yaw={round(args["yaw"]*10)}' if "yaw" in args else ""
        if name == "goto" and i+2 < len(motions) and motions[i+1][0] == "goto":
            _, down, down_snap, measure2, _ = motions[i+1]
            grip, grip_args, _, _, result = motions[i+2]
            target = down["xyz"]
            dz = point[2] - target[2]
            pick = not holding and grip == "close" and .02-1e-12 <= dz <= .20+1e-12
            place = holding and grip == "open" and dz > 0
            if (pick or place) and math.dist(point[:2], target[:2]) < .03 - 1e-12:
                probe(target, measure2 if measure2 is not None else measured, snap)
                # The first action cannot depend on a track first observed
                # during descent. Resolve each reference at its own launch.
                scene = scene_objects(snapshots[down_snap])
                if pick:
                    if "yaw" in down:
                        yaw = f',yaw={round(down["yaw"]*10)}'
                    emit(f"approach({resolve_anchor(target, objects)},dz={round(dz*1000)}{yaw})", snap)
                    ref = resolve_anchor(target, scene)
                    width = round(grip_args.get("width_m", 0)*1000)
                    width_arg = f",w={width}" if width else ""
                    emit(f'grasp({ref},mode="{_mode(target, scene)}"{width_arg})', down_snap)
                else:
                    carry_ref, offset = _surface_ref(target, objects)
                    emit(f"carry({carry_ref},dz={round(dz*1000)+offset})", snap)
                    ref, release = _surface_ref(target, scene)
                    emit(f"place({ref},dz={release})", down_snap)
                holding = pick if result is None else result
                i += 3
                continue
        if name == "goto":
            delta = args.get("by", (0, 0, 0))
            if holding and delta[2] > 0 and delta[0] == delta[1] == 0:
                emit(f"lift(dz={round(delta[2]*1000)})", snap)
            else:
                probe(point, measured, snap)
                emit(f"move({resolve_anchor(point, objects)}{yaw})", snap)
        elif name == "push_pull":
            emit(_push_line(args), snap)
        elif name == "arc":
            axis = args.get("axis", "z")
            degrees = float(args.get("deg", args.get("angle")))
            if not isinstance(axis, str):
                nonzero = [j for j, n in enumerate(axis) if n]
                if len(nonzero) != 1:
                    code = f'robot.arc({args["center"]},{degrees},axis={axis})'
                    emit(f"py({code!r})", snap)
                    i += 1
                    continue
                j = nonzero[0]
                degrees *= 1 if axis[j] > 0 else -1
                axis = "xyz"[j]
            suffix = "" if axis == "z" else f',axis="{axis}"'
            emit(f'arc({resolve_anchor(args["center"], objects)},deg={degrees:g}{suffix})', snap)
        elif name in ("open", "close"):
            holding = name == "close"
            width = round(1000 * args.get("width_m", 0 if holding else .08))
            emit(f"grasp(here,w={width})" if holding else f"release(w={width})", snap)
        elif name == "wait":
            emit(f'wait({args["ms"]})', snap)
        else:
            # Only literal expressions that pass the production py() safety parser survive.
            emit(f'py({args["code"]!r})', snap)
        if outcome is not None:
            holding = outcome
        i += 1


def transpile_episode(trace, *, verify_replay=False, preserve_waypoints=False,
                      allow_short_contact_noop=False) -> TranspiledEpisode:
    episode = TranspiledEpisode(trace)
    try:
        _mine(episode, preserve_waypoints=preserve_waypoints,
              allow_short_contact_noop=allow_short_contact_noop)
        for turn in episode.turns:
            parse_action_lines(turn)
            episode.token_estimates.append(estimate_tokens(turn))
        episode.transpile_valid = bool(episode.lines)
        episode.py_escape_rate = sum(s.startswith("py(") for s in episode.lines) / max(1, len(episode.lines))
        if verify_replay and episode.transpile_valid:
            episode.replay_verified = replay_episode(episode)
            if not episode.replay_verified:
                episode.error = "engine replay rejected the trajectory"
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        episode.error = str(exc)
    return episode


class _ReplayHAL(MockRobotHAL):
    """Synchronous kinematic mock. No Python payload is ever executed."""
    def get_state(self):
        return replace(super().get_state(), is_holding_object=self.gripper_width < .079)

    def send_motion(self, cmd):
        before = list(self.eef_pose[:3])
        super().send_motion(cmd)
        if cmd.name in ("approach_object", "place_on"):
            self.eef_pose[2] += cmd.args["z_offset_m"]
        if cmd.name == "place_on" and cmd.args["release"]:
            self.gripper_width = .08
        if cmd.name == "lift":
            self.eef_pose[2] += cmd.args["delta_z"]
        if cmd.name == "arc":
            self.eef_pose[:3] = _arc_point(before, self.eef_pose, cmd.args.get("axis", "z"), cmd.args["deg"])
        if cmd.name == "push_pull":
            self.eef_pose[:3] = [x+d for x, d in zip(before, cmd.args["delta_xyz"])]
        return CommandResult(cmd.cmd_id, cmd.epoch_id, "completed")


def replay_episode(episode):
    """Verify binding, dispatch, epoch and postconditions. This is not a physics success score."""
    snapshots = episode.trace["snapshots"]
    hal = _ReplayHAL()
    hal.eef_pose[:3] = snapshots[0].get("eef_pose", hal.eef_pose)[:3]
    if snapshots[0].get("holding"):
        hal.gripper_width = .02
    guard = (EpochFlushGuardV3.for_libero(hal) if episode.trace.get("suite", "").startswith("libero")
             else EpochFlushGuardV3(hal))
    engine = StreamingEngineV3(hal, guard=guard, binder=LateBinder(),
                               handlers={name: lambda seg, cmd: hal.send_motion(cmd)
                                         for name in ("probe", "arc", "push_pull", "py")})
    segments = []
    # The kinematic mock cannot sense a missed grasp or mid-flight drop.
    # Cross-check *all* observed states, including motions compressed into idioms.
    holding = hal.get_state().is_holding_object
    for name, _, _, _, observed in _motions(episode.trace):
        if name in ("open", "close"):
            holding = name == "close"
        if observed is not None and observed != holding:
            return False
    for i, line in enumerate(episode.lines):
        # Rebase offline timestamps to the replay clock. Recorded age_ms still applies.
        snap = snapshots[episode.snapshot_indices[i]]
        engine.binder.registry = [replace(o, last_seen_ns=0) for o in scene_objects(snap)]
        if i % 3 == 0:
            turn = engine.begin_turn()
        proposed = engine.feed(turn, line + "\n", complete=i % 3 == 2 or i+1 == len(episode.lines))
        segments.extend(proposed)
        if len(proposed) != 1 or engine.guard.flush_count or not guard.check_workspace_bounds(hal.eef_pose)[0]:
            return False
    engine.finish_episode()
    return (len(segments) == len(episode.lines) > 0 and all(s.state == "done" for s in segments)
            and not engine.metrics.stale_commands and not engine.queue)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--verify-replay", action="store_true")
    args = p.parse_args(argv)
    if Path(args.input).resolve() == Path(args.output).resolve():
        p.error("input and output must be distinct")
    total = kept = 0
    with dataset_output(args.output) as out:
        for trace in read_jsonl(args.input):
            total += 1
            ep = transpile_episode(trace, verify_replay=args.verify_replay)
            if ep.transpile_valid and (not args.verify_replay or ep.replay_verified):
                write_row(out, ep.to_dict())
                kept += 1
    print(json.dumps(dict(total=total, kept=kept)))


if __name__ == "__main__":
    main()
