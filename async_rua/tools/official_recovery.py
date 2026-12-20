"""Optional LIBERO-PRO offline validation tolerances. No controller settings are changed."""
from __future__ import annotations

import copy
import math

MIN_RETAINED_WIDTH_M = .0034
MAX_STALL_M = .020
MAX_STALL_DEG = 3.


def pinched_body(sim):
    """Return an opaque ID only when both Panda pads contact the same movable body."""
    from rua_harness.benches.arm import PANDA_PADS

    model = sim.model
    pads = {model.geom(name).id: set() for name in PANDA_PADS}
    for contact in sim.data.contact:
        if contact.dist > 0:
            continue
        a, b = contact.geom1, contact.geom2
        for pad, other in ((a, b), (b, a)):
            if pad in pads:
                body = int(model.geom_bodyid[other])
                if model.body_dofnum[body] and body not in model.geom_bodyid[list(pads)]:
                    pads[pad].add(body)
    common = set.intersection(*pads.values())
    return common.pop() if len(common) == 1 else None


def retained(previous, current, width, opening, same_body):
    return (previous is True and current is False and same_body and opening == 0
            and MIN_RETAINED_WIDTH_M <= width <= .006)


def recover_trace(raw):
    """Keep source status untouched. Only changed waypoints may enter a fresh physics replay."""
    trace = copy.deepcopy(raw)
    adjustments = []
    for i, rpc in enumerate(trace["rpcs"]):
        before, after = trace["snapshots"][i:i+2]
        args = rpc["args"]
        if rpc["name"] != "goto":
            continue
        same = before["pinched_body"] is not None and before["pinched_body"] == after["pinched_body"]
        if retained(before["holding"], rpc["holding"], after["gripper_width"], after["opening"], same):
            rpc.update(host_holding=False, holding=True)
            after.update(host_holding=False, holding=True)
            adjustments.append(dict(index=i, kind="bilateral_contact", width_m=after["gripper_width"]))
        if rpc["status"] != "interrupted":
            continue
        stop = rpc["stop"]
        actual = after["eef_pose"][:3]
        distance = math.dist(actual, args["xyz"])
        if (not stop["stalled"] or any(stop[k] for k in ("blocked", "jammed", "stretched", "at_limit"))
                or not distance <= MAX_STALL_M or not stop["err_deg"] <= MAX_STALL_DEG
                or before["holding"] != after["holding"] or args.get("grip_change")
                or rpc["end_step"] <= rpc["start_step"]):
            continue
        # Use the reachable endpoint. Never dispatch the interrupted target as a successful example.
        adjustments.append(dict(index=i, kind="observed_endpoint", distance_m=distance))
        rpc.update(source_status=rpc["status"], source_args=args, status="ok",
                   args={**args, "xyz": actual})
        rpc["args"].pop("by", None)
    trace["adjustments"] = adjustments
    return trace


def simple_stop(rpc, before, after):
    """A single interrupted move with known, unchanged grip and no hard fault."""
    stop = rpc.get("stop", {})
    return (rpc["name"] == "goto" and rpc["status"] == "interrupted"
            and rpc["end_step"] > rpc["start_step"] and rpc["args"]["grip"] is None
            and rpc["args"]["speed"] is None and before["holding"] is not None
            and before["holding"] == rpc["holding"] == after["holding"]
            and (stop.get("stalled") or stop.get("blocked"))
            and not any(stop[k] for k in ("jammed", "stretched", "at_limit"))
            and stop["err_deg"] <= MAX_STALL_DEG)


def plan_repair(trace):
    """Propose an absolute waypoint plan, never mark a failed command as completed."""
    if not trace["success"] or not trace["source_success"]:
        return None
    actions, edits = [], []
    rpcs = trace["rpcs"]
    for i, rpc in enumerate(rpcs):
        name, args = rpc["name"], rpc["args"]
        before, after = trace["snapshots"][i:i+2]
        if name == "goto":
            if args["speed"] is not None:
                return None
            kw = {k: args[k] for k in ("pitch", "yaw", "roll", "grip", "speed")}
            target = list(args["xyz"])
            if rpc["status"] == "interrupted":
                if not simple_stop(rpc, before, after) or i+1 == len(rpcs):
                    return None
                nxt = rpcs[i+1]
                if nxt["status"] != "completed" or target[2] >= before["eef_pose"][2]:
                    return None
                if (nxt["name"] == "goto" and "by" not in nxt["args"] and nxt["args"]["grip"] is None
                        and any(nxt["args"][k] != kw[k] for k in ("pitch", "yaw", "roll"))):
                    edits.append(dict(index=i, kind="skip_before_reorientation"))
                    continue
                if not (before["holding"] and nxt["name"] == "gripper"
                        and nxt["args"]["opening"] >= .5 and nxt["holding"] is False):
                    return None
                actual = after["eef_pose"][:3]
                if actual[2] <= target[2]:
                    return None
                if rpc["stop"]["blocked"]:
                    # Simulation candidate only. Keep intended XY and clear the obstruction.
                    target[2] = round(actual[2] + .036, 3)
                    kind = "clearance_release"
                else:
                    target = actual
                    kind = "retarget_release"
                edits.append(dict(index=i, kind=kind, target=target))
            elif rpc["status"] != "completed":
                return None
            if args.get("grip_change"):
                if kw["grip"] != 1 or before["holding"] is None or rpc["holding"] is not False:
                    return None
                actions.append((i, "gripper", [1.], {}))
                kw["grip"] = None
                edits.append(dict(index=i, kind="open_before_move"))
            elif kw["grip"] == 0 and before["opening"] == 0:
                kw["grip"] = None
                edits.append(dict(index=i, kind="omit_redundant_close"))
            actions.append((i, name, [target], kw))
        elif name == "gripper" and rpc["status"] == "completed":
            actions.append((i, name, [args["opening"]], {}))
        elif name == "wait" and rpc["status"] == "completed" and args["ms"] % 50 == 0:
            actions.append((i, name, [args["ms"]//50], {}))
        else:
            return None
    # A higher final release can terminate the simulation on opening. Propose
    # the shorter plan explicitly, and require success on that exact last RPC.
    if (len(rpcs) >= 3 and any(e["kind"] == "clearance_release" and e["index"] == len(rpcs)-3 for e in edits)
            and rpcs[-1]["name"] == "goto" and rpcs[-1]["args"]["grip"] is None
            and rpcs[-1]["args"]["xyz"][2] > trace["snapshots"][-2]["eef_pose"][2]):
        actions.pop()
        edits.append(dict(index=len(rpcs)-1, kind="omit_final_retreat"))
    return (actions, edits) if edits else None


def run_repair(rec, source, plan):
    """Replay from reset. Never copy scene estimates or images across a changed path."""
    from async_rua.tools.official_cells import Unsupported
    from rua_harness.kernel.host import Stop

    actions, edits = plan
    if rec.trace["init_state_sha256"] != source["init_state_sha256"]:
        raise ValueError("repair initial state mismatch")
    rec.trace.update(repair_edits=edits, source_recoveries=source["source_recoveries"],
                     perception_source="local_frames_only", source_indices=[a[0] for a in actions])
    for j, (index, name, args, kw) in enumerate(actions):
        rec.turn = source["rpcs"][index]["turn"]
        if name == "goto" and source["rpcs"][index]["args"]["grip"] == 0 and kw["grip"] is None:
            if rec.host.grip_goal != 0 or rec.host.holding is not True:
                raise Unsupported("redundant close without confirmed grasp")
        try:
            rec.motion(name, args, kw)
        except Stop:
            if not rec.sim.over or j != len(actions)-1:
                raise Unsupported("repair ended early") from None
        if rec.trace["rpcs"][-1]["status"] != "completed":
            raise Unsupported("repair motion interrupted")
    rec.snapshot()
    rec.trace.update(success=bool(rec.sim.success), steps=rec.sim.steps)
    return rec.trace
