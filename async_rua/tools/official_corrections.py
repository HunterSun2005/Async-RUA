"""Extract observed failures and next-action targets, independently replayed in LIBERO."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from async_rua.tools import dataset_output, read_jsonl, scene_objects, write_row
from async_rua.tools.augment_async import _Pack, _verified
from async_rua.tools.import_official import SOURCE, V27_SFT_DATASET
from async_rua.tools.official_cells import Unsupported
from async_rua.tools.official_recovery import simple_stop
from async_rua.tools.replay_official import NoRetry, _execute_line, _pose, _reset, bind_line
from async_rua.tools.train_qlora_v3 import validate_pack
from async_rua.tools.transpile_trace import _waypoint


def correction_pair(raw, i):
    """Do not skip a second failure, a change in grip, or an unrepresentable speed."""
    before, after, corrected = raw["snapshots"][i:i+3]
    failed, nxt = raw["rpcs"][i:i+2]
    if (not simple_stop(failed, before, after) or nxt["status"] != "completed"
            or nxt["turn"] <= failed["turn"] or nxt["holding"] is None
            or corrected["holding"] != nxt["holding"]
            or before["step"] != failed["start_step"] or after["step"] != failed["end_step"]
            or after["step"] != nxt["start_step"] or corrected["step"] != nxt["end_step"]
            or corrected["step"] <= after["step"]):
        raise Unsupported("no observed next-turn correction")
    first = _waypoint(failed["args"])
    args = nxt["args"]
    if (nxt["name"] == "goto" and args["speed"] is None and args["grip"] is None
            and nxt["holding"] == after["holding"]):
        second = _waypoint(args)
    elif (nxt["name"] == "gripper" and after["holding"] is True and nxt["holding"] is False
          and .5 <= args["opening"] <= 1 and math.isclose(args["width_m"], args["opening"]*.08)):
        mm = args["width_m"]*1000
        if not math.isclose(mm, round(mm)):
            raise Unsupported("fractional release width")
        second = f"release(w={round(mm)})"
    else:
        raise Unsupported("unsupported correction")
    if first == second:
        raise Unsupported("unchanged target")
    return first, second


def _native(host, rpc):
    a = rpc["args"]
    if rpc["name"] == "goto":
        result = host.dispatch("goto", (a["xyz"],), {k: a[k] for k in ("pitch", "yaw", "roll", "grip", "speed")})
        if not result.ok:
            raise Unsupported("additional motion failure")
    elif rpc["name"] == "gripper":
        host.dispatch("gripper", (a["opening"],), {})
    elif rpc["name"] == "wait" and a["ms"] % 50 == 0:
        host.dispatch("wait", (a["ms"]//50,), {})
    else:
        raise Unsupported("unsupported source RPC")


def verify_pair(server, raw, i, lines):
    """Run native prefix, failed Action-Line, corrective Action-Line, then native suffix on one reset."""
    from rua_harness.kernel.host import Stop

    host, digest = _reset(server, raw)
    if digest != raw["init_state_sha256"]:
        raise ValueError("initial state changed")
    sim = server.sim
    for j, rpc in enumerate(raw["rpcs"]):
        before, after = raw["snapshots"][j:j+2]
        events = []
        host.log = events.append
        try:
            if j in (i, i+1):
                cmd = bind_line(sim, lines[j-i], before, host.holding, j)
                _execute_line(host, cmd)
                if j == i:
                    raise Unsupported("failure did not recur")
            else:
                if rpc["status"] != "completed":
                    raise Unsupported("multiple failures")
                _native(host, rpc)
        except NoRetry:
            if j != i:
                raise
            event, = [e for e in events if e["kind"] == "goto"]
            for key in ("blocked", "stalled", "jammed", "stretched", "at_limit"):
                if bool(event["result"].get(key)) != rpc["stop"][key]:
                    raise Unsupported("different stop reason") from None
        except Stop:
            if j == i or j != len(raw["rpcs"])-1 or not sim.success:
                raise Unsupported("unexpected termination") from None
        actual = _pose(sim)
        expected = after["eef_pose"]
        if (sim.steps != after["step"] or host.holding != after["holding"]
                or abs(sim.finger_width()-after["gripper_width"]) > .001
                or math.dist(actual[:3], expected[:3]) > .001
                or abs(sum(a*b for a, b in zip(actual[3:], expected[3:]))) < .99999):
            raise Unsupported(f"state mismatch after RPC {j}")
    if not sim.success:
        raise Unsupported("original continuation missed goal")


def recovery_pack(raw, i, lines, *, som_mode="off", prompt_profile="v26"):
    before, after = raw["snapshots"][i:i+2]
    stop = raw["rpcs"][i]["stop"]
    reason = "+".join(k for k in ("blocked", "stalled") if stop[k])
    pack = _Pack(raw, scene_objects(raw["snapshots"][0]),
                 som_mode=som_mode, prompt_profile=prompt_profile)
    failed = pack.turn([lines[0]], before, tier="S2", defer=True)
    pack.settle([failed], failed=True)
    pack.turn([lines[1]], after, tier="S2", note=f"[SETTLED] move failed reason={reason}")
    row = pack.result("observed_recovery", i)
    if prompt_profile == "v27":
        row["dataset"] = V27_SFT_DATASET
    row.update(recovery_verified=True, source_rpc_indices=[i, i+1],
               source_steps=[s["step"] for s in raw["snapshots"][i:i+3]],
               parent_encoding="raw_rpc", frame_source=raw["frame_source"])
    for turn, outcome in zip(row["turns"], ("failed", "done"), strict=True):
        turn["outcome"] = outcome
        row["loss_mask"][turn["assistant_index"]] = int(outcome == "done")
    validate_pack(row, train=False)
    return row


def extract(root, output, *, reports=None):
    from rua_harness.benches.libero.server import Server
    from rua_harness.kernel.host import CallFailed

    audit = []
    if reports is None:
        reports = read_jsonl(root/"audit.jsonl")
    with dataset_output(output) as stream:
        for report in reports:
            if report["stage"] != "verified":
                continue
            folder = root/report["directory"]
            parent, = read_jsonl(folder/"verified.jsonl")
            if not _verified(parent) or parent["source"] != SOURCE or not report.get("physical"):
                raise ValueError("invalid verified parent")
            path = folder/"raw.jsonl"
            if report.get("repair_type") == "measurement":
                path = folder/"candidate"/"raw.jsonl"
            raw, = read_jsonl(path)
            if (not raw["source_success"] or not raw["success"] or raw.get("repair_edits")
                    or report["episode_id"] != raw["episode_id"] or report["init_state_sha256"] != raw["init_state_sha256"]
                    or any(raw[k] != parent[k] for k in ("source", "suite", "task_id", "seed", "split",
                           "episode_id", "revision", "source_sha256", "init_state_sha256"))):
                raise ValueError("mismatched raw trajectory")
            for i, rpc in enumerate(raw["rpcs"]):
                if rpc["status"] != "interrupted":
                    continue
                entry = dict(episode_id=raw["episode_id"], index=i, verified=False)
                audit.append(entry)
                server = Server()
                try:
                    lines = correction_pair(raw, i)
                    verify_pair(server, raw, i, lines)
                except (Unsupported, CallFailed, ValueError) as exc:
                    entry["reason"] = str(exc)
                    continue
                finally:
                    server.op_close()
                row = recovery_pack(raw, i, lines)
                write_row(stream, row)
                entry.update(verified=True, lines=lines, steps=row["source_steps"])
    summary = dict(pairs=len(audit), verified=sum(x["verified"] for x in audit), audit=audit)
    Path(str(output)+".stats.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(extract(args.run, args.output)))


if __name__ == "__main__":
    main()
