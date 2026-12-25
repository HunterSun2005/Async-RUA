"""Append-only chat messages for the 896-token GDN align cache."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from async_rua.contracts.types import FlushEvent
from async_rua.contracts.types_v3 import PlanSegment, SceneObjectV3, VisionTier, XYZ
from async_rua.flush_guard.epoch_guard_v3 import format_aggregated_flush
from async_rua.perception_daemon.spatial_graph import LIBERO_FRAME, SpatialFrame

RowState = tuple[XYZ, str, bool]

PROTOCOL = """Output 1-3 Action-Line calls, one per line. Optional first line replan().
No prose, assignments, control flow or imports. Lengths in mm, yaw integers in
tenths of a degree, floating yaw in degrees. References: o1.rim, o1.top,
o1.rim+(0,-15,70)@obj (base/obj/feature/tool), g7, mid(o3,o4),
px(wrist,184,126,f=19), here.
Never guess raw xyz() coordinates; ground targets with oX.rim/top/center (or offsets), mid(oX,oY), px(agentview|wrist,u,v,f=seq), here, or probe(q="label")/probe(px(...)).
T0 keep() look("agent"|"wrist") probe(ref,q="label") wait(ms) done("ok")
T1 approach(ref,dz=80,yaw=0,servo=1) move(ref,off=(0,0,0),yaw=0) lift(dz=120)
carry(ref,dz=100,clear=150) arc(ref,deg=45,axis="z")
T2 grasp(ref,mode="rim"|"center"|"handle",w=0) place(ref,dz=10,release=1)
insert(ref,depth=20,f=6) push_pull(ref,dxyz=(0,0,0),f=18) release(w=80) py("code")
Never set epochs, command IDs, tiers, speed, blend or safety limits.
Trust tracked objects in the live 3D scene table and act immediately; do NOT start
with replan(), look() or probe() unless the target object is missing or occluded.
T2 needs settlement. Predictions are conditional. Only settled outcomes count.
On !FLUSH discard invalid plans. Change strategy on try=2/2. Stop on L3.
Finish with done("ok") once the goal is visibly reached and never repeat relative lifts.
If grasp settles failed with holding=0 and width<10, call release(w=80) before re-approaching.
Disambiguate same-label objects with spatial relations and roles.
Prefer place(ref,dz) over move followed by release.
Example pick:
approach(o1.rim,dz=80)
grasp(o1.rim,mode="rim")
lift(dz=120)
Example place:
carry(o3.top,dz=100)
place(o3.top,dz=10)"""

PROTOCOL_V27 = PROTOCOL.replace(
    "px(wrist,184,126,f=19)", "px(agentview|wrist,u,v,f=seq)"
).replace(
    "Never guess raw xyz() coordinates;",
    "Camera-relative rim anchors are rim_front, rim_back, rim_left, rim_right, and rim_nearest. "
    "Rows may include compact sz=WxDxH dimensions in mm. LIBERO viewer axes are +y=right and -x=away. "
    "When present, agentview carries visual o1..oN ID-pill badges. Never guess raw xyz() coordinates;"
)


@dataclass(frozen=True, slots=True)
class _Block:
    section: str
    data: bytes
    tokens: int


def _block(section: str, role: str, text: str, tier: VisionTier = "S0",
           images: Sequence[bytes | str] = ()) -> _Block:
    if tier not in ("S0", "S1", "S2") or len(images) > {"S0": 0, "S1": 1, "S2": 2}[tier]:
        raise ValueError("invalid vision tier or image count")
    content: Any = text
    if images:
        content = [{"type": "text", "text": text}]
        for image in images:
            url = image if isinstance(image, str) else (
                "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii"))
            content.append({"type": "image_url", "image_url": {"url": url}})
    data = json.dumps({"role": role, "content": content}, ensure_ascii=False,
                      separators=(",", ":")).encode()
    tokens = 5 + math.ceil(len(text.encode()) / 3) + len(images) * (65 if tier == "S1" else 145)
    return _Block(section, data, tokens)


def _row(obj: SceneObjectV3, *, include_size: bool = False) -> str:
    xyz = ",".join(str(round(x * 1000)) for x in obj.pos_xyz)
    names = set(obj.anchors)
    if obj.rim_z is not None:
        names.add("rim")
    if obj.top_z is not None:
        names.add("top")
    size = ""
    if include_size:
        w, d, h = (round(abs(float(v)) * 1000) for v in obj.bbox_xyz)
        size = f" sz={w}x{d}x{h}"
    return (f"{obj.short_id} {obj.label} ({xyz}) {obj.status} id={obj.id_conf:.2f}{size} "
            f"{','.join(sorted(names))} {' '.join(obj.relations)}").strip()


def order_scene_objects(objects: Sequence[SceneObjectV3], *, frame: SpatialFrame = LIBERO_FRAME) -> list[SceneObjectV3]:
    """Return objects in deterministic viewer-plane radial order."""
    rx, ry = frame.right_xy
    ax, ay = frame.away_xy
    def key(obj: SceneObjectV3) -> tuple[float, float, str]:
        r = obj.pos_xyz[0] * rx + obj.pos_xyz[1] * ry
        a = obj.pos_xyz[0] * ax + obj.pos_xyz[1] * ay
        return round(r, 2), round(a, 2), obj.short_id
    return sorted(objects, key=key)


def _delta(text: str, tier: VisionTier, images: Sequence[bytes | str]) -> _Block:
    return _block("S4", "user", f"{tier} {text}", tier, images)


class AppendOnlyContextManagerV3:
    """One instance per episode. S3 and S4 are logical sections in arrival order.

    Keeping separate mutable message lists and concatenating them on demand
    would insert each settlement in front of previously emitted S4 bytes.
    """

    def __init__(self, task_instruction: str, objects: Sequence[SceneObjectV3] = (),
                 images: Sequence[bytes | str] = (), *, fold_threshold_tokens: int = 6000,
                 min_id_conf: float = 0.45, prompt_profile: str = "v26"):
        if prompt_profile not in ("v26", "v27"):
            raise ValueError("prompt_profile must be v26 or v27")
        self._lock = threading.RLock()
        self.fold_threshold_tokens = fold_threshold_tokens
        self.min_id_conf = min_id_conf
        self.prompt_profile = prompt_profile
        self._positions = {o.short_id: self._row_state(o) for o in objects}
        table_objects = order_scene_objects(objects) if prompt_profile == "v27" else objects
        protocol = PROTOCOL_V27 if prompt_profile == "v27" else PROTOCOL
        table = "\n".join(_row(o, include_size=prompt_profile == "v27") for o in table_objects)
        self._blocks = [_block("S1", "system", protocol),
                        _block("S2", "user", f"Task {task_instruction}\nS2 scene mm\n{table}", "S2", images)]
        self._settled: set[str] = set()

    def _row_state(self, obj: SceneObjectV3) -> RowState:
        return tuple(obj.pos_xyz), obj.status, obj.id_conf >= self.min_id_conf

    def prefix_bytes(self, section: str | None = None) -> bytes:
        with self._lock:
            return b"".join(b.data + b"\n" for b in self._blocks if not section or b.section == section)

    def get_static_prefix_hash(self) -> str:
        return hashlib.sha256(self.prefix_bytes("S1")).hexdigest()

    def build_messages(self) -> list[dict[str, Any]]:
        # Deserialization also isolates nested image dictionaries from clients.
        with self._lock:
            return [json.loads(b.data) for b in self._blocks]

    def build_speculative_messages(self, delta_text: str, vision_tier: VisionTier = "S0",
                                   images: Sequence[bytes | str] = ()) -> list[dict[str, Any]]:
        return self.build_messages() + [json.loads(_delta(delta_text, vision_tier, images).data)]

    def append_turn(self, delta_text: str, reply: str, vision_tier: VisionTier = "S0",
                    images: Sequence[bytes | str] = (), *,
                    positions: Mapping[str, RowState] | None = None) -> None:
        with self._lock:
            self._blocks.extend((_delta(delta_text, vision_tier, images), _block("S4", "assistant", reply)))
            if positions:
                self._positions.update(positions)

    def prepare_delta(self, objects: Iterable[SceneObjectV3], queue: Iterable[PlanSegment],
                      h_ms: float, predict_next_on: str = "-", *,
                      predicted_tcp: Sequence[float] | None = None,
                      refresh: Sequence[str] = ()) -> tuple[str, dict[str, RowState]]:
        """Preview row changes without advancing the baseline until the turn is committed."""
        queue = tuple(queue)
        flight = next((seg for seg in queue if seg.state == "active"), None)
        if flight and predict_next_on == "-":
            predict_next_on = "GRASP_HOLDING" if flight.name == "grasp" else "AT_GOAL"
        active = ",".join(f"{s.seg_id}:{s.name}@{s.progress:.0%}" for s in queue)
        lines = [f"queue=[{active}] H_ms={round(h_ms)} predict_next_on={predict_next_on}"]
        positions = {}
        with self._lock:
            for obj in objects:
                old = self._positions.get(obj.short_id)
                current = self._row_state(obj)
                if (obj.short_id in refresh or old is None or old[1:] != current[1:]
                        or math.dist(old[0], current[0]) > 0.01 + 1e-12):
                    lines.append(_row(obj, include_size=self.prompt_profile == "v27"))
                    positions[obj.short_id] = current
        if flight:
            lines.append(f"[IN_FLIGHT] {flight.seg_id}:{flight.name} progress={flight.progress:.0%}")
            end = f"[PREDICTED_END] in={round(h_ms)}ms predict_on={predict_next_on}"
            if predicted_tcp is not None:
                end += " tcp=(" + ",".join(str(round(x*1000)) for x in predicted_tcp[:3]) + ")"
            lines.append(end)
        return "\n".join(lines), positions

    def state_delta(self, objects: Iterable[SceneObjectV3], queue: Iterable[PlanSegment],
                    h_ms: float, predict_next_on: str = "-", *, commit: bool = False) -> str:
        with self._lock:
            text, positions = self.prepare_delta(objects, queue, h_ms, predict_next_on)
            if commit:
                self._positions.update(positions)
            return text

    def record_settled(self, seg: PlanSegment) -> None:
        with self._lock:
            if seg.state not in ("done", "failed") or seg.seg_id in self._settled:
                raise ValueError("expected a new settled segment")
            self._settled.add(seg.seg_id)
            self._blocks.append(_block("S3", "user", f"{seg.seg_id} {seg.name} {seg.state}"))

    def record_flush(self, event: FlushEvent, purged_seg_ids: Iterable[str] = (),
                     changed_objs: Iterable[str] = (), retry_count: int = 1, retry_budget: int = 2) -> None:
        line = format_aggregated_flush(event, purged_seg_ids, changed_objs, retry_count, retry_budget)
        with self._lock:
            self._blocks.append(_block("S3", "user", line))

    def get_rcr_lines(self) -> list[str]:
        with self._lock:
            return [json.loads(b.data)["content"] for b in self._blocks if b.section == "S3"]

    @property
    def estimated_tokens(self) -> int:
        with self._lock:
            return sum(b.tokens for b in self._blocks)

    def fold_at_milestone(self, summary: str) -> bool:
        """Replace dynamic history with a caller-supplied settled milestone snapshot."""
        with self._lock:
            if self.estimated_tokens <= self.fold_threshold_tokens:
                return False
            if not summary.strip():
                raise ValueError("milestone summary required")
            self._blocks = self._blocks[:2] + [_block("S3", "user", "Milestone " + summary)]
            return True
