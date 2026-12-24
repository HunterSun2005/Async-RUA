"""Additive Action-Line IR. Only RefSpec and wire arguments use millimetres."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Literal

from .types import ActionCommand, CommandTier, SceneObject, now_ns

RefKind = Literal["anchor", "offset", "geom", "pixel", "absolute", "here"]
SegState = Literal["proposed", "bound", "committed", "active", "done", "failed", "purged"]
FlushLevelV3 = Literal["L0_REPLAN", "L1_SOFT_HOLD", "L2_COMPLIANT_ABORT", "L3_HARD_ESTOP"]
ObjectStatusV3 = Literal["tracked", "occluded", "stale", "held", "settling"]
VisionTier = Literal["S0", "S1", "S2"]
XYZ = tuple[float, float, float]
Quat = tuple[float, float, float, float]


@dataclass(slots=True, frozen=True)
class RefSpec:
    kind: RefKind
    obj_id: str | None = None
    anchor: str = "center"
    offset_mm: XYZ = (0, 0, 0)
    frame: Literal["base", "obj", "feature", "tool"] = "base"
    geom_id: str | None = None
    mid: tuple[RefSpec, RefSpec] | None = None
    cam: str | None = None
    u: int | None = None
    v: int | None = None
    frame_seq: int | None = None
    xyz_mm: XYZ | None = None


@dataclass(slots=True, frozen=True)
class BoundTarget:
    xyz_m: XYZ
    yaw_rad: float | None = None
    quat_xyzw: Quat | None = None
    registry_version: int = 0
    id_conf: float = 1.0
    bound_ns: int = field(default_factory=now_ns)
    frozen: bool = False
    target_id: str | None = None
    geometry_age_ms: float = 0.0
    obj_compensated: bool = False
    raw_xyz_m: XYZ | None = None


@dataclass(slots=True)
class Predicate:
    kind: Literal["at_goal", "holding", "not_holding", "width_in", "obj_on", "still", "aligned"]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CommitConditions:
    required_epoch: int
    parent_seg_id: str | None = None
    required_parent_outcome: str | None = None
    require_holding: bool | None = None
    required_target_id: str | None = None
    min_id_conf: float = 0.45
    max_target_shift_m: float = 0.05
    max_geometry_age_ms: float = 500.0


@dataclass(slots=True, kw_only=True)
class SceneObjectV3(SceneObject):
    short_id: str
    top_z: float | None = None
    rim_z: float | None = None
    grasp_yaw: float | None = None
    grasp_yaw_conf: float = 0.0
    grasp_width: float | None = None
    obb_size_xy: tuple[float, float] | None = None
    obb_yaw_rad: float | None = None
    contour_xy: tuple[tuple[float, float], ...] | None = None
    points_xyz: tuple[XYZ, ...] | None = None
    anchors: dict[str, XYZ] = field(default_factory=dict)
    relations: list[str] = field(default_factory=list)
    vel_xyz: XYZ = (0, 0, 0)
    id_conf: float = 1.0
    version: int = 0
    status: ObjectStatusV3 = "tracked"

    @classmethod
    def from_v1(cls, obj: SceneObject, *, short_id: str) -> SceneObjectV3:
        base = {f.name: getattr(obj, f.name) for f in fields(SceneObject)}
        x, y, z = obj.pos_xyz
        top = z + obj.bbox_xyz[2] / 2
        return cls(**base, short_id=short_id, top_z=top, id_conf=obj.conf,
                   anchors={"center": obj.pos_xyz, "top": (x, y, top)})


@dataclass(slots=True)
class PlanSegment:
    seg_id: str
    plan_id: str
    epoch_id: int
    idx: int
    name: str
    tier: CommandTier
    ref: RefSpec | None = None
    args: dict[str, Any] = field(default_factory=dict)
    pre: list[Predicate] = field(default_factory=list)
    post: list[Predicate] = field(default_factory=list)
    conditions: CommitConditions | None = None
    est_ms_p50: float = 900.0
    est_ms_p90: float = 1200.0
    state: SegState = "proposed"
    binding: BoundTarget | None = None
    conditioned_on: str | None = None
    origin: str = "policy"
    proposed_ns: int = field(default_factory=now_ns)
    bound_ns: int = 0
    committed_ns: int = 0
    started_ns: int = 0
    settled_ns: int = 0
    progress: float = 0.0

    def __post_init__(self) -> None:
        if self.conditions is None:
            self.conditions = CommitConditions(self.epoch_id, self.conditioned_on)

    @property
    def requirements(self) -> CommitConditions:
        """Return the epoch-specific conditions initialized at proposal."""
        if self.conditions is None:
            raise ValueError("missing commit conditions")
        return self.conditions

    def to_action_command(self) -> ActionCommand:
        """Lower v1-compatible primitives. Extension names require a local handler."""
        names = {"keep": "keep_going", "approach": "approach_object", "move": "move_to",
                 "carry": "transport_to", "place": "place_on", "insert": "compliant_insert"}
        name = names.get(self.name, self.name)
        wire = self.args
        args: dict[str, Any] = {}
        if not self.binding and (self.name in ("approach", "move", "carry", "place", "insert")
                                 or self.ref and self.name != "probe"):
            raise ValueError("cannot dispatch an unbound reference")
        if self.binding:
            args["target_xyz"] = list(self.binding.xyz_m)
            if self.binding.yaw_rad is not None:
                args["yaw_rad"] = self.binding.yaw_rad
            if self.binding.quat_xyzw is not None:
                args["quat_xyzw"] = list(self.binding.quat_xyzw)
        if self.name == "approach":
            args["z_offset_m"] = wire.get("dz", 80) / 1000
        elif self.name == "lift":
            args["delta_z"] = wire.get("dz", 120) / 1000
        elif self.name == "carry":
            args["target_xyz"][2] += wire.get("dz", 100) / 1000
            if "clear" in wire:
                args["clearance_z"] = wire["clear"] / 1000
        elif self.name in ("grasp", "release"):
            args["width_m"] = wire.get("w", 0 if self.name == "grasp" else 80) / 1000
        elif self.name == "place":
            args.update(z_offset_m=wire.get("dz", 10) / 1000, release=bool(wire.get("release", 1)))
        elif self.name == "insert":
            depth_m = wire["depth"] / 1000
            args["target_xyz"][2] -= depth_m
            args["depth_m"] = depth_m
            args["force_limit_n"] = min(150.0, max(1.0, float(wire.get("f", 6))))
        elif self.name == "wait":
            args["duration_s"] = wire["ms"] / 1000
        elif self.name == "done":
            args["summary"] = str(wire.get("status", ""))
        elif self.name == "push_pull":
            args["delta_xyz"] = [x / 1000 for x in wire["dxyz"]]
            args["force_limit_n"] = min(40., float(wire.get("f", 18)))
        elif self.name in ("look", "probe", "arc", "py"):
            args.update(wire)
        return ActionCommand(self.seg_id, self.epoch_id, self.tier, name, args,
                             blend_radius_m=0.025 if self.tier == "T1_BLENDABLE" else 0.0,
                             stop_on_force_n=min(8.0, args.get("force_limit_n", 8.0)))
