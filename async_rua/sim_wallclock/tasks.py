"""Representative tabletop manipulation benchmark tasks for Async-RUA v1.0.

All objects rest on a neutral light-gray tabletop at ``z = 0.0`` within the
reachable workspace ``x in [0.28, 0.62]``, ``y in [-0.26, 0.26]``. Every
movable object and target zone uses a high-contrast, visually distinct RGBA
color suitable for real rendered RGB-D color + depth segmentation.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any

import numpy as np

from async_rua.contracts import TaskSpec

WORKSPACE_X_BOUNDS: tuple[float, float] = (0.28, 0.62)
WORKSPACE_Y_BOUNDS: tuple[float, float] = (-0.26, 0.26)
TABLE_Z: float = 0.0
TABLE_RGBA: list[float] = [0.78, 0.78, 0.80, 1.0]


def _box_obj(
    name: str,
    kind: str,
    size_xyz: list[float],
    pos: list[float],
    rgba: list[float],
    *,
    mass: float = 0.12,
) -> dict[str, Any]:
    static = kind != "movable"
    return {
        "name": name,
        "label": name,
        "kind": kind,
        "shape": "box",
        "size_xyz": [float(v) for v in size_xyz],
        "half_extents": [float(v) * 0.5 for v in size_xyz],
        "pos": [float(v) for v in pos],
        "rgba": [float(v) for v in rgba],
        "mass": 0.0 if static else float(mass),
        "static": static,
    }


def _cyl_obj(
    name: str,
    kind: str,
    radius: float,
    half_height: float,
    pos: list[float],
    rgba: list[float],
    *,
    mass: float = 0.15,
) -> dict[str, Any]:
    static = kind != "movable"
    return {
        "name": name,
        "label": name,
        "kind": kind,
        "shape": "cylinder",
        "radius": float(radius),
        "half_height": float(half_height),
        "size_xyz": [float(2.0 * radius), float(2.0 * radius), float(2.0 * half_height)],
        "pos": [float(v) for v in pos],
        "rgba": [float(v) for v in rgba],
        "mass": 0.0 if static else float(mass),
        "friction": [1.2, 0.02, 0.01],
        "linear_damping": 0.05,
        "angular_damping": 0.015,
        "static": static,
    }


def _canonical_task_specs() -> list[TaskSpec]:
    """Return the 5 canonical tabletop manipulation TaskSpecs (seed=0 layout)."""
    return [
        TaskSpec(
            task_id="pick_red_cube_to_blue_zone",
            instruction="Pick up the red_cube and place it onto the blue_zone.",
            objects=[
                _box_obj(
                    name="red_cube",
                    kind="movable",
                    size_xyz=[0.048, 0.048, 0.048],
                    pos=[0.44, -0.13, 0.024],
                    rgba=[0.90, 0.12, 0.12, 1.0],
                ),
                _box_obj(
                    name="blue_zone",
                    kind="zone",
                    size_xyz=[0.12, 0.12, 0.006],
                    pos=[0.46, 0.13, 0.003],
                    rgba=[0.12, 0.25, 0.92, 1.0],
                ),
            ],
            goal={
                "type": "in_zone",
                "object": "red_cube",
                "zone": "blue_zone",
                "xy_tol": 0.065,
                "min_z": 0.015,
                "max_z": 0.068,
                "require_released": True,
            },
            timeout_s=30.0,
            seed=0,
        ),
        TaskSpec(
            task_id="pick_green_cylinder_to_tray",
            instruction="Pick up the green_cylinder and place it onto the yellow_tray.",
            objects=[
                _cyl_obj(
                    name="green_cylinder",
                    kind="movable",
                    radius=0.024,
                    half_height=0.028,
                    pos=[0.42, -0.14, 0.028],
                    rgba=[0.12, 0.85, 0.18, 1.0],
                    mass=0.15,
                ),
                _box_obj(
                    name="yellow_tray",
                    kind="zone",
                    size_xyz=[0.13, 0.13, 0.008],
                    pos=[0.48, 0.14, 0.004],
                    rgba=[0.95, 0.82, 0.10, 1.0],
                ),
            ],
            goal={
                "type": "in_zone",
                "object": "green_cylinder",
                "zone": "yellow_tray",
                "xy_tol": 0.070,
                "min_z": 0.018,
                "max_z": 0.078,
                "require_released": True,
            },
            timeout_s=30.0,
            seed=0,
        ),
        TaskSpec(
            task_id="stack_red_on_blue",
            instruction="Pick up the red_cube and stack it squarely on top of the blue_cube.",
            objects=[
                _box_obj(
                    name="red_cube",
                    kind="movable",
                    size_xyz=[0.048, 0.048, 0.048],
                    pos=[0.43, -0.12, 0.024],
                    rgba=[0.90, 0.12, 0.12, 1.0],
                ),
                _box_obj(
                    name="blue_cube",
                    kind="movable",
                    size_xyz=[0.048, 0.048, 0.048],
                    pos=[0.47, 0.10, 0.024],
                    rgba=[0.12, 0.25, 0.92, 1.0],
                ),
            ],
            goal={
                "type": "stacked_on",
                "top_object": "red_cube",
                "bottom_object": "blue_cube",
                "xy_tol": 0.040,
                "min_dz": 0.036,
                "max_dz": 0.062,
                "require_released": True,
            },
            timeout_s=35.0,
            seed=0,
        ),
        TaskSpec(
            task_id="sort_two_blocks",
            instruction=(
                "Sort both blocks: place the red_cube onto the red_zone "
                "and place the green_cube onto the green_zone."
            ),
            objects=[
                _box_obj(
                    name="red_cube",
                    kind="movable",
                    size_xyz=[0.048, 0.048, 0.048],
                    pos=[0.38, -0.14, 0.024],
                    rgba=[0.90, 0.12, 0.12, 1.0],
                ),
                _box_obj(
                    name="green_cube",
                    kind="movable",
                    size_xyz=[0.048, 0.048, 0.048],
                    pos=[0.38, 0.14, 0.024],
                    rgba=[0.12, 0.85, 0.18, 1.0],
                ),
                _box_obj(
                    name="red_zone",
                    kind="zone",
                    size_xyz=[0.11, 0.11, 0.006],
                    pos=[0.53, 0.13, 0.003],
                    rgba=[0.85, 0.15, 0.65, 1.0],
                ),
                _box_obj(
                    name="green_zone",
                    kind="zone",
                    size_xyz=[0.11, 0.11, 0.006],
                    pos=[0.53, -0.13, 0.003],
                    rgba=[0.10, 0.78, 0.78, 1.0],
                ),
            ],
            goal={
                "type": "all_of",
                "subgoals": [
                    {
                        "type": "in_zone",
                        "object": "red_cube",
                        "zone": "red_zone",
                        "xy_tol": 0.062,
                        "min_z": 0.015,
                        "max_z": 0.068,
                        "require_released": True,
                    },
                    {
                        "type": "in_zone",
                        "object": "green_cube",
                        "zone": "green_zone",
                        "xy_tol": 0.062,
                        "min_z": 0.015,
                        "max_z": 0.068,
                        "require_released": True,
                    },
                ],
            },
            timeout_s=45.0,
            seed=0,
        ),
        TaskSpec(
            task_id="pick_and_avoid_obstacle",
            instruction=(
                "Pick up the orange_block, lift it safely over the central gray divider wall, "
                "and place it onto the purple_pad."
            ),
            objects=[
                _box_obj(
                    name="orange_block",
                    kind="movable",
                    size_xyz=[0.048, 0.048, 0.048],
                    pos=[0.33, -0.02, 0.024],
                    rgba=[0.96, 0.48, 0.08, 1.0],
                ),
                _box_obj(
                    name="divider",
                    kind="obstacle",
                    size_xyz=[0.03, 0.24, 0.11],
                    pos=[0.45, 0.0, 0.055],
                    rgba=[0.35, 0.35, 0.38, 1.0],
                ),
                _box_obj(
                    name="purple_pad",
                    kind="zone",
                    size_xyz=[0.12, 0.12, 0.006],
                    pos=[0.555, 0.02, 0.003],
                    rgba=[0.62, 0.20, 0.88, 1.0],
                ),
            ],
            goal={
                "type": "in_zone",
                "object": "orange_block",
                "zone": "purple_pad",
                "xy_tol": 0.065,
                "min_z": 0.015,
                "max_z": 0.068,
                "require_released": True,
            },
            timeout_s=35.0,
            seed=0,
        ),
    ]


def _apply_seed_jitter(spec: TaskSpec, seed: int) -> TaskSpec:
    """Apply small deterministic XY jitter to movable objects when seed != 0."""
    out = copy.deepcopy(spec)
    out.seed = int(seed)
    if seed == 0:
        return out

    digest = hashlib.sha256(f"async_rua:{spec.task_id}:{seed}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    jitter = 0.018
    for obj in out.objects:
        if obj.get("kind") != "movable":
            continue
        sx, sy, _ = obj["size_xyz"]
        # Keep strictly inside workspace bounds and clear of central divider if present.
        x0, y0, z0 = obj["pos"]
        dx = float(rng.uniform(-jitter, jitter))
        dy = float(rng.uniform(-jitter, jitter))
        nx = float(np.clip(x0 + dx, WORKSPACE_X_BOUNDS[0] + sx * 0.6, WORKSPACE_X_BOUNDS[1] - sx * 0.6))
        ny = float(np.clip(y0 + dy, WORKSPACE_Y_BOUNDS[0] + sy * 0.6, WORKSPACE_Y_BOUNDS[1] - sy * 0.6))
        if spec.task_id == "pick_and_avoid_obstacle":
            # Keep orange_block cleanly on the -x side of the divider wall (x <= 0.37)
            nx = min(nx, 0.365)
        obj["pos"] = [round(nx, 4), round(ny, 4), float(z0)]
    return out


def get_benchmark_tasks(seed: int = 0) -> list[TaskSpec]:
    """Return all 5 benchmark manipulation tasks (fresh copies)."""
    return [_apply_seed_jitter(spec, seed) for spec in _canonical_task_specs()]


def get_task_by_id(task_id: str, seed: int = 0) -> TaskSpec:
    """Look up a single benchmark TaskSpec by its ``task_id``."""
    for spec in _canonical_task_specs():
        if spec.task_id == task_id:
            return _apply_seed_jitter(spec, seed)
    valid = ", ".join(s.task_id for s in _canonical_task_specs())
    raise KeyError(f"Unknown task_id {task_id!r}. Valid task IDs: {valid}")
