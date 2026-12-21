"""Real-time wall-clock simulation HAL, benchmark tasks, and LIBERO bridge."""

from importlib import import_module

from .multi_arm_view import MultiArmView, SwitchingArmView
from .tasks import (
    TABLE_RGBA,
    TABLE_Z,
    WORKSPACE_X_BOUNDS,
    WORKSPACE_Y_BOUNDS,
    get_benchmark_tasks,
    get_task_by_id,
)

# Views and mocks work without simulator or rendering libraries.
_BACKENDS = {
    "fr3_workcell_adapter": ("Fr3WorkcellWallClockHAL",),
    "libero_adapter": (
        "LIBERO_CONTROL_DT",
        "LIBERO_CONTROL_HZ",
        "LiberoRuaHarnessAdapter",
        "depth_view_to_rgbd_frame",
        "libero_camera_dict_to_calibration",
    ),
    "mujoco_hal": (
        "AGENTVIEW_SPEC",
        "DEFAULT_CRUISE_SPEED_MPS",
        "DEFAULT_HOME_XYZ",
        "PHYSICS_DT",
        "PHYSICS_HZ",
        "WRIST_SPEC",
        "MuJoCoWallClockHAL",
    ),
}


def __getattr__(name: str):
    for module, exports in _BACKENDS.items():
        if name in exports:
            value = getattr(import_module(f".{module}", __name__), name)
            globals()[name] = value
            return value
    raise AttributeError(name)


__all__ = [
    *(name for exports in _BACKENDS.values() for name in exports),
    "MultiArmView",
    "SwitchingArmView",
    "TABLE_RGBA",
    "TABLE_Z",
    "WORKSPACE_X_BOUNDS",
    "WORKSPACE_Y_BOUNDS",
    "get_benchmark_tasks",
    "get_task_by_id",
]
