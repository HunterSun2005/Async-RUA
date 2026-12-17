"""Persistent 10-30 Hz 3D Perception Daemon for Async-RUA v1.0 (Milestone 1).

Exports:
- `PerceptionDaemon`, `PerceptionConfig`
- `ObjectRegistry`
- `Detection2D`, `MaskSegmenter`, `ColorDepthSegmenter`, `Sam3Segmenter`
- `ViewDetection3D`, `FusedObservation3D`, `back_project_pixels`, `back_project_mask`,
  `back_project_depth_image`, `project_world_points`, `estimate_3d_box_and_centroid`,
  `fuse_multiview_detections`
- v1.5: `FastMaskTracker3D` (pure-CPU fast tracker), `build_held_object_mask`,
  `disambiguate_scene_objects`, `labels_compatible`
"""

from .daemon import PerceptionConfig, PerceptionDaemon, SegmenterBackend
from .fast_tracker import FastMaskTracker3D
from .frame_buffer import (
    DropOldestFrameBuffer,
    encode_rgb_jpeg,
    inspect_frame_blackout,
    is_frame_blacked_out,
)
from .geometry_3d import (
    FAR_M,
    HIGH_Q,
    LOW_Q,
    MIN_PIXELS,
    NEAR_M,
    OUTLIER_M,
    OUTLIER_MADS,
    SAME_M,
    SAME_SHARE,
    FusedObservation3D,
    ViewDetection3D,
    back_project_depth_image,
    back_project_mask,
    back_project_pixels,
    back_project_world_z,
    build_held_object_mask,
    estimate_3d_box_and_centroid,
    estimate_surrounding_ring_z,
    fuse_multiview_detections,
    labels_compatible,
    project_world_points,
    valid_depth_mask,
)
from .object_registry import ObjectRegistry, disambiguate_scene_objects
from .segmenters import (
    DEFAULT_BENCHMARK_LABELS,
    DEFAULT_SAM3_TIMEOUT_S,
    DEFAULT_SAM3_URL,
    ON_ROBOT,
    ROBOT_SCORE,
    ColorDepthSegmenter,
    Detection2D,
    MaskSegmenter,
    Sam3Segmenter,
    extract_query_labels_from_instruction,
    sam3_image_id,
)

__all__ = [
    "ColorDepthSegmenter",
    "DEFAULT_BENCHMARK_LABELS",
    "DEFAULT_SAM3_TIMEOUT_S",
    "DEFAULT_SAM3_URL",
    "Detection2D",
    "DropOldestFrameBuffer",
    "FAR_M",
    "FastMaskTracker3D",
    "FusedObservation3D",
    "HIGH_Q",
    "LOW_Q",
    "MIN_PIXELS",
    "MaskSegmenter",
    "NEAR_M",
    "ON_ROBOT",
    "OUTLIER_M",
    "OUTLIER_MADS",
    "ObjectRegistry",
    "PerceptionConfig",
    "PerceptionDaemon",
    "ROBOT_SCORE",
    "SAME_M",
    "SAME_SHARE",
    "Sam3Segmenter",
    "SegmenterBackend",
    "ViewDetection3D",
    "back_project_depth_image",
    "back_project_mask",
    "back_project_pixels",
    "back_project_world_z",
    "build_held_object_mask",
    "disambiguate_scene_objects",
    "encode_rgb_jpeg",
    "estimate_3d_box_and_centroid",
    "estimate_surrounding_ring_z",
    "extract_query_labels_from_instruction",
    "fuse_multiview_detections",
    "inspect_frame_blackout",
    "is_frame_blacked_out",
    "labels_compatible",
    "project_world_points",
    "sam3_image_id",
    "valid_depth_mask",
]
