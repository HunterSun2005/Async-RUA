"""Milestone 1 tests for Async-RUA persistent 3D perception daemon.

Tests strictly exercise rendered/synthetic RGB-D pinhole images and camera calibrations
(zero simulator or ground-truth coordinate peeking):
1. Protocol conformance (`PerceptionSource`, `MaskSegmenter`).
2. Synthetic calibrated pinhole RGB-D raycasting of colored 3D boxes/zones/divider ->
   `ColorDepthSegmenter` + `geometry_3d` back-projection + multi-view fusion (< 1.5 cm error).
3. MAD depth outlier rejection and overhead top-surface bias compensation.
4. `Sam3Segmenter` exact Fast-RUA HTTP wire protocol (`/health`, `/image`, `/segment`, 404 retry).
5. `ObjectRegistry` anti-occlusion Re-ID (`tracked` -> `occluded` -> `tracked` with identical
   `obj_id`, plus `stale` transition after > 2000 ms).
6. `ObjectRegistry` sudden 5 cm displacement detection (`>= 0.04 m`) and held-object suppression.
7. `PerceptionDaemon` live 20 Hz loop against `MockRobotHAL` and a multi-camera synthetic HAL:
   `max_skew_ms <= 30.0`, noise/drop/occlusion injection, async `target_moved` callback,
   synchronous `measure_once()`, and clean thread shutdown.
"""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Optional
from unittest.mock import Mock

import httpx
import numpy as np
from PIL import Image

from async_rua.contracts import (
    CameraCalibration,
    PerceptionSource,
    RGBDFrame,
    RobotState,
    SceneObject,
    WorldSnapshot,
    now_ns,
)
from async_rua.contracts.mocks import MockEventRecorder, MockRobotHAL
from async_rua.perception_daemon import (
    ColorDepthSegmenter,
    Detection2D,
    DropOldestFrameBuffer,
    FusedObservation3D,
    MaskSegmenter,
    ObjectRegistry,
    PerceptionDaemon,
    Sam3Segmenter,
    ViewDetection3D,
    back_project_mask,
    estimate_3d_box_and_centroid,
    estimate_surrounding_ring_z,
    fuse_multiview_detections,
    is_frame_blacked_out,
    project_world_points,
    sam3_image_id,
)

# ---------------------------------------------------------------------------
# Pure-NumPy analytical pinhole RGB-D renderer (zero simulator dependency)
# ---------------------------------------------------------------------------


@dataclass
class _SyntheticBox:
    name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]  # full extents (sx, sy, sz)
    rgb: tuple[int, int, int]


def _look_at_calibration(
    name: str,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    width: int = 160,
    height: int = 120,
    fx: float = 160.0,
    fy: float = 160.0,
) -> CameraCalibration:
    """Build a Fast-RUA pinhole `CameraCalibration` (looks along -z, +y up, +x right)."""
    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    forward = tgt_v - eye_v
    forward /= np.linalg.norm(forward)
    cam_z = -forward  # camera looks along -z
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(cam_z, up_world))) > 0.99:
        up_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    cam_x = np.cross(up_world, cam_z)
    cam_x /= np.linalg.norm(cam_x)
    cam_y = np.cross(cam_z, cam_x)
    cam_y /= np.linalg.norm(cam_y)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = cam_x
    c2w[:3, 1] = cam_y
    c2w[:3, 2] = cam_z
    c2w[:3, 3] = eye_v

    return CameraCalibration(
        name=name,
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=(width - 1) / 2.0,
        cy=(height - 1) / 2.0,
        extrinsic_c2w=c2w.tolist(),
    )


def _render_rgbd_scene(
    boxes: list[_SyntheticBox],
    cal: CameraCalibration,
    *,
    table_z: float = 0.0,
    timestamp_ns: Optional[int] = None,
) -> RGBDFrame:
    """Analytical ray-plane + ray-AABB pinhole RGB-D renderer matching Fast-RUA conventions."""
    h, w = cal.height, cal.width
    ext = np.asarray(cal.extrinsic_c2w, dtype=np.float64)
    rot, origin = ext[:3, :3], ext[:3, 3]

    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    local_dir = np.stack(
        [(us - cal.cx) / cal.fx, -(vs - cal.cy) / cal.fy, -np.ones_like(us)],
        axis=-1,
    )  # (H, W, 3), optical-axis component is -1
    # Note: for a ray p(t) = origin + t * world_dir where local_dir has local_z = -1,
    # the parameter `t` IS the exact optical-axis depth along camera -z!
    world_dir = local_dir @ rot.T  # (H, W, 3)

    # Background table gray (0.78, 0.78, 0.80) -> (199, 199, 204)
    table_rgb = np.array([199, 199, 204], dtype=np.uint8)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    depth = np.full((h, w), np.inf, dtype=np.float64)

    # Intersect tabletop plane z = table_z
    dz = world_dir[:, :, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_table = (table_z - origin[2]) / dz
    hit_table = np.isfinite(t_table) & (t_table > 0.05) & (t_table < 6.0)
    depth[hit_table] = t_table[hit_table]
    rgb[hit_table] = table_rgb

    # Intersect each axis-aligned 3D box (slab method) with simple directional shading
    inv_dir = np.where(np.abs(world_dir) > 1e-12, 1.0 / np.where(np.abs(world_dir) > 1e-12, world_dir, 1.0), np.inf)
    for box in boxes:
        c = np.asarray(box.center, dtype=np.float64)
        half = 0.5 * np.asarray(box.size, dtype=np.float64)
        bmin = c - half
        bmax = c + half

        t0 = (bmin - origin) * inv_dir
        t1 = (bmax - origin) * inv_dir
        tmin = np.minimum(t0, t1)
        tmax = np.maximum(t0, t1)

        t_enter = np.max(tmin, axis=-1)
        t_exit = np.min(tmax, axis=-1)
        hit = (t_exit >= np.maximum(t_enter, 0.03)) & (t_enter < depth)
        if not np.any(hit):
            continue

        # Simple face shading: top face (+z) 100%, side faces 75% brightness
        hit_pts = origin + world_dir[hit] * t_enter[hit, None]
        is_top = np.abs(hit_pts[:, 2] - bmax[2]) < 1e-4
        shade = np.where(is_top, 1.0, 0.78)[:, None]
        col = np.clip(np.asarray(box.rgb, dtype=np.float64)[None, :] * shade, 0, 255).astype(np.uint8)
        depth[hit] = t_enter[hit]
        rgb[hit] = col

    depth_f32 = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
    return RGBDFrame(
        cam_name=cal.name,
        monotonic_ns=now_ns() if timestamp_ns is None else int(timestamp_ns),
        rgb=rgb,
        depth=depth_f32,
        rgb_jpeg=b"\xff\xd8\xff\xe0TEST_JPEG\xff\xd9",
        calibration=cal,
    )


class _SyntheticSceneHAL(MockRobotHAL):
    """Multi-camera synthetic HAL backed by our calibrated pinhole RGB-D renderer."""

    def __init__(self, boxes: list[_SyntheticBox]) -> None:
        super().__init__()
        self._scene_lock = threading.Lock()
        self.boxes = list(boxes)
        self._blackout_until_ns: dict[str, int] = {}
        self.agentview_cal = _look_at_calibration(
            "agentview", eye=(0.95, 0.0, 0.62), target=(0.45, 0.0, 0.02), width=160, height=120, fx=165.0, fy=165.0
        )
        self.wrist_cal = _look_at_calibration(
            "wrist", eye=(0.45, -0.22, 0.58), target=(0.45, 0.0, 0.02), width=160, height=120, fx=165.0, fy=165.0
        )

    def move_box(self, name: str, new_center: tuple[float, float, float]) -> None:
        with self._scene_lock:
            for b in self.boxes:
                if b.name == name:
                    b.center = new_center
                    return
        raise KeyError(name)

    def inject_camera_occlusion(self, cam_name: str, duration_ms: float) -> None:
        """Simulate HAL-level camera blackout (all-black RGB + invalid depth)."""
        until_ns = now_ns() + int(duration_ms * 1_000_000)
        with self._scene_lock:
            self._blackout_until_ns[cam_name] = until_ns

    def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
        ts = now_ns()
        with self._scene_lock:
            boxes_copy = [replace(b) for b in self.boxes]
            blackouts = dict(self._blackout_until_ns)
        out: dict[str, RGBDFrame] = {}
        for cam_name, cal in (("agentview", self.agentview_cal), ("wrist", self.wrist_cal)):
            if ts < max(blackouts.get("all", 0), blackouts.get(cam_name, 0)):
                out[cam_name] = RGBDFrame(
                    cam_name=cam_name,
                    monotonic_ns=ts,
                    rgb=np.zeros((cal.height, cal.width, 3), dtype=np.uint8),
                    depth=np.zeros((cal.height, cal.width), dtype=np.float32),
                    rgb_jpeg=b"\xff\xd8\xff\xe0BLACK_JPEG\xff\xd9",
                    calibration=cal,
                )
            else:
                out[cam_name] = _render_rgbd_scene(boxes_copy, cal, timestamp_ns=ts)
        return out


# ---------------------------------------------------------------------------
# 1. Protocol conformance tests
# ---------------------------------------------------------------------------


def test_protocol_conformance() -> None:
    hal = MockRobotHAL()
    daemon = PerceptionDaemon(hal, rate_hz=20.0)
    assert isinstance(daemon, PerceptionSource)
    assert isinstance(ColorDepthSegmenter(), MaskSegmenter)
    assert isinstance(Sam3Segmenter(), MaskSegmenter)

    # One-parameter backend swap to SAM3
    sam_daemon = PerceptionDaemon(hal, segmenter_backend="sam3", sam3_url="http://127.0.0.1:18300")
    assert isinstance(sam_daemon, PerceptionSource)
    sam_daemon.close()


# ---------------------------------------------------------------------------
# 2. Pinhole geometry, ColorDepthSegmenter, and multi-view 3D localization
# ---------------------------------------------------------------------------


def test_pinhole_projection_roundtrip_and_mad_outlier_rejection() -> None:
    cal = _look_at_calibration("agentview", eye=(0.9, -0.2, 0.6), target=(0.45, 0.05, 0.025))
    gt_pts = np.array(
        [
            [0.45, 0.05, 0.025],
            [0.40, -0.05, 0.050],
            [0.52, 0.12, 0.000],
        ],
        dtype=np.float64,
    )
    px, depths = project_world_points(gt_pts, cal)
    assert np.all(depths > 0.1)

    # Render a single cube and corrupt edge pixels with huge depth outliers
    cube = _SyntheticBox("red_cube", (0.45, 0.05, 0.025), (0.05, 0.05, 0.05), (225, 25, 25))
    frame = _render_rgbd_scene([cube], cal)
    seg = ColorDepthSegmenter()
    dets = seg.segment(frame)
    assert len(dets) == 1
    assert dets[0].label == "red_cube"

    noisy_depth = frame.depth.copy()
    ys, xs = np.nonzero(dets[0].mask)
    # Inject 5% catastrophic background depth spikes inside the mask
    noisy_depth[ys[::20], xs[::20]] = 3.5
    pts_world = back_project_mask(dets[0].mask, noisy_depth, cal)
    assert len(pts_world) > 20
    # Ensure MAD rejected all 3.5m background spikes (camera is ~0.75m away)
    assert float(np.max(np.abs(pts_world[:, 2]))) < 0.10
    pos, bbox, _ = estimate_3d_box_and_centroid(pts_world, camera_origins=[np.asarray(cal.extrinsic_c2w)[:3, 3]])
    err = float(np.linalg.norm(np.asarray(pos) - np.asarray(cube.center)))
    assert err < 0.015, f"Expected < 0.015 m error with depth spikes, got {err:.4f} m"


def test_synthetic_calibrated_rgbd_full_palette_localization_accuracy() -> None:
    """Verify full benchmark palette classification + multi-view 3D accuracy < 1.5 cm."""
    boxes = [
        _SyntheticBox("red_cube", (0.45, -0.10, 0.025), (0.05, 0.05, 0.05), (230, 25, 25)),
        _SyntheticBox("red_zone", (0.32, 0.14, 0.001), (0.09, 0.09, 0.002), (215, 30, 145)),
        _SyntheticBox("green_cube", (0.44, 0.12, 0.025), (0.05, 0.05, 0.05), (30, 205, 45)),
        _SyntheticBox("green_zone", (0.56, 0.14, 0.001), (0.09, 0.09, 0.002), (25, 195, 195)),
        _SyntheticBox("blue_cube", (0.52, -0.01, 0.025), (0.05, 0.05, 0.05), (30, 80, 235)),
        _SyntheticBox("blue_zone", (0.33, -0.14, 0.001), (0.09, 0.09, 0.002), (30, 80, 235)),
        _SyntheticBox("yellow_tray", (0.58, -0.13, 0.006), (0.10, 0.09, 0.012), (235, 220, 25)),
        _SyntheticBox("orange_block", (0.48, 0.05, 0.020), (0.05, 0.04, 0.04), (240, 115, 20)),
        _SyntheticBox("purple_pad", (0.31, 0.00, 0.001), (0.08, 0.08, 0.002), (150, 45, 215)),
        _SyntheticBox("divider", (0.40, -0.03, 0.050), (0.025, 0.10, 0.10), (85, 85, 90)),
    ]

    cam1 = _look_at_calibration("agentview", eye=(0.98, 0.0, 0.65), target=(0.45, 0.0, 0.02), width=240, height=180, fx=240.0, fy=240.0)
    cam2 = _look_at_calibration("wrist", eye=(0.45, -0.32, 0.62), target=(0.45, 0.0, 0.02), width=240, height=180, fx=240.0, fy=240.0)

    seg = ColorDepthSegmenter(table_z=0.0)
    view_dets: list[ViewDetection3D] = []
    for cal in (cam1, cam2):
        frame = _render_rgbd_scene(boxes, cal)
        cam_origin = np.asarray(cal.extrinsic_c2w, dtype=np.float64)[:3, 3]
        for det in seg.segment(frame):
            pts = back_project_mask(det.mask, frame.depth, cal)
            if len(pts) == 0:
                continue
            view_dets.append(
                ViewDetection3D(
                    cam_name=cal.name,
                    label=det.label,
                    score=det.score,
                    color_rgb=det.color_rgb,
                    points_world=pts,
                    camera_origin=cam_origin,
                    ring_z=estimate_surrounding_ring_z(det.mask, frame.depth, cal),
                    area_px=det.area,
                )
            )

    fused = fuse_multiview_detections(view_dets, table_z=0.0)
    by_label = {obs.label: obs for obs in fused}

    for box in boxes:
        assert box.name in by_label, f"Missing {box.name} in detected labels {sorted(by_label.keys())}"
        obs = by_label[box.name]
        err = float(np.linalg.norm(np.asarray(obs.pos_xyz) - np.asarray(box.center)))
        assert err < 0.015, (
            f"{box.name} localization error {err:.4f} m >= 0.015 m "
            f"(est={obs.pos_xyz}, gt={box.center})"
        )


def test_overhead_top_surface_bias_and_expected_label_disambiguation() -> None:
    """Directly overhead view sees only top surface; center z must still be accurate < 1.5 cm."""
    green_cyl = _SyntheticBox("green_cylinder", (0.45, 0.02, 0.030), (0.045, 0.045, 0.060), (30, 210, 45))
    cal = _look_at_calibration("overhead", eye=(0.45, 0.02, 0.70), target=(0.45, 0.02, 0.0), width=160, height=120, fx=200.0, fy=200.0)
    frame = _render_rgbd_scene([green_cyl], cal)

    seg = ColorDepthSegmenter(table_z=0.0)
    dets = seg.segment(frame, expected_labels=["green_cylinder", "yellow_tray"])
    assert len(dets) == 1
    assert dets[0].label == "green_cylinder"

    pts = back_project_mask(dets[0].mask, frame.depth, cal)
    ring_z = estimate_surrounding_ring_z(dets[0].mask, frame.depth, cal)
    assert ring_z is not None and abs(ring_z) < 0.005
    pos, bbox, _ = estimate_3d_box_and_centroid(
        pts,
        camera_origins=[np.asarray(cal.extrinsic_c2w)[:3, 3]],
        ring_zs=[ring_z],
        table_z=0.0,
    )
    err = float(np.linalg.norm(np.asarray(pos) - np.asarray(green_cyl.center)))
    assert err < 0.010, f"Overhead center bias error {err:.4f} m too high (est={pos}, gt={green_cyl.center})"
    assert abs(bbox[2] - 0.060) < 0.010


def test_blue_cube_on_blue_zone_3d_height_separation() -> None:
    """Verify blue_cube placed directly on blue_zone is split cleanly via RGB-D 3D height."""
    boxes = [
        _SyntheticBox("blue_zone", (0.45, 0.00, 0.001), (0.14, 0.14, 0.002), (30, 80, 235)),
        _SyntheticBox("blue_cube", (0.45, 0.00, 0.027), (0.05, 0.05, 0.050), (30, 80, 235)),
    ]
    cal = _look_at_calibration("agentview", eye=(0.90, 0.0, 0.60), target=(0.45, 0.0, 0.02), width=200, height=160, fx=220.0, fy=220.0)
    frame = _render_rgbd_scene(boxes, cal)
    dets = ColorDepthSegmenter(table_z=0.0).segment(frame)
    labels = {d.label for d in dets}
    assert "blue_cube" in labels
    assert "blue_zone" in labels


# ---------------------------------------------------------------------------
# 3. Sam3Segmenter HTTP protocol tests (MockTransport, no live server needed)
# ---------------------------------------------------------------------------


def test_sam3_segmenter_http_protocol_caching_and_404_reupload() -> None:
    h, w = 48, 64
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[10:30, 20:40] = (220, 30, 30)
    expected_id = sam3_image_id(rgb)

    mask_img = np.zeros((h, w), dtype=np.uint8)
    mask_img[10:30, 20:40] = 255
    buf = io.BytesIO()
    Image.fromarray(mask_img, mode="L").save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    calls: list[tuple[str, str]] = []
    state = {"uploaded": set(), "drop_once": False}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "device": "cpu"})
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/image":
            raw = base64.b64decode(body["rgb_b64"])
            assert body["shape"] == [h, w]
            assert len(raw) == h * w * 3
            state["uploaded"].add(expected_id)
            return httpx.Response(200, json={"image_id": expected_id})
        if request.url.path == "/segment":
            if state["drop_once"]:
                state["drop_once"] = False
                state["uploaded"].discard(body["image_id"])
                return httpx.Response(404, json={"error": "unknown image"})
            assert body["image_id"] == expected_id
            assert body["text"] == "red cube"
            return httpx.Response(
                200,
                json={
                    "masks": [
                        {"png_b64": png_b64, "score": 0.92, "box": [20, 10, 39, 29], "area": 400}
                    ]
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    cal = _look_at_calibration("agentview", eye=(0.9, 0.0, 0.6), target=(0.45, 0.0, 0.0), width=w, height=h)
    frame = RGBDFrame(
        cam_name="agentview",
        monotonic_ns=now_ns(),
        rgb=rgb,
        depth=np.ones((h, w), dtype=np.float32),
        rgb_jpeg=b"",
        calibration=cal,
    )

    with Sam3Segmenter("http://127.0.0.1:18300", transport=transport) as sam:
        assert sam.available() is True

        dets1 = sam.segment(frame, expected_labels=["red_cube"])
        assert len(dets1) == 1
        assert dets1[0].label == "red_cube"
        assert dets1[0].area == 400
        assert dets1[0].score == 0.92
        assert calls.count(("POST", "/image")) == 1

        # Second call with same RGB uses cached image_id without re-uploading
        dets2 = sam.segment(frame, expected_labels=["red_cube"])
        assert len(dets2) == 1
        assert calls.count(("POST", "/image")) == 1

        # Simulate service restart (404 unknown image) -> automatic re-upload & retry
        state["drop_once"] = True
        dets3 = sam.segment(frame, expected_labels=["red_cube"])
        assert len(dets3) == 1
        assert calls.count(("POST", "/image")) == 2


# ---------------------------------------------------------------------------
# 4 & 5. ObjectRegistry anti-occlusion Re-ID and target-moved jump detection
# ---------------------------------------------------------------------------


def _make_obs(
    label: str,
    pos_xyz: tuple[float, float, float],
    *,
    conf: float = 0.95,
    color_rgb: tuple[float, float, float] = (0.9, 0.1, 0.1),
) -> FusedObservation3D:
    return FusedObservation3D(
        label=label,
        pos_xyz=pos_xyz,
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=(0.05, 0.05, 0.05),
        conf=conf,
        color_rgb=color_rgb,
        num_points=120,
        views=["agentview"],
    )


def test_object_registry_upsert_only_touches_probe_matches() -> None:
    registry = ObjectRegistry(stale_timeout_ms=100, purge_timeout_ms=200)
    start = now_ns()
    registry.update([
        _make_obs("cup", (.4, -.06, .04)),
        _make_obs("cup", (.4, .06, .04)),
        _make_obs("plate", (.6, 0., .02)),
    ], start)
    left, right, plate = registry.get_objects()
    later = start + 1_000_000_000
    created, updated = registry.upsert_observations([
        _make_obs("cup", (.1, 0., .04)),
        _make_obs("cup", (.4, .05, .04), conf=.89),
    ], later)
    assert created.obj_id not in (left.obj_id, right.obj_id)
    assert created.label == "cup" and registry.get_object(created.obj_id) == created
    assert updated.obj_id == right.obj_id and updated.last_seen_ns == later
    assert updated.conf == .89 and .05 < updated.pos_xyz[1] < .06
    assert registry.upsert_observations([], later + 1_000_000_000) == []
    for untouched in (left, plate):
        assert registry.get_object(untouched.obj_id) == untouched
        assert registry._tracks[untouched.obj_id].missed_frames == 0
    assert len(registry) == 4 and all(o.status == "tracked" for o in registry.get_objects())


def test_object_registry_anti_occlusion_reid_and_stale_timeout() -> None:
    registry = ObjectRegistry(stale_timeout_ms=2000)
    t0 = 1_000_000_000_000  # arbitrary monotonic ns base

    # Initial tracking
    obs = _make_obs("red_cube", (0.45, 0.05, 0.025), conf=0.95)
    events = registry.update([obs], t0)
    assert events == []
    objs = registry.get_objects()
    assert len(objs) == 1
    orig_id = objs[0].obj_id
    assert objs[0].status == "tracked"
    assert objs[0].age_ms == 0

    # Occlude for 600 ms (12 ticks at 50 ms)
    for step in range(1, 13):
        ts = t0 + step * 50_000_000
        registry.update([], ts)
        occluded = registry.get_object(orig_id)
        assert occluded is not None
        assert occluded.obj_id == orig_id
        assert occluded.status == "occluded"
        assert occluded.age_ms == step * 50
        assert occluded.conf >= 0.20, f"Occluded conf dropped below 0.2: {occluded.conf}"
        assert occluded.pos_xyz == (0.45, 0.05, 0.025)

    occluded_600 = registry.get_object(orig_id)
    assert occluded_600 is not None
    assert occluded_600.age_ms == 600
    assert occluded_600.conf < 0.95

    # Restore object after 650 ms occlusion -> must re-acquire EXACT same obj_id
    t_restore = t0 + 650_000_000
    obs_back = _make_obs("red_cube", (0.454, 0.052, 0.025), conf=0.94)
    registry.update([obs_back], t_restore)
    restored = registry.get_objects()
    assert len(restored) == 1
    assert restored[0].obj_id == orig_id
    assert restored[0].status == "tracked"
    assert restored[0].age_ms == 0
    assert restored[0].conf >= 0.90

    # Occlude past stale_timeout_ms (2500 ms) -> must transition to "stale"
    registry.update([], t_restore + 2_500_000_000)
    stale = registry.get_object(orig_id)
    assert stale is not None
    assert stale.obj_id == orig_id
    assert stale.status == "stale"
    assert stale.age_ms == 2500


def test_object_registry_sudden_5cm_jump_and_held_suppression() -> None:
    registry = ObjectRegistry(target_moved_threshold_m=0.02)
    t0 = 2_000_000_000_000

    # Establish stable track
    registry.update([_make_obs("red_cube", (0.45, 0.05, 0.025))], t0)
    registry.update([_make_obs("red_cube", (0.45, 0.05, 0.025))], t0 + 50_000_000)
    orig_id = registry.get_objects()[0].obj_id

    # Sudden 5 cm jump while NOT held -> must fire target_moved with displacement >= 0.04 m
    moved = registry.update(
        [_make_obs("red_cube", (0.50, 0.05, 0.025))],
        t0 + 100_000_000,
    )
    assert len(moved) == 1
    moved_obj, disp_m = moved[0]
    assert moved_obj.obj_id == orig_id
    assert disp_m >= 0.04
    assert abs(moved_obj.pos_xyz[0] - 0.50) < 1e-6

    # Now simulate robot holding the cube and moving it 5 cm -> must NOT fire target_moved
    holding_state = RobotState(
        monotonic_ns=t0 + 150_000_000,
        eef_pose=[0.50, 0.05, 0.03, 1.0, 0.0, 0.0, 0.0],
        eef_vel=[0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
        eef_speed_mps=0.1,
        gripper_width=0.045,
        wrench_6d=[0.0] * 6,
        is_holding_object=True,
    )
    moved_while_held = registry.update(
        [_make_obs("red_cube", (0.55, 0.05, 0.045))],
        t0 + 150_000_000,
        robot_state=holding_state,
    )
    assert moved_while_held == []
    updated = registry.get_object(orig_id)
    assert updated is not None
    assert abs(updated.pos_xyz[0] - 0.55) < 1e-6


# ---------------------------------------------------------------------------
# 6. PerceptionDaemon live 20 Hz execution, clock sync, noise, occlusion, callbacks
# ---------------------------------------------------------------------------


def test_perception_daemon_with_mock_hal_clock_alignment_and_clean_stop() -> None:
    hal = MockRobotHAL()
    hal.start()
    recorder = MockEventRecorder()
    daemon = PerceptionDaemon(
        hal,
        rate_hz=20.0,
        recorder=recorder,
        depth_noise_std_m=0.002,
        seed=42,
    )
    assert isinstance(daemon, PerceptionSource)

    daemon.start()
    try:
        time.sleep(0.18)
        snap = daemon.get_snapshot(epoch_id=3)
        assert isinstance(snap, WorldSnapshot)
        assert snap.epoch_id == 3
        assert snap.max_skew_ms <= 30.0
        assert "agentview" in snap.rgb_frames
        assert "agentview" in snap.frame_timestamps_ns
        assert len(snap.rgb_frames["agentview"]) > 0
        assert daemon.get_stats()["ticks"] >= 2
    finally:
        daemon.stop()
        hal.stop()

    assert not daemon.is_running
    assert len(recorder.get_events()) > 0


def test_perception_daemon_live_tracking_occlusion_reid_jump_and_noise() -> None:
    boxes = [
        _SyntheticBox("red_cube", (0.45, 0.02, 0.025), (0.05, 0.05, 0.05), (230, 25, 25)),
        _SyntheticBox("blue_zone", (0.35, -0.10, 0.001), (0.09, 0.09, 0.002), (30, 80, 235)),
    ]
    hal = _SyntheticSceneHAL(boxes)
    hal.start()

    daemon = PerceptionDaemon(
        hal,
        rate_hz=20.0,
        depth_noise_std_m=0.002,
        simulated_delay_ms=5.0,
        drop_frame_prob=0.05,
        seed=7,
    )

    jump_events: list[tuple[SceneObject, float]] = []
    jump_signal = threading.Event()

    def on_moved(obj: SceneObject, disp_m: float) -> None:
        jump_events.append((obj, disp_m))
        jump_signal.set()

    daemon.register_target_moved_callback(on_moved)
    daemon.start()
    try:
        # Wait until red_cube is tracked
        deadline = time.monotonic() + 2.0
        red_id: Optional[str] = None
        while time.monotonic() < deadline:
            objs, ts = daemon.get_scene_objects()
            reds = [o for o in objs if o.label == "red_cube" and o.status == "tracked"]
            if reds:
                red_id = reds[0].obj_id
                err = float(np.linalg.norm(np.asarray(reds[0].pos_xyz) - np.asarray((0.45, 0.02, 0.025))))
                assert err < 0.015, f"Live daemon red_cube error {err:.4f} m >= 0.015 m"
                assert ts > 0
                break
            time.sleep(0.03)
        assert red_id is not None

        # Verify time-aligned multi-camera WorldSnapshot <= 30 ms skew
        snap = daemon.get_snapshot(epoch_id=1)
        assert snap.max_skew_ms <= 30.0
        assert set(snap.rgb_frames.keys()) == {"agentview", "wrist"}

        # Inject 350 ms full camera occlusion -> verify anti-occlusion Re-ID preserves obj_id
        daemon.occlude_camera("all", duration_ms=350.0)
        time.sleep(0.18)
        objs_occ, _ = daemon.get_scene_objects()
        red_occ = next(o for o in objs_occ if o.obj_id == red_id)
        assert red_occ.status == "occluded"
        assert red_occ.conf >= 0.20

        # Wait for occlusion to clear -> verify EXACT same obj_id returns to "tracked"
        deadline = time.monotonic() + 2.0
        reacquired = False
        while time.monotonic() < deadline:
            objs_after, _ = daemon.get_scene_objects()
            matches = [o for o in objs_after if o.obj_id == red_id and o.status == "tracked"]
            if matches:
                reacquired = True
                break
            time.sleep(0.03)
        assert reacquired, "Failed to re-acquire identical obj_id after occlusion cleared"

        # Confirm zero false-positive target_moved alarms during stationary noise & occlusion
        assert jump_events == [], f"Unexpected target_moved before move_box: {jump_events}"

        # Sudden 5 cm jump in synthetic scene -> verify target_moved callback fires >= 0.04 m
        hal.move_box("red_cube", (0.50, 0.02, 0.025))
        assert jump_signal.wait(timeout=1.5), "target_moved callback did not fire on 5 cm jump"
        matching_jumps = [(o, d) for o, d in jump_events if o.obj_id == red_id and d >= 0.04]
        assert matching_jumps, f"Expected jump >= 0.04 m for {red_id}, got {jump_events}"
    finally:
        daemon.stop()
        hal.stop()

    assert not daemon.is_running


def _probe_frame(cam: str) -> tuple[RGBDFrame, Detection2D]:
    cal = _look_at_calibration(cam, (.45, 0., .6), (.45, 0., .1))
    box = _SyntheticBox("cube", (.45, 0., .125), (.05, .05, .05), (230, 25, 25))
    frame = _render_rgbd_scene([box], cal, table_z=.1)
    mask = frame.rgb[:, :, 0] == 230
    return frame, Detection2D("cube", mask, .94, (.9, .1, .1), area=int(mask.sum()))


def test_probe_3d_text_lifts_and_publishes_persistent_tracks() -> None:
    frame, det = _probe_frame("agentview")
    sam = Mock(spec=Sam3Segmenter, default_prompts=["plate"], prompt_fallback=False)
    sam.segment_prompt.return_value = [det]
    recorder = MockEventRecorder()
    daemon = PerceptionDaemon(MockRobotHAL(), segmenter=sam, expected_labels=["plate"],
                              table_z=.1, recorder=recorder, epoch_provider=lambda: 7)
    assert daemon.probe_3d(text="cube") == []
    sam.segment_prompt.assert_not_called()
    daemon.latest_frames = Mock(return_value={"wrist": _probe_frame("wrist")[0], "agentview": frame})
    daemon.registry.update([_make_obs("plate", (.65, 0., .12))], frame.monotonic_ns)
    plate, = daemon.registry.get_objects()

    cube, = daemon.probe_3d(text="cube", cam_name="agent")
    sam.segment_prompt.assert_called_once_with(frame, text="cube")
    np.testing.assert_allclose(cube.pos_xyz, (.45, 0., .125), atol=.005)
    assert cube.last_seen_ns == frame.monotonic_ns
    assert daemon.registry.get_object(cube.obj_id) == cube
    assert daemon.get_scene_objects() == ([plate, cube], frame.monotonic_ns)

    # Re-probing the same exposure must publish a new version without duplicating IDs or prompts.
    again, = daemon.probe_3d(text="cube")
    objects, ts = daemon.get_scene_objects()
    assert again.obj_id == cube.obj_id and objects == [plate, again]
    assert ts == frame.monotonic_ns + 1
    assert daemon._perception_buffer[-1] == (ts, objects)
    assert daemon.query_labels == sam.default_prompts == ["plate", "cube"]
    assert [(e.stream, e.event_type, e.epoch_id) for e in recorder.get_events()] == [
        ("perception", "probe_3d", 7), ("perception", "probe_3d", 7)]
    sam.segment.assert_not_called()


def test_probe_3d_point_uses_supplied_frame_label_and_robot_mask() -> None:
    frame, det = _probe_frame("wrist")
    sam = Mock(spec=Sam3Segmenter, default_prompts=["plate"])
    sam.segment_prompt.return_value = [replace(det, label="at (80, 60)")]
    daemon = PerceptionDaemon(MockRobotHAL(), segmenter=sam, table_z=.1)
    daemon.latest_frames = Mock(side_effect=AssertionError("expected the supplied frame"))
    point = (80., 60.)
    obj, = daemon.probe_3d(point_uv=point, frame=frame, label="red cube")
    sam.segment_prompt.assert_called_once_with(frame, points=[point], labels=[1])
    assert obj.label == "red cube" and daemon.registry.get_objects() == [obj]
    np.testing.assert_allclose(obj.pos_xyz, (.45, 0., .125), atol=.005)
    hidden = replace(frame, robot_mask=det.mask)
    assert daemon.probe_3d(point_uv=point, frame=hidden, label="robot") == []
    assert daemon.get_scene_objects()[0] == [obj]


def test_probe_3d_text_fallback_is_opt_in() -> None:
    frame, det = _probe_frame("wrist")
    sam = Mock(spec=Sam3Segmenter, default_prompts=["plate"], prompt_fallback=False)
    sam.segment_prompt.return_value = []
    sam.segment.return_value = [det]
    daemon = PerceptionDaemon(MockRobotHAL(), segmenter=sam, table_z=.1)
    daemon.latest_frames = Mock(return_value={"wrist": frame})
    assert daemon.probe_3d(text="cube") == []
    sam.segment.assert_not_called()
    sam.prompt_fallback = True
    cube, = daemon.probe_3d(text="cube")
    sam.segment.assert_called_once_with(frame, expected_labels=["cube"])
    assert cube.label == "cube" and daemon.query_labels == ["cube"]
    assert sam.default_prompts == ["plate", "cube"]


def test_probe_3d_without_prompt_api_uses_requested_or_registered_labels() -> None:
    frame, det = _probe_frame("agentview")
    segmenter = Mock(spec=MaskSegmenter)
    segmenter.segment.return_value = [det]
    daemon = PerceptionDaemon(MockRobotHAL(), segmenter=segmenter, table_z=.1, expected_labels=["plate"])
    cube, = daemon.probe_3d(frame=frame, text="cube")
    segmenter.segment.assert_called_once_with(frame, expected_labels=["cube"])
    again, = daemon.probe_3d(frame=frame, point_uv=(80., 60.))
    segmenter.segment.assert_called_with(frame, expected_labels=["plate", "cube"])
    assert again.obj_id == cube.obj_id


def test_measure_once_sync_baseline_helper() -> None:
    boxes = [
        _SyntheticBox("red_cube", (0.45, 0.00, 0.025), (0.05, 0.05, 0.05), (230, 25, 25)),
    ]
    hal = _SyntheticSceneHAL(boxes)
    daemon = PerceptionDaemon(hal, rate_hz=20.0)
    # Works synchronously without starting background thread
    assert not daemon.is_running
    t0 = time.monotonic()
    objs, ts = daemon.measure_once(simulated_roundtrip_ms=30.0)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert elapsed_ms >= 25.0
    assert ts > 0
    assert len(objs) == 1
    assert objs[0].label == "red_cube"
    err = float(np.linalg.norm(np.asarray(objs[0].pos_xyz) - np.asarray((0.45, 0.00, 0.025))))
    assert err < 0.015


# ---------------------------------------------------------------------------
# 7. Milestone 2 tests: top-down z_center, shadow suppression, drop-oldest,
#    fast teleport interrupts, and partial/full blackout Re-ID
# ---------------------------------------------------------------------------


def test_top_down_wrist_cylinder_z_center_no_upward_bias() -> None:
    """Pure top-down wrist view & partial arm-occluded side of 5.6 cm cylinder stay near z=0.028 m."""
    # Case A: pure top-down wrist camera hovering directly above at z=0.16 m
    cyl = _SyntheticBox("green_cylinder", (0.45, 0.02, 0.028), (0.044, 0.044, 0.056), (30, 205, 45))
    wrist_cal = _look_at_calibration(
        "wrist", eye=(0.45, 0.02, 0.16), target=(0.45, 0.02, 0.0), width=160, height=120, fx=160.0, fy=160.0
    )
    frame = _render_rgbd_scene([cyl], wrist_cal)
    dets = ColorDepthSegmenter(table_z=0.0).segment(frame, expected_labels=["green_cylinder"])
    assert len(dets) == 1
    assert dets[0].label == "green_cylinder"
    pts_top = back_project_mask(dets[0].mask, frame.depth, wrist_cal)
    assert len(pts_top) > 20

    # Pure top-down points all sit near z=0.056; z_center must anchor to table_z=0.0 -> ~0.028 m
    pos_top, bbox_top, _ = estimate_3d_box_and_centroid(pts_top, table_z=0.0)
    assert abs(pos_top[2] - 0.028) < 0.005, f"Top-down z_center bias: {pos_top[2]:.4f} vs 0.028"
    assert abs(bbox_top[2] - 0.056) < 0.006

    # Case B: arm partially blocks lower side in agentview so visible z_min rises to ~0.035 m
    # while wrist sees top cap at z=0.056 m (reproduces MuJoCo hover bias)
    rng = np.random.default_rng(123)
    side_pts = np.column_stack(
        [
            rng.uniform(0.428, 0.472, 120),
            rng.uniform(-0.002, 0.042, 120),
            rng.uniform(0.035, 0.056, 120),
        ]
    )
    fused_hover = fuse_multiview_detections(
        [
            ViewDetection3D("wrist", "green_cylinder", 0.92, (0.12, 0.8, 0.18), pts_top, np.array([0.45, 0.02, 0.16])),
            ViewDetection3D("agentview", "green_cylinder", 0.90, (0.12, 0.8, 0.18), side_pts, np.array([0.95, 0.0, 0.62])),
        ],
        table_z=0.0,
        robot_state=RobotState(
            monotonic_ns=now_ns(),
            eef_pose=[0.45, 0.02, 0.16, 1.0, 0.0, 0.0, 0.0],
            eef_vel=[0.0] * 6,
            eef_speed_mps=0.0,
            gripper_width=0.08,
            wrench_6d=[0.0] * 6,
            is_holding_object=False,
        ),
    )
    assert len(fused_hover) == 1
    assert abs(fused_hover[0].pos_xyz[2] - 0.028) < 0.005, (
        f"Hover partial-occlusion z_center jumped to {fused_hover[0].pos_xyz[2]:.4f} m"
    )
    assert abs(fused_hover[0].bbox_xyz[2] - 0.056) < 0.006

    # Case C: stacked red_cube (z in [0.05, 0.10]) on blue_cube (z in [0.0, 0.05]) stays stacked
    blue_pts = np.column_stack(
        [rng.uniform(0.425, 0.475, 150), rng.uniform(-0.025, 0.025, 150), rng.uniform(0.002, 0.050, 150)]
    )
    red_pts = np.column_stack(
        [rng.uniform(0.425, 0.475, 150), rng.uniform(-0.025, 0.025, 150), rng.uniform(0.051, 0.100, 150)]
    )
    fused_stack = fuse_multiview_detections(
        [
            ViewDetection3D("agentview", "blue_cube", 0.95, (0.1, 0.3, 0.9), blue_pts, np.array([0.95, 0.0, 0.62])),
            ViewDetection3D("agentview", "red_cube", 0.95, (0.9, 0.1, 0.1), red_pts, np.array([0.95, 0.0, 0.62])),
        ],
        table_z=0.0,
    )
    by_lbl = {o.label: o for o in fused_stack}
    assert abs(by_lbl["blue_cube"].pos_xyz[2] - 0.025) < 0.005
    assert abs(by_lbl["red_cube"].pos_xyz[2] - 0.075) < 0.005

    # Case D: held object lifted in gripper (is_holding_object=True, xy <= 4 cm) is NOT pulled to table_z
    lifted_pts = np.column_stack(
        [rng.uniform(0.425, 0.475, 120), rng.uniform(0.025, 0.075, 120), rng.uniform(0.065, 0.115, 120)]
    )
    held_state = RobotState(
        monotonic_ns=now_ns(),
        eef_pose=[0.45, 0.05, 0.09, 1.0, 0.0, 0.0, 0.0],
        eef_vel=[0.0] * 6,
        eef_speed_mps=0.0,
        gripper_width=0.045,
        wrench_6d=[0.0] * 6,
        is_holding_object=True,
    )
    fused_held = fuse_multiview_detections(
        [ViewDetection3D("agentview", "red_cube", 0.95, (0.9, 0.1, 0.1), lifted_pts, np.array([0.95, 0.0, 0.62]))],
        table_z=0.0,
        robot_state=held_state,
    )
    assert abs(fused_held[0].pos_xyz[2] - 0.090) < 0.008


def test_shadow_fragment_does_not_spawn_duplicate_zone_track() -> None:
    """Low-z shadowed edge fragment near green_cube must never spawn phantom track_green_zone_2."""
    # 1. Segmenter test: green_cube + real green_zone + shadowed low-z fragment at green_cube's edge
    boxes = [
        _SyntheticBox("green_cube", (0.44, 0.12, 0.025), (0.05, 0.05, 0.05), (30, 205, 45)),
        _SyntheticBox("green_zone", (0.56, 0.14, 0.001), (0.09, 0.09, 0.002), (25, 195, 195)),
        # Phantom shadow sliver right next to green_cube's bottom edge (conflicting cyan hue, small)
        _SyntheticBox("shadow_sliver", (0.44, 0.095, 0.002), (0.025, 0.015, 0.004), (35, 120, 120)),
    ]
    cal = _look_at_calibration(
        "agentview", eye=(0.95, 0.0, 0.62), target=(0.48, 0.10, 0.02), width=240, height=180, fx=240.0, fy=240.0
    )
    frame = _render_rgbd_scene(boxes, cal)
    dets = ColorDepthSegmenter(table_z=0.0).segment(
        frame, expected_labels=["green_cube", "green_zone"]
    )
    zone_dets = [d for d in dets if d.label == "green_zone"]
    assert len(zone_dets) == 1, f"Expected exactly 1 green_zone, got {len(zone_dets)}"

    # 2. Registry single-instance guard: even if a phantom duplicate green_zone observation arrives,
    #    ObjectRegistry must NOT spawn track_green_zone_2.
    registry = ObjectRegistry(expected_labels=["red_cube", "green_cube", "red_zone", "green_zone"])
    t0 = 3_000_000_000_000
    registry.update(
        [
            _make_obs("green_cube", (0.44, 0.12, 0.025), color_rgb=(0.12, 0.80, 0.18)),
            _make_obs("green_zone", (0.56, 0.14, 0.001), color_rgb=(0.10, 0.76, 0.76)),
        ],
        t0,
    )
    # Next frame includes a phantom shadow green_zone right at green_cube's XY
    registry.update(
        [
            _make_obs("green_cube", (0.44, 0.12, 0.025), color_rgb=(0.12, 0.80, 0.18)),
            _make_obs("green_zone", (0.56, 0.14, 0.001), color_rgb=(0.10, 0.76, 0.76)),
            _make_obs("green_zone", (0.44, 0.12, 0.002), conf=0.72, color_rgb=(0.15, 0.55, 0.55)),
        ],
        t0 + 50_000_000,
    )
    zones = [o for o in registry.get_objects() if o.label == "green_zone"]
    assert len(zones) == 1
    assert zones[0].obj_id == "track_green_zone_1"


def test_drop_oldest_frame_buffer_prevents_stale_backlog() -> None:
    """DropOldestFrameBuffer drops stale unconsumed frames and avoids queue buildup under slow consumers."""
    # 1. Direct unit test of DropOldestFrameBuffer (capacity 1 per camera + JPEG pre-extraction)
    buf = DropOldestFrameBuffer(preextract_jpeg=True)
    cal = _look_at_calibration("agentview", eye=(0.9, 0.0, 0.6), target=(0.45, 0.0, 0.0), width=32, height=24)
    for seq in range(1, 11):
        frame = RGBDFrame(
            cam_name="agentview",
            monotonic_ns=seq * 1_000_000,
            rgb=np.full((24, 32, 3), seq * 10, dtype=np.uint8),
            depth=np.ones((24, 32), dtype=np.float32),
            rgb_jpeg=b"",  # force JPEG pre-extraction on producer side
            calibration=cal,
            frame_seq=seq,
        )
        buf.put("agentview", frame)

    assert buf.dropped_frames_count == 9
    assert buf.produced_frames_count == 10
    latest, _ = buf.get_latest(timeout_s=0.1)
    assert "agentview" in latest
    assert latest["agentview"].frame_seq == 10  # got newest frame, zero stale backlog
    assert len(latest["agentview"].rgb_jpeg) > 0  # pre-extracted JPEG populated
    assert buf.pending_count == 0

    # 2. Live PerceptionDaemon with slow consumer (simulated_delay_ms > capture period)
    hal = _SyntheticSceneHAL(
        [_SyntheticBox("red_cube", (0.45, 0.0, 0.025), (0.05, 0.05, 0.05), (230, 25, 25))]
    )
    hal.start()
    daemon = PerceptionDaemon(
        hal,
        rate_hz=25.0,
        capture_rate_hz=40.0,
        simulated_delay_ms=75.0,  # slower than 25 ms capture interval -> triggers drop-oldest
    )
    daemon.start()
    try:
        time.sleep(0.32)
        assert daemon.dropped_frames_count > 0, "Expected drop-oldest buffer to drop stale frames"
        stats = daemon.get_stats()
        assert stats["buffer_dropped_frames"] > 0
        snap = daemon.get_snapshot(epoch_id=2)
        assert snap.max_skew_ms <= 30.0
    finally:
        daemon.stop()
        hal.stop()
    assert not daemon.is_running


def test_object_teleport_fast_interrupt_same_obj_id() -> None:
    """5 cm object teleport fires target_moved immediately (< 200 ms) with exact SAME obj_id and disp >= 0.045."""
    boxes = [
        _SyntheticBox("red_cube", (0.45, 0.00, 0.025), (0.05, 0.05, 0.05), (230, 25, 25)),
    ]
    hal = _SyntheticSceneHAL(boxes)
    hal.start()
    daemon = PerceptionDaemon(hal, rate_hz=20.0, expected_labels=["red_cube"])

    events: list[tuple[SceneObject, float, float]] = []
    fired = threading.Event()

    def on_moved(obj: SceneObject, disp_m: float) -> None:
        events.append((obj, disp_m, time.monotonic()))
        fired.set()

    daemon.register_target_moved_callback(on_moved)
    daemon.start()
    try:
        deadline = time.monotonic() + 1.5
        orig_id: Optional[str] = None
        while time.monotonic() < deadline:
            objs, _ = daemon.get_scene_objects()
            if objs and objs[0].status == "tracked":
                orig_id = objs[0].obj_id
                break
            time.sleep(0.02)
        assert orig_id is not None
        assert events == []

        # Teleport red_cube by exactly 5 cm in X
        t_teleport = time.monotonic()
        hal.move_box("red_cube", (0.50, 0.00, 0.025))
        assert fired.wait(timeout=1.0), "target_moved callback did not fire after 5 cm teleport"

        moved_obj, disp_m, t_fired = events[0]
        latency_ms = (t_fired - t_teleport) * 1000.0
        assert moved_obj.obj_id == orig_id, f"ID jumped on teleport: {moved_obj.obj_id} != {orig_id}"
        assert disp_m >= 0.045, f"Expected displacement >= 0.045 m, got {disp_m:.4f} m"
        assert latency_ms < 250.0, f"Teleport interrupt too slow: {latency_ms:.1f} ms"
        # Ensure no duplicate track was created
        objs_after, _ = daemon.get_scene_objects()
        assert len(objs_after) == 1
        assert objs_after[0].obj_id == orig_id
    finally:
        daemon.stop()
        hal.stop()


def test_partial_wrist_and_full_blackout_occlusion_reid() -> None:
    """Wrist-only blackout and full blackout both preserve exact obj_ids with zero ID jumps."""
    boxes = [
        _SyntheticBox("red_cube", (0.45, -0.06, 0.025), (0.05, 0.05, 0.05), (230, 25, 25)),
        _SyntheticBox("green_cube", (0.45, 0.08, 0.025), (0.05, 0.05, 0.05), (30, 205, 45)),
    ]
    hal = _SyntheticSceneHAL(boxes)
    hal.start()
    recorder = MockEventRecorder()
    daemon = PerceptionDaemon(
        hal,
        rate_hz=20.0,
        recorder=recorder,
        expected_labels=["red_cube", "green_cube"],
    )

    # Verify blackout detector directly
    black_cal = hal.wrist_cal
    black_frame = RGBDFrame(
        cam_name="wrist",
        monotonic_ns=now_ns(),
        rgb=np.zeros((black_cal.height, black_cal.width, 3), dtype=np.uint8),
        depth=np.zeros((black_cal.height, black_cal.width), dtype=np.float32),
        rgb_jpeg=b"",
        calibration=black_cal,
    )
    assert is_frame_blacked_out(black_frame) is True

    daemon.start()
    try:
        # Wait until both cubes are tracked
        deadline = time.monotonic() + 2.0
        initial_ids: dict[str, str] = {}
        while time.monotonic() < deadline:
            objs, _ = daemon.get_scene_objects()
            by_lbl = {o.label: o for o in objs if o.status == "tracked"}
            if "red_cube" in by_lbl and "green_cube" in by_lbl:
                initial_ids = {k: v.obj_id for k, v in by_lbl.items()}
                break
            time.sleep(0.02)
        assert len(initial_ids) == 2

        # Part A: Wrist-only blackout via HAL for 300 ms -> agentview keeps both cubes tracked & IDs stable
        hal.inject_camera_occlusion("wrist", 300.0)
        time.sleep(0.16)
        objs_partial, _ = daemon.get_scene_objects()
        assert len(objs_partial) == 2
        for o in objs_partial:
            assert o.obj_id == initial_ids[o.label]
            assert o.status == "tracked"

        occ_events = [e for e in recorder.get_events() if e.event_type == "occlusion_detected"]
        assert any(e.payload.get("camera") == "wrist" for e in occ_events), (
            f"Expected wrist occlusion_detected event, got {occ_events}"
        )

        # Wait for wrist blackout to clear
        time.sleep(0.22)

        # Part B: Full both-camera blackout via HAL for 350 ms -> status="occluded" with exact same obj_ids
        hal.inject_camera_occlusion("all", 350.0)
        time.sleep(0.18)
        objs_full_occ, _ = daemon.get_scene_objects()
        assert len(objs_full_occ) == 2
        for o in objs_full_occ:
            assert o.obj_id == initial_ids[o.label]
            assert o.status == "occluded"
            assert o.conf >= 0.20

        # Wait for full blackout to clear -> exact same obj_ids return to status="tracked"
        deadline = time.monotonic() + 2.0
        restored_ok = False
        while time.monotonic() < deadline:
            objs_back, _ = daemon.get_scene_objects()
            if (
                len(objs_back) == 2
                and all(o.status == "tracked" and o.obj_id == initial_ids[o.label] for o in objs_back)
            ):
                restored_ok = True
                break
            time.sleep(0.03)
        assert restored_ok, "Failed to restore exact obj_ids to tracked after full blackout"
    finally:
        daemon.stop()
        hal.stop()
    assert not daemon.is_running


def test_unique_expected_label_large_sync_transport_reassociates() -> None:
    """A 0.35 m single-step jump of a unique expected label re-associates to the same obj_id."""
    registry = ObjectRegistry(
        expected_labels=["red_cube", "red_zone"],
        max_match_dist_m=0.22,
        stale_timeout_ms=2000,
    )
    t0 = 4_000_000_000_000

    # Initial Sync measurement before transport
    registry.update(
        [
            _make_obs("red_cube", (0.395, -0.140, 0.025)),
            _make_obs("red_zone", (0.533, 0.130, 0.001), color_rgb=(0.85, 0.12, 0.55)),
        ],
        t0,
    )
    orig_id = next(o.obj_id for o in registry.get_objects() if o.label == "red_cube")

    # Infrequent Sync measure_once() 3 s later after a 0.35 m pick-and-place transport
    moved = registry.update(
        [
            _make_obs("red_cube", (0.535, 0.180, 0.025)),
            _make_obs("red_zone", (0.533, 0.130, 0.001), color_rgb=(0.85, 0.12, 0.55)),
        ],
        t0 + 3_000_000_000,
    )
    red_tracks = [o for o in registry.get_objects() if o.label == "red_cube"]
    assert len(red_tracks) == 1
    assert red_tracks[0].obj_id == orig_id
    assert red_tracks[0].status == "tracked"
    assert red_tracks[0].age_ms == 0
    assert float(np.linalg.norm(np.asarray(red_tracks[0].pos_xyz) - np.asarray((0.535, 0.180, 0.025)))) < 1e-6
    assert len(moved) == 1
    assert moved[0][0].obj_id == orig_id
    assert moved[0][1] >= 0.34


def test_single_frame_self_occlusion_glitch_filtered_by_jump_confirm() -> None:
    """Single-frame ~3.5 cm self-occlusion glitch must NOT fire target_moved; 2 persistent frames DO."""
    registry = ObjectRegistry(target_moved_threshold_m=0.02)
    assert registry.jump_confirm_frames == 2
    t0 = 5_000_000_000_000

    registry.update([_make_obs("green_cube", (0.44, 0.12, 0.025))], t0)
    orig_id = registry.get_objects()[0].obj_id

    # Single-frame arm self-occlusion glitch (disp=3.46 cm, z drops to 0.0127 m)
    glitch_events = registry.update(
        [_make_obs("green_cube", (0.460, 0.145, 0.0127))],
        t0 + 50_000_000,
    )
    assert glitch_events == [], f"Single-frame glitch falsely fired target_moved: {glitch_events}"

    # Next frame recovers cleanly -> track stays at original pose, zero interrupts
    recover_events = registry.update(
        [_make_obs("green_cube", (0.44, 0.12, 0.025))],
        t0 + 100_000_000,
    )
    assert recover_events == []
    obj = registry.get_object(orig_id)
    assert obj is not None
    assert float(np.linalg.norm(np.asarray(obj.pos_xyz) - np.asarray((0.44, 0.12, 0.025)))) < 0.005

    # Genuine persistent 3.0 cm push across 2 consecutive frames -> confirms on 2nd frame
    e1 = registry.update([_make_obs("green_cube", (0.47, 0.12, 0.025))], t0 + 150_000_000)
    assert e1 == []
    e2 = registry.update([_make_obs("green_cube", (0.47, 0.12, 0.025))], t0 + 200_000_000)
    assert len(e2) == 1
    assert e2[0][0].obj_id == orig_id
    assert e2[0][1] >= 0.025


def test_recorder_events_strictly_monotonic_with_sensor_ts_in_payload() -> None:
    """Recorder timestamps emitted by PerceptionDaemon must be strictly non-decreasing across all streams."""
    boxes = [
        _SyntheticBox("red_cube", (0.45, 0.00, 0.025), (0.05, 0.05, 0.05), (230, 25, 25)),
    ]
    hal = _SyntheticSceneHAL(boxes)
    hal.start()
    recorder = MockEventRecorder()
    daemon = PerceptionDaemon(
        hal,
        rate_hz=25.0,
        simulated_delay_ms=15.0,
        recorder=recorder,
        expected_labels=["red_cube"],
    )
    daemon.start()
    try:
        time.sleep(0.12)
        daemon.get_snapshot(epoch_id=1)
        hal.inject_camera_occlusion("wrist", 120.0)
        time.sleep(0.08)
        daemon.get_snapshot(epoch_id=2)
        time.sleep(0.10)
        hal.move_box("red_cube", (0.50, 0.00, 0.025))
        time.sleep(0.15)
        daemon.get_snapshot(epoch_id=3)
    finally:
        daemon.stop()
        hal.stop()

    events = recorder.get_events()
    assert len(events) >= 5
    timestamps = [e.monotonic_ns for e in events]
    for idx in range(len(timestamps) - 1):
        assert timestamps[idx] <= timestamps[idx + 1], (
            f"Out-of-order recorder event at index {idx}: "
            f"{events[idx].event_type}({timestamps[idx]}) > {events[idx+1].event_type}({timestamps[idx+1]})"
        )

    snap_evts = [e for e in events if e.event_type == "snapshot_built"]
    scene_evts = [e for e in events if e.event_type == "scene_update"]
    occ_evts = [e for e in events if e.event_type == "occlusion_detected"]
    moved_evts = [e for e in events if e.event_type == "target_moved"]
    assert snap_evts and all("snapshot_monotonic_ns" in e.payload for e in snap_evts)
    assert scene_evts and all("capture_monotonic_ns" in e.payload for e in scene_evts)
    assert occ_evts and all("frame_monotonic_ns" in e.payload for e in occ_evts)
    assert moved_evts and all("capture_monotonic_ns" in e.payload for e in moved_evts)


# ---------------------------------------------------------------------------
# 8. Phase v1.1 tests: concurrency safety, live epoch_provider, clean teardown
# ---------------------------------------------------------------------------


def test_concurrent_get_snapshot_and_run_loop_thread_safe() -> None:
    """Hammering get_snapshot() & measure_once() immediately at 30 Hz must never race or raise."""

    class _RaceDetectingSegmenter:
        """Wraps ColorDepthSegmenter and asserts no two threads ever enter segment() simultaneously."""

        def __init__(self) -> None:
            self._inner = ColorDepthSegmenter(table_z=0.0)
            self._busy = threading.Lock()
            self.close_calls = 0

        def segment(
            self,
            frame: RGBDFrame,
            *,
            expected_labels: Optional[list[str]] = None,
            robot_mask: Optional[np.ndarray] = None,
        ) -> Any:
            acquired = self._busy.acquire(blocking=False)
            assert acquired, "Concurrent re-entry into segmenter detected!"
            try:
                return self._inner.segment(
                    frame, expected_labels=expected_labels, robot_mask=robot_mask
                )
            finally:
                self._busy.release()

        def close(self) -> None:
            self.close_calls += 1

    boxes = [
        _SyntheticBox("red_cube", (0.45, 0.00, 0.025), (0.05, 0.05, 0.05), (230, 25, 25)),
        _SyntheticBox("blue_zone", (0.35, -0.10, 0.001), (0.09, 0.09, 0.002), (30, 80, 235)),
    ]
    hal = _SyntheticSceneHAL(boxes)
    hal.start()
    seg = _RaceDetectingSegmenter()
    daemon = PerceptionDaemon(
        hal,
        rate_hz=30.0,
        segmenter=seg,
        depth_noise_std_m=0.002,
        drop_frame_prob=0.05,
        seed=11,
    )

    errors: list[BaseException] = []
    snapshots: list[WorldSnapshot] = []
    snaps_lock = threading.Lock()

    def worker(worker_idx: int) -> None:
        try:
            for step in range(12):
                snap = daemon.get_snapshot(epoch_id=worker_idx + 1)
                assert isinstance(snap, WorldSnapshot)
                assert snap.epoch_id == worker_idx + 1
                assert snap.max_skew_ms <= 30.0
                with snaps_lock:
                    snapshots.append(snap)
                if step % 4 == 0:
                    daemon.measure_once()
                time.sleep(0.005)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    daemon.start()
    # Immediately hammer get_snapshot() before the first background tick settles
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    # Verify idempotent stop() and close() cleanly join threads and close segmenter once
    daemon.stop()
    daemon.stop()
    daemon.close()
    daemon.close()
    hal.stop()

    assert errors == [], f"Concurrent access raised errors: {errors!r}"
    assert len(snapshots) == 72
    assert not daemon.is_running
    assert seg.close_calls == 1


def test_perception_recorder_uses_live_epoch_provider() -> None:
    """Recorded 'perception' events must carry live dynamic epoch_id from epoch_provider, never 0."""
    boxes = [
        _SyntheticBox("red_cube", (0.45, 0.00, 0.025), (0.05, 0.05, 0.05), (230, 25, 25)),
    ]
    hal = _SyntheticSceneHAL(boxes)
    hal.start()
    recorder = MockEventRecorder()

    current_epoch = {"value": 1}
    daemon = PerceptionDaemon(
        hal,
        rate_hz=25.0,
        recorder=recorder,
        epoch_provider=lambda: current_epoch["value"],
        expected_labels=["red_cube"],
    )

    # Epoch 1: initial scene_update via measure_once() + live loop
    daemon.start()
    try:
        time.sleep(0.10)

        # Bump to Epoch 2 and trigger wrist occlusion_detected + scene_update
        current_epoch["value"] = 2
        hal.inject_camera_occlusion("wrist", 120.0)
        time.sleep(0.10)

        # Swap epoch_provider dynamically via set_epoch_provider() to Epoch 3 and trigger target_moved
        epoch_v3 = {"value": 3}
        daemon.set_epoch_provider(lambda: epoch_v3["value"])
        time.sleep(0.06)
        hal.move_box("red_cube", (0.50, 0.00, 0.025))
        time.sleep(0.12)
    finally:
        daemon.close()
        hal.stop()

    perc_events = [e for e in recorder.get_events() if e.stream == "perception"]
    assert perc_events, "Expected perception events in recorder"
    assert all(e.epoch_id != 0 for e in perc_events), (
        f"Found hardcoded epoch_id=0 in perception events: {perc_events}"
    )

    scene_epochs = {e.epoch_id for e in perc_events if e.event_type == "scene_update"}
    assert {1, 2, 3}.issubset(scene_epochs), f"Expected epochs 1, 2, 3 in scene_update, got {scene_epochs}"

    occ_events = [e for e in perc_events if e.event_type == "occlusion_detected"]
    assert occ_events and any(e.epoch_id == 2 for e in occ_events), (
        f"Expected occlusion_detected with epoch_id=2, got {occ_events}"
    )

    moved_events = [e for e in perc_events if e.event_type == "target_moved"]
    assert moved_events and any(e.epoch_id == 3 for e in moved_events), (
        f"Expected target_moved with epoch_id=3, got {moved_events}"
    )


def test_sam3_visual_container_fallback_and_cross_prompt_dedup() -> None:
    from async_rua.perception_daemon.segmenters import extract_query_labels_from_instruction

    assert "layer" not in extract_query_labels_from_instruction(
        "Pick the akita black bowl in the top layer of the wooden cabinet and place it on the plate"
    )

    h, w = 48, 64
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    expected_id = sam3_image_id(rgb)

    def _png(y0: int, y1: int, x0: int, x1: int) -> str:
        arr = np.zeros((h, w), dtype=np.uint8)
        arr[y0:y1, x0:x1] = 255
        buf = io.BytesIO()
        Image.fromarray(arr, mode="L").save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    mask_bowl = _png(6, 20, 6, 20)
    mask_can = _png(6, 20, 26, 40)
    mask_ramekin = _png(26, 40, 26, 40)
    queried: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/image":
            return httpx.Response(200, json={"image_id": expected_id})
        if request.url.path == "/segment":
            body = json.loads(request.content.decode("utf-8"))
            txt = body["text"]
            queried.append(txt)
            if txt == "black bowl":
                return httpx.Response(200, json={"masks": [{"png_b64": mask_bowl, "score": 0.72, "box": [6, 6, 19, 19], "area": 196}]})
            if txt == "soup can":
                return httpx.Response(200, json={"masks": [{"png_b64": mask_can, "score": 0.70, "box": [26, 6, 39, 19], "area": 196}]})
            if txt == "small bowl":
                # Returns both the already-matched black bowl (higher raw score!) and the true ramekin.
                return httpx.Response(
                    200,
                    json={
                        "masks": [
                            {"png_b64": mask_bowl, "score": 0.90, "box": [6, 6, 19, 19], "area": 196},
                            {"png_b64": mask_ramekin, "score": 0.65, "box": [26, 26, 39, 39], "area": 196},
                        ]
                    },
                )
            return httpx.Response(200, json={"masks": []})
        return httpx.Response(404, json={"error": "not found"})

    cal = _look_at_calibration("agentview", eye=(0.9, 0.0, 0.6), target=(0.45, 0.0, 0.0), width=w, height=h)
    frame = RGBDFrame(
        cam_name="agentview",
        monotonic_ns=now_ns(),
        rgb=rgb,
        depth=np.ones((h, w), dtype=np.float32),
        rgb_jpeg=b"",
        calibration=cal,
    )
    with Sam3Segmenter("http://127.0.0.1:18300", transport=httpx.MockTransport(handler), prompt_fallback=True) as sam:
        dets = sam.segment(frame, expected_labels=["ramekin", "akita black bowl", "alphabet soup"])
    # Direct hit ("akita black bowl" via "black bowl") beats visual fallback ("ramekin" via "small bowl")
    # on the shared mask_bowl outline, while ramekin keeps mask_ramekin and alphabet soup hits "soup can".
    assert "soup can" in queried
    assert [(d.label, d.bbox_2d) for d in dets] == [
        ("ramekin", (26, 26, 39, 39)),
        ("akita black bowl", (6, 6, 19, 19)),
        ("alphabet soup", (26, 6, 39, 19)),
    ]
