"""Async-RUA v1.5 perception tests.

Covers:
1. 10-30 Hz Slow-Detect (SAM3 keyframes, ~2 Hz, 200 ms latency) / Fast-Track (pure-CPU
   `FastMaskTracker3D`, 20 Hz) hybrid `PerceptionDaemon` on a smoothly moving object, plus a
   direct < 10 ms / 512x512 CPU tracker micro-benchmark.
2. Held-object occlusion masking (`build_held_object_mask`): a bowl held at z = 0.14 m right over a
   flat plate must never inflate the plate's measured height (the live LIBERO t0/t1 bug).
3. Hardened `estimate_surrounding_ring_z` at a table edge with the floor (-0.8 m) visible in about
   half of the ring band.
4. Spatial-relation instance disambiguation (`disambiguate_scene_objects`) between two black bowls.
5. Generic (toy-hardcode-free) label compatibility and flat-surface detection.
"""

from __future__ import annotations

import statistics
import threading
import time
from dataclasses import replace
from typing import Any, Optional

import numpy as np

from async_rua.contracts import CameraCalibration, RGBDFrame, RobotState, SceneObject, now_ns
from async_rua.contracts.mocks import MockRobotHAL
from async_rua.perception_daemon import (
    Detection2D,
    FastMaskTracker3D,
    PerceptionConfig,
    PerceptionDaemon,
    back_project_mask,
    build_held_object_mask,
    disambiguate_scene_objects,
    estimate_3d_box_and_centroid,
    estimate_surrounding_ring_z,
    labels_compatible,
)
from async_rua.perception_daemon.geometry_3d import fuse_multiview_detections, ViewDetection3D
from async_rua.tests.test_perception_v12 import (
    _encode_mask_png_b64,
    _LocalMockSam3Server,
    _look_at_calibration,
    _mask_box,
    _render_scene_with_masks,
    _SceneBox,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _red_mask(rgb: np.ndarray) -> np.ndarray:
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return (r > 140) & (g < 80) & (b < 80)


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return inter / union if union else 0.0


class _MovingCubeHAL(MockRobotHAL):
    """Two-camera synthetic HAL whose red cube glides smoothly along +y (5 cm/s)."""

    def __init__(self, *, speed_mps: float = 0.05) -> None:
        super().__init__()
        self.speed_mps = float(speed_mps)
        self._t_start_ns: Optional[int] = None
        self._lock = threading.Lock()
        self.history: list[tuple[int, tuple[float, float, float]]] = []
        self.static_boxes = [
            _SceneBox("blue_block", (0.38, 0.12, 0.02), (0.04, 0.04, 0.04), (30, 80, 235)),
        ]
        self.agentview_cal = _look_at_calibration(
            "agentview", eye=(0.95, 0.0, 0.62), target=(0.45, 0.0, 0.025), width=160, height=120, fx=165.0, fy=165.0
        )
        self.wrist_cal = _look_at_calibration(
            "wrist", eye=(0.45, -0.26, 0.58), target=(0.45, 0.0, 0.025), width=160, height=120, fx=165.0, fy=165.0
        )

    def cube_center_at(self, ts_ns: int) -> tuple[float, float, float]:
        if self._t_start_ns is None:
            return (0.47, -0.07, 0.025)
        dt = max(0.0, (ts_ns - self._t_start_ns) / 1e9)
        y = min(0.09, -0.07 + self.speed_mps * dt)
        return (0.47, y, 0.025)

    def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
        ts = now_ns()
        with self._lock:
            if self._t_start_ns is None:
                self._t_start_ns = ts
            center = self.cube_center_at(ts)
            self.history.append((ts, center))
        boxes = [_SceneBox("red_cube", center, (0.05, 0.05, 0.05), (230, 25, 25))] + [
            replace(b) for b in self.static_boxes
        ]
        out: dict[str, RGBDFrame] = {}
        for cam_name, cal in (("agentview", self.agentview_cal), ("wrist", self.wrist_cal)):
            frame, _ = _render_scene_with_masks(boxes, cal, timestamp_ns=ts)
            out[cam_name] = frame
        return out


# ---------------------------------------------------------------------------
# 1. Slow SAM3 keyframes (200 ms) + 20 Hz fast CPU tracker
# ---------------------------------------------------------------------------


def test_hybrid_slow_sam3_fast_cpu_tracker_20hz() -> None:
    """2 Hz slow SAM3 keyframes + 20 Hz CPU tracking keep a moving cube within 1.5 cm."""
    # --- 1a. Direct CPU tracker micro-benchmark on 512x512 frames (< 10 ms per frame) ---
    cal512 = _look_at_calibration(
        "agentview", eye=(0.95, 0.0, 0.62), target=(0.45, 0.0, 0.025), width=512, height=512, fx=520.0, fy=520.0
    )
    scene_a = [
        _SceneBox("red_cube", (0.47, -0.05, 0.025), (0.05, 0.05, 0.05), (230, 25, 25)),
        _SceneBox("blue_block", (0.38, 0.12, 0.02), (0.04, 0.04, 0.04), (30, 80, 235)),
        _SceneBox("plate", (0.55, 0.10, 0.005), (0.14, 0.14, 0.01), (240, 240, 240)),
    ]
    frame_a, masks_a = _render_scene_with_masks(scene_a, cal512)
    dets_a = [
        Detection2D(label=name, mask=masks_a[name], score=0.92, color_rgb=(0.5, 0.5, 0.5), area=int(masks_a[name].sum()))
        for name in ("red_cube", "blue_block", "plate")
    ]
    tracker = FastMaskTracker3D()
    assert tracker.update_from_keyframe("agentview", frame_a, dets_a) == 3

    frames_moved: list[tuple[RGBDFrame, dict[str, np.ndarray]]] = []
    for k in range(1, 21):
        moved = [replace(scene_a[0], center=(0.47, -0.05 + 0.003 * k, 0.025))] + scene_a[1:]
        fr, ms = _render_scene_with_masks(moved, cal512, timestamp_ns=frame_a.monotonic_ns + k * 50_000_000)
        frames_moved.append((fr, ms))
    times_ms: list[float] = []
    for fr, ms in frames_moved:
        t0 = time.perf_counter()
        out = tracker.track_frame("agentview", fr)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        by_label = {d.label: d for d in out}
        assert set(by_label) == {"red_cube", "blue_block", "plate"}
        assert _mask_iou(by_label["red_cube"].mask, ms["red_cube"]) > 0.80
        assert _mask_iou(by_label["plate"].mask, ms["plate"]) > 0.80
    med_ms = statistics.median(times_ms)
    assert med_ms < 10.0, f"CPU fast tracker too slow on 512x512: median {med_ms:.2f} ms ({times_ms})"
    # 3D centroid follows the 6 cm glide (median of the visible surface points)
    final_c = dict(tracker.tracked_centroids("agentview"))["red_cube"]
    assert abs(float(final_c[1]) - (-0.05 + 0.06)) < 0.01

    # --- 1b. End-to-end daemon: mock SAM3 with 200 ms latency per /segment call ---
    hal = _MovingCubeHAL(speed_mps=0.05)
    sam3_delay_s = 0.20

    def handle_segment(body: dict[str, Any], rgb: np.ndarray) -> tuple[int, dict[str, Any]]:
        time.sleep(sam3_delay_s)
        if "red" not in str(body.get("text", "")):
            return 200, {"masks": []}
        m = _red_mask(rgb)
        if not np.any(m):
            return 200, {"masks": []}
        return 200, {
            "masks": [{"png_b64": _encode_mask_png_b64(m), "score": 0.93, "box": _mask_box(m), "area": int(m.sum())}]
        }

    with _LocalMockSam3Server(handle_segment) as srv:
        daemon = PerceptionDaemon(
            hal,
            rate_hz=20.0,
            segmenter_backend="sam3",
            sam3_url=srv.url,
            expected_labels=["red_cube"],
            hybrid_tracking=True,
            keyframe_interval_s=0.5,
        )
        assert daemon.hybrid_tracking_active is True
        assert daemon.config.hybrid_tracking is True and daemon.config.keyframe_interval_s == 0.5
        daemon.start()
        errors: list[float] = []
        try:
            # Wait for the seeding keyframe + a few fast ticks
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                st = daemon.get_stats()
                if st["fast_track_ticks"] >= 5 and st["slow_keyframe_ticks"] >= 1:
                    break
                time.sleep(0.02)
            time.sleep(0.3)  # let the EMA settle onto the moving object
            t_end = time.monotonic() + 2.4
            while time.monotonic() < t_end:
                objs, ts = daemon.get_scene_objects()
                reds = [o for o in objs if o.label == "red_cube"]
                assert len(reds) == 1, f"expected exactly one red_cube track, got {objs}"
                gt = np.asarray(hal.cube_center_at(ts))
                errors.append(float(np.linalg.norm(np.asarray(reds[0].pos_xyz) - gt)))
                time.sleep(0.05)
            stats = daemon.get_stats()

            # request_keyframe(): forces a synchronous slow refresh on the next tick
            kf_before = stats["slow_keyframe_ticks"]
            daemon.request_keyframe()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and daemon.get_stats()["slow_keyframe_ticks"] <= kf_before:
                time.sleep(0.02)
            assert daemon.get_stats()["slow_keyframe_ticks"] > kf_before
            assert daemon.get_stats()["keyframe_requests"] == 1
        finally:
            daemon.close()

    fast = stats["fast_track_ticks"]
    slow = stats["slow_keyframe_ticks"]
    assert slow >= 2, f"expected periodic slow keyframes, got {slow}"
    assert fast >= 4 * slow and fast >= 30, f"fast={fast} slow={slow}"
    assert stats["mean_fast_track_ms"] < 25.0, f"mean fast tick {stats['mean_fast_track_ms']:.2f} ms"
    assert len(errors) >= 20
    max_err = max(errors)
    assert max_err < 0.015, (
        f"3D tracking error too large between keyframes: max={max_err * 100:.2f} cm, "
        f"median={statistics.median(errors) * 100:.2f} cm"
    )
    # The object really moved several centimetres during the measurement window
    ys = [c[1] for _, c in hal.history]
    assert max(ys) - min(ys) > 0.10


def test_color_depth_backend_never_enables_hybrid_tracking() -> None:
    hal = MockRobotHAL()
    d = PerceptionDaemon(hal, rate_hz=20.0)
    assert d.hybrid_tracking_active is False and d.fast_tracker is None
    d.request_keyframe()  # harmless no-op for non-hybrid backends
    d.measure_once()
    st = d.get_stats()
    assert st["fast_track_ticks"] == 0 and st["slow_keyframe_ticks"] == 0
    d.close()
    off = PerceptionDaemon(hal, segmenter_backend="sam3", sam3_url="http://127.0.0.1:9", hybrid_tracking=False)
    assert off.hybrid_tracking_active is False
    off.close()
    cfg = PerceptionConfig()
    assert cfg.hybrid_tracking is True and cfg.keyframe_interval_s == 0.5


# ---------------------------------------------------------------------------
# 2. Held-object occlusion masking
# ---------------------------------------------------------------------------


def _held_scene() -> tuple[RGBDFrame, dict[str, np.ndarray], np.ndarray, RobotState, CameraCalibration]:
    cal = _look_at_calibration(
        "wrist_down", eye=(0.50, 0.0, 0.62), target=(0.50, 0.0, 0.0), width=200, height=160, fx=200.0, fy=200.0
    )
    plate = _SceneBox("plate", (0.50, 0.0, 0.005), (0.18, 0.18, 0.01), (235, 235, 235))
    bowl = _SceneBox("black_bowl", (0.52, 0.0, 0.14), (0.12, 0.12, 0.05), (40, 40, 40))
    gripper = _SceneBox("gripper", (0.52, 0.0, 0.19), (0.025, 0.05, 0.05), (90, 90, 95), is_robot=True)
    frame, masks = _render_scene_with_masks([plate, bowl, gripper], cal)
    # SAM3-style amodal plate outline (the plate's full footprint, through the hovering bowl)
    _, plate_only = _render_scene_with_masks([plate], cal)
    state = RobotState(
        monotonic_ns=frame.monotonic_ns,
        eef_pose=[0.52, 0.0, 0.16, 1.0, 0.0, 0.0, 0.0],
        eef_vel=[0.0] * 6,
        eef_speed_mps=0.0,
        gripper_width=0.03,
        wrench_6d=[0.0] * 6,
        is_holding_object=True,
    )
    return frame, masks, plate_only["plate"], state, cal


def test_held_object_mask_prevents_overhead_plate_contamination() -> None:
    frame, masks, plate_amodal, state, cal = _held_scene()
    rm = np.asarray(frame.robot_mask, dtype=bool)
    plate_visible = masks["plate"]
    bowl_visible = masks["black_bowl"]
    # Sanity: the bowl hides most of the plate in this camera
    hidden_share = 1.0 - plate_visible.sum() / float(plate_amodal.sum())
    assert hidden_share > 0.55, hidden_share

    assert build_held_object_mask(frame, None) is None
    assert build_held_object_mask(frame, replace(state, is_holding_object=False)) is None

    held_raw = build_held_object_mask(frame, state, dilate_px=0)
    assert held_raw is not None and int((held_raw & plate_visible).sum()) == 0
    held = build_held_object_mask(frame, state)
    assert held is not None and held.shape == plate_amodal.shape and held.dtype == bool
    # Covers the held bowl ...
    assert (held & bowl_visible).sum() >= 0.97 * bowl_visible.sum()
    # ... while leaving the majority of the visible plate rim intact (only 3 px silhouette dilation touches the edge)
    assert (held & plate_visible).sum() < 0.50 * plate_visible.sum()

    # Bug reproduction: without the held mask, plate points come from the bowl (top ~0.165 m)
    pts_bad = back_project_mask(plate_amodal, frame.depth, cal, robot_mask=rm)
    assert float(np.percentile(pts_bad[:, 2], 97)) > 0.10

    eff = rm | held
    pts = back_project_mask(plate_amodal, frame.depth, cal, robot_mask=eff)
    assert len(pts) > 20
    assert float(np.max(pts[:, 2])) < 0.02
    ring = estimate_surrounding_ring_z(plate_amodal, frame.depth, cal, robot_mask=eff)
    assert ring is not None and abs(ring) < 0.005
    pos, bbox, _ = estimate_3d_box_and_centroid(pts, ring_zs=[ring], table_z=0.0)
    assert 0.0 <= pos[2] <= 0.015, pos
    assert pos[2] + 0.5 * bbox[2] <= 0.02, (pos, bbox)

    # End-to-end PerceptionDaemon: SAM3-like segmenter returns amodal plate + visible bowl
    class _FixedSegmenter:
        thread_safe = True

        def segment(self, fr: RGBDFrame, *, expected_labels=None, robot_mask=None) -> list[Detection2D]:
            return [
                Detection2D("plate", plate_amodal.copy(), 0.9, (0.92, 0.92, 0.92), area=int(plate_amodal.sum())),
                Detection2D("black bowl", bowl_visible.copy(), 0.9, (0.16, 0.16, 0.16), area=int(bowl_visible.sum())),
            ]

    class _HoldingHAL(MockRobotHAL):
        def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
            return {"wrist_down": replace(frame, monotonic_ns=now_ns())}

        def get_state(self) -> RobotState:
            return replace(state, monotonic_ns=now_ns())

    def _measure(masking: bool) -> dict[str, SceneObject]:
        cfg = PerceptionConfig(held_object_masking=masking)
        daemon = PerceptionDaemon(_HoldingHAL(), config=cfg, segmenter=_FixedSegmenter(), table_z=0.0)
        try:
            objs, _ = daemon.measure_once()
            objs, _ = daemon.measure_once()  # 2nd tick: held label known from the registry
        finally:
            daemon.close()
        return {o.label: o for o in objs}

    good = _measure(True)
    plate_obj = good["plate"]
    plate_top = plate_obj.pos_xyz[2] + 0.5 * plate_obj.bbox_xyz[2]
    assert 0.0 <= plate_obj.pos_xyz[2] <= 0.015 and plate_top <= 0.02, plate_obj
    # The held bowl itself is still measured up in the gripper
    assert good["black bowl"].pos_xyz[2] > 0.10

    bad = _measure(False)
    bad_top = bad["plate"].pos_xyz[2] + 0.5 * bad["plate"].bbox_xyz[2]
    assert bad_top > 0.10, "Without held masking the plate should be contaminated (bug repro)"


# ---------------------------------------------------------------------------
# 3. Hardened surrounding ring z at a table edge
# ---------------------------------------------------------------------------


def test_surrounding_ring_z_rejects_table_edge_drop_background() -> None:
    floor_z = -0.8
    # Table top (z = 0) covers only x <= 0.60 and y <= 0.0: the cube sits at the table corner
    table = _SceneBox("table", (0.30, -0.30, -0.025), (0.60, 0.60, 0.05), (199, 199, 204))
    cube = _SceneBox("red_cube", (0.575, -0.025, 0.025), (0.05, 0.05, 0.05), (230, 25, 25))
    cal = _look_at_calibration(
        "overhead", eye=(0.575, -0.025, 0.60), target=(0.575, -0.025, 0.0), width=200, height=160, fx=220.0, fy=220.0
    )
    frame, masks = _render_scene_with_masks([table, cube], cal, table_z=floor_z)
    cube_mask = masks["red_cube"]

    # Verify the ring band really sees the far floor in a large share of its pixels
    import cv2

    m_u8 = cube_mask.astype(np.uint8)
    near = cv2.dilate(m_u8, np.ones((5, 5), np.uint8)).astype(bool)
    far = cv2.dilate(m_u8, np.ones((17, 17), np.uint8)).astype(bool)
    band = far & ~near
    band_depth = frame.depth[band]
    floor_share = float(np.mean(band_depth > 0.60 + 0.5))
    assert floor_share > 0.35, f"floor share in ring band only {floor_share:.2f}"

    ring = estimate_surrounding_ring_z(cube_mask, frame.depth, cal)
    assert ring is not None and abs(ring - 0.0) < 0.005, f"ring_z={ring}"

    pts = back_project_mask(cube_mask, frame.depth, cal)
    pos, bbox, _ = estimate_3d_box_and_centroid(pts, ring_zs=[ring], table_z=0.0)
    assert abs(pos[2] - 0.025) < 0.006 and abs(bbox[2] - 0.05) < 0.006

    # A cube on a pillar exactly its own footprint: every ring pixel is far floor -> None
    pillar = _SceneBox("pillar", (0.575, -0.025, -0.40), (0.05, 0.05, 0.80), (120, 120, 120))
    frame_p, masks_p = _render_scene_with_masks([pillar, cube], cal, table_z=floor_z)
    assert estimate_surrounding_ring_z(masks_p["red_cube"], frame_p.depth, cal) is None


# ---------------------------------------------------------------------------
# 4. Spatial relation disambiguation
# ---------------------------------------------------------------------------


def _obj(obj_id: str, label: str, pos: tuple[float, float, float], bbox: tuple[float, float, float]) -> SceneObject:
    return SceneObject(
        obj_id=obj_id,
        label=label,
        pos_xyz=pos,
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=bbox,
        conf=0.9,
        age_ms=0,
        status="tracked",
    )


def test_spatial_relation_disambiguation_two_bowls() -> None:
    bowl_a = _obj("track_black_bowl_1", "black bowl", (0.50, -0.10, 0.03), (0.11, 0.11, 0.05))
    bowl_b = _obj("track_black_bowl_2", "black bowl", (0.40, 0.20, 0.09), (0.11, 0.11, 0.05))
    plate = _obj("track_plate_1", "plate", (0.50, -0.22, 0.008), (0.18, 0.18, 0.016))
    ramekin = _obj("track_ramekin_1", "ramekin", (0.50, 0.02, 0.02), (0.07, 0.07, 0.04))
    cookie_box = _obj("track_cookie_box_1", "cookie box", (0.40, 0.20, 0.03), (0.14, 0.08, 0.06))
    scene = [bowl_b, plate, cookie_box, bowl_a, ramekin]
    bowls = [bowl_b, bowl_a]

    def pick(query: str, objs=None) -> SceneObject:
        ranked = disambiguate_scene_objects(objs if objs is not None else scene, query, all_objects=scene)
        assert ranked, query
        assert all(o.label == "black bowl" for o in ranked), (query, ranked)
        return ranked[0]

    assert pick("left black bowl").obj_id == bowl_a.obj_id  # min y
    assert pick("right black bowl").obj_id == bowl_b.obj_id  # max y
    assert pick("black bowl between plate and ramekin").obj_id == bowl_a.obj_id
    assert pick("akita black bowl between the plate and the ramekin").obj_id == bowl_a.obj_id
    assert pick("black bowl next to ramekin").obj_id == bowl_a.obj_id
    assert pick("black bowl on cookie box").obj_id == bowl_b.obj_id
    assert pick("the black bowl on top of the cookie box").obj_id == bowl_b.obj_id
    # Full LIBERO instruction: the trailing "place it on the plate" clause must not leak in
    assert (
        pick("pick up the black bowl between the plate and the ramekin and place it on the plate").obj_id
        == bowl_a.obj_id
    )
    assert pick("pick up the black bowl on the cookie box and place it on the plate").obj_id == bowl_b.obj_id
    # Pre-filtered candidate list + generic head noun
    assert pick("front bowl", bowls).obj_id == bowl_a.obj_id  # max x
    assert pick("back bowl", bowls).obj_id == bowl_b.obj_id  # min x
    assert pick("black bowl near the plate").obj_id == bowl_a.obj_id
    # Deterministic: same answer regardless of input order
    assert pick("right black bowl", [bowl_a, bowl_b]).obj_id == pick("right black bowl", [bowl_b, bowl_a]).obj_id
    # center: closest to the workspace median XY
    ranked_center = disambiguate_scene_objects(scene, "black bowl from table center", all_objects=scene)
    med = np.median(np.asarray([o.pos_xyz[:2] for o in scene]), axis=0)
    exp = min(bowls, key=lambda o: float(np.linalg.norm(np.asarray(o.pos_xyz[:2]) - med)))
    assert ranked_center[0].obj_id == exp.obj_id
    # Reference phrase with its own positional cue: "next to the right plate"
    plate_r = _obj("track_plate_2", "plate", (0.42, 0.33, 0.008), (0.18, 0.18, 0.016))
    scene2 = scene + [plate_r]
    r = disambiguate_scene_objects(scene2, "black bowl next to the right plate", all_objects=scene2)
    assert r[0].obj_id == bowl_b.obj_id
    r = disambiguate_scene_objects(scene2, "black bowl next to the left plate", all_objects=scene2)
    assert r[0].obj_id == bowl_a.obj_id
    assert disambiguate_scene_objects([], "left bowl") == []


# ---------------------------------------------------------------------------
# 5. Generic label compatibility & flat-surface detection (no toy hardcodes)
# ---------------------------------------------------------------------------


def test_generic_label_compat_and_flat_surface_detection() -> None:
    assert labels_compatible("green_cube", "green_cylinder")
    assert labels_compatible("black_bowl", "black bowl")
    assert labels_compatible("Red Block", "red_cube")
    assert not labels_compatible("red_cube", "green_cube")
    assert not labels_compatible("plate", "bowl")
    assert not labels_compatible("cookie box", "cookie cube")  # "box" is a container, not a primitive solid

    rng = np.random.default_rng(3)
    cam_o = np.array([0.95, 0.0, 0.62])
    # Any thin patch lying on the table is flat, whatever its label ("place mat", "goal area", ...)
    mat_pts = np.column_stack(
        [rng.uniform(0.40, 0.52, 300), rng.uniform(-0.06, 0.06, 300), rng.uniform(0.0, 0.004, 300)]
    )
    # The top-only face of a 5 cm cube is thin too, but far above its support: NOT flat
    top_pts = np.column_stack(
        [rng.uniform(0.40, 0.45, 200), rng.uniform(0.10, 0.15, 200), rng.uniform(0.049, 0.051, 200)]
    )
    dets = [
        ViewDetection3D("agentview", "place mat", 0.9, (0.2, 0.6, 0.3), mat_pts, cam_o, ring_z=0.0),
        ViewDetection3D("agentview", "wooden block", 0.9, (0.6, 0.4, 0.2), top_pts, cam_o, ring_z=0.0),
    ]
    fused = {f.label: f for f in fuse_multiview_detections(dets, table_z=0.0)}
    mat = fused["place mat"]
    assert mat.bbox_xyz[2] <= 0.015 and mat.pos_xyz[2] <= 0.01
    blk = fused["wooden block"]
    assert abs(blk.pos_xyz[2] - 0.025) < 0.006 and abs(blk.bbox_xyz[2] - 0.05) < 0.006


# ---------------------------------------------------------------------------
# 6. Regression: placement descent must never erase destination zones/cubes
# ---------------------------------------------------------------------------


def test_held_object_mask_preserves_destination_zone_during_descent_mujoco_and_libero() -> None:
    """Vertical cylinder + table_z clamp never erases tabletop zones/plates at table_z=0.0 or 0.90."""
    for table_z in (0.0, 0.90):
        cal = _look_at_calibration(
            "agentview",
            eye=(0.95, 0.0, table_z + 0.55),
            target=(0.50, 0.0, table_z),
            width=200,
            height=160,
            fx=220.0,
            fy=220.0,
        )
        zone = _SceneBox("blue_zone", (0.50, 0.0, table_z + 0.003), (0.14, 0.14, 0.006), (30, 60, 220))
        held_cube = _SceneBox("red_cube", (0.50, 0.0, table_z + 0.055), (0.048, 0.048, 0.048), (220, 35, 35))
        frame, masks = _render_scene_with_masks([zone, held_cube], cal, table_z=table_z)
        state = RobotState(
            monotonic_ns=frame.monotonic_ns,
            eef_pose=[0.50, 0.0, table_z + 0.055, 1.0, 0.0, 0.0, 0.0],
            eef_vel=[0.0] * 6,
            eef_speed_mps=0.0,
            gripper_width=0.045,
            wrench_6d=[0.0] * 6,
            is_holding_object=True,
        )
        held_raw = build_held_object_mask(frame, state, table_z=table_z, dilate_px=0)
        assert held_raw is not None
        # Zero pixels of the destination zone on the table are masked
        assert int((held_raw & masks["blue_zone"]).sum()) == 0
        # The descending held cube itself IS masked
        assert (held_raw & masks["red_cube"]).sum() >= 0.95 * masks["red_cube"].sum()


def test_daemon_stacking_descent_does_not_erase_destination_cube() -> None:
    """When the held cube is segmented in 2D, intersecting with its dilated mask preserves the target cube."""
    cal = _look_at_calibration(
        "agentview",
        eye=(0.95, 0.0, 0.55),
        target=(0.50, 0.0, 0.03),
        width=200,
        height=160,
        fx=220.0,
        fy=220.0,
    )
    blue_cube = _SceneBox("blue_cube", (0.50, 0.0, 0.024), (0.048, 0.048, 0.048), (30, 60, 220))
    red_cube = _SceneBox("red_cube", (0.50, 0.0, 0.085), (0.048, 0.048, 0.048), (220, 35, 35))
    frame, masks = _render_scene_with_masks([blue_cube, red_cube], cal, table_z=0.0)
    state = RobotState(
        monotonic_ns=frame.monotonic_ns,
        eef_pose=[0.50, 0.0, 0.085, 1.0, 0.0, 0.0, 0.0],
        eef_vel=[0.0] * 6,
        eef_speed_mps=0.0,
        gripper_width=0.045,
        wrench_6d=[0.0] * 6,
        is_holding_object=True,
    )

    class _StackSegmenter:
        thread_safe = True

        def segment(self, fr: RGBDFrame, *, expected_labels=None, robot_mask=None) -> list[Detection2D]:
            return [
                Detection2D("blue_cube", masks["blue_cube"].copy(), 0.9, (0.12, 0.24, 0.86), area=int(masks["blue_cube"].sum())),
                Detection2D("red_cube", masks["red_cube"].copy(), 0.9, (0.86, 0.14, 0.14), area=int(masks["red_cube"].sum())),
            ]

    class _StackHAL(MockRobotHAL):
        def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
            return {"agentview": replace(frame, monotonic_ns=now_ns())}

        def get_state(self) -> RobotState:
            return replace(state, monotonic_ns=now_ns())

    def _run(masking: bool) -> dict[str, SceneObject]:
        daemon = PerceptionDaemon(
            _StackHAL(),
            config=PerceptionConfig(held_object_masking=masking),
            segmenter=_StackSegmenter(),
            table_z=0.0,
        )
        try:
            objs, _ = daemon.measure_once()
            objs, _ = daemon.measure_once()
        finally:
            daemon.close()
        return {o.label: o for o in objs}

    with_mask = _run(True)
    no_mask = _run(False)
    assert "blue_cube" in with_mask and "red_cube" in with_mask
    # Held masking must not shift or erase the destination blue_cube relative to unmasked view
    for axis in range(3):
        assert abs(with_mask["blue_cube"].pos_xyz[axis] - no_mask["blue_cube"].pos_xyz[axis]) < 0.008
    assert with_mask["red_cube"].pos_xyz[2] > 0.06
