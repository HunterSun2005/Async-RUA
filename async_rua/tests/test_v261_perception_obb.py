"""Phase A geometry and keyframe publication regressions, using synthetic RGB-D."""
from __future__ import annotations

import json
import math
import threading
from dataclasses import replace

import httpx
import numpy as np
import pytest

from async_rua.contracts import CameraCalibration, RGBDFrame, SceneObject, now_ns
from async_rua.contracts.mocks import MockRobotHAL
from async_rua.contracts.types_v3 import SceneObjectV3
from async_rua.perception_daemon import (
    Detection2D, FastMaskTracker3D, ObjectRegistry, PerceptionConfig, PerceptionDaemon,
    Sam3Segmenter, ViewDetection3D, extract_query_labels_from_instruction,
    fuse_multiview_detections, sam3_image_id,
)
from async_rua.perception_daemon.affordance import compute_affordances, enrich_scene
from async_rua.perception_daemon.gpu_lease import GpuLease, GpuPhase
from async_rua.perception_daemon.sam3_fast_server import encode_mask_packbits
from async_rua.perception_daemon.spatial_graph import SpatialFrame, annotate_relations


def _box(angle=0., x=.4):
    u, v = np.meshgrid(np.linspace(-.06, .06, 30), np.linspace(-.015, .015, 10))
    c, s = math.cos(angle), math.sin(angle)
    return np.column_stack(((x + c*u - s*v).ravel(), (s*u + c*v).ravel(), np.full(u.size, .04)))


def _view(pts, label="box", cam="agentview", ring=0.):
    return ViewDetection3D(cam, label, .92, (.8, .3, .2), pts, np.array([.4, 0., .8]), ring)


def _obj(label="bowl"):
    return SceneObject("id", label, (.4, 0., .06), (0., 0., 0., 1.), (.16, .14, .12), .9, 0, "tracked")


@pytest.mark.parametrize("degrees", [0, 45, 90, -35])
def test_rotated_box_narrow_jaw_in_registry_and_affordances(degrees):
    angle = math.radians(degrees)
    pts = _box(angle)
    view = _view(pts)
    assert view.points_xyz == _view(pts.copy()).points_xyz
    assert len(view.points_xyz) == 128
    # A higher-scoring but sparsely sampled second view should not shrink the grasp.
    partial = replace(_view(pts[90:150], cam="wrist"), score=.95)
    obs, = fuse_multiview_detections([view, partial])
    assert obs.views == ["agentview", "wrist"]
    assert obs.points_xyz == view.points_xyz
    assert 3 <= len(obs.contour_xy) <= 32
    registry = ObjectRegistry()
    registry.update([obs], 1)
    tracked, = registry.get_objects()
    assert isinstance(tracked, SceneObjectV3)
    enriched, = enrich_scene([tracked])
    for obj in (tracked, enriched):
        assert obj.obb_size_xy == pytest.approx((.03, .12), abs=1e-6)
        assert obj.points_xyz == obs.points_xyz
        assert obj.contour_xy == obs.contour_xy
        assert obj.obb_yaw_rad == obs.obb_yaw_rad
    for obj in (enriched, compute_affordances(_obj("box"), points=pts)):
        assert obj.grasp_width == pytest.approx(.03, abs=1e-6)
        assert math.sin(obj.grasp_yaw - angle) == pytest.approx(0., abs=1e-5)
        assert obj.grasp_yaw_conf >= .8
        assert obj.grasp_yaw == obj.obb_yaw_rad
    if degrees == 45:
        assert min(np.ptp(pts[:, :2], axis=0)) > 3 * enriched.grasp_width
    changed, = fuse_multiview_detections([_view(_box(angle + .2))])
    registry.update([changed], 2)
    assert registry.get_object(tracked.obj_id).points_xyz == changed.points_xyz


def test_measured_contour_height_and_camera_rims():
    # Diamond rays at 45 degrees hit edge midpoints, far inside the AABB corners.
    obj = SceneObjectV3.from_v1(_obj(), short_id="o4")
    obj.contour_xy = ((.46, 0.), (.4, .06), (.34, 0.), (.4, -.06))
    obj.points_xyz = tuple((.4, 0., z) for z in [.07] * 92 + [.08] * 7 + [.7])
    out = compute_affordances(obj)
    assert out.top_z == pytest.approx(.08)
    assert out.rim_z == pytest.approx(.07 - .012)
    assert out.anchors["top"][2] == pytest.approx(.08)
    assert out.anchors["center"][2] == pytest.approx(.04)
    assert out.anchors["grip"][2] == pytest.approx(.055)
    for relative, cardinal, u, v in (("front", "east", 1, 0), ("back", "west", -1, 0),
                                     ("right", "north", 0, 1), ("left", "south", 0, -1)):
        assert out.anchors["rim_" + relative] == out.anchors["rim_" + cardinal]
        assert out.anchors["rim_" + cardinal] == pytest.approx((.4 + u*.056, v*.056, .058))
    a = 1/math.sqrt(2)
    tilted = compute_affordances(obj, camera_axes=SpatialFrame((a, a), (-a, a)))
    r = .03 - .004*a
    assert tilted.anchors["rim_right"] == pytest.approx((.4+r, r, .058))
    assert tilted.anchors["rim_front"] == pytest.approx((.4+r, -r, .058))
    assert tilted.anchors["rim"] == tilted.anchors["rim_nearest"]


def test_compact_hull_and_upper_lip_from_points_only():
    t = np.linspace(0, 2*math.pi, 512, endpoint=False)
    lip = np.column_stack((.4+.05*np.cos(t), .05*np.sin(t), np.full_like(t, .08)))
    base = (.4, 0., .02) + (lip - (.4, 0., .08)) * 1.4
    pts = np.vstack((base, lip))
    view = _view(pts, "mug")
    assert 3 <= len(view.contour_xy) <= 32
    out = compute_affordances(_obj("mug"), points=pts)
    assert out.anchors["rim_east"] == pytest.approx((.446, 0., .064), abs=.001)
    assert out.grasp_yaw_conf == 0.
    legacy = compute_affordances(_obj("mug"))
    assert legacy.top_z == pytest.approx(.12)
    assert legacy.grasp_width == pytest.approx(.14)
    assert legacy.anchors["rim_east"] == pytest.approx((.476, 0., .104))
    assert legacy.anchors["rim_front"] == legacy.anchors["rim_east"]


def test_workspace_discards_ghosts_before_grouping_and_elevated_bowl_uses_ring():
    bounds = {"x": (.05, .8), "y": (-.4, .4), "z": (0., .2)}
    ghosts = [_view(_box(x=x), cam=f"wall{i}") for i, x in enumerate([.022, -.854])]
    assert len(fuse_multiview_detections(ghosts)) == 2
    assert not fuse_multiview_detections(ghosts, workspace_bounds=bounds)
    # The near wall and a valid view are within the fusion gate.
    real = _view(_box(x=.078))
    obs, = fuse_multiview_detections([real, *ghosts], workspace_bounds=bounds)
    assert obs.views == ["agentview"]
    assert obs.pos_xyz[0] == pytest.approx(.078)
    pts = _box()
    pts[:, 2] = .08
    pts[::10, 2] = .005
    bowl, = fuse_multiview_detections([_view(pts, "black bowl", ring=.032)])
    assert bowl.bbox_xyz[2] == pytest.approx(.048)
    assert bowl.pos_xyz[2] - bowl.bbox_xyz[2]/2 == pytest.approx(.032)


def test_peak_conf_and_occlusion_floors_expire():
    registry = ObjectRegistry(stale_timeout_ms=1000)
    obs, = fuse_multiview_detections([_view(_box())])
    registry.update([obs], 0)
    registry.update([replace(obs, conf=.12)], 10_000_000)
    obj, = registry.get_objects()
    assert registry._tracks[obj.obj_id].peak_conf == pytest.approx(.92)
    for age in [5, 400, 999, 1000]:
        registry.update([], (age+10)*1_000_000)
        hidden, = registry.get_objects()
        assert hidden.status == "occluded"
        assert hidden.conf == pytest.approx(.35)
        assert hidden.points_xyz == obs.points_xyz
    registry.update([], 1_011_000_000)
    expired, = registry.get_objects()
    assert expired.status == "stale" and expired.conf < .30
    registry.reset()
    registry.update([replace(obs, conf=.35)], 0)
    registry.update([], 1_000_000_000)
    assert registry.get_objects()[0].conf == pytest.approx(.20)


def _frame(cam="agentview", x=.4):
    extr = np.eye(4)
    extr[:3, 3] = (x, 0., 1.)
    cal = CameraCalibration(cam, 64, 64, 300., 300., 32., 32., extr.tolist())
    return RGBDFrame(cam, now_ns(), np.full((64, 64, 3), 110, np.uint8),
                     np.full((64, 64), .96, np.float32), b"", cal)


class _Segmenter:
    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self.resume = threading.Event()
        self.cache_resets = 0

    def reset_episode_cache(self):
        self.cache_resets += 1

    def segment(self, frame, **kwargs):
        self.calls.append((frame.cam_name, threading.get_ident()))
        if len(self.calls) > 1:
            self.started.set()
            assert self.resume.wait(2.)
        mask = np.zeros_like(frame.depth, bool)
        mask[25:40, 20:45] = True
        label = "seed" if len(self.calls) == 1 else "new"
        return [Detection2D(label, mask, .93, (.5, .5, .5), area=int(mask.sum()))]


@pytest.mark.parametrize("hybrid", [True, False])
def test_keyframe_worker_publishes_without_another_tick_and_respects_prefill(hybrid):
    hal, segmenter, lease = MockRobotHAL(), _Segmenter(), GpuLease()
    frames = {cam: _frame(cam) for cam in ("agentview", "wrist")}
    daemon = PerceptionDaemon(hal, segmenter_backend="sam3", segmenter=segmenter,
                              gpu_lease=lease, keyframe_interval_s=60., hybrid_tracking=hybrid)
    try:
        lease.set_phase(GpuPhase.PREFILL)
        assert not lease.may_submit(urgent=True)
        assert lease.may_submit(urgent=True, allow_during_prefill=True)
        daemon._process_frames(frames, hal.get_state(), allow_fast=True)
        assert daemon._seeded.is_set()
        assert set(daemon.latest_frames()) == {"agentview", "wrist"}
        before = daemon.keyframe_seq
        daemon.request_keyframe()
        assert not segmenter.started.wait(.025)
        lease.set_phase(GpuPhase.IDLE)
        assert segmenter.started.wait(.5)
        assert daemon._tick_lock.acquire(timeout=.1)
        daemon._tick_lock.release()
        assert not daemon.wait_for_keyframe(before, timeout_s=.01)
        assert [cam for cam, _ in segmenter.calls] == ["agentview", "agentview"]
        assert segmenter.calls[-1][1] != threading.get_ident()
        segmenter.resume.set()
        assert daemon.wait_for_keyframe(before)
        assert daemon.wait_for_keyframe(timeout_s=0)
        assert not daemon.wait_for_keyframe(timeout_s=0)
        assert not daemon.wait_for_keyframe(daemon.keyframe_seq, timeout_s=0)
        for objects in (daemon.registry.get_objects(), daemon.get_scene_objects()[0],
                        daemon.get_snapshot(0).scene_objects):
            fresh, = [o for o in objects if o.label == "new"]
            assert fresh.status == "tracked" and fresh.obb_size_xy[0] > .02
        daemon.reset()
        assert segmenter.cache_resets == 1
        assert daemon.keyframe_seq > before
    finally:
        segmenter.resume.set()
        daemon.close()


def test_release_only_and_reset_during_http():
    hal, segmenter = MockRobotHAL(), _Segmenter()
    daemon = PerceptionDaemon(hal, segmenter_backend="sam3", segmenter=segmenter, keyframe_interval_s=60.)
    state = hal.get_state()
    try:
        assert FastMaskTracker3D().max_misses == 20
        for holding in (False, True):
            daemon._process_frames({"agentview": _frame()}, replace(state, is_holding_object=holding),
                                   allow_fast=True)
        assert daemon._keyframe_future is None
        before = daemon.keyframe_seq
        daemon._process_frames({"agentview": _frame()}, state, allow_fast=True)
        assert segmenter.started.wait(.5)
        future = daemon._keyframe_future
        daemon.reset()
        segmenter.resume.set()
        future.result(timeout=1.)
        assert daemon.keyframe_seq == before
        assert not daemon.registry.get_objects()
    finally:
        segmenter.resume.set()
        daemon.close()


def test_multicamera_opt_in_parallel_seed_and_flush():
    hal = MockRobotHAL()
    cameras = []
    both_running = threading.Barrier(2)

    class ParallelSegmenter:
        thread_safe = True

        def segment(self, frame, **kwargs):
            cameras.append(frame.cam_name)
            both_running.wait(timeout=1.)
            mask = np.zeros_like(frame.depth, bool)
            mask[15:40, 10:45] = True
            return [Detection2D("box", mask, .85, (.4, .4, .4), area=int(mask.sum()))]

    cfg = PerceptionConfig(segmenter_backend="sam3", seed_agentview_only=False)
    daemon = PerceptionDaemon(hal, config=cfg, segmenter=ParallelSegmenter())
    try:
        frames = {cam: _frame(cam) for cam in ("agentview", "wrist")}
        daemon._process_frames(frames, hal.get_state(), allow_fast=True)
        obj, = daemon.registry.get_objects()
        assert obj.conf == pytest.approx(1 - .15**2)
        daemon.request_keyframe()
        assert daemon.wait_for_keyframe()
        assert sorted(cameras) == ["agentview", "agentview", "wrist", "wrist"]
    finally:
        daemon.close()


def test_prefill_timeout_defers_urgent_work_until_next_tick():
    hal, segmenter, lease = MockRobotHAL(), _Segmenter(), GpuLease()
    segmenter.resume.set()
    daemon = PerceptionDaemon(hal, segmenter_backend="sam3", segmenter=segmenter,
                              gpu_lease=lease, keyframe_interval_s=60.)
    try:
        daemon._process_frames({"agentview": _frame()}, hal.get_state(), allow_fast=True)
        lease.set_phase("PREFILL")
        daemon.request_keyframe()
        daemon._keyframe_future.result(timeout=.6)
        assert not segmenter.started.is_set()
        lease.set_phase("IDLE")
        daemon._process_frames({"agentview": _frame()}, hal.get_state(), allow_fast=True)
        assert daemon.wait_for_keyframe()
        assert segmenter.started.is_set()
        lease.set_phase("DECODE")
        assert lease.may_submit()
    finally:
        daemon.close()


def test_workspace_applies_to_seed_and_explicit_wrist_probe():
    hal, segmenter = MockRobotHAL(), _Segmenter()
    segmenter.resume.set()
    config = PerceptionConfig(segmenter_backend="sam3", workspace_bounds={"x": (.05, .8)})
    daemon = PerceptionDaemon(hal, segmenter=segmenter, config=config)
    try:
        daemon._process_frames({"agentview": _frame(x=.022)}, hal.get_state(), allow_fast=True)
        assert not daemon.registry.get_objects()
        assert not daemon.probe_3d(frame=_frame("wrist", -.854))
        assert daemon.probe_3d(frame=_frame("wrist", .4))
        assert [cam for cam, _ in segmenter.calls] == ["agentview", "wrist", "wrist"]
    finally:
        daemon.close()


@pytest.mark.parametrize("text, labels", [
    ("turn on the stove’s burner", ["stove", "burner"]),
    ("open the cabinet’s middle drawer", ["cabinet", "drawer"]),
    ("turn the stove‘s knob", ["stove", "knob"]),
    ("black bowl not on the ramekin", ["black bowl", "ramekin"]),
    ("black bowl never on the ramekin", ["black bowl", "ramekin"]),
    ("black bowl without", ["black bowl"]),
])
def test_prompt_hygiene(text, labels):
    assert extract_query_labels_from_instruction(text) == labels


def test_episode_cache_retries_only_missing_winners():
    frame = _frame()
    batches = []
    available = {"mug": 5, "small bowl": 35}

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "capabilities": ["segment_batch", "packbits"]})
        if req.url.path == "/image":
            return httpx.Response(200, json={"image_id": sam3_image_id(frame.rgb)})
        assert req.url.path == "/segment_batch"
        texts = json.loads(req.content)["texts"]
        batches.append(texts)
        results = {}
        for text in texts:
            if text in available:
                mask = np.zeros_like(frame.depth, bool)
                x = available[text]
                mask[5:20, x:x+10] = True
                results[text] = [dict(score=.9, mask_b64=encode_mask_packbits(mask),
                                      mask_format="packbits", shape=list(mask.shape))]
        return httpx.Response(200, json={"results": results})

    with Sam3Segmenter(transport=httpx.MockTransport(handler), prompt_fallback=True,
                       default_prompts=["red mug", "ramekin"]) as sam:
        assert [d.label for d in sam.segment(frame)] == ["red mug", "ramekin"]
        seed = batches.copy()
        batches.clear()
        assert len(sam.segment(frame)) == 2
        assert batches == [["mug", "small bowl"]]
        batches.clear()
        available["red mug"] = available.pop("mug")
        assert len(sam.segment(frame)) == 2
        assert batches == [["mug", "small bowl"], ["red mug"]]
        batches.clear()
        assert len(sam.segment(frame)) == 2
        assert batches == [["red mug", "small bowl"]]
        batches.clear()
        sam.reset_episode_cache()
        assert len(sam.segment(frame)) == 2
        assert batches == seed


def test_spatial_t3_occluded_cookies_box_support():
    bowl = compute_affordances(replace(_obj(), pos_xyz=(.47, 0., .079), bbox_xyz=(.11, .11, .06)), "o1")
    box = compute_affordances(replace(_obj("cookies box"), pos_xyz=(.4, .04, .015),
                                     bbox_xyz=(.05, .04, .03), status="occluded"), "o2")
    annotate_relations([bowl, box])
    assert "on:o2" in bowl.relations
    for position in ((.47, 0., .11), (.51, 0., .079)):
        bowl.pos_xyz = position
        annotate_relations([bowl, box])
        assert "on:o2" not in bowl.relations
