"""Batch 3B regression checks and warmed CPU timings. Run with -s for measurements."""

from __future__ import annotations

import base64
import json
import statistics
import time
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest

from async_rua.contracts.types import CameraCalibration, RGBDFrame
from async_rua.eval import video
from async_rua.perception_daemon import (
    Detection2D,
    DropOldestFrameBuffer,
    FastMaskTracker3D,
    Sam3Segmenter,
    ViewDetection3D,
    back_project_mask,
    back_project_pixels,
    estimate_surrounding_ring_z,
    fuse_multiview_detections,
    sam3_image_id,
)
from async_rua.perception_daemon.geometry_3d import _fast_quantile_bounds
from async_rua.perception_daemon.sam3_fast_server import (
    LRUGpuStateCache,
    _server_types,
    decode_mask_packbits,
    encode_mask_packbits,
)
from async_rua.sim_wallclock.fr3_workcell_adapter import Fr3WorkcellWallClockHAL


def _frame(size=65, cam="agentview", offset=0):
    pose = np.eye(4)
    pose[:3, 3] = (offset, 0, 1)
    cal = CameraCalibration(cam, size, size, 900, 900, size / 2, size / 2, pose.tolist())
    return RGBDFrame(cam, 1, np.zeros((size, size, 3), np.uint8), np.ones((size, size), np.float32), b"", cal)


def test_packbits_and_state_lru():
    mask = np.random.default_rng(93).random((71, 83)) > 0.65
    packed = encode_mask_packbits(mask)
    assert base64.b64decode(packed) == np.packbits(mask.ravel()).tobytes()
    decoded = decode_mask_packbits(packed, list(mask.shape))
    assert decoded.dtype == bool
    np.testing.assert_array_equal(mask, decoded)
    with pytest.raises(ValueError):
        decode_mask_packbits(packed, (2, 2))

    cache = LRUGpuStateCache(capacity=2)
    state = object()
    cache.put("a", state)
    cache.put("b", object())
    assert cache.get("a") is state
    cache.put("c", object())
    assert len(cache) == 2 and cache.get("b") is None
    assert cache.get("a") is state and cache.get("c") is not None


def test_server_batch_reuses_fpn_and_text_cache():
    """Run harness scoring on CPU with a tiny stand-in backbone and no weights."""
    torch = pytest.importorskip("torch")
    from harness.services import sam3_server as base

    engine_type, service_type = _server_types(base)
    engine = engine_type.__new__(engine_type)
    engine.states = LRUGpuStateCache()
    engine.tap = SimpleNamespace()
    engine._blank = {(16, 16): object()}
    engine._text, engine._text_cap = OrderedDict(), 10
    engine._autocast = nullcontext
    engine.gpu_name, engine.bf16_values = "cpu", 0
    engine.trim = lambda slack: None
    engine.memory = lambda: {"torch_alloc_mb": 0}
    image_calls, text_calls = [], []

    def set_image(image):
        image_calls.append(image)
        engine.tap.recorded = []
        return {"backbone_out": {"vision": len(image_calls)}}

    def forward_text(texts, device):
        text_calls.extend(texts)
        return {"language_features": texts, "language_mask": None}

    def grounding(backbone_out, **kwargs):
        assert "vision" in backbone_out and "language_features" in backbone_out
        mask = -torch.ones(1, 1, 16, 16)
        mask[:, :, 3:9, 4:12] = 1
        return {"presence_logit_dec": torch.ones(1, 1), "pred_logits": torch.ones(1, 1, 1),
                "pred_masks": mask}

    engine.proc = SimpleNamespace(set_image=set_image, find_stage=None)
    engine.model = SimpleNamespace(backbone=SimpleNamespace(forward_text=forward_text),
                                   forward_grounding=grounding, _get_dummy_prompt=lambda: None)
    engine.interpolate = torch.nn.functional.interpolate
    service = service_type(engine, 8, 1024, "test")
    service.process_mb = lambda: 0
    try:
        health, _ = service.get_health({})
        assert health["ok"] and health["capabilities"] == ["segment_batch", "packbits"]

        def upload(value):
            rgb = np.full((16, 16, 3), value, np.uint8)
            body = {"rgb_b64": base64.b64encode(rgb).decode(), "shape": [16, 16]}
            return service.post_image(body)[0]["image_id"]

        a, b = upload(1), upload(2)
        request = {"image_id": a, "texts": ["plate", "cup", "plate"]}
        data, _ = service.post_segment_batch(request)
        assert list(data["results"]) == ["plate", "cup"]
        entry, = data["results"]["plate"]
        assert entry["bbox"] == [4, 3, 11, 8]
        assert decode_mask_packbits(entry["mask_b64"], entry["shape"]).sum() == 48
        upload(3)  # b was least recently used
        data, _ = service.post_segment_batch({**request, "mask_format": "png"})
        assert base64.b64decode(data["results"]["cup"][0]["mask_b64"]).startswith(b"\x89PNG")
        assert len(image_calls) == 3
        service.post_segment_batch({**request, "image_id": b})
        assert len(image_calls) == 4  # only one replay for both prompts
        assert text_calls == ["plate", "cup"]
    finally:
        service.gpu.shutdown()


def test_batch_direct_and_unmatched_fallback():
    frame = _frame()
    key = sam3_image_id(frame.rgb)
    calls = []
    batches = []

    def handler(req):
        calls.append(req.url.path)
        if req.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "capabilities": ["segment_batch", "packbits"]})
        if req.url.path == "/image":
            return httpx.Response(200, json={"image_id": key})
        assert req.url.path == "/segment_batch"
        body = json.loads(req.content)
        assert body["mask_format"] == "packbits" and body["image_id"] == key
        batches.append(body["texts"])
        results = {}
        for text in body["texts"]:
            results[text] = []
            if text in ("red mug", "plate", "small bowl"):
                x = {"red mug": 3, "plate": 23, "small bowl": 43}[text]
                mask = np.zeros(frame.depth.shape, bool)
                mask[5:17, x:x+12] = True
                results[text].append({"score": 0.9, "mask_b64": encode_mask_packbits(mask),
                                      "shape": list(mask.shape), "mask_format": "packbits",
                                      "bbox": [x, 5, x+11, 16]})
        return httpx.Response(200, json={"image_id": key, "results": results})

    with Sam3Segmenter(transport=httpx.MockTransport(handler), prompt_fallback=True) as client:
        dets = client.segment(frame, expected_labels=["red_mug", "plate", "red mug"])
        assert batches == [["red mug", "mug", "plate"]]
        assert [(d.label, d.area) for d in dets] == [("red_mug", 144), ("plate", 144)]
        assert dets[0].bbox_2d == (3, 5, 14, 16) and dets[0].mask[5, 3]
        dets = client.segment(frame, expected_labels=["ramekin", "red mug"])
        assert batches[1:] == [["ramekin", "red mug", "mug"], ["small bowl", "cup", "bowl"]]
        assert [d.label for d in dets] == ["ramekin", "red mug"]
        assert calls.count("/health") == calls.count("/image") == 1


@pytest.mark.parametrize("status", [None, 404, 405, 200])
def test_legacy_and_png_batch_negotiation(status):
    frame = _frame()
    mask = np.zeros(frame.depth.shape, np.uint8)
    mask[4:10, 8:22] = 255
    png = base64.b64encode(cv2.imencode(".png", mask)[1]).decode()
    calls = []

    def handler(req):
        calls.append(req.url.path)
        if req.url.path == "/health":
            caps = {} if status is None else {"capabilities": ["segment_batch"]}
            return httpx.Response(200, json={"ok": True, **caps})
        if req.url.path == "/image":
            return httpx.Response(200, json={"image_id": sam3_image_id(frame.rgb)})
        if req.url.path == "/segment_batch":
            assert json.loads(req.content)["mask_format"] == "png"
            if status == 200:
                return httpx.Response(200, json={"results": {"mug": [
                    {"mask_b64": png, "mask_format": "png", "score": 0.8}
                ]}})
            return httpx.Response(status, json={"error": "missing route"})
        assert req.url.path == "/segment"
        return httpx.Response(200, json={"masks": [{"png_b64": png, "score": 0.8}]})

    with Sam3Segmenter(transport=httpx.MockTransport(handler)) as client:
        for _ in range(2):
            det, = client.segment(frame, expected_labels=["mug"])
            np.testing.assert_array_equal(det.mask, mask > 0)
        assert client._supports_batch is (status == 200)
    assert calls.count("/health") == 1
    assert calls.count("/segment_batch") == (0 if status is None else 2 if status == 200 else 1)
    assert calls.count("/segment") == (0 if status == 200 else 2)


def test_frame_buffer_preserves_robot_mask():
    frame = _frame()
    frame.robot_mask = frame.depth > 0
    buffer = DropOldestFrameBuffer()
    buffer.put(frame.cam_name, frame)
    prepared = buffer.get_latest()[0][frame.cam_name]
    assert prepared.rgb_jpeg and prepared.robot_mask is frame.robot_mask


def _measure(fn, repeats=15):
    fn()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        timings.append((time.perf_counter() - start) * 1000)
    return result, statistics.median(timings), max(timings)


def test_geometry_dense_accuracy_and_speed():
    rng = np.random.default_rng(45)
    for n in (1, 2, 3, 101, 2048):
        v = rng.normal(size=n)
        np.testing.assert_allclose(_fast_quantile_bounds(v, 3, 97), np.percentile(v, [3, 97]))

    views = []
    for camera, shift in (("agentview", 0), ("wrist", 24)):
        frame = _frame(512, camera, shift * 0.95 / 900)
        for i in range(6):
            mask = np.zeros_like(frame.depth, np.uint8)
            xy = (100 + (i % 3) * 150 - shift, 120 + (i // 3) * 200)
            cv2.ellipse(mask, xy, (55, 37), i * 12, 0, 360, 1, -1)
            mask = mask.view(bool)
            frame.depth[mask] = 0.95 + rng.normal(0, 0.0003, mask.sum())
            views.append((frame, mask, str(i)))

    def measure(dense=False):
        detections = []
        for frame, mask, label in views:
            cal = frame.calibration
            if dense:
                vs, us = np.nonzero(cv2.erode(mask.view(np.uint8), np.ones((3, 3), np.uint8)))
                pts = back_project_pixels(us, vs, frame.depth[vs, us], cal)
                bounds = None
            else:
                pts = back_project_mask(mask, frame.depth, cal)
                assert len(pts) == 2048
                bounds = _fast_quantile_bounds(pts[:, 2], 3, 97)
            ring = estimate_surrounding_ring_z(mask, frame.depth, cal, obj_z_bounds=bounds)
            assert ring == pytest.approx(0.0)
            detections.append(ViewDetection3D(cal.name, label, 0.9, (1, 0, 0), pts,
                                              np.asarray(cal.extrinsic_c2w)[:3, 3], ring))
        return {d.label: np.asarray(d.pos_xyz) for d in fuse_multiview_detections(detections)}

    reference = measure(dense=True)
    fused, median, peak = _measure(measure)
    assert len(reference) == len(fused) == 6
    delta = max(np.linalg.norm(reference[k] - fused[k]) for k in reference)
    print(f"geometry median {median:.3f} ms, max {peak:.3f} ms, max delta {delta*1000:.4f} mm")
    assert delta < 0.001 and median < 15


def test_tracker_textured_roi_speed():
    frame = _frame(512)
    rng = np.random.default_rng(44)
    mask = np.zeros_like(frame.depth, bool)
    mask[150:350, 150:350] = True
    frame.rgb[mask] = rng.integers(0, 256, (mask.sum(), 3), dtype=np.uint8)
    frame.depth[mask] = 0.94
    tracker = FastMaskTracker3D()
    det = Detection2D("tray", mask, 0.95, (0.5, 0.5, 0.5), area=int(mask.sum()))
    assert tracker.update_from_keyframe(frame.cam_name, frame, [det]) == 1
    # Random dark gaps force the tracker to process a textured candidate mask.
    frame.rgb[mask & (rng.random(mask.shape) < 0.18)] = 0
    frame.robot_mask = np.zeros_like(mask)
    frame.robot_mask[200:230, 201:237] = True

    def track():
        frame.monotonic_ns += 50_000_000
        return tracker.track_frame(frame.cam_name, frame)

    result, median, peak = _measure(track, 30)
    print(f"tracker median {median:.3f} ms, max {peak:.3f} ms")
    assert median < 15
    assert len(result) == 1 and result[0].area > 37000
    assert not (result[0].mask & frame.robot_mask).any()


def test_codec_selection(monkeypatch):
    for available in (True, False):
        monkeypatch.setattr(video, "probe_nvenc", lambda: available)
        for preference in ("auto", "nvenc"):
            encoder, args = video.resolve_video_codec(preference)
            assert encoder == ("h264_nvenc" if available else "libx264")
            assert args[:2] == ["-c:v", encoder]
            assert args[-4:] == ["-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        assert video.resolve_video_codec("libx264")[0] == "libx264"


def _recording(n):
    rgb = np.full((72, 96, 3), (230, 30, 10), np.uint8)
    return [(i, rgb, np.roll(rgb, 1, axis=2), np.roll(rgb, 2, axis=2)) for i in range(n)]


def _check_video(path: Path, count: int):
    assert path.stat().st_size
    reader = cv2.VideoCapture(str(path))
    try:
        assert reader.get(cv2.CAP_PROP_FRAME_COUNT) == count
        ok, frame = reader.read()
        assert ok and frame.shape == (756, 2160, 3)
        assert frame[400, 300, 2] > 200 and frame[400, 300, 0] < 30
    finally:
        reader.release()


def test_ram_video_export(tmp_path):
    hal = Fr3WorkcellWallClockHAL()
    hal._recorded_frames = _recording(10)
    hal._recorded_frames[0] = (0, *(cv2.resize(im, (720, 720)) for im in hal._recorded_frames[0][1:]))
    path = tmp_path / "ram.mp4"
    info = hal.export_recorded_frames_video(path, stage_steps={"pick": 0, "place": 5}, clear_after=True)
    print(f"RAM video {info}")
    assert not hal._recorded_frames
    assert info["frames"] == 10 and info["fps"] == 20 and info["video_path"] == str(path)
    assert info["codec"] == video.resolve_video_codec()[0]
    _check_video(path, 10)


def test_parallel_flush_and_deferred_directory_export(tmp_path):
    hal = Fr3WorkcellWallClockHAL(record_frames_dir=tmp_path)
    hal._recorded_frames = _recording(10)
    hal._recorded_frames.append((10, *hal._recorded_frames[0][1:3], None))
    start = time.perf_counter()
    assert hal.flush_recorded_frames() == 11
    print(f"32 JPEGs {(time.perf_counter()-start)*1000:.3f} ms")
    assert hal.flush_recorded_frames() == 0
    expected = {f"step_{i:04d}_{name}.jpg" for i in range(11)
                for name in ("agentview", "wrist", "right_wrist") if i != 10 or name != "right_wrist"}
    assert {p.name for p in tmp_path.iterdir()} == expected
    for name in expected:
        assert cv2.imread(str(tmp_path / name)).shape == (72, 96, 3)
    path = tmp_path / "jpeg.mp4"
    with video.DeferredVideoQueue() as queue:
        job = queue.submit(tmp_path, path, codec="libx264")
        assert queue.drain() == [job.result()]
    print(f"JPEG video {job.result()}")
    _check_video(path, 11)
