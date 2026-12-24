"""Async-RUA v1.2 perception & SAM3 upgrade tests.

Covers:
1. First-class `RGBDFrame.robot_mask` propagation through `ColorDepthSegmenter`,
   `Sam3Segmenter`, `back_project_mask`, `estimate_surrounding_ring_z`, and
   `PerceptionDaemon` (including synthetic robot arm occluding half of a cube).
2. Parallel multi-camera `PerceptionDaemon` + local HTTP SAM3 server (`/health`,
   `/image`, `/segment`): genuine 2-camera concurrency speedup, `ON_ROBOT` mask
   filtering (`overlap >= 0.5` and `score < 0.5`), prompt deduplication / cap,
   and fast cancellation (< 200 ms) on `daemon.close()` during 503 OOM retries
   and slow hung SAM3 responses.
3. Natural-language `extract_query_labels_from_instruction()` (zero access to
   `task_spec.objects`) across all 5 canonical benchmark instructions and
   realistic LIBERO instructions, plus `PerceptionDaemon(..., task_instruction=...)`.
4. Generalized `surrounding_ring_z` 3D z-anchoring on raised shelves/plates
   (`z = 0.15 m` and `z = 0.05 m`), with `robot_mask` ring exclusion and
   `table_z` fallback when ring depth is unavailable.
"""

from __future__ import annotations

import base64
import http.server
import io
import json
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

import numpy as np
import pytest
from PIL import Image

from async_rua.contracts import CameraCalibration, RGBDFrame, now_ns
from async_rua.contracts.mocks import MockRobotHAL
from async_rua.perception_daemon import (
    DEFAULT_SAM3_TIMEOUT_S,
    ON_ROBOT,
    ROBOT_SCORE,
    ColorDepthSegmenter,
    PerceptionConfig,
    PerceptionDaemon,
    Sam3Segmenter,
    back_project_mask,
    estimate_3d_box_and_centroid,
    estimate_surrounding_ring_z,
    extract_query_labels_from_instruction,
    sam3_image_id,
)
from async_rua.sim_wallclock.tasks import get_benchmark_tasks

# ---------------------------------------------------------------------------
# Pure-NumPy analytical pinhole RGB-D + robot_mask renderer
# ---------------------------------------------------------------------------


@dataclass
class _SceneBox:
    name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]  # (sx, sy, sz)
    rgb: tuple[int, int, int]
    is_robot: bool = False


def _look_at_calibration(
    name: str,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    width: int = 160,
    height: int = 120,
    fx: float = 165.0,
    fy: float = 165.0,
) -> CameraCalibration:
    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    forward = tgt_v - eye_v
    forward /= np.linalg.norm(forward)
    cam_z = -forward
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


def _render_scene_with_masks(
    boxes: list[_SceneBox],
    cal: CameraCalibration,
    *,
    table_z: float = 0.0,
    timestamp_ns: Optional[int] = None,
    include_jpeg: bool = True,
) -> tuple[RGBDFrame, dict[str, np.ndarray]]:
    """Render calibrated RGB-D frame plus exact per-box pixel masks and `robot_mask`."""
    h, w = cal.height, cal.width
    ext = np.asarray(cal.extrinsic_c2w, dtype=np.float64)
    rot, origin = ext[:3, :3], ext[:3, 3]

    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    local_dir = np.stack(
        [(us - cal.cx) / cal.fx, -(vs - cal.cy) / cal.fy, -np.ones_like(us)],
        axis=-1,
    )
    world_dir = local_dir @ rot.T

    table_rgb = np.array([199, 199, 204], dtype=np.uint8)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    depth = np.full((h, w), np.inf, dtype=np.float64)
    hit_owner = np.full((h, w), -1, dtype=np.int32)

    dz = world_dir[:, :, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_table = (table_z - origin[2]) / dz
    hit_table = np.isfinite(t_table) & (t_table > 0.05) & (t_table < 6.0)
    depth[hit_table] = t_table[hit_table]
    rgb[hit_table] = table_rgb

    inv_dir = np.where(
        np.abs(world_dir) > 1e-12,
        1.0 / np.where(np.abs(world_dir) > 1e-12, world_dir, 1.0),
        np.inf,
    )
    for idx, box in enumerate(boxes):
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

        hit_pts = origin + world_dir[hit] * t_enter[hit, None]
        is_top = np.abs(hit_pts[:, 2] - bmax[2]) < 1e-4
        shade = np.where(is_top, 1.0, 0.80)[:, None]
        col = np.clip(np.asarray(box.rgb, dtype=np.float64)[None, :] * shade, 0, 255).astype(
            np.uint8
        )
        depth[hit] = t_enter[hit]
        rgb[hit] = col
        hit_owner[hit] = idx

    robot_mask = np.zeros((h, w), dtype=bool)
    box_masks: dict[str, np.ndarray] = {}
    for idx, box in enumerate(boxes):
        m = hit_owner == idx
        box_masks[box.name] = m
        if box.is_robot:
            robot_mask |= m

    depth_f32 = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
    frame = RGBDFrame(
        cam_name=cal.name,
        monotonic_ns=now_ns() if timestamp_ns is None else int(timestamp_ns),
        rgb=rgb,
        depth=depth_f32,
        rgb_jpeg=b"\xff\xd8\xff\xe0TEST_JPEG\xff\xd9" if include_jpeg else b"",
        calibration=cal,
        robot_mask=robot_mask if np.any(robot_mask) else np.zeros((h, w), dtype=bool),
    )
    return frame, box_masks


def _encode_mask_png_b64(mask: np.ndarray) -> str:
    img = (np.asarray(mask, dtype=bool).astype(np.uint8)) * 255
    buf = io.BytesIO()
    Image.fromarray(img, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _mask_box(mask: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


class _MultiCamSceneHAL(MockRobotHAL):
    """Two-camera synthetic HAL emitting `RGBDFrame`s with exact `robot_mask`s."""

    def __init__(
        self,
        boxes: list[_SceneBox],
        *,
        include_jpeg: bool = True,
        attach_robot_mask: bool = True,
    ) -> None:
        super().__init__()
        self._scene_lock = threading.Lock()
        self.boxes = list(boxes)
        self.include_jpeg = include_jpeg
        self.attach_robot_mask = attach_robot_mask
        self.agentview_cal = _look_at_calibration(
            "agentview",
            eye=(0.95, 0.0, 0.62),
            target=(0.45, 0.0, 0.025),
            width=160,
            height=120,
            fx=165.0,
            fy=165.0,
        )
        self.wrist_cal = _look_at_calibration(
            "wrist",
            eye=(0.45, -0.26, 0.58),
            target=(0.45, 0.0, 0.025),
            width=160,
            height=120,
            fx=165.0,
            fy=165.0,
        )

    def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
        ts = now_ns()
        with self._scene_lock:
            boxes_copy = [replace(b) for b in self.boxes]
        out: dict[str, RGBDFrame] = {}
        for cam_name, cal in (("agentview", self.agentview_cal), ("wrist", self.wrist_cal)):
            frame, _ = _render_scene_with_masks(
                boxes_copy,
                cal,
                timestamp_ns=ts,
                include_jpeg=self.include_jpeg,
            )
            if not self.attach_robot_mask:
                frame.robot_mask = None
            out[cam_name] = frame
        return out


# ---------------------------------------------------------------------------
# Local real-HTTP Mock SAM3 Server (`/health`, `/image`, `/segment`)
# ---------------------------------------------------------------------------


class _LocalMockSam3Server:
    """Real localhost HTTP server implementing Fast-RUA's SAM3 service protocol."""

    def __init__(
        self,
        segment_fn: Callable[[dict[str, Any], np.ndarray], tuple[int, dict[str, Any]]],
    ) -> None:
        self._segment_fn = segment_fn
        self._lock = threading.Lock()
        self.images: dict[str, np.ndarray] = {}
        self.segment_prompts: list[str] = []
        self.active_segment_calls: int = 0
        self.max_concurrent_segment_calls: int = 0
        self.segment_entered = threading.Event()
        self.release_slow = threading.Event()

        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"ok": True, "device": "mock-cpu"})
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/image":
                    raw = base64.b64decode(body["rgb_b64"])
                    h, w = int(body["shape"][0]), int(body["shape"][1])
                    rgb = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
                    img_id = sam3_image_id(rgb)
                    with parent._lock:
                        parent.images[img_id] = rgb
                    self._send_json(200, {"image_id": img_id})
                    return

                if self.path == "/segment":
                    img_id = body.get("image_id", "")
                    with parent._lock:
                        rgb = parent.images.get(img_id)
                        parent.segment_prompts.append(str(body.get("text", "")))
                        parent.active_segment_calls += 1
                        if parent.active_segment_calls > parent.max_concurrent_segment_calls:
                            parent.max_concurrent_segment_calls = parent.active_segment_calls
                    parent.segment_entered.set()
                    try:
                        if rgb is None:
                            self._send_json(404, {"error": "unknown image"})
                            return
                        status, payload = parent._segment_fn(body, rgb)
                        self._send_json(status, payload)
                    finally:
                        with parent._lock:
                            parent.active_segment_calls -= 1
                    return

                self._send_json(404, {"error": "not found"})

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_LocalMockSam3Server":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release_slow.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 1. First-class `RGBDFrame.robot_mask` 2D & 3D exclusion tests
# ---------------------------------------------------------------------------


def test_rgbd_frame_robot_mask_excludes_robot_arm_in_2d_and_3d() -> None:
    """Synthetic robot arm occluding half of a cube must be excluded from 2D & 3D estimation."""
    cal = _look_at_calibration(
        "agentview", eye=(0.95, 0.0, 0.62), target=(0.45, 0.0, 0.025), width=200, height=150, fx=220.0, fy=220.0
    )

    # Backward compatibility check: RGBDFrame without robot_mask defaults cleanly to None
    legacy_frame = RGBDFrame(
        "agentview",
        now_ns(),
        np.zeros((10, 10, 3), dtype=np.uint8),
        np.ones((10, 10), dtype=np.float32),
        b"",
        cal,
    )
    assert legacy_frame.robot_mask is None

    cube_center = (0.45, 0.00, 0.025)
    cube = _SceneBox("red_cube", cube_center, (0.05, 0.05, 0.05), (230, 25, 25), is_robot=False)
    # Render clean cube alone to obtain its full unoccluded 2D footprint
    _, clean_masks = _render_scene_with_masks([cube], cal)
    full_cube_2d = clean_masks["red_cube"]
    assert int(np.count_nonzero(full_cube_2d)) > 100

    # Place a synthetic robot arm link directly in front of the +y half of the cube,
    # closer to the camera and higher in Z (~0.11 m) with dark-gray arm housing AND a red gripper pad
    # so without robot_mask it BOTH pollutes 2D segmentation and drags 3D depth/Z upward.
    robot_arm = _SceneBox(
        "robot_arm",
        (0.54, 0.020, 0.095),
        (0.045, 0.055, 0.110),
        (220, 30, 30),  # same red hue as cube -> worst-case 2D & 3D contamination!
        is_robot=True,
    )
    frame_with_arm, masks_with_arm = _render_scene_with_masks([cube, robot_arm], cal)
    robot_mask = frame_with_arm.robot_mask
    assert robot_mask is not None
    # Verify robot arm genuinely occludes a large fraction (~30-75%) of the cube's 2D footprint
    occluded_overlap = int(np.count_nonzero(full_cube_2d & robot_mask))
    occ_ratio = occluded_overlap / float(np.count_nonzero(full_cube_2d))
    assert 0.20 <= occ_ratio <= 0.80, f"Expected partial half occlusion, got ratio={occ_ratio:.2f}"

    # 1a. 2D segmentation via ColorDepthSegmenter strictly excludes robot_mask pixels
    seg = ColorDepthSegmenter(table_z=0.0)
    dets_masked = seg.segment(frame_with_arm)  # uses frame.robot_mask automatically
    assert len(dets_masked) == 1
    assert dets_masked[0].label == "red_cube"
    assert int(np.count_nonzero(dets_masked[0].mask & robot_mask)) == 0

    # Without robot_mask, the red robot arm contaminates the 2D detection & 3D centroid severely
    frame_unmasked = RGBDFrame(
        cam_name=frame_with_arm.cam_name,
        monotonic_ns=frame_with_arm.monotonic_ns,
        rgb=frame_with_arm.rgb,
        depth=frame_with_arm.depth,
        rgb_jpeg=frame_with_arm.rgb_jpeg,
        calibration=frame_with_arm.calibration,
        robot_mask=None,
    )
    pts_no_mask = back_project_mask(full_cube_2d, frame_unmasked.depth, cal, robot_mask=None)
    pts_with_mask = back_project_mask(full_cube_2d, frame_with_arm.depth, cal, robot_mask=robot_mask)
    assert len(pts_with_mask) > 20
    # All back-projected points with robot_mask must stay on the cube (z <= 0.055), never on the 0.15 m arm
    assert float(np.max(pts_with_mask[:, 2])) < 0.060
    assert float(np.max(pts_no_mask[:, 2])) > 0.090, "Expected unmasked points to include elevated robot arm"

    # 1b. End-to-end PerceptionDaemon with 2 cameras (agentview half-occluded by arm + wrist view)
    # Also test include_jpeg=False + depth_noise_std_m > 0 to verify robot_mask survives staging & noise!
    hal = _MultiCamSceneHAL([cube, robot_arm], include_jpeg=False, attach_robot_mask=True)
    hal.start()
    daemon = PerceptionDaemon(
        hal,
        rate_hz=25.0,
        depth_noise_std_m=0.001,
        task_instruction="Pick up the red_cube.",
        seed=42,
    )
    daemon.start()
    try:
        deadline = time.monotonic() + 2.0
        red_obj = None
        while time.monotonic() < deadline:
            objs, _ = daemon.get_scene_objects()
            reds = [o for o in objs if o.label == "red_cube" and o.status == "tracked"]
            if reds:
                red_obj = reds[0]
                break
            time.sleep(0.03)
        assert red_obj is not None, "PerceptionDaemon failed to track red_cube with robot_mask"
        # No phantom second object from the robot arm
        all_objs, _ = daemon.get_scene_objects()
        assert len(all_objs) == 1
        err = float(np.linalg.norm(np.asarray(red_obj.pos_xyz) - np.asarray(cube_center)))
        assert err < 0.015, (
            f"Cube centroid drifted under arm occlusion despite robot_mask: "
            f"est={red_obj.pos_xyz}, gt={cube_center}, err={err:.4f} m"
        )
    finally:
        daemon.close()
        hal.stop()


# ---------------------------------------------------------------------------
# 2. Local HTTP SAM3 server: parallel multi-camera speedup, ON_ROBOT, cancel
# ---------------------------------------------------------------------------


def test_sam3_parallel_multicamera_speedup_and_fusion() -> None:
    """Two-camera PerceptionDaemon with SAM3 runs cameras concurrently for real wall-clock speedup."""
    boxes = [
        _SceneBox("red_cube", (0.45, -0.06, 0.025), (0.05, 0.05, 0.05), (230, 25, 25)),
        _SceneBox("blue_zone", (0.45, 0.08, 0.002), (0.09, 0.09, 0.004), (30, 80, 235)),
    ]
    hal = _MultiCamSceneHAL(boxes)

    # Precompute exact ground-truth masks per camera image so the local mock SAM3 server
    # returns realistic PNG masks matching each camera's rendered RGB.
    masks_by_img: dict[str, dict[str, tuple[str, list[int], int]]] = {}
    for cal in (hal.agentview_cal, hal.wrist_cal):
        fr, box_masks = _render_scene_with_masks(boxes, cal)
        key = sam3_image_id(fr.rgb)
        masks_by_img[key] = {
            "red cube": (
                _encode_mask_png_b64(box_masks["red_cube"]),
                _mask_box(box_masks["red_cube"]),
                int(np.count_nonzero(box_masks["red_cube"])),
            ),
            "blue zone": (
                _encode_mask_png_b64(box_masks["blue_zone"]),
                _mask_box(box_masks["blue_zone"]),
                int(np.count_nonzero(box_masks["blue_zone"])),
            ),
        }

    per_call_delay_s = 0.08

    def handle_segment(body: dict[str, Any], rgb: np.ndarray) -> tuple[int, dict[str, Any]]:
        time.sleep(per_call_delay_s)
        img_id = body["image_id"]
        text = body["text"]
        entry = masks_by_img.get(img_id, {}).get(text)
        if entry is None:
            return 200, {"masks": []}
        png_b64, box, area = entry
        return 200, {"masks": [{"png_b64": png_b64, "score": 0.93, "box": box, "area": area}]}

    with _LocalMockSam3Server(handle_segment) as srv:
        # 1. Parallel (default for segmenter_backend="sam3")
        par_daemon = PerceptionDaemon(
            hal,
            config=PerceptionConfig(
                segmenter_backend="sam3",
                sam3_url=srv.url,
                seed_agentview_only=False,
            ),
            expected_labels=["red_cube", "blue_zone"],
        )
        assert par_daemon.parallel_cameras is True
        # Warm image upload cache once so timing isolates /segment concurrency
        par_daemon.measure_once()
        srv.max_concurrent_segment_calls = 0

        t0 = time.monotonic()
        objs_par, _ = par_daemon.measure_once()
        t_par = time.monotonic() - t0
        max_conc_par = srv.max_concurrent_segment_calls
        par_daemon.close()
        assert par_daemon._camera_executor is None

        # 2. Sequential baseline (`parallel_cameras=False`)
        seq_daemon = PerceptionDaemon(
            hal,
            config=PerceptionConfig(
                segmenter_backend="sam3",
                sam3_url=srv.url,
                parallel_cameras=False,
                seed_agentview_only=False,
            ),
            expected_labels=["red_cube", "blue_zone"],
        )
        assert seq_daemon.parallel_cameras is False
        seq_daemon.measure_once()
        srv.max_concurrent_segment_calls = 0

        t1 = time.monotonic()
        objs_seq, _ = seq_daemon.measure_once()
        t_seq = time.monotonic() - t1
        max_conc_seq = srv.max_concurrent_segment_calls
        seq_daemon.close()

    assert max_conc_par >= 2, f"Expected >= 2 concurrent SAM3 camera calls, got {max_conc_par}"
    assert max_conc_seq == 1
    assert t_par < 0.72 * t_seq, (
        f"Expected parallel 2-cam SAM3 speedup: t_par={t_par*1000:.1f} ms vs t_seq={t_seq*1000:.1f} ms"
    )
    by_lbl = {o.label: o for o in objs_par}
    assert "red_cube" in by_lbl and "blue_zone" in by_lbl
    err_red = float(np.linalg.norm(np.asarray(by_lbl["red_cube"].pos_xyz) - np.asarray((0.45, -0.06, 0.025))))
    assert err_red < 0.015
    assert len(objs_seq) == 2


def test_sam3_on_robot_filtering_dedup_and_max_prompts() -> None:
    """Verify ON_ROBOT (0.5/0.5) mask rejection, robot pixel stripping, prompt dedup, and cap."""
    h, w = 64, 80
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    depth = np.ones((h, w), dtype=np.float32)
    cal = _look_at_calibration("agentview", eye=(0.9, 0.0, 0.6), target=(0.45, 0.0, 0.0), width=w, height=h)

    # Robot mask covers left half (cols 0..39)
    robot_mask = np.zeros((h, w), dtype=bool)
    robot_mask[:, :40] = True

    # Mask 1: 75% on robot (cols 10..49 -> 30 cols on robot, 10 cols off robot), score=0.42 < 0.5
    # Must be REJECTED by ON_ROBOT rule even though off-robot area is 200 px >= min_pixels!
    m_low_on_robot = np.zeros((h, w), dtype=bool)
    m_low_on_robot[10:30, 10:50] = True

    # Mask 2: 60% on robot (cols 22..46 -> 18 cols on robot, 7 cols off robot), score=0.88 >= 0.5
    # Must be KEPT with all robot pixels strictly stripped out (cols 40..46 only -> 20*7 = 140 px)
    m_high_held = np.zeros((h, w), dtype=bool)
    m_high_held[35:55, 22:47] = True

    # Mask 3: 0% on robot (cols 55..70), score=0.78 -> kept intact
    m_clean = np.zeros((h, w), dtype=bool)
    m_clean[10:30, 55:70] = True

    assert ON_ROBOT == 0.5 and ROBOT_SCORE == 0.5

    def handle_segment(body: dict[str, Any], _rgb: np.ndarray) -> tuple[int, dict[str, Any]]:
        if body["text"] == "red cube":
            return 200, {
                "masks": [
                    {
                        "png_b64": _encode_mask_png_b64(m_low_on_robot),
                        "score": 0.42,
                        "box": _mask_box(m_low_on_robot),
                        "area": int(np.count_nonzero(m_low_on_robot)),
                    },
                    {
                        "png_b64": _encode_mask_png_b64(m_high_held),
                        "score": 0.88,
                        "box": _mask_box(m_high_held),
                        "area": int(np.count_nonzero(m_high_held)),
                    },
                    {
                        "png_b64": _encode_mask_png_b64(m_clean),
                        "score": 0.78,
                        "box": _mask_box(m_clean),
                        "area": int(np.count_nonzero(m_clean)),
                    },
                ]
            }
        return 200, {"masks": []}

    frame = RGBDFrame(
        cam_name="agentview",
        monotonic_ns=now_ns(),
        rgb=rgb,
        depth=depth,
        rgb_jpeg=b"",
        calibration=cal,
        robot_mask=robot_mask,
    )

    with _LocalMockSam3Server(handle_segment) as srv:
        with Sam3Segmenter(srv.url) as sam:
            assert sam.request_timeout_s == DEFAULT_SAM3_TIMEOUT_S == 3.0
            assert sam.available() is True

            # Duplicate prompts (underscore/space/case) must be deduplicated into 2 HTTP calls
            dets = sam.segment(
                frame,
                expected_labels=["red_cube", "red cube", "RED_CUBE", "blue_zone", "blue zone"],
            )
            assert srv.segment_prompts == ["red cube", "blue zone"]
            # Mask 1 (score 0.42, 75% on robot) dropped; Mask 2 (stripped) & Mask 3 kept!
            assert len(dets) == 2
            scores = sorted(d.score for d in dets)
            assert scores == [0.78, 0.88]
            for det in dets:
                assert int(np.count_nonzero(det.mask & robot_mask)) == 0
            held_det = next(d for d in dets if d.score == 0.88)
            assert held_det.area == 20 * 7
            assert held_det.bbox_2d[0] == 40  # stripped robot cols 22..39

        # Test `max_prompts_per_tick=1`
        srv.segment_prompts.clear()
        with Sam3Segmenter(srv.url, max_prompts_per_tick=1, request_timeout_s=2.0) as sam_cap:
            assert sam_cap.request_timeout_s == 2.0
            sam_cap.segment(frame, expected_labels=["red_cube", "blue_zone", "yellow_tray"])
            assert srv.segment_prompts == ["red cube"]


def test_sam3_fast_cancellation_on_daemon_close_503_and_slow_server() -> None:
    """`daemon.close()` must cancel in-flight SAM3 503 OOM retries and slow requests in < 200 ms."""
    boxes = [_SceneBox("red_cube", (0.45, 0.0, 0.025), (0.05, 0.05, 0.05), (230, 25, 25))]
    hal = _MultiCamSceneHAL(boxes)
    hal.start()

    try:
        # Case A: SAM3 server returning 503 OOM (would previously block 0.5 s per prompt via time.sleep)
        def handle_503(_body: dict[str, Any], _rgb: np.ndarray) -> tuple[int, dict[str, Any]]:
            return 503, {"error": "CUDA out of memory"}

        with _LocalMockSam3Server(handle_503) as srv_503:
            daemon = PerceptionDaemon(
                hal,
                rate_hz=20.0,
                segmenter_backend="sam3",
                sam3_url=srv_503.url,
                expected_labels=["red_cube", "blue_zone", "green_cube", "yellow_tray"],
            )
            daemon.start()
            assert srv_503.segment_entered.wait(timeout=2.0), "Daemon never reached SAM3 /segment"
            # Give the client a few ms to receive 503 and enter cancel_event.wait(0.5)
            time.sleep(0.03)
            t0 = time.monotonic()
            daemon.close()
            close_ms = (time.monotonic() - t0) * 1000.0
            assert not daemon.is_running
            assert close_ms < 200.0, f"503 OOM cancellation took {close_ms:.1f} ms (>= 200 ms)"

        # Case B: Slow SAM3 server stalling for 2.5 s inside /segment with 6 prompts
        def handle_slow(_body: dict[str, Any], _rgb: np.ndarray) -> tuple[int, dict[str, Any]]:
            srv_slow.release_slow.wait(timeout=2.5)
            return 200, {"masks": []}

        with _LocalMockSam3Server(handle_slow) as srv_slow:
            daemon_slow = PerceptionDaemon(
                hal,
                rate_hz=20.0,
                segmenter_backend="sam3",
                sam3_url=srv_slow.url,
                sam3_request_timeout_s=3.0,
                expected_labels=["p1", "p2", "p3", "p4", "p5", "p6"],
            )
            daemon_slow.start()
            assert srv_slow.segment_entered.wait(timeout=2.0), "Daemon never reached slow SAM3 /segment"
            time.sleep(0.02)
            t0 = time.monotonic()
            daemon_slow.close()
            close_ms = (time.monotonic() - t0) * 1000.0
            assert not daemon_slow.is_running
            assert close_ms < 200.0, f"Slow SAM3 cancellation took {close_ms:.1f} ms (>= 200 ms)"

        # Case C: Direct Sam3Segmenter multi-prompt sweep aborts cleanly mid-sweep on cancel_event
        calls_seen: list[str] = []
        cancel_ev = threading.Event()

        def handle_mid_cancel(body: dict[str, Any], _rgb: np.ndarray) -> tuple[int, dict[str, Any]]:
            calls_seen.append(str(body["text"]))
            cancel_ev.set()  # cancel right after the 1st prompt
            return 200, {"masks": []}

        with _LocalMockSam3Server(handle_mid_cancel) as srv_mid:
            fr = hal.get_rgbd_frames()["agentview"]
            with Sam3Segmenter(srv_mid.url, cancel_event=cancel_ev) as sam:
                out = sam.segment(fr, expected_labels=["a", "b", "c", "d", "e", "f"])
            assert out == []
            assert calls_seen == ["a"], f"Expected stop after 1st prompt, saw {calls_seen}"
    finally:
        hal.stop()


# ---------------------------------------------------------------------------
# 3. Natural-language instruction -> query labels (ZERO GT task_spec.objects)
# ---------------------------------------------------------------------------


def test_extract_query_labels_from_instruction_benchmarks_and_libero() -> None:
    """Verify clean NLP label extraction on all 5 benchmark tasks + realistic LIBERO instructions."""
    # All 5 canonical Async-RUA benchmark instructions (exact match without touching task_spec.objects!)
    expected_by_task = {
        "pick_red_cube_to_blue_zone": ["red_cube", "blue_zone"],
        "pick_green_cylinder_to_tray": ["green_cylinder", "yellow_tray"],
        "stack_red_on_blue": ["red_cube", "blue_cube"],
        "sort_two_blocks": ["red_cube", "red_zone", "green_cube", "green_zone"],
        "pick_and_avoid_obstacle": ["orange_block", "divider", "purple_pad"],
    }
    tasks = get_benchmark_tasks(seed=0)
    assert len(tasks) == 5
    for spec in tasks:
        extracted = extract_query_labels_from_instruction(spec.instruction)
        assert extracted == expected_by_task[spec.task_id], (
            f"Task {spec.task_id}: got {extracted!r}, expected {expected_by_task[spec.task_id]!r}"
        )

    # 6 realistic LIBERO / real-world natural-language instructions
    libero_cases: list[tuple[str, list[str]]] = [
        (
            "pick up the black bowl between the plate and the ramekin and place it on the plate",
            ["black bowl", "plate", "ramekin"],
        ),
        (
            "open the middle drawer of the wooden cabinet and put the red mug inside",
            ["drawer", "wooden cabinet", "red mug"],
        ),
        (
            "pick up the butter and the cream cheese and place them in the basket",
            ["butter", "cream cheese", "basket"],
        ),
        (
            "put the white mug on the left plate and put the yellow and white mug on the right plate",
            ["white mug", "plate", "yellow and white mug"],
        ),
        (
            "put the wine bottle on top of the wooden cabinet",
            ["wine bottle", "wooden cabinet"],
        ),
        (
            "pick up the black bowl from table center and place it on the plate",
            ["black bowl", "plate"],
        ),
    ]
    for instr, expected in libero_cases:
        got = extract_query_labels_from_instruction(instr)
        assert got == expected, f"Instruction {instr!r}: got {got!r}, expected {expected!r}"

    assert extract_query_labels_from_instruction("") == []
    assert extract_query_labels_from_instruction("   ") == []


def test_perception_daemon_derives_labels_from_task_instruction_and_tracks_multi_instance() -> None:
    """`PerceptionDaemon(task_instruction=...)` derives SAM3 prompts without `expected_labels`."""
    bowl_1 = _SceneBox("black_bowl_1", (0.42, -0.09, 0.025), (0.06, 0.06, 0.05), (40, 40, 40))
    bowl_2 = _SceneBox("black_bowl_2", (0.50, 0.09, 0.025), (0.06, 0.06, 0.05), (40, 40, 40))
    plate = _SceneBox("plate", (0.45, 0.00, 0.008), (0.09, 0.09, 0.016), (235, 235, 235))
    boxes = [bowl_1, bowl_2, plate]
    hal = _MultiCamSceneHAL(boxes)

    masks_by_img: dict[str, dict[str, list[tuple[str, list[int], int]]]] = {}
    for cal in (hal.agentview_cal, hal.wrist_cal):
        fr, box_masks = _render_scene_with_masks(boxes, cal)
        key = sam3_image_id(fr.rgb)
        masks_by_img[key] = {
            "black bowl": [
                (
                    _encode_mask_png_b64(box_masks["black_bowl_1"]),
                    _mask_box(box_masks["black_bowl_1"]),
                    int(np.count_nonzero(box_masks["black_bowl_1"])),
                ),
                (
                    _encode_mask_png_b64(box_masks["black_bowl_2"]),
                    _mask_box(box_masks["black_bowl_2"]),
                    int(np.count_nonzero(box_masks["black_bowl_2"])),
                ),
            ],
            "plate": [
                (
                    _encode_mask_png_b64(box_masks["plate"]),
                    _mask_box(box_masks["plate"]),
                    int(np.count_nonzero(box_masks["plate"])),
                )
            ],
        }

    def handle_segment(body: dict[str, Any], _rgb: np.ndarray) -> tuple[int, dict[str, Any]]:
        entries = masks_by_img.get(body["image_id"], {}).get(body["text"], [])
        return 200, {
            "masks": [
                {"png_b64": png, "score": 0.91, "box": box, "area": area}
                for png, box, area in entries
            ]
        }

    instruction = "pick up the black bowl between the plate and the ramekin and place it on the plate"
    with _LocalMockSam3Server(handle_segment) as srv:
        daemon = PerceptionDaemon(
            hal,
            segmenter_backend="sam3",
            sam3_url=srv.url,
            task_instruction=instruction,
        )
        try:
            assert daemon.query_labels == ["black bowl", "plate", "ramekin"]
            objs, _ = daemon.measure_once()
            # SAM3 must have been queried purely with the instruction-derived phrases
            assert set(srv.segment_prompts) == {"black bowl", "plate", "ramekin"}
            # Multi-instance tracking: both black bowls AND the plate must be tracked cleanly
            bowls = [o for o in objs if o.label == "black bowl"]
            plates = [o for o in objs if o.label == "plate"]
            assert len(bowls) == 2, f"Expected 2 black bowls tracked, got {objs}"
            assert len(plates) == 1
            # Sanitized obj_ids contain no whitespace
            for o in objs:
                assert " " not in o.obj_id
        finally:
            daemon.close()

    # Backward compatibility: explicit expected_labels overrides task_instruction
    explicit_daemon = PerceptionDaemon(
        hal,
        expected_labels=["red_cube"],
        task_instruction=instruction,
    )
    assert explicit_daemon.query_labels == ["red_cube"]
    explicit_daemon.close()


# ---------------------------------------------------------------------------
# 4. Generalized `surrounding_ring_z` 3D anchoring on raised shelves / plates
# ---------------------------------------------------------------------------


def test_surrounding_ring_z_anchoring_on_raised_shelf_and_plate() -> None:
    """Objects resting on raised shelves/plates anchor to `surrounding_ring_z`, not hardcoded table_z=0."""
    # Case A: Overhead top-down view of a 5 cm cube resting on a raised z = 0.15 m shelf
    # (only the cube's top face at z = 0.20 m is visible in depth; surrounding shelf is at z = 0.15 m)
    shelf_z = 0.15
    cube_height = 0.05
    cube_center = (0.45, 0.00, shelf_z + 0.5 * cube_height)  # z = 0.175 m
    shelf = _SceneBox(
        "raised_shelf",
        (0.45, 0.00, 0.5 * shelf_z),
        (0.28, 0.28, shelf_z),
        (199, 199, 204),  # neutral light-gray shelf surface
    )
    cube = _SceneBox(
        "red_cube",
        cube_center,
        (0.05, 0.05, cube_height),
        (230, 25, 25),
    )
    overhead_cal = _look_at_calibration(
        "overhead",
        eye=(0.45, 0.00, 0.75),
        target=(0.45, 0.00, shelf_z),
        width=200,
        height=160,
        fx=220.0,
        fy=220.0,
    )
    frame, _ = _render_scene_with_masks([shelf, cube], overhead_cal, table_z=0.0)
    dets = ColorDepthSegmenter(table_z=0.0).segment(frame, expected_labels=["red_cube"])
    assert len(dets) == 1
    assert dets[0].label == "red_cube"

    pts = back_project_mask(dets[0].mask, frame.depth, overhead_cal)
    assert len(pts) > 20
    # Confirm pure top-down view only sees top face near z = 0.20 m
    assert float(np.percentile(pts[:, 2], 5)) > 0.195

    ring_z = estimate_surrounding_ring_z(dets[0].mask, frame.depth, overhead_cal)
    assert ring_z is not None and abs(ring_z - shelf_z) < 0.005, (
        f"Expected surrounding ring_z ~ {shelf_z}, got {ring_z}"
    )

    pos, bbox, _ = estimate_3d_box_and_centroid(
        pts,
        camera_origins=[np.asarray(overhead_cal.extrinsic_c2w)[:3, 3]],
        ring_zs=[ring_z],
        table_z=0.0,  # default flat table_z=0.0 must NOT drag raised shelf object down!
    )
    assert abs(pos[2] - 0.175) < 0.006, f"Raised shelf z_center wrong: est={pos[2]:.4f} vs 0.175"
    assert abs(bbox[2] - 0.050) < 0.006, f"Raised shelf height wrong: est={bbox[2]:.4f} vs 0.050"
    err = float(np.linalg.norm(np.asarray(pos) - np.asarray(cube_center)))
    assert err < 0.010

    # Case B: Partially occluded side view on a raised z = 0.05 m plate (z_max = 0.10 <= 0.12 m,
    # where previously hardcoded `z_base = table_z = 0.0` would wrongly give cz = 0.05 m!)
    rng = np.random.default_rng(7)
    plate_z = 0.05
    plate_cube_pts = np.column_stack(
        [
            rng.uniform(0.425, 0.475, 120),
            rng.uniform(-0.025, 0.025, 120),
            rng.uniform(0.075, 0.100, 120),  # lower side partially occluded
        ]
    )
    pos_plate, bbox_plate, _ = estimate_3d_box_and_centroid(
        plate_cube_pts,
        ring_zs=[plate_z],
        table_z=0.0,
    )
    assert abs(pos_plate[2] - 0.075) < 0.005, f"Plate z_center wrong: est={pos_plate[2]:.4f} vs 0.075"
    assert abs(bbox_plate[2] - 0.050) < 0.005

    # Case C: Robot hovering right beside the cube on the z = 0.15 m shelf —
    # `estimate_surrounding_ring_z(..., robot_mask=rm)` ignores robot ring pixels and keeps 0.15 m!
    hover_robot = _SceneBox(
        "hover_arm",
        (0.45, 0.042, 0.30),
        (0.08, 0.025, 0.06),
        (90, 90, 95),
        is_robot=True,
    )
    frame_hover, hover_masks = _render_scene_with_masks(
        [shelf, cube, hover_robot], overhead_cal, table_z=0.0
    )
    ring_z_masked = estimate_surrounding_ring_z(
        hover_masks["red_cube"],
        frame_hover.depth,
        overhead_cal,
        robot_mask=frame_hover.robot_mask,
    )
    assert ring_z_masked is not None and abs(ring_z_masked - shelf_z) < 0.005

    # Case D: Fallback to `table_z` when surrounding ring depth is unavailable
    table_top_pts = np.column_stack(
        [
            rng.uniform(0.425, 0.475, 100),
            rng.uniform(-0.025, 0.025, 100),
            np.full(100, 0.050),
        ]
    )
    pos_fb, bbox_fb, _ = estimate_3d_box_and_centroid(
        table_top_pts,
        ring_zs=None,
        table_z=0.0,
    )
    assert abs(pos_fb[2] - 0.025) < 0.005
    assert abs(bbox_fb[2] - 0.050) < 0.005


# ---------------------------------------------------------------------------
# 5. Background perception pause() / resume() / paused() without blocking on-demand
# ---------------------------------------------------------------------------


def test_perception_daemon_pause_resume_and_context_manager() -> None:
    """`pause()` / `resume()` / `paused()` halt background SAM3 polling while keeping snapshots & on-demand working."""
    cube = _SceneBox("red_cube", (0.45, 0.00, 0.025), (0.05, 0.05, 0.05), (230, 25, 25))
    hal = _MultiCamSceneHAL([cube])
    hal.start()

    masks_by_img: dict[str, tuple[str, list[int], int]] = {}
    for cal in (hal.agentview_cal, hal.wrist_cal):
        fr, box_masks = _render_scene_with_masks([cube], cal)
        masks_by_img[sam3_image_id(fr.rgb)] = (
            _encode_mask_png_b64(box_masks["red_cube"]),
            _mask_box(box_masks["red_cube"]),
            int(np.count_nonzero(box_masks["red_cube"])),
        )

    def handle_segment(body: dict[str, Any], _rgb: np.ndarray) -> tuple[int, dict[str, Any]]:
        entry = masks_by_img.get(body["image_id"])
        if entry is None:
            return 200, {"masks": []}
        png_b64, box, area = entry
        return 200, {"masks": [{"png_b64": png_b64, "score": 0.94, "box": box, "area": area}]}

    try:
        with _LocalMockSam3Server(handle_segment) as srv:
            daemon = PerceptionDaemon(
                hal,
                rate_hz=30.0,
                segmenter_backend="sam3",
                sam3_url=srv.url,
                expected_labels=["red_cube"],
            )
            daemon.start()
            try:
                assert daemon.is_paused is False

                # Wait until background loop completes >= 2 ticks and tracks red_cube.
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if daemon.get_stats()["ticks"] >= 2:
                        objs, _ = daemon.get_scene_objects()
                        if any(o.label == "red_cube" for o in objs):
                            break
                    time.sleep(0.02)
                assert daemon.get_stats()["ticks"] >= 2

                # 1. pause(): stops background segmenter calls cleanly (0 calls while paused).
                daemon.pause()
                assert daemon.is_paused is True
                # Allow any single pre-pause in-flight HTTP call to finish cleanly.
                time.sleep(0.04)
                with srv._lock:
                    calls_at_pause = len(srv.segment_prompts)
                ticks_at_pause = daemon.get_stats()["ticks"]

                time.sleep(0.25)

                with srv._lock:
                    calls_while_paused = len(srv.segment_prompts)
                stats_paused = daemon.get_stats()
                assert calls_while_paused == calls_at_pause, (
                    f"Background SAM3 calls occurred while paused: {calls_while_paused} != {calls_at_pause}"
                )
                assert stats_paused["ticks"] == ticks_at_pause
                assert stats_paused["paused_skipped_ticks"] >= 2

                # 2. get_snapshot() still returns the latest aligned snapshot immediately while paused
                #    WITHOUT triggering any background SAM3 calls!
                snap = daemon.get_snapshot(epoch_id=7)
                assert snap.epoch_id == 7
                assert set(snap.rgb_frames.keys()) == {"agentview", "wrist"}
                assert any(o.label == "red_cube" for o in snap.scene_objects)
                with srv._lock:
                    assert len(srv.segment_prompts) == calls_at_pause

                # 3. On-demand Sam3Segmenter.segment_prompt() is NOT blocked while paused.
                sam_seg = daemon._segmenter
                assert isinstance(sam_seg, Sam3Segmenter)
                fresh_frame = hal.get_rgbd_frames()["agentview"]
                on_demand_dets = sam_seg.segment_prompt(fresh_frame, text="red cube")
                assert len(on_demand_dets) == 1
                assert on_demand_dets[0].label == "red cube"

                # 4. resume(): background perception resumes smoothly.
                daemon.resume()
                assert daemon.is_paused is False
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if daemon.get_stats()["ticks"] >= ticks_at_pause + 2:
                        break
                    time.sleep(0.02)
                assert daemon.get_stats()["ticks"] >= ticks_at_pause + 2

                # 5. paused() context manager: pauses on enter, resumes on exit (including on exception).
                with daemon.paused():
                    assert daemon.is_paused is True
                    time.sleep(0.04)
                    with srv._lock:
                        ctx_calls_before = len(srv.segment_prompts)
                    ctx_ticks_before = daemon.get_stats()["ticks"]
                    ctx_skipped_before = daemon.get_stats()["paused_skipped_ticks"]
                    time.sleep(0.20)
                    with srv._lock:
                        assert len(srv.segment_prompts) == ctx_calls_before
                    assert daemon.get_stats()["ticks"] == ctx_ticks_before
                    assert daemon.get_stats()["paused_skipped_ticks"] > ctx_skipped_before

                assert daemon.is_paused is False

                with pytest.raises(RuntimeError, match="boom"):
                    with daemon.paused():
                        assert daemon.is_paused is True
                        raise RuntimeError("boom")
                assert daemon.is_paused is False

                ticks_after_ctx = daemon.get_stats()["ticks"]
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if daemon.get_stats()["ticks"] >= ticks_after_ctx + 2:
                        break
                    time.sleep(0.02)
                assert daemon.get_stats()["ticks"] >= ticks_after_ctx + 2
            finally:
                daemon.close()
    finally:
        hal.stop()
