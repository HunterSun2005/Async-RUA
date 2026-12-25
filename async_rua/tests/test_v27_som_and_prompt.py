from types import SimpleNamespace

import numpy as np
from PIL import Image

from async_rua.context_manager.kv_prompt_v3 import PROTOCOL, PROTOCOL_V27, AppendOnlyContextManagerV3, _row
from async_rua.contracts.types import CameraCalibration
from async_rua.contracts.types_v3 import SceneObjectV3
from async_rua.perception_daemon.som_overlay import (
    encode_frame_jpeg, project_object_uv, render_som_overlay, scale_calibration,
)
from async_rua.perception_daemon.spatial_graph import annotate_relations
from async_rua.runner import RunnerConfig, _build_arg_parser
from async_rua.scheduler.episode_v3 import StreamingEpisode


def obj(short_id="o1", label="bowl", pos=(0.0, 0.0, -1.0), **kw):
    status = kw.pop("status", "tracked")
    return SceneObjectV3(obj_id=short_id, label=label, pos_xyz=pos,
                         quat_xyzw=(0, 0, 0, 1), bbox_xyz=(.1, .1, .1),
                         conf=.9, age_ms=0, status=status, short_id=short_id,
                         id_conf=kw.pop("id_conf", .9), **kw)


def cal():
    return CameraCalibration("agentview", 100, 80, 50, 50, 50, 40,
                             np.eye(4).tolist())


def test_calibration_scaling_and_projection_for_object_and_dict():
    c = cal()
    scaled = scale_calibration(c, (100, 80), (200, 160))
    assert (scaled.fx, scaled.fy, scaled.cx, scaled.cy, scaled.width, scaled.height) == (100, 100, 100, 80, 200, 160)
    assert project_object_uv(obj(), c, dst_size=(100, 80)) == (50.0, 40.0, 1.0)
    d = {"fx": 50, "fy": 50, "cx": 50, "cy": 40, "width": 100, "height": 80,
         "extrinsics": np.eye(4).tolist()}
    assert project_object_uv(obj(), d, dst_size=(100, 80)) == (50.0, 40.0, 1.0)
    assert project_object_uv(obj(pos=(0, 0, 1)), c, dst_size=(100, 80)) is None


def test_native_libero_camera_dicts_and_native_src_size_for_resized_jpeg():
    pose = np.eye(4).tolist()
    native = {"width": 256, "height": 256, "focal": 300, "pose": pose}
    assert project_object_uv(obj(pos=(0, 0, -1)), native, dst_size=(256, 256)) == (127.5, 127.5, 1.0)
    native_k = {"width": 256, "height": 256, "k": [[300, 0, 127.5], [0, 300, 127.5], [0, 0, 1]], "pose": pose}
    assert project_object_uv(obj(pos=(0, 0, -1)), native_k, dst_size=(256, 256)) == (127.5, 127.5, 1.0)
    resized_cal = CameraCalibration("agentview", 256, 256, 300, 300, 127.5, 127.5, pose)
    _, centers = render_som_overlay(Image.new("RGB", (384, 384)), [obj(pos=(0, 0, -1))], resized_cal)
    assert centers["o1"] == (191, 191)


def test_som_overlay_filters_and_avoids_overlap():
    image = Image.new("RGB", (100, 80), "gray")
    stale = obj("o3", status="stale")
    held = obj("o4", status="held")
    low = obj("o5", id_conf=.2)
    close = obj("o2", pos=(.01, 0, -1))
    out, centers = render_som_overlay(image, [obj(), close, stale, held, low], cal())
    assert out.getpixel((50, 40)) != image.getpixel((50, 40))
    assert set(centers) == {"o1", "o2"}
    assert abs(centers["o1"][0] - centers["o2"][0]) >= 18 or abs(centers["o1"][1] - centers["o2"][1]) >= 14
    same, placed = render_som_overlay(image, [obj()], cal(), mode="off")
    assert same is image and placed == {}


def test_offline_online_jpeg_parity():
    rgb = np.full((80, 100, 3), 127, dtype=np.uint8)
    frame = SimpleNamespace(rgb=rgb, calibration=cal(), frame_seq=7)
    episode = StreamingEpisode.__new__(StreamingEpisode)
    episode.cfg = SimpleNamespace(include_images_in_prompt=True, som_mode="id_pill")
    episode.perception = SimpleNamespace(latest_frames=lambda: {"agentview": frame})
    episode.scene = [obj()]
    episode.frames, episode.frame_sizes, episode._pinned_frames = {}, {}, set()
    online, _ = episode._images("S2", initial=True)
    offline = encode_frame_jpeg(rgb, size=384, objects=episode.scene, cal=frame.calibration, som_mode="id_pill")
    assert online == [offline]


def test_streaming_s2_refresh_hides_held_badge():
    rgb = np.full((80, 100, 3), 127, dtype=np.uint8)
    frame = SimpleNamespace(rgb=rgb, calibration=cal(), frame_seq=8)
    episode = StreamingEpisode.__new__(StreamingEpisode)
    episode.cfg = SimpleNamespace(include_images_in_prompt=True, som_mode="id_pill")
    episode.perception = SimpleNamespace(latest_frames=lambda: {"agentview": frame})
    episode.scene = [obj()]
    episode.frames, episode.frame_sizes, episode._pinned_frames = {}, {}, set()
    held = obj(status="held")
    images, _ = episode._images("S2", objects=[held])
    plain = episode._encode_resized_jpeg(frame, 384)
    assert images == [plain]


def test_prompt_profiles_preserve_v26_and_add_v27_geometry():
    item = obj()
    assert _row(item) == _row(item, include_size=False)
    assert "sz=" not in _row(item)
    assert "sz=100x100x100" in _row(item, include_size=True)
    assert AppendOnlyContextManagerV3("").build_messages()[0]["content"] == PROTOCOL
    v27 = AppendOnlyContextManagerV3("", [item], prompt_profile="v27").build_messages()[0]["content"]
    assert v27 == PROTOCOL_V27 and "184,126,f=19" not in v27 and "rim_front" in v27
    assert "sz=100x100x100" in AppendOnlyContextManagerV3("", [item], prompt_profile="v27").build_messages()[1]["content"]


def test_duplicate_relations_and_runner_defaults():
    a, b = obj("o1", "cup", (0, 0, .1)), obj("o2", "cup", (.08, 0, .1))
    landmark = obj("o3", "plate", (.12, 0, -.1))
    annotate_relations([a, b, landmark])
    assert any(r == "near:o3" for r in a.relations + b.relations)
    assert RunnerConfig().som_mode == "off" and RunnerConfig().prompt_profile == "v26"
    args = _build_arg_parser().parse_args(["--som-mode", "id_pill", "--prompt-profile", "v27"])
    assert args.som_mode == "id_pill" and args.prompt_profile == "v27"
