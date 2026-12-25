from __future__ import annotations

import numpy as np

from async_rua.contracts import CameraCalibration, RGBDFrame
from async_rua.contracts.mocks import MockRobotHAL
from async_rua.perception_daemon.daemon import PerceptionConfig, PerceptionDaemon
from async_rua.perception_daemon.segmenters import Detection2D, expand_seed_query_labels, is_distractor_label


def test_expand_seed_labels_default_and_basic():
    task = ["cream cheese", "basket"]
    assert expand_seed_query_labels(task, enable_distractors=False) == task
    assert expand_seed_query_labels(task, enable_distractors=True) == task + ["bottle", "box", "can", "mug"]


def test_expand_seed_labels_overlap_and_bypass():
    out = expand_seed_query_labels(["cream cheese box", "akita black bowl", "plate"], enable_distractors=True)
    assert out == ["cream cheese box", "akita black bowl", "plate", "bottle", "can", "mug"]
    assert expand_seed_query_labels(["red_cube", "blue_zone"], enable_distractors=True) == ["red_cube", "blue_zone"]
    assert expand_seed_query_labels(["white cover", "fixture"], enable_distractors=True) == ["white cover", "fixture"]
    assert is_distractor_label("Bottle", ["cream cheese"])
    assert not is_distractor_label("BOTTLE", ["bottle"])


class _RecordingSegmenter:
    thread_safe = True
    def __init__(self): self.calls = []
    def segment(self, frame, *, expected_labels=None, robot_mask=None):
        self.calls.append(list(expected_labels or []))
        return []


def _frame():
    cal = CameraCalibration(name="agentview", width=8, height=8, fx=8, fy=8, cx=4, cy=4, extrinsic_c2w=np.eye(4).tolist())
    return RGBDFrame(cam_name="agentview", monotonic_ns=1, rgb=np.full((8, 8, 3), 128, np.uint8), depth=np.ones((8, 8), np.float32), rgb_jpeg=b"", calibration=cal)


def test_daemon_seed_distractors_only_initial_scan():
    for enabled, expected in ((True, ["cream cheese", "basket", "bottle", "box", "can", "mug"]), (False, ["cream cheese", "basket"])):
        seg = _RecordingSegmenter()
        d = PerceptionDaemon(MockRobotHAL(), config=PerceptionConfig(segmenter_backend="sam3", seed_distractor_prompts=enabled), segmenter=seg, expected_labels=["cream cheese", "basket"])
        d._process_frames({"agentview": _frame()}, d._hal.get_state(), inject_delay=False)
        assert seg.calls[0] == expected
        d._seeded.set()
        d._process_frames({"agentview": _frame()}, d._hal.get_state(), inject_delay=False)
        assert seg.calls[1] == ["cream cheese", "basket"]
        d.close()


def test_daemon_latches_detected_distractor_for_post_seed_keyframes():
    class DetectingSegmenter(_RecordingSegmenter):
        def segment(self, frame, *, expected_labels=None, robot_mask=None):
            self.calls.append(list(expected_labels or []))
            if len(self.calls) == 1:
                mask = np.ones(frame.depth.shape, dtype=bool)
                return [Detection2D("cream cheese", mask, .9, (.5, .5, .5)),
                        Detection2D("bottle", mask, .9, (.5, .5, .5))]
            return []

    seg = DetectingSegmenter()
    d = PerceptionDaemon(MockRobotHAL(), config=PerceptionConfig(
        segmenter_backend="sam3", seed_distractor_prompts=True), segmenter=seg,
        expected_labels=["cream cheese"])
    d._process_frames({"agentview": _frame()}, d._hal.get_state(), inject_delay=False)
    d._seeded.set()
    d._process_frames({"agentview": _frame()}, d._hal.get_state(), inject_delay=False)
    assert seg.calls[0] == ["cream cheese", "bottle", "box", "can", "mug"]
    assert seg.calls[1] == ["cream cheese", "bottle"]
    d.close()
