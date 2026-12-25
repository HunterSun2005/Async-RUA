import hashlib
import io
import json
import pytest
from PIL import Image

from async_rua.context_manager.kv_prompt_v3 import AppendOnlyContextManagerV3
from async_rua.tools.import_official import V27_SFT_DATASET
from async_rua.tools.train_qlora_v3 import apply_mix_weights, validate_pack
from async_rua.tools.transpile_trace import _motions, transpile_episode


def _contact_trace(end_xyz, *, status="interrupted", stop=None, success=True):
    return {
        "episode_id": "ep00001",
        "suite": "libero_10",
        "task_id": "libero_10_t3",
        "instruction": "close drawer",
        "success": success,
        "rpcs": [
            {"name": "goto", "args": {"xyz": [0.45, 0.0, 0.2]}, "status": status,
             "stop": {"blocked": True} if stop is None else stop, "holding": False},
            {"name": "wait", "args": {"ms": 100}, "status": "completed", "holding": False},
        ],
        "snapshots": [
            {"rpc_index": 0, "eef_pose": [0.40, 0.0, 0.2, 0, 0, 0, 1], "holding": False, "objects": []},
            {"rpc_index": 1, "eef_pose": [*end_xyz, 0, 0, 0, 1], "holding": False, "objects": []},
        ],
    }


def test_contact_stop_short_noop_opt_in_and_strict_rejects():
    short_trace = _contact_trace([0.402, 0.0, 0.2], status="blocked")
    # Default v26 contract still rejects sub-5mm stops
    assert transpile_episode(short_trace).error == "unsettled RPC 0"
    # Opt-in v27 articulated contract settles sub-5mm stop as contact_stop_noop
    adjs = []
    motions = list(_motions(short_trace, adjustments=adjs, allow_short_contact_noop=True))
    assert len(motions) == 1 and motions[0][0] == "wait"
    assert len(adjs) == 1 and adjs[0]["kind"] == "contact_stop_noop"
    # Unsafe/failed cases still fail closed even when opted in
    for bad in (
        _contact_trace([0.402, 0.0, 0.2], stop={"blocked": True, "jammed": True}),
        _contact_trace([0.402, 0.0, 0.2], success=False),
    ):
        with pytest.raises(ValueError, match="unsettled RPC 0"):
            list(_motions(bad, allow_short_contact_noop=True))


def test_mix_weights_noop():
    rows = [{"source": "a", "episode_id": "1"}]
    out, manifest = apply_mix_weights(rows, None)
    assert out == rows
    assert manifest["applied"] is False


def test_mix_weights_integer_and_manifest():
    rows = [{"source": "mujoco_3w_press", "suite": "m", "augmentation": "x", "episode_id": "1"},
            {"source": "other", "suite": "l", "augmentation": "y", "episode_id": "2"}]
    out, manifest = apply_mix_weights(rows, {"source:mujoco_3w_press": 2}, seed=3)
    assert len(out) == 3
    assert manifest["by_source"]["mujoco_3w_press"] == {"before": 1, "after": 2}


def test_mix_weights_fractional_is_deterministic():
    rows = [{"source": "a", "episode_id": str(i)} for i in range(8)]
    a, ma = apply_mix_weights(rows, {"source:a": 0.5}, seed=9)
    b, mb = apply_mix_weights(rows, {"source:a": 0.5}, seed=9)
    assert a == b and ma["output_packs"] == mb["output_packs"]


def test_mix_weights_rejects_unknown_prefix():
    with pytest.raises(ValueError, match="unknown mix_weights prefix: 'foo'"):
        apply_mix_weights([], {"foo:bar": 2})


def _v27_validation_row(profile="v27"):
    image = io.BytesIO()
    Image.new("RGB", (256, 256), "red").save(image, "JPEG")
    jpeg = image.getvalue()
    context = AppendOnlyContextManagerV3("put the cube in the basket", [], [jpeg], prompt_profile=profile)
    context.append_turn("queue=[a:move@0%] H_ms=100 predict_next_on=-", "move(o1)", "S2", [jpeg, jpeg])
    context.append_turn("queue=[] H_ms=0 predict_next_on=-", "done()", "S2", [jpeg, jpeg])
    messages = context.build_messages()
    sections = ["S1", "S2", "S4", "S4", "S4", "S4"]
    digest = hashlib.sha256()
    turns = []
    for index, message in enumerate(messages):
        digest.update(json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
        if index in (3, 5):
            turns.append({"assistant_index": index, "prefix_sha256": digest.copy().hexdigest(), "vision_tier": "S2"})
    return dict(
        episode_id="libero/libero/ep00001", suite="libero_10", task_id="libero_10_t1", seed=0,
        init_state_sha256="0" * 64, source="fixture", split="eval", messages=messages,
        sections=sections, s1_sha256=context.get_static_prefix_hash(),
        loss_mask=[0, 0, 0, 0, 0, 1], assistant_only=True, turns=turns, dataset=V27_SFT_DATASET,
    )


def test_validate_v27_protocol_and_masked_counterfactual():
    row = _v27_validation_row()
    validate_pack(row, train=False)
    with pytest.raises(ValueError, match="S1 global prefix changed"):
        validate_pack(_v27_validation_row("v26"), train=False)
