"""Opt-in SAM3 server with two resident image states and batched text queries.

Run with python -m async_rua.perception_daemon.sam3_fast_server --port 18301.
The harness (including torch) is imported only by the server entry point.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


def encode_mask_packbits(mask: np.ndarray) -> str:
    """Encode a row-major binary mask with zero padding in the last byte."""
    bits = np.packbits(np.asarray(mask, dtype=np.uint8).ravel())
    return base64.b64encode(bits).decode("ascii")


def decode_mask_packbits(mask_b64: str, shape: Sequence[int]) -> np.ndarray:
    h, w = shape
    bits = np.frombuffer(base64.b64decode(mask_b64, validate=True), dtype=np.uint8)
    if h <= 0 or w <= 0 or bits.size != (h * w + 7) // 8:
        raise ValueError(f"Invalid packed mask length for shape {shape}")
    return np.unpackbits(bits, count=h * w).reshape(h, w).view(bool)


class LRUGpuStateCache:
    """Own references to the most recent image states on the single GPU worker."""

    def __init__(self, capacity: int = 2):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._states: OrderedDict[str, Any] = OrderedDict()

    def __len__(self) -> int:
        return len(self._states)

    def get(self, image_id: str) -> Any:
        if image_id not in self._states:
            return None
        self._states.move_to_end(image_id)
        return self._states[image_id]

    def put(self, image_id: str, state: Any) -> None:
        self._states[image_id] = state
        self._states.move_to_end(image_id)
        if len(self._states) > self.capacity:
            self._states.popitem(last=False)


def _batch_mask(mask: np.ndarray, score: float, fmt: str) -> dict:
    if fmt == "png":
        from harness.services.sam3_server import mask_json

        legacy = mask_json(mask, score)
        bbox, encoded = legacy["box"], legacy["png_b64"]
    else:
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        bbox = [int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])]
        encoded = encode_mask_packbits(mask)
    return {"score": round(score, 4), "bbox": bbox, "mask_b64": encoded,
            "mask_format": fmt, "shape": list(mask.shape)}


def _server_types(base):
    """Build subclasses lazily so CPU clients need neither torch nor the SAM3 package."""

    @dataclass
    class Picture(base.Picture):
        image_id: str

    class Engine(base.Engine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.states = LRUGpuStateCache()

        def encode(self, rgb: np.ndarray) -> Picture:
            # Keep the FPN result already produced by set_image, in addition to the
            # stride-preserving pinned trunk used by the harness for older images.
            key = base.image_id(rgb)
            with base.torch.inference_mode(), self._autocast():
                self.tap.record = True
                try:
                    state = self.proc.set_image(base.Image.fromarray(rgb))
                    trunk = [base.to_host(t.to(base.torch.bfloat16)) for t in self.tap.recorded]
                finally:
                    self.tap.record = False
                    self.tap.recorded = None
                self.states.put(key, state)
            nbytes = sum(t.numel() * t.element_size() for t in trunk)
            return Picture(trunk, *rgb.shape[:2], nbytes, key)

        def _state(self, pic: Picture) -> dict:
            state = self.states.get(pic.image_id)
            if state is None:
                state = super()._state(pic)
                self.states.put(pic.image_id, state)
            # Isolate prompt-specific dictionary updates while sharing tensor storage.
            return {**state, "backbone_out": dict(state["backbone_out"])}

        def by_text_batch(self, pic: Picture, prompts: dict) -> dict:
            # by_text uses the harness text LRU, autocast, stable ranking and
            # chunked upsampling. One Service._gpu job covers the entire sweep.
            return {text: self.by_text(pic, p.text, p.max_masks, p.min_score)
                    for text, p in prompts.items()}

    class Service(base.Service):
        def get_health(self, body: dict) -> tuple[dict, str]:
            payload, note = super().get_health(body)
            payload["capabilities"] = ["segment_batch", "packbits"]
            return payload, note

        def post_segment_batch(self, body: dict) -> tuple[dict, str]:
            key, texts = body.get("image_id"), body.get("texts")
            fmt = body.get("mask_format", "packbits")
            if not isinstance(key, str) or not key:
                raise base.bad("image_id must be the string that /image returned")
            if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
                raise base.bad("texts must be a non-empty list of strings")
            if fmt not in ("packbits", "png"):
                raise base.bad("mask_format must be packbits or png")
            prompts = {text: base.parse_prompt({
                "text": text, "max_masks": body.get("max_masks", 4),
                "min_score": body.get("min_score", 0.3),
            }) for text in texts}
            pic = self.pictures.get(key)
            if pic is None:
                raise base.HttpError(404, "unknown image")
            found, _ = self._gpu(self.engine.by_text_batch, pic, prompts)
            results = {text: [_batch_mask(m, s, fmt) for m, s in masks if m.any()]
                       for text, masks in found.items()}
            return {"image_id": key, "results": results}, f"{key[:10]} {len(results)} texts"

    return Engine, Service


def main(argv: list[str] | None = None) -> int:
    from harness.services import sam3_server as base

    # The harness CLI resolves its constructors and the handler's route table
    # from module globals. Scope the overrides to this server's lifetime.
    original = base.Engine, base.Service, base.ROUTES
    engine, service = _server_types(base)
    try:
        base.Engine, base.Service = engine, service
        base.ROUTES = {
            **base.ROUTES,
            ("GET", "/health"): ("health", service.get_health),
            ("POST", "/segment_batch"): ("segment", service.post_segment_batch),
        }
        return base.main(argv)
    finally:
        base.Engine, base.Service, base.ROUTES = original


if __name__ == "__main__":
    raise SystemExit(main())
