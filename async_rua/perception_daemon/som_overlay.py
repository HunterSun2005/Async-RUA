"""Deterministic, lightweight Set-of-Mark overlays for RGB frames."""
from __future__ import annotations

import copy
import io
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from async_rua.contracts.types_v3 import SceneObjectV3
from async_rua.contracts.types import CameraCalibration
from async_rua.perception_daemon.geometry_3d import project_world_points

SOM_MODES = ("off", "id_pill")


def _value(cal: Any, name: str, default: Any = None) -> Any:
    if isinstance(cal, dict):
        if name in cal:
            return cal[name]
        for key in ("intrinsics", "K"):
            nested = cal.get(key)
            if isinstance(nested, dict) and name in nested:
                return nested[name]
            if key == "K" and nested is not None:
                matrix = np.asarray(nested)
                if matrix.shape == (3, 3):
                    return {"fx": matrix[0, 0], "fy": matrix[1, 1],
                            "cx": matrix[0, 2], "cy": matrix[1, 2]}.get(name, default)
    return getattr(cal, name, default)


def _extrinsic(cal: Any) -> Any:
    if isinstance(cal, dict):
        return cal.get("extrinsic_c2w", cal.get("extrinsics"))
    return getattr(cal, "extrinsic_c2w", None)


def _normalize_calibration(cal: Any) -> CameraCalibration | None:
    """Normalize supported calibration representations to ``CameraCalibration``."""
    if isinstance(cal, CameraCalibration):
        return cal
    if not isinstance(cal, dict):
        return None
    try:
        # Native LIBERO camera dictionaries use pose/pose_cv plus focal or k/K.
        if any(key in cal for key in ("pose", "pose_cv", "focal", "k")):
            from async_rua.sim_wallclock.libero_adapter import libero_camera_dict_to_calibration
            return libero_camera_dict_to_calibration("agentview", cal)
        ext = _extrinsic(cal)
        if ext is None or np.asarray(ext).shape != (4, 4):
            return None
        width = int(_value(cal, "width", 0))
        height = int(_value(cal, "height", 0))
        fx, fy = float(_value(cal, "fx")), float(_value(cal, "fy"))
        cx, cy = float(_value(cal, "cx")), float(_value(cal, "cy"))
        return CameraCalibration(
            name=str(cal.get("name", "agentview")), width=width, height=height,
            fx=fx, fy=fy, cx=cx, cy=cy,
            extrinsic_c2w=np.asarray(ext, dtype=float).tolist(),
        )
    except (TypeError, ValueError, KeyError, AttributeError, ImportError):
        return None


def scale_calibration(cal: Any, src_size: tuple[int, int], dst_size: tuple[int, int]) -> Any:
    """Scale a pinhole calibration from source pixels to destination pixels."""
    normalized = _normalize_calibration(cal)
    if normalized is not None:
        cal = normalized
    try:
        sw, sh = (float(src_size[0]), float(src_size[1]))
        dw, dh = (float(dst_size[0]), float(dst_size[1]))
        if min(sw, sh, dw, dh) <= 0:
            return None
        fx, fy = float(_value(cal, "fx")), float(_value(cal, "fy"))
        cx, cy = float(_value(cal, "cx")), float(_value(cal, "cy"))
        ext = _extrinsic(cal)
        if ext is None or np.asarray(ext).shape != (4, 4):
            return None
    except (TypeError, ValueError, AttributeError):
        return None
    sx, sy = dw / sw, dh / sh
    try:
        from dataclasses import replace
        return replace(cal, fx=fx * sx, fy=fy * sy, cx=cx * sx, cy=cy * sy,
                       width=int(round(dw)), height=int(round(dh)))
    except (TypeError, ValueError, AttributeError):
        return None


def project_object_uv(obj: SceneObjectV3, cal: Any, *, dst_size: tuple[int, int],
                      src_size: tuple[int, int] | None = None) -> tuple[float, float, float] | None:
    """Project an object's center, falling back to its top anchor if needed."""
    if cal is None:
        return None
    try:
        cal = _normalize_calibration(cal)
        if cal is None:
            return None
        work_cal = scale_calibration(cal, src_size, dst_size) if src_size else cal
        if work_cal is None:
            return None
        points = [np.asarray(obj.pos_xyz, dtype=float)]
        uv, depth = project_world_points(np.asarray(points), work_cal)
        candidates = [(uv[0], float(depth[0]))]
        if (candidates[0][1] <= 0.05 or not (0 <= candidates[0][0][0] < dst_size[0]
                                            and 0 <= candidates[0][0][1] < dst_size[1])):
            top = obj.anchors.get("top")
            if top is not None:
                uv2, depth2 = project_world_points(np.asarray([top], dtype=float), work_cal)
                candidates.append((uv2[0], float(depth2[0])))
        for point, dep in candidates:
            if dep > 0.05 and 0 <= point[0] < dst_size[0] and 0 <= point[1] < dst_size[1]:
                return float(point[0]), float(point[1]), dep
    except (TypeError, ValueError, AttributeError, IndexError):
        return None
    return None


def _font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(path, 10)
        except OSError:
            pass
    return ImageFont.load_default()


def render_som_overlay(image: Image.Image, objects: Sequence[SceneObjectV3], cal: Any, *,
                       mode: str = "id_pill", min_id_conf: float = 0.35,
                       src_size: tuple[int, int] | None = None) -> tuple[Image.Image, dict[str, tuple[int, int]]]:
    if mode == "off" or cal is None or not objects:
        return image, {}
    if mode not in SOM_MODES:
        raise ValueError(f"unknown SOM mode {mode!r}")
    rgb = image.convert("RGB")
    normalized = _normalize_calibration(cal)
    if normalized is None:
        return rgb, {}
    cal_w, cal_h = int(getattr(normalized, "width", 0)), int(getattr(normalized, "height", 0))
    effective_src_size = ((cal_w, cal_h) if cal_w > 0 and cal_h > 0
                          else (src_size or rgb.size))
    projected = []
    for obj in objects:
        if obj.status in ("stale", "held") or obj.id_conf < min_id_conf or not obj.short_id:
            continue
        uv = project_object_uv(obj, normalized, dst_size=rgb.size, src_size=effective_src_size)
        if uv is not None:
            projected.append((uv[2], obj.short_id, uv[0], uv[1]))
    if not projected:
        return rgb, {}
    projected.sort(key=lambda x: x[0], reverse=True)
    out = Image.new("RGBA", rgb.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(out)
    font = _font()
    placed: dict[str, tuple[int, int]] = {}
    for _, short_id, u, v in projected:
        x, y = int(round(u)), int(round(v))
        # Deterministically move later badges up, then sideways, until they separate.
        for attempt in range(12):
            if all(abs(x - px) >= 18 or abs(y - py) >= 14 for px, py in placed.values()):
                break
            if attempt % 2 == 0:
                y -= 12
            else:
                x += 18
            x = max(10, min(rgb.width - 10, x))
            y = max(7, min(rgb.height - 7, y))
        bbox = draw.textbbox((0, 0), short_id, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        min_x, max_x = tw // 2 + 4, rgb.width - ((tw + 1) // 2 + 4)
        min_y, max_y = th // 2 + 3, rgb.height - ((th + 1) // 2 + 3)
        if max_x < min_x:
            x = rgb.width // 2
        else:
            x = max(min_x, min(max_x, x))
        if max_y < min_y:
            y = rgb.height // 2
        else:
            y = max(min_y, min(max_y, y))
        left, top = x - tw // 2 - 4, y - th // 2 - 3
        right, bottom = x + (tw + 1) // 2 + 4, y + (th + 1) // 2 + 3
        draw.rounded_rectangle((left, top, right, bottom), radius=4,
                               fill=(18, 22, 28, 185), outline=(255, 255, 255, 220), width=1)
        draw.text((x - tw / 2 - bbox[0], y - th / 2 - bbox[1]), short_id,
                  font=font, fill=(255, 255, 255, 255))
        placed[short_id] = (x, y)
    return Image.alpha_composite(rgb.convert("RGBA"), out).convert("RGB"), placed


def encode_frame_jpeg(image_or_rgb: Image.Image | np.ndarray | bytes | str | Path, *, size: int,
                      objects: Sequence[SceneObjectV3] = (), cal: Any = None,
                      som_mode: str = "off", min_id_conf: float = 0.35, quality: int = 82) -> bytes:
    if isinstance(image_or_rgb, Image.Image):
        image = image_or_rgb.convert("RGB")
    elif isinstance(image_or_rgb, np.ndarray):
        image = Image.fromarray(image_or_rgb).convert("RGB")
    elif isinstance(image_or_rgb, (str, Path)):
        image = Image.open(image_or_rgb).convert("RGB")
    elif isinstance(image_or_rgb, (bytes, bytearray)):
        image = Image.open(io.BytesIO(image_or_rgb)).convert("RGB")
    else:
        raise TypeError("unsupported image input")
    normalized = _normalize_calibration(cal)
    cal_w = getattr(normalized, "width", 0) if normalized is not None else 0
    cal_h = getattr(normalized, "height", 0) if normalized is not None else 0
    src_size = (int(cal_w), int(cal_h)) if cal_w > 0 and cal_h > 0 else image.size
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.LANCZOS)
    if som_mode != "off":
        image, _ = render_som_overlay(image, objects, cal, mode=som_mode,
                                      min_id_conf=min_id_conf, src_size=src_size)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=quality)
    return buf.getvalue()
