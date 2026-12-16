"""2D mask segmenters operating strictly on rendered/captured RGB-D frames.

Provides:
- `Detection2D`: 2D semantic mask detection with score and mean RGB color.
- `MaskSegmenter`: runtime-checkable Protocol for pluggable segmentation backends.
- `ColorDepthSegmenter`: local zero-VRAM RGB-D color + 3D-height connected-component
  segmenter tuned for the Async-RUA tabletop manipulation benchmark palette.
- `Sam3Segmenter`: HTTP client wrapper speaking Fast-RUA's exact SAM3 service protocol
  (`http://127.0.0.1:18300`, `/health`, `/image`, `/segment`).
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

import cv2
import httpx
import numpy as np
from PIL import Image

from async_rua.contracts.types import RGBDFrame

from .geometry_3d import MIN_PIXELS, back_project_pixels, back_project_world_z

DEFAULT_SAM3_URL = "http://127.0.0.1:18300"

DEFAULT_BENCHMARK_LABELS: tuple[str, ...] = (
    "red_cube",
    "red_zone",
    "green_cube",
    "green_cylinder",
    "green_zone",
    "blue_cube",
    "blue_zone",
    "yellow_tray",
    "orange_block",
    "purple_pad",
    "divider",
)


@dataclass(slots=True)
class Detection2D:
    """Single-view 2D segmentation mask with label, confidence score, and median RGB."""

    label: str
    mask: np.ndarray  # bool (H, W)
    score: float
    color_rgb: tuple[float, float, float]
    bbox_2d: tuple[int, int, int, int] = (0, 0, 0, 0)  # x0, y0, x1, y1 inclusive
    area: int = 0


@runtime_checkable
class MaskSegmenter(Protocol):
    """Pluggable 2D mask segmentation backend operating on a single RGBDFrame."""

    def segment(
        self,
        frame: RGBDFrame,
        *,
        expected_labels: Optional[list[str]] = None,
        robot_mask: Optional[np.ndarray] = None,
    ) -> list[Detection2D]:
        """Return 2D object mask detections from ``frame`` (strictly RGB-D, no GT)."""
        ...


def _median_rgb_norm(rgb: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    pixels = rgb[mask]
    if len(pixels) == 0:
        return (0.5, 0.5, 0.5)
    med = np.median(pixels.astype(np.float32), axis=0) / 255.0
    return (float(med[0]), float(med[1]), float(med[2]))


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _clean_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Remove 1-px speckles via light morphological opening when mask is large enough."""
    u8 = mask.astype(np.uint8)
    if int(np.count_nonzero(u8)) < 40:
        return mask
    opened = cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return opened.astype(bool)


def _match_expected_label(
    default_label: str,
    prefix: str,
    expected_labels: Optional[Sequence[str]],
    *,
    is_flat: bool = False,
) -> str:
    """Optionally disambiguate a label using text-prompt hints (analogous to SAM3 prompts)."""
    if not expected_labels:
        return default_label
    if default_label in expected_labels:
        return default_label
    candidates = [lbl for lbl in expected_labels if lbl.startswith(prefix)]
    if not candidates:
        return default_label
    if is_flat:
        flat_cands = [c for c in candidates if c.endswith(("_zone", "_pad", "_mat", "_tray"))]
        if len(flat_cands) == 1:
            return flat_cands[0]
    else:
        elev_cands = [c for c in candidates if not c.endswith(("_zone", "_pad", "_mat"))]
        if len(elev_cands) == 1:
            return elev_cands[0]
    return default_label


class ColorDepthSegmenter:
    """Local zero-VRAM segmenter operating strictly on rendered RGB + back-projected Depth.

    Separates chromatic tabletop objects and flat target zones/pads via OpenCV HSV hue bands
    and back-projected 3D height above ``table_z`` (never simulator ground truth), plus
    neutral dark-gray elevated dividers while rejecting background table gray ``(0.78, 0.78, 0.80)``
    and optional robot masks.
    """

    def __init__(
        self,
        *,
        table_z: float = 0.0,
        min_pixels: int = max(MIN_PIXELS, 16),
        zone_min_pixels: int = 36,
        zone_min_saturation: int = 85,
        zone_min_value: int = 65,
        shadow_suppress_radius_m: float = 0.035,
        max_picture_share: float = 0.50,
        min_saturation: int = 65,
        min_value: int = 45,
        divider_max_saturation: int = 55,
        divider_min_value: int = 35,
        divider_max_value: int = 165,
        max_object_z: float = 0.45,
    ) -> None:
        self.table_z = float(table_z)
        self.min_pixels = int(min_pixels)
        self.zone_min_pixels = int(zone_min_pixels)
        self.zone_min_saturation = int(zone_min_saturation)
        self.zone_min_value = int(zone_min_value)
        self.shadow_suppress_radius_m = float(shadow_suppress_radius_m)
        self.max_picture_share = float(max_picture_share)
        self.min_saturation = int(min_saturation)
        self.min_value = int(min_value)
        self.divider_max_saturation = int(divider_max_saturation)
        self.divider_min_value = int(divider_min_value)
        self.divider_max_value = int(divider_max_value)
        self.max_object_z = float(max_object_z)

    def segment(
        self,
        frame: RGBDFrame,
        *,
        expected_labels: Optional[list[str]] = None,
        robot_mask: Optional[np.ndarray] = None,
    ) -> list[Detection2D]:
        rgb = np.asarray(frame.rgb, dtype=np.uint8)
        depth = np.asarray(frame.depth, dtype=np.float32)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got {rgb.shape}")
        h, w = rgb.shape[:2]
        max_pixels = int(self.max_picture_share * h * w)

        world_z, valid_d = back_project_world_z(depth, frame.calibration)

        eligible = valid_d & (world_z >= self.table_z - 0.03) & (world_z <= self.table_z + self.max_object_z)
        if robot_mask is not None:
            eligible &= ~np.asarray(robot_mask, dtype=bool)

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        # Exclude background table gray ~(0.78, 0.78, 0.80) -> low S, high V (~195..215)
        chromatic = eligible & (sat >= self.min_saturation) & (val >= self.min_value)

        detections: list[Detection2D] = []

        # 1. Red: H in [0..10] or [170..180]
        red_mask = chromatic & ((hue <= 10) | (hue >= 170))
        detections.extend(
            self._extract_height_split_components(
                red_mask,
                rgb=rgb,
                hsv=hsv,
                depth=depth,
                calibration=frame.calibration,
                world_z=world_z,
                valid_d=valid_d,
                elevated_label=_match_expected_label("red_cube", "red_", expected_labels, is_flat=False),
                flat_label=_match_expected_label("red_zone", "red_", expected_labels, is_flat=True),
                height_threshold_m=0.012,
                require_high_sv=True,
                max_pixels=max_pixels,
            )
        )

        # 2. Crimson / Magenta: H in [145..169] -> red_zone (flat z <= 0.015)
        crimson_mask = chromatic & (hue >= 145) & (hue <= 169)
        detections.extend(
            self._extract_simple_components(
                crimson_mask,
                rgb=rgb,
                hsv=hsv,
                world_z=world_z,
                valid_d=valid_d,
                label=_match_expected_label("red_zone", "red_", expected_labels, is_flat=True),
                max_z_above_table=0.018,
                min_z_above_table=None,
                max_pixels=max_pixels,
            )
        )

        # 3. Orange: H in [11..19] -> orange_block (elevated z > 0.012)
        orange_mask = chromatic & (hue >= 11) & (hue <= 19)
        detections.extend(
            self._extract_simple_components(
                orange_mask,
                rgb=rgb,
                hsv=hsv,
                world_z=world_z,
                valid_d=valid_d,
                label=_match_expected_label("orange_block", "orange_", expected_labels, is_flat=False),
                min_z_above_table=0.012,
                max_z_above_table=None,
                max_pixels=max_pixels,
            )
        )

        # 4. Yellow: H in [20..38] -> yellow_tray
        yellow_mask = chromatic & (hue >= 20) & (hue <= 38)
        detections.extend(
            self._extract_simple_components(
                yellow_mask,
                rgb=rgb,
                hsv=hsv,
                world_z=world_z,
                valid_d=valid_d,
                label=_match_expected_label("yellow_tray", "yellow_", expected_labels, is_flat=True),
                min_z_above_table=None,
                max_z_above_table=None,
                max_pixels=max_pixels,
            )
        )

        # 5. Green: H in [42..78] -> green_cube / green_cylinder (elevated z > 0.012)
        green_mask = chromatic & (hue >= 42) & (hue <= 78)
        detections.extend(
            self._extract_green_components(
                green_mask,
                rgb=rgb,
                hsv=hsv,
                depth=depth,
                calibration=frame.calibration,
                world_z=world_z,
                valid_d=valid_d,
                expected_labels=expected_labels,
                max_pixels=max_pixels,
            )
        )

        # 6. Cyan / Teal: H in [80..100] -> green_zone (flat z <= 0.015)
        cyan_mask = chromatic & (hue >= 80) & (hue <= 100)
        detections.extend(
            self._extract_simple_components(
                cyan_mask,
                rgb=rgb,
                hsv=hsv,
                world_z=world_z,
                valid_d=valid_d,
                label=_match_expected_label("green_zone", "green_", expected_labels, is_flat=True),
                min_z_above_table=None,
                max_z_above_table=0.018,
                max_pixels=max_pixels,
            )
        )

        # 7. Blue: H in [102..130] -> blue_cube (z > 0.015) vs blue_zone (z <= 0.015)
        blue_mask = chromatic & (hue >= 102) & (hue <= 130)
        detections.extend(
            self._extract_height_split_components(
                blue_mask,
                rgb=rgb,
                hsv=hsv,
                depth=depth,
                calibration=frame.calibration,
                world_z=world_z,
                valid_d=valid_d,
                elevated_label=_match_expected_label("blue_cube", "blue_", expected_labels, is_flat=False),
                flat_label=_match_expected_label("blue_zone", "blue_", expected_labels, is_flat=True),
                height_threshold_m=0.015,
                require_high_sv=False,
                max_pixels=max_pixels,
            )
        )

        # 8. Purple: H in [131..144] -> purple_pad
        purple_mask = chromatic & (hue >= 131) & (hue <= 144)
        detections.extend(
            self._extract_simple_components(
                purple_mask,
                rgb=rgb,
                hsv=hsv,
                world_z=world_z,
                valid_d=valid_d,
                label=_match_expected_label("purple_pad", "purple_", expected_labels, is_flat=True),
                min_z_above_table=None,
                max_z_above_table=None,
                max_pixels=max_pixels,
            )
        )

        # 9. Divider: dark neutral gray, low S, medium-low V, tall elevated z > 0.04 & height > 0.06
        divider_mask = (
            eligible
            & (sat <= self.divider_max_saturation)
            & (val >= self.divider_min_value)
            & (val <= self.divider_max_value)
            & (world_z > self.table_z + 0.008)
            & (world_z < self.table_z + 0.35)
        )
        detections.extend(
            self._extract_divider_components(
                divider_mask,
                rgb=rgb,
                world_z=world_z,
                valid_d=valid_d,
                label=_match_expected_label("divider", "divider", expected_labels, is_flat=False),
                max_pixels=max_pixels,
            )
        )

        return self._filter_shadow_zone_fragments(
            detections,
            hsv=hsv,
            depth=depth,
            valid_d=valid_d,
            calibration=frame.calibration,
        )

    def _score_component(self, area: int, hsv: np.ndarray, comp: np.ndarray, *, chromatic: bool = True) -> float:
        size_factor = min(1.0, area / 400.0)
        if chromatic:
            s_med = float(np.median(hsv[:, :, 1][comp])) / 255.0
            v_med = float(np.median(hsv[:, :, 2][comp])) / 255.0
            base = 0.72 + 0.14 * s_med + 0.06 * v_med + 0.06 * size_factor
        else:
            base = 0.74 + 0.16 * size_factor
        return float(min(0.98, max(0.55, base)))

    def _iter_components(self, mask: np.ndarray, max_pixels: int) -> list[tuple[np.ndarray, int]]:
        if not mask.any():
            return []
        cleaned = _clean_binary_mask(mask)
        n_labels, cc_labels, stats, _ = cv2.connectedComponentsWithStats(
            cleaned.astype(np.uint8), connectivity=8
        )
        out: list[tuple[np.ndarray, int]] = []
        for idx in range(1, n_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < self.min_pixels or area > max_pixels:
                continue
            out.append((cc_labels == idx, area))
        return out

    def _extract_simple_components(
        self,
        mask: np.ndarray,
        *,
        rgb: np.ndarray,
        hsv: np.ndarray,
        world_z: np.ndarray,
        valid_d: np.ndarray,
        label: str,
        min_z_above_table: Optional[float],
        max_z_above_table: Optional[float],
        max_pixels: int,
    ) -> list[Detection2D]:
        results: list[Detection2D] = []
        for comp, area in self._iter_components(mask, max_pixels):
            zs = world_z[comp & valid_d]
            if len(zs) < self.min_pixels // 2:
                continue
            z_top = float(np.percentile(zs, 85)) - self.table_z
            if min_z_above_table is not None and z_top <= min_z_above_table:
                continue
            if max_z_above_table is not None and z_top > max_z_above_table:
                continue
            results.append(
                Detection2D(
                    label=label,
                    mask=comp,
                    score=self._score_component(area, hsv, comp, chromatic=True),
                    color_rgb=_median_rgb_norm(rgb, comp),
                    bbox_2d=_mask_bbox(comp),
                    area=area,
                )
            )
        return results

    def _extract_height_split_components(
        self,
        mask: np.ndarray,
        *,
        rgb: np.ndarray,
        hsv: np.ndarray,
        depth: np.ndarray,
        calibration: Any,
        world_z: np.ndarray,
        valid_d: np.ndarray,
        elevated_label: str,
        flat_label: str,
        height_threshold_m: float,
        require_high_sv: bool,
        max_pixels: int,
    ) -> list[Detection2D]:
        """Classify same-hue elevated objects vs flat zones strictly from back-projected 3D height.

        Also cleanly separates an elevated cube sitting on top of a same-color flat zone
        without clipping the lower side face of an isolated cube.
        """
        results: list[Detection2D] = []

        for comp, area in self._iter_components(mask, max_pixels):
            valid_comp = comp & valid_d
            zs = world_z[valid_comp]
            if len(zs) < self.min_pixels // 2:
                continue
            z_top = float(np.percentile(zs, 85)) - self.table_z

            if z_top <= height_threshold_m:
                results.append(
                    Detection2D(
                        label=flat_label,
                        mask=comp,
                        score=self._score_component(area, hsv, comp, chromatic=True),
                        color_rgb=_median_rgb_norm(rgb, comp),
                        bbox_2d=_mask_bbox(comp),
                        area=area,
                    )
                )
                continue

            if require_high_sv:
                s_p90 = float(np.percentile(hsv[:, :, 1][comp], 90))
                v_p90 = float(np.percentile(hsv[:, :, 2][comp], 90))
                if s_p90 < 85.0 or v_p90 < 85.0:
                    continue

            # Check if a flat same-color zone extends substantially around the elevated object
            split_z = self.table_z + min(height_threshold_m, 0.012)
            flat_sub = valid_comp & (world_z <= split_z)
            elev_sub = valid_comp & (world_z > split_z)
            flat_area = int(np.count_nonzero(flat_sub))
            elev_area = int(np.count_nonzero(elev_sub))

            split_into_both = False
            if flat_area >= max(self.min_pixels * 2, int(0.28 * area)) and elev_area >= self.min_pixels:
                fvs, fus = np.nonzero(flat_sub)
                evs, eus = np.nonzero(elev_sub)
                flat_xy = back_project_pixels(fus, fvs, depth[fvs, fus], calibration)[:, :2]
                elev_xy = back_project_pixels(eus, evs, depth[evs, eus], calibration)[:, :2]
                flat_span = float(np.max(np.percentile(flat_xy, 95, axis=0) - np.percentile(flat_xy, 5, axis=0)))
                elev_span = float(np.max(np.percentile(elev_xy, 95, axis=0) - np.percentile(elev_xy, 5, axis=0)))
                if flat_span > elev_span + 0.025:
                    split_into_both = True

            if split_into_both:
                results.append(
                    Detection2D(
                        label=elevated_label,
                        mask=elev_sub,
                        score=self._score_component(elev_area, hsv, elev_sub, chromatic=True),
                        color_rgb=_median_rgb_norm(rgb, elev_sub),
                        bbox_2d=_mask_bbox(elev_sub),
                        area=elev_area,
                    )
                )
                results.append(
                    Detection2D(
                        label=flat_label,
                        mask=flat_sub,
                        score=self._score_component(flat_area, hsv, flat_sub, chromatic=True),
                        color_rgb=_median_rgb_norm(rgb, flat_sub),
                        bbox_2d=_mask_bbox(flat_sub),
                        area=flat_area,
                    )
                )
            else:
                results.append(
                    Detection2D(
                        label=elevated_label,
                        mask=comp,
                        score=self._score_component(area, hsv, comp, chromatic=True),
                        color_rgb=_median_rgb_norm(rgb, comp),
                        bbox_2d=_mask_bbox(comp),
                        area=area,
                    )
                )

        return results

    def _extract_green_components(
        self,
        mask: np.ndarray,
        *,
        rgb: np.ndarray,
        hsv: np.ndarray,
        depth: np.ndarray,
        calibration: Any,
        world_z: np.ndarray,
        valid_d: np.ndarray,
        expected_labels: Optional[list[str]],
        max_pixels: int,
    ) -> list[Detection2D]:
        results: list[Detection2D] = []

        has_cyl_hint = bool(expected_labels and "green_cylinder" in expected_labels)
        has_cube_hint = bool(expected_labels and "green_cube" in expected_labels)

        for comp, area in self._iter_components(mask, max_pixels):
            valid_comp = comp & valid_d
            zs = world_z[valid_comp]
            if len(zs) < self.min_pixels // 2:
                continue
            z_top = float(np.percentile(zs, 85)) - self.table_z
            if z_top <= 0.012:
                # Green hue band [42..78] is for elevated green cubes/cylinders only
                # (green_zone is cyan/teal [80..100]); skip low-z shadow edge fragments.
                continue
            if has_cyl_hint and not has_cube_hint:
                label = "green_cylinder"
            elif has_cube_hint and not has_cyl_hint:
                label = "green_cube"
            else:
                # Distinguish tall/slender green cylinder vs roughly cubic green_cube via 3D aspect
                vs, us = np.nonzero(valid_comp)
                pts = back_project_pixels(us, vs, depth[vs, us], calibration)
                dx = float(np.percentile(pts[:, 0], 95) - np.percentile(pts[:, 0], 5))
                dy = float(np.percentile(pts[:, 1], 95) - np.percentile(pts[:, 1], 5))
                horiz = max(dx, dy, 1e-4)
                height = float(np.percentile(pts[:, 2], 97)) - self.table_z
                label = "green_cylinder" if (height / horiz >= 1.25) else "green_cube"
            results.append(
                Detection2D(
                    label=label,
                    mask=comp,
                    score=self._score_component(area, hsv, comp, chromatic=True),
                    color_rgb=_median_rgb_norm(rgb, comp),
                    bbox_2d=_mask_bbox(comp),
                    area=area,
                )
            )
        return results

    def _extract_divider_components(
        self,
        mask: np.ndarray,
        *,
        rgb: np.ndarray,
        world_z: np.ndarray,
        valid_d: np.ndarray,
        label: str,
        max_pixels: int,
    ) -> list[Detection2D]:
        results: list[Detection2D] = []
        for comp, area in self._iter_components(mask, max_pixels):
            zs = world_z[comp & valid_d]
            if len(zs) < self.min_pixels:
                continue
            z_top = float(np.percentile(zs, 95))
            z_bot = float(np.percentile(zs, 5))
            # Must be elevated (> 0.04 m above table), grounded near table (< 0.05 m), and tall (> 0.06 m)
            if (z_top - self.table_z) <= 0.04:
                continue
            if (z_bot - self.table_z) > 0.05:
                continue
            base_z = self.table_z if (z_bot - self.table_z) <= 0.025 else z_bot
            height = z_top - base_z
            if height <= 0.06:
                continue
            results.append(
                Detection2D(
                    label=label,
                    mask=comp,
                    score=self._score_component(area, np.empty((1, 1, 3)), comp, chromatic=False),
                    color_rgb=_median_rgb_norm(rgb, comp),
                    bbox_2d=_mask_bbox(comp),
                    area=area,
                )
            )
        return results

    @staticmethod
    def _circular_hue_diff(h1: float, h2: float) -> float:
        d = abs(h1 - h2)
        return min(d, 180.0 - d)

    def _filter_shadow_zone_fragments(
        self,
        detections: list[Detection2D],
        *,
        hsv: np.ndarray,
        depth: np.ndarray,
        valid_d: np.ndarray,
        calibration: Any,
    ) -> list[Detection2D]:
        """Reject tiny/dim flat zone fragments and shadow-induced zone slivers near elevated objects."""
        if not detections:
            return detections

        # Precompute 3D XY centroid, XY span, and median hue for elevated cubes/cylinders/blocks
        elevated_info: list[tuple[str, float, float, float, float]] = []
        for det in detections:
            if det.label.endswith(("_zone", "_pad")) or det.label in ("yellow_tray", "divider"):
                continue
            vmask = det.mask & valid_d
            vs, us = np.nonzero(vmask)
            if len(us) == 0:
                continue
            pts = back_project_pixels(us, vs, depth[vs, us], calibration)
            ex = float(np.median(pts[:, 0]))
            ey = float(np.median(pts[:, 1]))
            e_span = float(
                max(
                    np.percentile(pts[:, 0], 95) - np.percentile(pts[:, 0], 5),
                    np.percentile(pts[:, 1], 95) - np.percentile(pts[:, 1], 5),
                )
            )
            e_hue = float(np.median(hsv[:, :, 0][det.mask]))
            elevated_info.append((det.label, ex, ey, e_span, e_hue))

        filtered: list[Detection2D] = []
        for det in detections:
            if not det.label.endswith(("_zone", "_pad")):
                filtered.append(det)
                continue

            # Stronger area & SV gate for flat zones/pads to eliminate shadow slivers
            if det.area < self.zone_min_pixels:
                continue
            s_med = float(np.median(hsv[:, :, 1][det.mask]))
            v_med = float(np.median(hsv[:, :, 2][det.mask]))
            if s_med < self.zone_min_saturation or v_med < self.zone_min_value:
                continue

            if not elevated_info:
                filtered.append(det)
                continue

            vmask = det.mask & valid_d
            vs, us = np.nonzero(vmask)
            if len(us) == 0:
                continue
            pts = back_project_pixels(us, vs, depth[vs, us], calibration)
            # Back-project 2D mask centroid (or median valid world XY)
            zx = float(np.median(pts[:, 0]))
            zy = float(np.median(pts[:, 1]))
            z_span = float(
                max(
                    np.percentile(pts[:, 0], 95) - np.percentile(pts[:, 0], 5),
                    np.percentile(pts[:, 1], 95) - np.percentile(pts[:, 1], 5),
                )
            )
            z_hue = float(np.median(hsv[:, :, 0][det.mask]))

            suppressed = False
            for e_label, ex, ey, e_span, e_hue in elevated_info:
                if math.hypot(zx - ex, zy - ey) <= self.shadow_suppress_radius_m:
                    hue_conflict = self._circular_hue_diff(z_hue, e_hue) > 15.0
                    is_wrapping_pad = z_span > e_span + 0.030 and det.area >= max(self.zone_min_pixels * 3, 120)
                    if hue_conflict and not is_wrapping_pad:
                        suppressed = True
                        break
                    # Even for same-hue, reject tiny shadow slivers that don't extend past the cube
                    if not is_wrapping_pad and det.area < max(self.zone_min_pixels * 2, 80):
                        suppressed = True
                        break
            if not suppressed:
                filtered.append(det)

        return filtered


def sam3_image_id(rgb: np.ndarray) -> str:
    """Compute the exact SHA-256 image ID used by Fast-RUA's SAM3 HTTP service."""
    h, w = rgb.shape[:2]
    digest = hashlib.sha256(b"%dx%d:" % (h, w))
    digest.update(memoryview(np.ascontiguousarray(rgb)).cast("B"))
    return digest.hexdigest()


class Sam3Segmenter:
    """SAM3 HTTP segmenter speaking Fast-RUA's exact `services/sam3_server.py` protocol.

    Protocol (`http://127.0.0.1:18300`):
    - ``GET /health`` -> ``{"ok": true, ...}``
    - ``POST /image`` -> ``{"rgb_b64": ..., "shape": [H, W]}`` -> ``{"image_id": sha256}``
    - ``POST /segment`` -> ``{"image_id": sha256, "text": ..., "max_masks": ..., "min_score": ...}``
      -> ``{"masks": [{"png_b64": ..., "score": float, "box": [x0, y0, x1, y1], "area": int}]}``
    """

    def __init__(
        self,
        url: str = DEFAULT_SAM3_URL,
        *,
        default_prompts: Optional[Sequence[str]] = None,
        timeout_s: float = 10.0,
        min_score: float = 0.25,
        max_masks_per_prompt: int = 4,
        min_pixels: int = MIN_PIXELS,
        max_picture_share: float = 0.85,
        remember_images: int = 256,
        http_client: Optional[httpx.Client] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.default_prompts = list(default_prompts or DEFAULT_BENCHMARK_LABELS)
        self.timeout_s = float(timeout_s)
        self.min_score = float(min_score)
        self.max_masks_per_prompt = int(max_masks_per_prompt)
        self.min_pixels = int(min_pixels)
        self.max_picture_share = float(max_picture_share)
        self._remember = int(remember_images)
        self._owns_client = http_client is None
        if http_client is not None:
            self._http = http_client
        else:
            kwargs: dict[str, Any] = {
                "base_url": self.url,
                "timeout": self.timeout_s,
                "trust_env": False,
            }
            if transport is not None:
                kwargs["transport"] = transport
            self._http = httpx.Client(**kwargs)
        self._known: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()

    def health(self) -> dict[str, Any]:
        status, data = self._request("GET", "/health", None)
        if status != 200:
            raise RuntimeError(f"SAM3 /health failed ({status}): {data.get('error', data)}")
        return data

    def available(self) -> bool:
        try:
            return bool(self.health().get("ok"))
        except Exception:
            return False

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> "Sam3Segmenter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def segment(
        self,
        frame: RGBDFrame,
        *,
        expected_labels: Optional[list[str]] = None,
        robot_mask: Optional[np.ndarray] = None,
    ) -> list[Detection2D]:
        rgb = np.ascontiguousarray(np.asarray(frame.rgb, dtype=np.uint8))
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got {rgb.shape}")
        h, w = rgb.shape[:2]
        max_pixels = int(self.max_picture_share * h * w)
        prompts = list(expected_labels) if expected_labels else list(self.default_prompts)
        if not prompts:
            return []

        key = sam3_image_id(rgb)
        if not self._has(key):
            self._upload(rgb, key)

        detections: list[Detection2D] = []
        for label in prompts:
            text_prompt = label.replace("_", " ").strip()
            body = {
                "image_id": key,
                "text": text_prompt,
                "max_masks": self.max_masks_per_prompt,
                "min_score": self.min_score,
            }
            status, data = self._post("/segment", body)
            if status == 404 and data.get("error") == "unknown image":
                self._forget(key)
                self._upload(rgb, key)
                status, data = self._post("/segment", body)
            if status != 200:
                raise RuntimeError(f"SAM3 /segment failed ({status}): {data.get('error', data)}")

            for entry in data.get("masks", []):
                mask = self._decode_mask(entry["png_b64"], h, w)
                if robot_mask is not None:
                    mask = mask & ~np.asarray(robot_mask, dtype=bool)
                area = int(np.count_nonzero(mask))
                if area < self.min_pixels or area > max_pixels:
                    continue
                score = float(entry.get("score", 0.0))
                if score < self.min_score:
                    continue
                raw_box = entry.get("box")
                bbox_2d = (
                    (int(raw_box[0]), int(raw_box[1]), int(raw_box[2]), int(raw_box[3]))
                    if raw_box is not None and len(raw_box) == 4
                    else _mask_bbox(mask)
                )
                detections.append(
                    Detection2D(
                        label=label,
                        mask=mask,
                        score=score,
                        color_rgb=_median_rgb_norm(rgb, mask),
                        bbox_2d=bbox_2d,
                        area=area,
                    )
                )

        return detections

    def _has(self, key: str) -> bool:
        with self._lock:
            if key in self._known:
                self._known.move_to_end(key)
                return True
            return False

    def _forget(self, key: str) -> None:
        with self._lock:
            self._known.pop(key, None)

    def _upload(self, rgb: np.ndarray, key: str) -> None:
        body = {
            "rgb_b64": base64.b64encode(memoryview(rgb).cast("B")).decode("ascii"),
            "shape": [int(rgb.shape[0]), int(rgb.shape[1])],
        }
        status, data = self._post("/image", body)
        if status != 200:
            raise RuntimeError(f"SAM3 /image upload failed ({status}): {data.get('error', data)}")
        returned_id = data.get("image_id")
        if returned_id is not None and returned_id != key:
            raise RuntimeError(f"SAM3 returned image_id={returned_id!r}, expected {key!r}")
        with self._lock:
            self._known[key] = None
            while len(self._known) > self._remember:
                self._known.popitem(last=False)

    def _post(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        status, data = self._request("POST", path, body)
        if status == 503 and "out of memory" in str(data.get("error", "")):
            time.sleep(0.5)
            status, data = self._request("POST", path, body)
        return status, data

    def _request(
        self,
        method: str,
        path: str,
        body: Optional[dict[str, Any]],
    ) -> tuple[int, dict[str, Any]]:
        resp: Optional[httpx.Response] = None
        for attempt in (1, 2):
            try:
                resp = self._http.request(method, path, json=body)
                break
            except httpx.TimeoutException as exc:
                raise ConnectionError(
                    f"SAM3 service at {self.url} timed out after {self.timeout_s:g}s"
                ) from exc
            except httpx.TransportError as exc:
                if attempt == 2:
                    raise ConnectionError(
                        f"SAM3 service at {self.url} unreachable ({type(exc).__name__}: {exc})"
                    ) from exc
                time.sleep(0.1)
        assert resp is not None
        try:
            data = resp.json()
        except ValueError:
            data = {"error": resp.text[:300]}
        if not isinstance(data, dict):
            data = {"error": repr(data)[:300]}
        return resp.status_code, data

    @staticmethod
    def _decode_mask(png_b64: str, h: int, w: int) -> np.ndarray:
        with Image.open(io.BytesIO(base64.b64decode(png_b64))) as im:
            mask = np.asarray(im.convert("L")) > 0
        if mask.shape != (h, w):
            raise ValueError(f"SAM3 mask shape {mask.shape} != expected {(h, w)}")
        return mask
