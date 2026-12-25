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
import re
import socket
import threading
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
DEFAULT_SAM3_TIMEOUT_S: float = 3.0

#: Matching `harness/src/rua_harness/vision/rgbd.py`:
#: An outline lying this much on the robot, with a score below ROBOT_SCORE, shows the robot.
ON_ROBOT: float = 0.5
ROBOT_SCORE: float = 0.5
SAME_OUTLINE_IOU: float = 0.85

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

S2_SEED_DISTRACTOR_LABELS: tuple[str, ...] = ("bottle", "box", "can", "mug", "bowl", "plate")
_WORKCELL_3W_KEYWORDS = ("fixture", "white cover", "groove", "seal", "rubber", "workcell", "lid")


def expand_seed_query_labels(
    task_labels: Sequence[str], *, enable_distractors: bool = False,
    distractor_bank: Sequence[str] = S2_SEED_DISTRACTOR_LABELS, max_distractors: int = 4,
) -> list[str]:
    """Return task labels with optional generic tabletop labels for the initial SAM3 seed."""
    labels: list[str] = []
    seen: set[str] = set()
    for label in task_labels:
        key = str(label).strip().lower()
        if key not in seen:
            labels.append(label)
            seen.add(key)
    if not enable_distractors or not task_labels:
        return labels
    lowered = [str(label).lower() for label in task_labels]
    if any("_" in str(label) for label in task_labels) or any(
        keyword in text for text in lowered for keyword in _WORKCELL_3W_KEYWORDS
    ):
        return list(task_labels)
    added = 0
    for distractor in distractor_bank:
        if added >= max(0, int(max_distractors)):
            break
        token = str(distractor).strip()
        norm = token.lower()
        if not norm or norm in seen or any(norm in text for text in lowered):
            continue
        labels.append(distractor)
        seen.add(norm)
        added += 1
    return labels


def is_distractor_label(label: str, task_labels: Sequence[str]) -> bool:
    """Whether ``label`` is absent from the normalized task-label set."""
    norm = str(label).strip().lower()
    return norm not in {str(item).strip().lower() for item in task_labels}

# ---------------------------------------------------------------------------
# Pure natural-language instruction -> semantic object query label extractor
# (ZERO simulator / TaskSpec.objects access)
# ---------------------------------------------------------------------------

_COLOR_MODIFIERS: tuple[str, ...] = (
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "purple",
    "black",
    "white",
    "gray",
    "grey",
    "brown",
    "pink",
    "silver",
    "gold",
    "beige",
    "tan",
    "cyan",
    "teal",
    "magenta",
    "navy",
    "dark",
    "light",
)

_COMPOUND_COLOR_RE = re.compile(
    r"\b("
    + "|".join(_COLOR_MODIFIERS)
    + r")\s+and\s+("
    + "|".join(_COLOR_MODIFIERS)
    + r")\s+([a-z][a-z0-9_-]*)\b"
)

_MULTIWORD_SEPARATORS: tuple[str, ...] = (
    "to the front of",
    "to the back of",
    "to the left of",
    "to the right of",
    "at the front of",
    "at the back of",
    "at the top of",
    "at the bottom of",
    "in the middle of",
    "in the center of",
    "in the centre of",
    "on the left of",
    "on the right of",
    "on the side of",
    "on top of",
    "in front of",
    "next to",
    "close to",
    "near to",
    "away from",
    "far from",
    "adjacent to",
    "out of",
    "inside of",
    "outside of",
    "pick up",
    "picks up",
    "picking up",
    "put down",
    "put back",
    "place down",
    "place back",
    "set down",
    "set the",
    "set a",
    "set an",
    "set it",
    "set them",
    "press the",
    "press a",
    "lift up",
    "move back",
    "move away",
    "pull open",
    "push open",
    "pull out",
    "push in",
    "slide out",
    "slide in",
    "turn on",
    "turn off",
    "switch on",
    "switch off",
    "take out",
    "drop off",
    "stack up",
    "line up",
    "open up",
    "close up",
)

_MULTIWORD_SEP_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in _MULTIWORD_SEPARATORS) + r")\b"
)

_SINGLE_WORD_SEPARATORS: frozenset[str] = frozenset(
    {
        # Manipulation & general verbs (omitting object-noun homonyms like can/stand/press/switch/set)
        "pick", "picks", "picking", "picked",
        "place", "places", "placing", "placed",
        "put", "puts", "putting",
        "stack", "stacks", "stacking", "stacked",
        "sort", "sorts", "sorting", "sorted",
        "lift", "lifts", "lifting", "lifted",
        "move", "moves", "moving", "moved",
        "push", "pushes", "pushing", "pushed",
        "pull", "pulls", "pulling", "pulled",
        "open", "opens", "opening", "opened",
        "close", "closes", "closing", "closed",
        "shut", "shuts", "shutting",
        "turn", "turns", "turning", "turned",
        "drop", "drops", "dropping", "dropped",
        "grasp", "grasps", "grasping", "grasped",
        "grab", "grabs", "grabbing", "grabbed",
        "take", "takes", "taking", "taken",
        "insert", "inserts", "inserting", "inserted",
        "slide", "slides", "sliding",
        "pour", "pours", "pouring", "poured",
        "hold", "holds", "holding", "held",
        "bring", "brings", "bringing",
        "carry", "carries", "carrying",
        "hang", "hangs", "hanging",
        "flip", "flips", "flipping",
        "rotate", "rotates", "rotating",
        "align", "aligns", "aligning",
        "avoid", "avoids", "avoiding",
        "reach", "reaches", "reaching",
        "approach", "approaches", "approaching",
        "release", "releases", "releasing",
        "use", "uses", "using",
        "keep", "keeps", "keeping",
        "make", "makes", "making",
        "ensure", "ensures",
        "leave", "leaves", "leaving",
        "is", "are", "was", "were", "be", "being", "been",
        "has", "have", "had", "do", "does", "did",
        "should", "would", "could", "will", "must",
        # Prepositions & directional particles
        "on", "onto", "in", "into", "inside", "outside",
        "over", "under", "underneath", "beneath", "above", "below",
        "between", "among", "beside", "behind", "near",
        "from", "to", "toward", "towards", "at", "of",
        "with", "without", "by", "for", "through", "across",
        "around", "against", "along", "via", "as", "than",
        "up", "down", "off", "out", "away",
        # Conjunctions, pronouns & manner adverbs
        "and", "or", "but", "then", "also", "while", "when", "where",
        "until", "after", "before", "if", "so", "that", "which", "who",
        "it", "its", "them", "they", "their", "there", "here",
        "you", "your", "we", "our",
        "safely", "squarely", "carefully", "gently", "slowly", "quickly",
        "directly", "cleanly", "neatly", "firmly", "completely", "fully",
        "upright", "straight", "again", "finally",
    }
)

_LEADING_DETERMINERS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "both", "all", "each", "every", "either", "neither",
        "some", "any", "other", "another", "this", "that", "these", "those",
        "my", "your", "its", "their", "one", "two", "three", "four", "same",
    }
)

_POSITIONAL_MODIFIERS: frozenset[str] = frozenset(
    {
        "left", "right", "leftmost", "rightmost",
        "top", "bottom", "middle", "mid", "central", "center", "centre",
        "front", "back", "rear", "upper", "lower", "inner", "outer",
        "nearest", "closest", "farthest", "furthest",
        "first", "second", "third", "last",
        "nearby", "adjacent", "opposite", "remaining",
    }
)

_NON_OBJECT_HEADS: frozenset[str] = frozenset(
    {
        "arm", "gripper", "hand", "finger", "fingers", "robot", "eef",
        "table", "tabletop", "floor", "ground", "surface", "workspace",
        "scene", "camera", "view", "side", "edge", "corner", "spot",
        "position", "location", "area", "way",
        "layer", "tier", "level", "section", "compartment",
    }
)

# Open-vocabulary visual-container hypernyms used ONLY as a fallback when SAM3 returns
# zero masks for both the exact noun phrase and its modifier-dropped head noun
# (e.g. packaged foods whose visual appearance is a can/box/bottle/carton, or rare
# kitchenware like a ramekin). Specific compound cues come first for higher precision.
_VISUAL_CONTAINER_FALLBACKS: dict[str, tuple[str, ...]] = {
    "soup": ("soup can", "can"),
    "beans": ("can",),
    "tuna": ("can",),
    "corn": ("can",),
    "spam": ("can", "box"),
    "cheese": ("cheese box", "box", "package"),
    "butter": ("butter box", "yellow box", "box", "package", "carton"),
    "pudding": ("pudding box", "box", "package"),
    "macaroni": ("box", "carton", "package"),
    "pasta": ("box", "package"),
    "spaghetti": ("box", "package"),
    "cereal": ("box", "carton"),
    "cookies": ("cookie box", "box", "package"),
    "crackers": ("box", "package"),
    "chocolate": ("box", "package"),
    "milk": ("milk carton", "carton", "bottle"),
    "juice": ("juice carton", "carton", "bottle"),
    "ketchup": ("ketchup bottle", "bottle"),
    "mustard": ("mustard bottle", "bottle"),
    "sauce": ("sauce bottle", "jar", "bottle"),
    "dressing": ("bottle",),
    "mayonnaise": ("jar", "bottle"),
    "jam": ("jar",),
    "honey": ("jar", "bottle"),
    "oil": ("bottle",),
    "wine": ("wine bottle", "bottle"),
    "soda": ("can", "bottle"),
    "water": ("bottle",),
    "ramekin": ("small bowl", "cup", "bowl"),
    "caddy": ("basket", "container", "tray", "organizer", "holder"),
    "coaster": ("pad", "mat"),
    "pot": ("moka pot", "coffee pot", "kettle", "pitcher", "silver pot"),
    "stove": ("burner", "stovetop", "cooktop", "hotplate"),
    "drawer": ("cabinet drawer", "wooden drawer", "handle", "cabinet"),
    "cabinet": ("wooden cabinet", "shelf", "cupboard", "drawer"),
    "microwave": ("oven", "appliance", "box"),
    "book": ("notebook", "binder", "folder"),
    "mug": ("cup", "coffee mug"),
    # Industrial / CAD tabletop parts
    "cover": ("white box", "white block", "block"),
    "lid": ("white box", "white block", "block"),
    "cap": ("white box", "white block", "block"),
    "fixture": ("grey box", "gray box", "metal box", "block"),
    "jig": ("grey box", "gray box", "metal box", "block"),
}

_BARE_ADJECTIVES: frozenset[str] = frozenset(
    set(_COLOR_MODIFIERS)
    | _POSITIONAL_MODIFIERS
    | {
        "wooden", "metal", "metallic", "plastic", "glass", "ceramic", "porcelain",
        "small", "large", "big", "little", "tall", "short", "wide", "narrow",
        "flat", "round", "square", "high", "low", "clean", "dirty", "empty",
        "full", "open", "closed", "shut", "ready", "done", "safe", "clear",
        "level", "new", "old", "heavy",
    }
)

_GENERIC_UMBRELLA_PLURALS: frozenset[str] = frozenset(
    {
        "objects", "items", "things", "pieces", "blocks", "cubes",
        "targets", "obstacles", "shapes",
    }
)

_PRESERVE_S_NOUNS: frozenset[str] = frozenset(
    {
        "beans", "cookies", "crackers", "chips", "fries", "noodles", "oats",
        "peas", "nuts", "raisins", "grapes", "berries", "cherries", "strawberries",
        "glass", "glasses", "scissors", "tongs", "pliers", "thermos", "compass",
        "mattress", "harness", "chassis", "brass", "grass", "chess", "dress",
        "press", "gas", "bus", "lens", "cactus", "citrus", "asparagus", "hummus",
        "couscous", "series", "species",
    }
)


def _singularize_head_token(tok: str) -> str:
    """Conservatively singularize a plural English head noun (e.g. 'pots' -> 'pot', 'boxes' -> 'box')."""
    if len(tok) <= 3 or "_" in tok or tok in _PRESERVE_S_NOUNS:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith(("ches", "shes", "xes", "zes")) and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is", "os")):
        return tok[:-1]
    return tok

_PUNCT_SPLIT_RE = re.compile(r"[,.;:!?()\[\]\"/]+")
_POSSESSIVE_RE = re.compile(r"'s\b")
_SINGLE_SEP_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in sorted(_SINGLE_WORD_SEPARATORS, key=len, reverse=True)) + r")\b"
)


def extract_query_labels_from_instruction(instruction: str) -> list[str]:
    """Extract semantic object query labels strictly from a natural-language task instruction.

    Operates purely on the instruction string via clean regex / noun-phrase chunking
    (ZERO access to simulator ground truth or ``TaskSpec.objects``):
    - Preserves explicit benchmark snake_case identifiers (e.g. ``red_cube``,
      ``green_cylinder``, ``blue_zone``, ``yellow_tray``, ``orange_block``, ``purple_pad``)
      and canonical obstacle names (e.g. ``divider`` from ``central gray divider wall``).
    - Extracts visual appearance noun phrases for LIBERO / real-world instructions
      (e.g. ``"black bowl"``, ``"wooden cabinet"``, ``"red mug"``, ``"plate"``,
      ``"drawer"``, ``"butter"``, ``"cream cheese"``, ``"yellow and white mug"``).
    - Returns deduplicated labels preserving order of appearance.
    """
    if not instruction or not instruction.strip():
        return []

    text = instruction.strip().lower().replace("’", "'").replace("‘", "'")
    # Split possessive "'s" (e.g. "wooden cabinet's drawer" -> "wooden cabinet | drawer")
    text = _POSSESSIVE_RE.sub(" | ", text)
    # Remove stray quotes/apostrophes and turn clause punctuation into delimiters
    text = text.replace("'", " ")
    text = _PUNCT_SPLIT_RE.sub(" | ", text)

    # Protect multi-color appearance compounds like "yellow and white mug" before splitting on "and"
    # (uses word-character sentinel so `\band\b` does not match inside it)
    text = _COMPOUND_COLOR_RE.sub(
        lambda m: f"{m.group(1)}__and__{m.group(2)} {m.group(3)}", text
    )

    # Split on multi-word spatial prepositions and phrasal verbs first, then single-word separators
    text = _MULTIWORD_SEP_RE.sub(" | ", text)
    text = _SINGLE_SEP_RE.sub(" | ", text)

    raw_candidates: list[str] = []
    for chunk in text.split("|"):
        tokens = [tok.strip("-") for tok in chunk.split() if tok.strip("-")]
        # Strip leading determiners, quantifiers, numbers, and spatial/positional modifiers
        while tokens and (
            tokens[0] in _LEADING_DETERMINERS
            or tokens[0] in _POSITIONAL_MODIFIERS
            or tokens[0].isdigit()
        ):
            tokens.pop(0)
        # Strip trailing positional/adverb particles (e.g. "table center", "bowl back", "stove top")
        while tokens and (
            tokens[-1] in _POSITIONAL_MODIFIERS
            or tokens[-1] in _LEADING_DETERMINERS
            or tokens[-1] in {"not", "never", "without"}
        ):
            tokens.pop()
        if not tokens:
            continue

        # Restore protected compound-color joins
        restored_tokens: list[str] = []
        for tok in tokens:
            if "__and__" in tok:
                parts = tok.split("__and__")
                for idx, part in enumerate(parts):
                    if idx > 0:
                        restored_tokens.append("and")
                    if part:
                        restored_tokens.append(part)
            else:
                restored_tokens.append(tok)
        tokens = [t for t in restored_tokens if t]
        if not tokens:
            continue

        # Canonicalize benchmark obstacle phrases like "gray divider wall" -> "divider"
        if "divider" in tokens and tokens[-1] in ("divider", "wall", "barrier", "panel"):
            phrase = "divider"
        else:
            # Keep umbrella plurals distinguishable until the filtering pass below.
            umbrella = len(tokens) == 1 and tokens[0] in _GENERIC_UMBRELLA_PLURALS
            if "_" not in " ".join(tokens) and not umbrella:
                tokens[-1] = _singularize_head_token(tokens[-1])
            phrase = " ".join(tokens)

        head = tokens[-1]
        # Reject robot body parts & workspace background surfaces (unless explicit snake_case label)
        if "_" not in phrase:
            if head in _NON_OBJECT_HEADS:
                continue
            if len(tokens) == 1 and (head in _BARE_ADJECTIVES or len(head) <= 1):
                continue

        raw_candidates.append(phrase)

    # Suppress generic umbrella plural intros (e.g. "Sort both blocks: ...") when specific labels exist
    specific = [c for c in raw_candidates if c not in _GENERIC_UMBRELLA_PLURALS]
    filtered = specific or [_singularize_head_token(c) for c in raw_candidates]

    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for label in filtered:
        if label not in seen:
            seen.add(label)
            out.append(label)
    return out


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    return float(inter) / float(np.count_nonzero(a | b))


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

    thread_safe: bool = True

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
        eff_robot_mask = robot_mask if robot_mask is not None else frame.robot_mask
        if eff_robot_mask is not None:
            rm = np.asarray(eff_robot_mask, dtype=bool)
            if rm.shape != (h, w):
                raise ValueError(f"robot_mask shape {rm.shape} != frame shape {(h, w)}")
            eligible &= ~rm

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


class _Sam3Cancelled(RuntimeError):
    """Internal control-flow signal raised when `Sam3Segmenter.cancel_event` is set."""


class Sam3Segmenter:
    """SAM3 HTTP segmenter speaking Fast-RUA's exact `services/sam3_server.py` protocol.

    Protocol (`http://127.0.0.1:18300`):
    - ``GET /health`` -> ``{"ok": true, ...}``
    - ``POST /image`` -> ``{"rgb_b64": ..., "shape": [H, W]}`` -> ``{"image_id": sha256}``
    - ``POST /segment_batch`` for frame-wide text sweeps when advertised by /health
    - ``POST /segment`` -> ``{"image_id": sha256, "text": ..., "max_masks": ..., "min_score": ...}``
      -> ``{"masks": [{"png_b64": ..., "score": float, "box": [x0, y0, x1, y1], "area": int}]}``
    """

    thread_safe: bool = True

    def __init__(
        self,
        url: str = DEFAULT_SAM3_URL,
        *,
        default_prompts: Optional[Sequence[str]] = None,
        request_timeout_s: Optional[float] = None,
        timeout_s: Optional[float] = None,
        min_score: float = 0.30,
        max_masks_per_prompt: int = 4,
        max_prompts_per_tick: Optional[int] = None,
        min_pixels: int = MIN_PIXELS,
        max_picture_share: float = 0.85,
        on_robot_threshold: float = ON_ROBOT,
        robot_score_threshold: float = ROBOT_SCORE,
        remember_images: int = 256,
        prompt_fallback: bool = False,
        use_batch: bool = True,
        mask_format: str = "packbits",
        cancel_event: Optional[threading.Event] = None,
        http_client: Optional[httpx.Client] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.default_prompts = list(default_prompts or DEFAULT_BENCHMARK_LABELS)
        effective_timeout = (
            float(request_timeout_s)
            if request_timeout_s is not None
            else (float(timeout_s) if timeout_s is not None else DEFAULT_SAM3_TIMEOUT_S)
        )
        self.request_timeout_s = effective_timeout
        self.timeout_s = effective_timeout
        self.min_score = float(min_score)
        self.max_masks_per_prompt = int(max_masks_per_prompt)
        if max_prompts_per_tick is not None and int(max_prompts_per_tick) <= 0:
            raise ValueError(f"max_prompts_per_tick must be positive, got {max_prompts_per_tick}")
        self.max_prompts_per_tick: Optional[int] = (
            int(max_prompts_per_tick) if max_prompts_per_tick is not None else None
        )
        self.min_pixels = int(min_pixels)
        self.max_picture_share = float(max_picture_share)
        self.on_robot_threshold = float(on_robot_threshold)
        self.robot_score_threshold = float(robot_score_threshold)
        self._remember = int(remember_images)
        self.prompt_fallback = bool(prompt_fallback)
        if mask_format not in ("packbits", "png"):
            raise ValueError("mask_format must be packbits or png")
        self.mask_format = mask_format
        self.use_batch = use_batch
        self._supports_batch: Optional[bool] = None if use_batch else False
        self._supports_packbits = False
        self._capability_lock = threading.Lock()
        self.cancel_event: threading.Event = (
            cancel_event if cancel_event is not None else threading.Event()
        )
        self._owns_client = http_client is None
        if http_client is not None:
            self._http = http_client
        else:
            kwargs: dict[str, Any] = {
                "base_url": self.url,
                "timeout": self.request_timeout_s,
                "trust_env": False,
            }
            if transport is not None:
                kwargs["transport"] = transport
            self._http = httpx.Client(**kwargs)
        self._known: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()
        self._winning_prompts: dict[str, str] = {}

    def reset_episode_cache(self) -> None:
        with self._lock:
            # Replace the map so in-flight requests can only update the old episode.
            self._winning_prompts = {}

    def health(self) -> dict[str, Any]:
        status, data = self._request("GET", "/health", None)
        if status != 200:
            raise RuntimeError(f"SAM3 /health failed ({status}): {data.get('error', data)}")
        if self._supports_batch is None:
            caps = data.get("capabilities") or []
            self._supports_packbits = "packbits" in caps
            self._supports_batch = "segment_batch" in caps
        return data

    def _can_batch(self) -> bool:
        if self._supports_batch is None:
            with self._capability_lock:
                if self._supports_batch is None:
                    try:
                        self.health()
                    except _Sam3Cancelled:
                        raise
                    except (RuntimeError, httpx.HTTPError, OSError):
                        # Legacy proxies may expose only /image and /segment.
                        self._supports_batch = False
        return bool(self._supports_batch)

    def available(self) -> bool:
        try:
            return bool(self.health().get("ok"))
        except Exception:
            return False

    def cancel(self) -> None:
        """Signal all in-flight SAM3 prompt sweeps and retries to abort immediately."""
        self.cancel_event.set()
        self._abort_active_sockets()

    def reset_cancel(self) -> None:
        """Clear cancellation state before restarting a daemon."""
        self.cancel_event.clear()

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def _abort_active_sockets(self) -> None:
        """Best-effort shutdown of active HTTP sockets so blocked reads wake immediately."""
        try:
            transport = getattr(self._http, "_transport", None)
            pool = getattr(transport, "_pool", None)
            connections = getattr(pool, "connections", None)
            if connections is None:
                return
            for conn in list(connections):
                inner = getattr(conn, "_connection", None)
                stream = (
                    getattr(inner, "_network_stream", None)
                    if inner is not None
                    else getattr(conn, "_network_stream", None)
                )
                sock = getattr(stream, "_sock", None)
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
        except Exception:
            pass

    def close(self) -> None:
        self.cancel()
        if self._owns_client:
            try:
                self._http.close()
            except Exception:
                pass

    def __enter__(self) -> "Sam3Segmenter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _prepare_prompts(self, raw_prompts: Sequence[str]) -> list[tuple[str, str]]:
        """Deduplicate prompts preserving order and apply optional `max_prompts_per_tick` cap."""
        seen: set[str] = set()
        prepared: list[tuple[str, str]] = []
        for raw in raw_prompts:
            label = str(raw).strip()
            if not label:
                continue
            text_prompt = " ".join(label.replace("_", " ").split())
            if not text_prompt:
                continue
            norm = text_prompt.lower()
            if norm in seen:
                continue
            seen.add(norm)
            prepared.append((label, text_prompt))
            if self.max_prompts_per_tick is not None and len(prepared) >= self.max_prompts_per_tick:
                break
        return prepared

    def _post_segment_with_reupload(
        self,
        rgb: np.ndarray,
        key: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        if self.cancel_event.is_set():
            raise _Sam3Cancelled()
        if not self._has(key):
            self._upload(rgb, key)
        path = "/segment_batch" if "texts" in body else "/segment"
        status, data = self._post(path, body)
        if status == 404 and data.get("error") == "unknown image":
            if self.cancel_event.is_set():
                raise _Sam3Cancelled()
            self._forget(key)
            self._upload(rgb, key)
            status, data = self._post(path, body)
        if path == "/segment_batch" and status in (404, 405) and data.get("error") != "unknown image":
            self._supports_batch = False
            return {}
        if status != 200:
            raise RuntimeError(f"SAM3 {path} failed ({status}): {data.get('error', data)}")
        return data

    def _decode_and_filter_masks(
        self,
        raw_entries: Sequence[dict[str, Any]],
        *,
        rgb: np.ndarray,
        label: str,
        rm: Optional[np.ndarray],
        min_score: float,
        max_results: Optional[int] = None,
    ) -> list[Detection2D]:
        h, w = rgb.shape[:2]
        max_pixels = int(self.max_picture_share * h * w)
        sorted_entries = sorted(
            raw_entries,
            key=lambda e: -float(e.get("score", 0.0)),
        )
        kept_masks: list[np.ndarray] = []
        detections: list[Detection2D] = []
        for entry in sorted_entries:
            score = float(entry.get("score", 0.0))
            if score < min_score:
                continue
            if entry.get("mask_format") == "packbits":
                from .sam3_fast_server import decode_mask_packbits

                if tuple(entry["shape"]) != (h, w):
                    raise ValueError(f"SAM3 mask shape {entry['shape']} != expected {(h, w)}")
                raw_mask = decode_mask_packbits(entry["mask_b64"], (h, w))
            else:
                raw_mask = self._decode_mask(entry.get("mask_b64") or entry["png_b64"], h, w)
            raw_area = int(np.count_nonzero(raw_mask))
            if raw_area < self.min_pixels or raw_area > max_pixels:
                continue
            if rm is not None:
                robot_overlap = int(np.count_nonzero(raw_mask & rm))
                if (
                    robot_overlap >= self.on_robot_threshold * raw_area
                    and score < self.robot_score_threshold
                ):
                    continue
                mask = raw_mask & ~rm
                area = int(np.count_nonzero(mask))
                if area < self.min_pixels or area > max_pixels:
                    continue
            else:
                mask = raw_mask
                area = raw_area
            if any(_mask_iou(mask, prev) > SAME_OUTLINE_IOU for prev in kept_masks):
                continue
            kept_masks.append(mask)
            raw_box = entry.get("bbox", entry.get("box"))
            if rm is not None and area != raw_area:
                bbox_2d = _mask_bbox(mask)
            elif raw_box is not None and len(raw_box) == 4:
                bbox_2d = (
                    int(raw_box[0]),
                    int(raw_box[1]),
                    int(raw_box[2]),
                    int(raw_box[3]),
                )
            else:
                bbox_2d = _mask_bbox(mask)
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
            if max_results is not None and len(detections) >= max_results:
                break
        return detections

    def segment_prompt(
        self,
        frame: RGBDFrame,
        *,
        text: Optional[str] = None,
        points: Optional[list[tuple[float, float]]] = None,
        labels: Optional[list[int]] = None,
        box: Optional[tuple[float, float, float, float]] = None,
        min_score: float = 0.30,
        max_results: int = 8,
        robot_mask: Optional[np.ndarray] = None,
        multimask: Optional[bool] = None,
    ) -> list[Detection2D]:
        """Run an on-demand SAM3 `/segment` prompt (text, points/labels, and/or box) on `frame`.

        Matches `rua_harness/vision/sam3_client.py` and `services/sam3_server.py`:
        - Uploads `frame.rgb` via the cached `/image` helper (auto-reuploading on 404).
        - Sends `text`, or `points`+`labels` and/or `box` with `max_masks` and `min_score`.
        - Filters out robot masks via `ON_ROBOT` / `ROBOT_SCORE` and strips `robot_mask` pixels.
        - Returns real 2D `Detection2D` masks sorted by score descending.
        """
        if self.cancel_event.is_set():
            return []
        rgb = np.ascontiguousarray(np.asarray(frame.rgb, dtype=np.uint8))
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got {rgb.shape}")
        h, w = rgb.shape[:2]

        eff_robot_mask = robot_mask if robot_mask is not None else frame.robot_mask
        rm: Optional[np.ndarray] = None
        if eff_robot_mask is not None:
            rm = np.asarray(eff_robot_mask, dtype=bool)
            if rm.shape != (h, w):
                raise ValueError(f"robot_mask shape {rm.shape} != frame shape {(h, w)}")

        eff_max_results = max(1, min(64, int(max_results)))
        eff_min_score = max(0.0, min(1.0, float(min_score)))

        key = sam3_image_id(rgb)
        body: dict[str, Any] = {
            "image_id": key,
            "max_masks": eff_max_results,
            "min_score": eff_min_score,
        }

        det_label: str
        if text is not None:
            if points is not None or labels is not None or box is not None:
                raise ValueError("give either text, or points and/or box - not both")
            text_clean = str(text).strip()
            if not text_clean:
                raise ValueError("text must be a non-empty string")
            body["text"] = text_clean
            det_label = text_clean
        else:
            if points is None and box is None:
                raise ValueError("give text=, points=, or box=")
            label_parts: list[str] = []
            if points is not None:
                try:
                    pts_arr = np.asarray(points, dtype=np.float64)
                except (TypeError, ValueError):
                    pts_arr = np.zeros((0,), dtype=np.float64)
                if pts_arr.shape == (2,):
                    pts_arr = pts_arr[None, :]
                if (
                    pts_arr.ndim != 2
                    or pts_arr.shape[1] != 2
                    or len(pts_arr) == 0
                    or not bool(np.all(np.isfinite(pts_arr)))
                ):
                    raise ValueError(f"points must be a non-empty list of (x, y), got {points!r}")
                clamped_pts = [
                    [
                        min(max(float(p[0]), 0.0), float(w - 1)),
                        min(max(float(p[1]), 0.0), float(h - 1)),
                    ]
                    for p in pts_arr
                ]
                if labels is not None:
                    lbl_list = [int(v) for v in labels]
                    if len(lbl_list) != len(clamped_pts) or any(v not in (0, 1) for v in lbl_list):
                        raise ValueError(
                            "labels must be a list of 1 (on the object) or 0 (not on it), one per point"
                        )
                else:
                    lbl_list = [1] * len(clamped_pts)
                if box is None and 1 not in lbl_list:
                    raise ValueError(
                        "at least one point must be positive (label 1) when there is no box"
                    )
                body["points"] = clamped_pts
                body["labels"] = lbl_list
                pos_pts = [p for p, v in zip(clamped_pts, lbl_list) if v == 1]
                if len(clamped_pts) == 1 and pos_pts:
                    label_parts.append(f"at ({pos_pts[0][0]:.0f}, {pos_pts[0][1]:.0f})")
                else:
                    label_parts.append(f"{len(pos_pts)}+/{len(clamped_pts) - len(pos_pts)}- points")
            elif labels is not None:
                raise ValueError("labels need points")

            if box is not None:
                try:
                    b_arr = np.asarray(box, dtype=np.float64).reshape(-1)
                except (TypeError, ValueError):
                    b_arr = np.zeros((0,), dtype=np.float64)
                if b_arr.size != 4 or not bool(np.all(np.isfinite(b_arr))):
                    raise ValueError(f"box must be (x0, y0, x1, y1), got {box!r}")
                x0, y0, x1, y1 = (float(b_arr[i]) for i in range(4))
                if x1 <= x0 or y1 <= y0:
                    raise ValueError(f"box must have x1 > x0 and y1 > y0, got {box!r}")
                body["box"] = [x0, y0, x1, y1]
                label_parts.append(
                    f"box ({int(round(x0))}, {int(round(y0))})-({int(round(x1))}, {int(round(y1))})"
                )

            if multimask is not None:
                body["multimask"] = bool(multimask)

            det_label = " + ".join(label_parts)

        try:
            data = self._post_segment_with_reupload(rgb, key, body)
        except _Sam3Cancelled:
            return []

        return self._decode_and_filter_masks(
            data.get("masks", []),
            rgb=rgb,
            label=det_label,
            rm=rm,
            min_score=eff_min_score,
            max_results=eff_max_results,
        )

    def segment(
        self,
        frame: RGBDFrame,
        *,
        expected_labels: Optional[list[str]] = None,
        robot_mask: Optional[np.ndarray] = None,
    ) -> list[Detection2D]:
        if self.cancel_event.is_set():
            return []
        rgb = np.ascontiguousarray(np.asarray(frame.rgb, dtype=np.uint8))
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got {rgb.shape}")
        h, w = rgb.shape[:2]
        eff_robot_mask = robot_mask if robot_mask is not None else frame.robot_mask
        rm: Optional[np.ndarray] = None
        if eff_robot_mask is not None:
            rm = np.asarray(eff_robot_mask, dtype=bool)
            if rm.shape != (h, w):
                raise ValueError(f"robot_mask shape {rm.shape} != frame shape {(h, w)}")

        with self._lock:
            episode = self._winning_prompts
            winners = episode.copy()
        raw_prompts = list(expected_labels) if expected_labels else list(self.default_prompts)
        prompts = self._prepare_prompts(raw_prompts)
        if not prompts:
            return []

        key = sam3_image_id(rgb)
        detections: list[Detection2D] = []
        try:
            if self.cancel_event.is_set():
                return []
            queries: list[tuple[str, list[str], list[str]]] = []
            for label, text_prompt in prompts:
                if self.cancel_event.is_set():
                    return []
                direct_candidates = [text_prompt]
                words = text_prompt.split()
                visual_candidates: list[str] = []
                if self.prompt_fallback:
                    if len(words) >= 2:
                        # Open-vocab fallback: drop unrecognized leading modifiers (e.g. "akita black bowl" -> "black bowl" -> "bowl").
                        for drop in range(1, min(3, len(words))):
                            sub = " ".join(words[drop:])
                            if sub and sub not in direct_candidates:
                                direct_candidates.append(sub)
                    head_word = words[-1].lower() if words else ""
                    for cue in _VISUAL_CONTAINER_FALLBACKS.get(head_word, ()):
                        if cue not in direct_candidates and cue not in visual_candidates:
                            visual_candidates.append(cue)

                queries.append((label, direct_candidates, visual_candidates))

            options = {"image_id": key, "max_masks": self.max_masks_per_prompt, "min_score": self.min_score}
            results: dict[str, list[dict[str, Any]]] = {}

            def fetch_batch(candidates: Sequence[str]) -> None:
                texts = list(dict.fromkeys(t for t in candidates if t not in results))
                if not texts or not self._can_batch():
                    return
                fmt = self.mask_format if self._supports_packbits else "png"
                data = self._post_segment_with_reupload(
                    rgb, key, {**options, "texts": texts, "mask_format": fmt}
                )
                if "results" in data:
                    if data.get("image_id", key) != key:
                        raise RuntimeError("SAM3 batch returned a different image_id")
                    results.update((text, data["results"].get(text, [])) for text in texts)

            # Batch cached winners alongside uncached direct queries. Retry only
            # labels with no usable masks, keeping visual cues at lower priority.
            hits: dict[str, tuple[bool, list[Detection2D]]] = {}
            matched_text: dict[str, str] = {}
            for stage in range(3):
                pending = []
                for label, direct, visual in queries:
                    if label in hits:
                        continue
                    winner = winners.get(label)
                    if stage == 0:
                        candidates = [winner] if winner else direct
                    elif stage == 1:
                        candidates = [t for t in direct if t != winner] if winner else []
                    else:
                        candidates = [t for t in visual if t != winner]
                    if candidates:
                        pending.append((label, candidates, visual))
                fetch_batch([t for _, candidates, _ in pending for t in candidates])
                for label, candidates, visual in pending:
                    for text in candidates:
                        if self.cancel_event.is_set():
                            raise _Sam3Cancelled()
                        if text not in results:
                            data = self._post_segment_with_reupload(rgb, key, {**options, "text": text})
                            results[text] = data.get("masks", [])
                        if not results[text]:
                            continue
                        used_visual = text in visual
                        dets = self._decode_and_filter_masks(
                            results[text], rgb=rgb, label=label, rm=rm,
                            min_score=max(self.min_score, 0.34) if used_visual else self.min_score,
                        )
                        if dets:
                            hits[label] = (used_visual, dets)
                            matched_text[label] = text
                            break
            prompt_results = [hits[label] for label, _, _ in queries if label in hits]

            # Cross-prompt mask deduplication: prefer direct hits over visual-container
            # fallbacks and higher confidence on ties so a fallback prompt (e.g. "ramekin" -> "bowl")
            # never duplicates an already-segmented object under a second label.
            ranked: list[tuple[int, float, int, Detection2D]] = []
            seq = 0
            for used_fb, dets in prompt_results:
                for det in dets:
                    ranked.append((1 if used_fb else 0, -det.score, seq, det))
                    seq += 1
            ranked.sort(key=lambda item: (item[0], item[1], item[2]))
            kept_masks: list[np.ndarray] = []
            deduped: list[tuple[int, Detection2D]] = []
            cross_prompt_iou = min(SAME_OUTLINE_IOU, 0.75)
            for _fb_rank, _neg_score, orig_idx, det in ranked:
                if any(_mask_iou(det.mask, prev) > cross_prompt_iou for prev in kept_masks):
                    continue
                kept_masks.append(det.mask)
                deduped.append((orig_idx, det))
            deduped.sort(key=lambda item: item[0])
            detections = [det for _, det in deduped]
            with self._lock:
                for det in detections:
                    episode[det.label] = matched_text[det.label]
        except _Sam3Cancelled:
            return []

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
        if self.cancel_event.is_set():
            raise _Sam3Cancelled()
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
        if self.cancel_event.is_set():
            raise _Sam3Cancelled()
        status, data = self._request("POST", path, body)
        if status == 503:
            if self.cancel_event.wait(0.5):
                raise _Sam3Cancelled()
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
            if self.cancel_event.is_set():
                raise _Sam3Cancelled()
            try:
                resp = self._http.request(method, path, json=body)
                break
            except httpx.TimeoutException as exc:
                if self.cancel_event.is_set():
                    raise _Sam3Cancelled() from exc
                raise ConnectionError(
                    f"SAM3 service at {self.url} timed out after {self.request_timeout_s:g}s"
                ) from exc
            except httpx.TransportError as exc:
                if self.cancel_event.is_set():
                    raise _Sam3Cancelled() from exc
                if attempt == 2:
                    raise ConnectionError(
                        f"SAM3 service at {self.url} unreachable ({type(exc).__name__}: {exc})"
                    ) from exc
                if self.cancel_event.wait(0.1):
                    raise _Sam3Cancelled() from exc
            except (httpx.HTTPError, OSError, RuntimeError) as exc:
                if self.cancel_event.is_set():
                    raise _Sam3Cancelled() from exc
                raise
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
