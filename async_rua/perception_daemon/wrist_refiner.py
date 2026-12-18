"""Stateless CPU measurement for a 20 Hz wrist servo."""
from dataclasses import dataclass
import math

import numpy as np

from async_rua.contracts.types import RGBDFrame
from async_rua.contracts.types_v3 import SceneObjectV3, XYZ
from .affordance import box_points, principal_yaw


@dataclass(frozen=True, slots=True)
class RefineDelta:
    dxyz_m: XYZ = (0., 0., 0.)
    dyaw_rad: float = 0.
    quality: float = 0.
    n_pixels: int = 0


class WristRefiner:
    def __init__(self, gain: float = .3, min_pixels: int = 24):
        self.gain = gain
        self.min_pixels = min_pixels

    def refine(self, frame: RGBDFrame, target: SceneObjectV3) -> RefineDelta:
        """Return a bounded correction and the number of sampled inlier pixels."""
        pts = box_points(frame, target, margin_m=.03, max_samples=12_000)
        # Exclude support surfaces that become visible when the fingers hide the object.
        if target.bbox_xyz[2] > .012:
            bottom = target.pos_xyz[2] - target.bbox_xyz[2]/2
            pts = pts[pts[:, 2] > bottom + .003]
        if len(pts) < self.min_pixels:
            return RefineDelta(n_pixels=len(pts))
        center = np.median(pts, axis=0)
        mad = np.median(np.abs(pts-center), axis=0)
        pts = pts[(np.abs(pts-center) <= np.maximum(4*mad, .004)).all(axis=1)]
        if len(pts) < self.min_pixels:
            return RefineDelta(n_pixels=len(pts))
        measured = np.median(pts, axis=0)
        # A downward wrist usually sees the top surface, not the volume centroid.
        if np.ptp(pts[:, 2]) < .005 and target.top_z is not None:
            measured[2] -= target.top_z - target.pos_xyz[2]
        delta = self.gain * (measured - target.pos_xyz)
        delta *= .03 / max(.03, float(np.linalg.norm(delta)))
        yaw = target.grasp_yaw or 0.
        error = math.remainder(principal_yaw(pts, yaw) - yaw, math.pi)
        limit = math.radians(15)
        return RefineDelta(tuple(map(float, delta)), max(-limit, min(limit, self.gain*error)),
                           min(1., len(pts)/(4*self.min_pixels)), len(pts))
