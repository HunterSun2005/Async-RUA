"""Insertion in an arbitrary axis frame with bounded plane search."""
import math
import numpy as np

from async_rua.contracts.types_v3 import XYZ
from .guarded_descent import Step


def unit(vector: XYZ | np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-9:
        raise ValueError("direction must be finite and nonzero")
    return np.asarray(vector) / length


def bounded(vector: np.ndarray, limit: float) -> np.ndarray:
    return vector * (limit / max(limit, float(np.linalg.norm(vector))))


class Insertion:
    def __init__(self, axis: XYZ = (0., 0., -1.), *, radius_m: float = .006,
                 force_limit_n: float = 6., max_turns: float = 3.):
        self.axis = unit(axis)
        self.u = unit(np.cross(self.axis, np.eye(3)[np.argmin(abs(self.axis))]))
        self.v = np.cross(self.axis, self.u)
        self.radius = radius_m
        self.force_limit_n = min(force_limit_n, 6.)
        self.max_angle = math.tau * max_turns
        self.angle = 0.
        self.offset = np.zeros(3)
        self._stop: Step | None = None

    def step(self, remaining_m: float, force_xyz: XYZ, dt: float = .05) -> Step:
        if self._stop:
            return self._stop
        axial = float(self.axis @ force_xyz)
        lateral = force_xyz - axial*self.axis
        if np.linalg.norm(force_xyz) >= self.force_limit_n:
            self._stop = Step("L2")
        elif remaining_m <= 1e-5:
            self._stop = Step("done")
        elif axial < -2. and self.angle >= self.max_angle:
            self._stop = Step("L2")
        else:
            searching = axial < -2.
            advance = min(.02 * dt, remaining_m)
            desired = self.offset
            if searching:
                advance = 0.
                self.angle = min(self.max_angle, self.angle + math.tau * dt)
                radius = self.radius * self.angle / self.max_angle
                desired = radius * (math.cos(self.angle)*self.u + math.sin(self.angle)*self.v)
            new = bounded(desired + .005 * dt * lateral, self.radius)
            change = bounded(new - self.offset, .04*dt)
            self.offset += change
            return Step("search" if searching else "insert", tuple(advance*self.axis + change))
        return self._stop
