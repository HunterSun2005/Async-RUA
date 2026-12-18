"""Lift clear of an early rim graze before moving laterally."""
import math
from async_rua.contracts.types_v3 import XYZ
from .guarded_descent import GuardedDescent, Step


class RimCompliance:
    def __init__(self, target_z: float, force_limit_n: float = 16.):
        self.descent = GuardedDescent(target_z, force_limit_n)
        self.retries = 0
        self._lift_z: float | None = None
        self._slide: XYZ = (0., 0., 0.)
        self._stop: Step | None = None

    def step(self, z: float, force_xyz: XYZ, dt: float = .05) -> Step:
        if self._stop:
            return self._stop
        fx, fy, fz = force_xyz
        if math.hypot(*force_xyz) >= self.descent.force_limit_n:
            self._stop = Step("L2")
            return self._stop
        if self._lift_z is not None:
            if z < self._lift_z - .0005:
                return Step("lift", (0., 0., self._lift_z-z))
            self._lift_z = None
            return Step("slide", self._slide)
        if fz > 4.5 and z > self.descent.target_z + .012:
            if self.retries >= 2:
                self._stop = Step("L2")
                return self._stop
            self.retries += 1
            self._lift_z = z + .008
            length = math.hypot(fx, fy)
            if length < 1e-6:
                fx, fy, length = (1. if self.retries == 1 else -1.), 0., 1.
            self._slide = (.006*fx/length, .006*fy/length, 0.)
            return Step("lift", (0., 0., .008))
        step = self.descent.step(z, fz, dt)
        if step.stopped:
            self._stop = step
        return step
