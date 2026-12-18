"""Tangent drive with passive compliance normal to a hinge or drawer path."""
import math
import numpy as np

from async_rua.contracts.types_v3 import XYZ
from .guarded_descent import Step
from .insertion import bounded, unit


class Articulation:
    def __init__(self, speed_mps: float = .08, force_limit_n: float = 18.):
        self.speed_mps = speed_mps
        self.force_limit_n = force_limit_n
        self._stop: Step | None = None

    def push_pull(self, direction: XYZ, remaining_m: float, force_xyz: XYZ, dt: float = .05) -> Step:
        """Use measured remaining travel and world-frame environment reaction, in N."""
        if self._stop:
            return self._stop
        if math.hypot(*force_xyz) >= self.force_limit_n:
            self._stop = Step("L2")
        elif remaining_m <= 1e-5:
            self._stop = Step("done")
        else:
            tangent = unit(direction)
            along = float(tangent @ force_xyz)
            lateral = force_xyz - tangent*along
            speed = self.speed_mps * max(0., 1 + min(0., along)/self.force_limit_n)
            drive = tangent * min(remaining_m, speed*dt)
            # Velocity admittance of 10 mm/s/N, bounded to 2 mm per 20 Hz tick.
            return Step("drive", tuple(drive + bounded(.01*lateral, .04)*dt))
        return self._stop

    def arc(self, xyz: XYZ, hinge: XYZ, remaining_rad: float, force_xyz: XYZ,
            axis: XYZ = (0., 0., 1.), dt: float = .05) -> Step:
        tangent = np.cross(unit(axis), np.subtract(xyz, hinge))
        radius = float(np.linalg.norm(tangent))
        if radius < 1e-6:
            raise ValueError("TCP lies on hinge axis")
        return self.push_pull(tuple(tangent * math.copysign(1., remaining_rad)),
                              radius*abs(remaining_rad), force_xyz, dt)
