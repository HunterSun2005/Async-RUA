"""One measured pose and reaction wrench in, one Cartesian increment out."""
from dataclasses import dataclass
from typing import Literal

from async_rua.contracts.types_v3 import XYZ


@dataclass(frozen=True, slots=True)
class Step:
    phase: Literal["descend", "lift", "slide", "insert", "search", "drive", "contact", "done", "L2"]
    delta_xyz: XYZ = (0., 0., 0.)

    @property
    def stopped(self) -> bool:
        return self.phase in ("done", "contact", "L2")


@dataclass
class GuardedDescent:
    target_z: float
    force_limit_n: float = 6.
    speed_mps: float = .12
    contact_n: float = 4.5
    z_tol_m: float = .004
    _stop: Step | None = None
    _best_z: float | None = None
    _stall_ticks: int = 0

    def step(self, z: float, fz: float, dt: float = .05) -> Step:
        """Use tared upward force. A contact stop stays latched even after unloading."""
        if self._stop:
            return self._stop
        gap = z - self.target_z
        if self._best_z is None or z < self._best_z - .0005:
            self._best_z = z
            self._stall_ticks = 0
        else:
            self._stall_ticks += 1
        if fz >= min(self.force_limit_n, self.contact_n):
            self._stop = Step("contact")
        elif gap <= self.z_tol_m:
            self._stop = Step("done")
        elif self._stall_ticks >= 8 and gap <= .025:
            # Impedance controller settled against a rigid surface below force_limit_n.
            self._stop = Step("contact")
        else:
            # Never cross the slow zone at cruise speed, even on a long tick.
            travel = (min(self.speed_mps * dt, gap - .02) if gap > .020001
                      else min(.03 * dt, gap, self.speed_mps * dt))
            return Step("descend", (0., 0., -travel))
        return self._stop
