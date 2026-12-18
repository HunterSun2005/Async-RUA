"""Convert v3 command parameters into feedback steps on the LIBERO control thread."""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation

from async_rua.contracts import ActionCommand
from .articulation import Articulation
from .guarded_descent import GuardedDescent, Step
from .insertion import Insertion, unit
from .rim_compliance import RimCompliance


class LocalMotion:
    """One command's measured progress, including a bounded no-progress budget."""

    def __init__(self, cmd: ActionCommand, start: np.ndarray, rim: bool):
        args = cmd.args
        self.goal = np.array(args["target_xyz"], dtype=float)
        self.goal[2] += args.get("z_offset_m", 0.)
        self.started = self.finished = False
        self.ticks = 0
        self.name = cmd.name
        if cmd.name == "arc":
            self.axis = np.eye(3)["xyz".index(args.get("axis", "z"))]
            self.hinge = self.goal
            self.angle = math.radians(args["deg"])
            self.previous = start - self.hinge
            if np.linalg.norm(np.cross(self.axis, self.previous)) < .005:
                raise ValueError("degenerate hinge radius")
            rot = Rotation.from_rotvec(self.axis*self.angle)
            self.goal = self.hinge + rot.apply(self.previous)
            self.drive = Articulation()
        elif cmd.name == "push_pull":
            delta = np.asarray(args["delta_xyz"])
            self.direction = unit(delta)
            self.goal = start + delta
            self.drive = Articulation(force_limit_n=args["force_limit_n"])
        elif cmd.name == "compliant_insert":
            self.insert = Insertion(force_limit_n=args["force_limit_n"])
        elif cmd.name in ("grasp", "place_on"):
            self.descent = RimCompliance(self.goal[2]) if rim else GuardedDescent(self.goal[2])
        else:
            raise ValueError("unsupported local primitive")

    def step(self, xyz: np.ndarray, force: np.ndarray, dt: float) -> Step | None:
        """Retain the original smooth approach until aligned for vertical descent."""
        if not self.started:
            if self.name not in ("arc", "push_pull"):
                if np.linalg.norm(self.goal[:2]-xyz[:2]) > .005 or self.goal[2] > xyz[2]:
                    return None
            self.started = True
        self.ticks += 1
        if self.ticks > 200 or not np.isfinite(force).all():
            return Step("L2")
        if self.name == "arc":
            arm = xyz - self.hinge
            a = np.cross(self.axis, self.previous)
            b = np.cross(self.axis, arm)
            if np.linalg.norm(b) < .005:
                return Step("L2")
            change = math.atan2(self.axis @ np.cross(a, b), a @ b)
            self.previous = arm
            if abs(self.angle) <= .005 or self.angle * (self.angle-change) <= 0:
                return Step("done")
            self.angle -= change
            return self.drive.arc(xyz, self.hinge, self.angle, force, self.axis, dt)
        if self.name == "push_pull":
            remaining = (self.goal-xyz) @ self.direction
            return self.drive.push_pull(self.direction, remaining, force, dt)
        if self.name == "compliant_insert":
            return self.insert.step(xyz[2]-self.goal[2], force, dt)
        if isinstance(self.descent, RimCompliance):
            return self.descent.step(xyz[2], force, dt)
        return self.descent.step(xyz[2], force[2], dt)
