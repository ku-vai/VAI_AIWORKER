"""Convert DROID Panda states and actions to UR5e base-frame TCP targets."""

from dataclasses import dataclass

import numpy as np

from vai_robotics.ur5e.controllers import MAX_ANGULAR_SPEED, MAX_LINEAR_SPEED
from vai_robotics.ur5e.rg2_visual import OPEN_WIDTH_MM
from .. import DROID_HZ
from .kinematics import PANDA_HIGH, PANDA_LOW, RAD_PER_ACTION, PandaFrame, _forward, _pose


def _joints(joint_position):
    q = np.asarray(joint_position, dtype=float)
    # A float32 policy observation can round a valid double-precision limit outwards.
    if q.shape != (7,) or not np.all((PANDA_LOW - 1e-6 <= q) & (q <= PANDA_HIGH + 1e-6)):
        raise ValueError("Expected seven Panda joint angles in radians within joint limits")
    return np.clip(q, PANDA_LOW, PANDA_HIGH)


@dataclass(frozen=True)
class UR5eTargets:
    """One TCP pose and continuous RG2 aperture in mm per policy step."""

    tcp: list
    width_mm: np.ndarray

    @property
    def closed(self):
        """Binary decision used by the current RG2 preview controller."""
        return self.width_mm < OPEN_WIDTH_MM / 2


class PandaToUR5e(PandaFrame):
    def pose(self, joint_position):
        """Project an absolute Panda state into the UR frame, without taking a control step."""
        point, hand = _forward(_joints(joint_position))
        return self._offset + self._base.apply(point), self._base * hand * self._tool

    def convert(self, joint_position, actions, *, measured_tcp=None):
        """Integrate an (N, 8) DROID chunk at 15 Hz, bounding TCP speed at every step.

        Supply the measured TCP corresponding to the policy state to cancel IK residuals.
        No hardware interface is opened or commanded.
        """
        actions = np.asarray(actions, dtype=float)
        if actions.ndim != 2 or actions.shape[1] != 8 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("Expected a nonempty finite DROID action chunk of shape (N, 8)")
        q = _joints(joint_position)
        point, hand = _forward(q)
        offset, tool = self._offset, self._tool
        if measured_tcp is not None:
            xyz, orientation = _pose(measured_tcp)
            offset = xyz - self._base.apply(point)
            tool = (self._base * hand).inv() * orientation
        trajectory = []
        for velocity in actions[:, :7]:
            # DROID scales all axes together when a normalized speed exceeds one.
            delta = RAD_PER_ACTION * (velocity / max(1., np.abs(velocity).max()))
            delta = np.clip(q + delta, PANDA_LOW, PANDA_HIGH) - q
            # Shorten the joint step itself so a later zero action never catches up
            # to a previous target that exceeded the UR speed limit.
            for _ in range(8):
                new_point, new_hand = _forward(q + delta)
                step = new_point - point
                turn = new_hand * hand.inv()
                ratio = DROID_HZ * max(np.linalg.norm(step) / MAX_LINEAR_SPEED,
                                       turn.magnitude() / MAX_ANGULAR_SPEED)
                if ratio <= 1.:
                    break
                delta *= .999 / ratio
            else:
                raise ValueError("Cannot satisfy UR TCP speed limits for the Panda step")
            q, point, hand = q + delta, new_point, new_hand
            trajectory.append((offset + self._base.apply(point), self._base * hand * tool))
        return UR5eTargets(trajectory, OPEN_WIDTH_MM * (1. - np.clip(actions[:, 7], 0., 1.)))
