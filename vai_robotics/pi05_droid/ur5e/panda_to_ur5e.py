"""Convert DROID Panda states and actions to UR5e base-frame TCP targets."""

from dataclasses import dataclass

import numpy as np

from vai_robotics.ur5e.rg2_visual import OPEN_WIDTH_MM
from .kinematics import PANDA_HIGH, PANDA_LOW, RAD_PER_ACTION, PandaFrame, _pose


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
    motion: np.ndarray  # the virtual Panda's last joint step in radians
    commands: np.ndarray  # (N, 7) distance to each joint target, 1 being the most that DROID's controller accepts

    @property
    def closed(self):
        """Binary decision used by the current RG2 preview controller."""
        return self.width_mm < OPEN_WIDTH_MM / 2


class PandaToUR5e(PandaFrame):
    def pose(self, joint_position):
        """Project an absolute Panda state into the UR frame, without taking a control step."""
        point, hand = self._forward(_joints(joint_position))
        return self._offset + self._base.apply(point), self._base * hand * self._tool

    def convert(self, joint_position, actions, *, measured_tcp=None, response=(1., 0.), motion=0.):
        """Follow an (N, 8) DROID chunk at 15 Hz. Only the Panda's joint limits cut it off.

        Joint velocities are integrated. Joint positions are the targets themselves.

        The default response reaches every joint target. FRANKA_RESPONSE moves like DROID's robot instead,
        starting with the joint step `motion` that the previous chunk ended with.

        Supply the measured TCP corresponding to the policy state to cancel IK residuals.
        No hardware interface is opened or commanded.
        """
        actions = np.asarray(actions, dtype=float)
        if actions.ndim != 2 or actions.shape[1] != 8 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("Expected a nonempty finite DROID action chunk of shape (N, 8)")
        q = _joints(joint_position)
        point, hand = self._forward(q)
        offset, tool = self._offset, self._tool
        if measured_tcp is not None:
            xyz, orientation = _pose(measured_tcp)
            offset = xyz - self._base.apply(point)
            tool = (self._base * hand).inv() * orientation
        pull, momentum = response
        trajectory, commands = [], []
        for action in actions[:, :7]:
            command = (action - q) / RAD_PER_ACTION if self._control.positions else action
            commands.append(command)
            # OpenPI's DROID runner clips each normalized joint speed to one.
            step = pull * RAD_PER_ACTION * np.clip(command, -1, 1) + momentum * motion
            previous, q = q, np.clip(q + step, PANDA_LOW, PANDA_HIGH)
            motion = q - previous
            point, hand = self._forward(q)
            trajectory.append((offset + self._base.apply(point), self._base * hand * tool))
        return UR5eTargets(trajectory, OPEN_WIDTH_MM * (1. - np.clip(actions[:, 7], 0., 1.)), motion,
                           np.array(commands))
