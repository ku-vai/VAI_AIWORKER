"""Bridge UR5e feedback and MuJoCo targets with the DROID policy."""

from dataclasses import dataclass, replace

import numpy as np

from .. import HORIZON
from ..policy import infer_actions, prepare_inputs
from .kinematics import Control, _along_tool
from .panda_to_ur5e import PandaToUR5e, UR5eTargets
from .ur5e_to_panda import UR5eToPanda


@dataclass(frozen=True)
class Observation:
    pose: tuple
    joints: np.ndarray
    width_mm: float
    images: dict


@dataclass(frozen=True)
class Prediction:
    inputs: dict
    actions: np.ndarray
    trajectory: UR5eTargets

    @property
    def panda_q(self):
        return self.inputs["observation/joint_position"]

    @property
    def gripper_position(self):
        return float(self.inputs["observation/gripper_position"][0])

    @property
    def targets(self):
        return self.trajectory.tcp

    def replay(self, simulation, *, measured_tcp=None):
        """Run only in MuJoCo. Keep the transform from a measured tool to the simulated one."""
        if measured_tcp is not None:
            xyz, rot = measured_tcp
            simulated_xyz, simulated_rot = simulation.pose()
            offset = rot.inv().apply(simulated_xyz - xyz)
            alignment = rot.inv() * simulated_rot
        for closed, (xyz, rot) in zip(self.trajectory.closed, self.targets, strict=True):
            if measured_tcp is not None:
                xyz, rot = xyz + rot.apply(offset), rot * alignment
            simulation.step((xyz, rot), closed=bool(closed))
            yield simulation.joints().copy()


class DroidPolicy:
    """Observations and targets are poses of the robot's TCP.

    The policy moves and tilts the hand about its fingertips. If the TCP is set above them,
    give the distance along the tool z axis, or a tilt shifts the fingertips sideways.

    With `control` from the model's record, the targets move as far as the arm did in its training data.
    By default that is the motion of DROID's Franka under the same actions. Use one object per run.
    The robot waits during inference, so each chunk continues with the motion the last one ended with.
    """

    def __init__(self, infer, start_pose, prompt, *, yaw_deg, horizon=8, fingertip_offset_m=0., control=Control()):
        if not prompt.strip() or not 1 <= horizon <= HORIZON:
            raise ValueError("Expected a nonempty instruction and between 1 and 15 preview steps.")
        if not np.isfinite(fingertip_offset_m):
            raise ValueError("Expected a finite distance to the fingertips.")
        self.infer = infer
        self._offset = fingertip_offset_m
        start_pose = _along_tool(start_pose, self._offset)
        self.to_panda = UR5eToPanda(start_pose, yaw_deg=yaw_deg, control=control)
        self.to_ur5e = PandaToUR5e(start_pose, yaw_deg=yaw_deg, control=control)
        self._response = control.response
        self.prompt = prompt.strip()
        self.horizon = horizon
        self._motion = np.zeros(7)

    def predict(self, obs):
        fingertips = _along_tool(obs.pose, self._offset)
        state = self.to_panda.state(fingertips, obs.width_mm)
        inputs = prepare_inputs(state, obs.images, self.prompt)
        actions = infer_actions(self.infer, inputs)
        trajectory = self.to_ur5e.convert(state[:7], actions[:self.horizon], measured_tcp=fingertips,
                                         response=self._response, motion=self._motion)
        self._motion = trajectory.motion
        trajectory = replace(trajectory, tcp=[_along_tool(pose, -self._offset) for pose in trajectory.tcp])
        return Prediction(inputs, actions, trajectory)
