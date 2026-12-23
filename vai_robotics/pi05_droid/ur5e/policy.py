"""Bridge UR5e feedback and MuJoCo targets with the DROID policy."""

from dataclasses import dataclass

import numpy as np

from .. import HORIZON
from ..policy import infer_actions, prepare_inputs
from .kinematics import DEFAULT_YAW_DEG
from .panda_to_ur5e import UR5eTargets
from .retarget import Retarget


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
        """Run only in MuJoCo. Preserve the measured tool-to-flange transform in shadow mode."""
        if measured_tcp is not None:
            xyz, rot = measured_tcp
            flange_xyz, flange_rot = simulation.pose()
            offset = rot.inv().apply(flange_xyz - xyz)
            alignment = rot.inv() * flange_rot
        for closed, (xyz, rot) in zip(self.trajectory.closed, self.targets, strict=True):
            if measured_tcp is not None:
                xyz, rot = xyz + rot.apply(offset), rot * alignment
            simulation.step((xyz, rot), closed=bool(closed))
            yield simulation.joints().copy()


class DroidPolicy:
    def __init__(self, infer, start_pose, prompt, *, yaw_deg=DEFAULT_YAW_DEG, horizon=8):
        if not prompt.strip() or not 1 <= horizon <= HORIZON:
            raise ValueError("Expected a nonempty instruction and between 1 and 15 preview steps.")
        self.infer = infer
        self.bridge = Retarget(start_pose, yaw_deg=yaw_deg)
        self.prompt = prompt.strip()
        self.horizon = horizon

    def predict(self, obs):
        state = self.bridge.to_panda.state(obs.pose, obs.width_mm)
        inputs = prepare_inputs(state, obs.images, self.prompt)
        actions = infer_actions(self.infer, inputs)
        trajectory = self.bridge.to_ur5e.convert(state[:7], actions[:self.horizon], measured_tcp=obs.pose)
        return Prediction(inputs, actions, trajectory)
