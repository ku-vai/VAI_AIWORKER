"""Paired converters for callers using the original preview interface."""

from .. import DROID_HZ as DROID_HZ
from .kinematics import DEFAULT_YAW_DEG, _forward as _forward
from .panda_to_ur5e import PandaToUR5e
from .ur5e_to_panda import UR5eToPanda


class Retarget:
    def __init__(self, start_pose, *, yaw_deg=DEFAULT_YAW_DEG):
        self.to_panda = UR5eToPanda(start_pose, yaw_deg=yaw_deg)
        self.to_ur5e = PandaToUR5e(start_pose, yaw_deg=yaw_deg)

    def joint_position(self, pose):
        return self.to_panda.joint_position(pose)

    def preview(self, pose, actions):
        return self.to_ur5e.convert(self.joint_position(pose), actions, measured_tcp=pose).tcp
