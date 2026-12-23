"""UR5e kinematics read from the exported URDF, without a MuJoCo dependency."""

from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation


ARM_JOINTS = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)
HOME_RAD = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.])  # "home" keyframe in ur5e.xml
# The MuJoCo model turns its base link half a revolution. Poses here use the same outer frame.
BASE_ROTATION = Rotation.from_euler("z", 180, degrees=True)

_DAMPING = .002 ** 2
_MAX_IK_STEP = .2  # rad per iteration


def _origin(joint):
    origin = joint.find("origin")
    xyz, rpy = (np.array(origin.get(key).split(), dtype=float) for key in ("xyz", "rpy"))
    return xyz, Rotation.from_euler("xyz", rpy).as_matrix()


class ArmKinematics:
    """Kinematics of the control point, `tcp_z_m` along the tool axis from the flange."""

    def __init__(self, urdf, *, tcp_z_m=0.):
        joints = {joint.get("name"): joint for joint in ElementTree.parse(urdf).iterfind("joint")}
        self._links = [(*_origin(joints[name]), np.array(joints[name].find("axis").get("xyz").split(), dtype=float))
                       for name in ARM_JOINTS]
        flange, self._tool_axes = _origin(joints["rg2_base_fixed"])
        self._tcp = flange + tcp_z_m * self._tool_axes[:, 2]

    def _solve(self, q):
        """Return the control point and tool axes with the 6x6 geometric Jacobian."""
        xyz, axes = np.zeros(3), BASE_ROTATION.as_matrix()
        anchors, directions = [], []
        for (offset, alignment, axis), angle in zip(self._links, q, strict=True):
            xyz = xyz + axes @ offset
            axes = axes @ alignment
            anchors.append(xyz)
            directions.append(axes @ axis)
            axes = axes @ Rotation.from_rotvec(angle * axis).as_matrix()
        xyz = xyz + axes @ self._tcp
        jacobian = np.vstack([np.cross(directions, xyz - np.array(anchors)).T, np.transpose(directions)])
        return xyz, axes @ self._tool_axes, jacobian

    def pose(self, q):
        xyz, axes, _ = self._solve(q)
        return xyz, Rotation.from_matrix(axes)

    def joints(self, pose, q, *, iterations=20):
        """Damped least-squares IK from a nearby configuration. Follow the closest pose if out of reach."""
        target, rotation = pose
        q = np.array(q, dtype=float)
        for _ in range(iterations):
            xyz, axes, jacobian = self._solve(q)
            error = np.r_[target - xyz, (rotation * Rotation.from_matrix(axes).inv()).as_rotvec()]
            if np.abs(error).max() < 1e-6:
                break
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + _DAMPING * np.eye(6), error)
            q += np.clip(step, -_MAX_IK_STEP, _MAX_IK_STEP)
        return q
