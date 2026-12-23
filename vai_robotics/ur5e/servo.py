"""Bounded differential IK shared by the MuJoCo simulations of the UR5e."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


ARM = slice(0, 6)  # The UR5e comes first in qpos, qvel and ctrl of every model.
JOINT_SPEED = 1.5  # rad/s, maximum slew of each position actuator's target
_DAMPING = .002 ** 2


def arm_target(model, data, site, xyz, rotation, previous, *, max_step):
    """Move six joint setpoints toward a site pose, each by at most `max_step` rad."""
    frame = data.site(site)
    current = Rotation.from_matrix(frame.xmat.reshape(3, 3))
    error = np.r_[xyz - frame.xpos, (rotation * current.inv()).as_rotvec()]
    jacobian = np.empty((6, model.nv))
    mujoco.mj_jacSite(model, data, jacobian[:3], jacobian[3:], frame.id)
    arm = jacobian[:, ARM]
    change = data.qpos[ARM] + arm.T @ np.linalg.solve(arm @ arm.T + _DAMPING * np.eye(6), error) - previous
    # Scale all six joints together to preserve the Cartesian direction.
    change *= max_step / max(max_step, np.abs(change).max())
    return np.clip(previous + change, *model.actuator_ctrlrange[ARM].T)
