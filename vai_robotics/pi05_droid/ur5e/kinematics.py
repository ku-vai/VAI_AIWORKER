"""Geometry, units and frame calibration shared by both conversion directions."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


# DROID reset and joint_velocity_to_delta, respectively:
# https://github.com/droid-dataset/droid/blob/main/droid/robot_env.py
# https://github.com/droid-dataset/droid/blob/main/droid/robot_ik/robot_ik_solver.py
PANDA_RESET = np.deg2rad([0, -36, 0, -144, 0, 108, 0])
RAD_PER_ACTION = 0.2
# DROID's Franka is compliant and does not reach a target within one 15 Hz step. Each step it moves by
# pull * (target - position) + momentum * (its previous step). Fitted to 101 public DROID episodes. See the README.
FRANKA_RESPONSE = .0855, .698

# Joint frames and limits from the Panda model (metres, radians):
# https://github.com/google-deepmind/mujoco_menagerie/blob/main/franka_emika_panda/panda.xml
_ORIGINS = np.array([
    [0, 0, .333], [0, 0, 0], [0, -.316, 0], [.0825, 0, 0],
    [-.0825, .384, 0], [0, 0, 0], [.088, 0, 0],
])
_TWISTS = np.deg2rad([0, -90, 90, 90, -90, 90, 90])
PANDA_LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -.0175, -2.8973])
PANDA_HIGH = np.array([2.8973, 1.7628, 2.8973, -.0698, 2.8973, 3.7525, 2.8973])
_HAND = Rotation.from_euler("z", -np.pi / 4)


HAND_REACH_M = .107 + .1034  # flange to grasp centre of the Panda's own hand


@dataclass(frozen=True)
class Control:
    """How a model's arm actions are meant, and the virtual Panda whose joints it was given.

    These belong to the training data of a model. They are not settings to tune.
    """

    positions: bool = False  # absolute joint targets in radians instead of normalized joint velocities
    response: tuple = FRANKA_RESPONSE  # how far the arm follows a command, see above. (1, 0) reaches each target
    reach_m: float = HAND_REACH_M  # flange to fingertips along the tool axis
    lift_m: float = 0.  # The virtual Panda works this much higher than its reset pose. The robot does not.
    continuous: bool = False  # Look for joint angles near the last ones instead of near the reset pose.

    @classmethod
    def of(cls, info):
        """Read it from a model's record. Models without one use joint velocities."""
        values = info.get("control")
        return cls(**dict(values, response=tuple(values["response"]))) if values else cls()


def _forward(q, reach_m=HAND_REACH_M):
    """Virtual grasp centre, `reach_m` from the flange."""
    xyz = np.zeros(3)
    axes = np.eye(3)
    rotations = Rotation.from_euler("XZ", np.column_stack((_TWISTS, q))).as_matrix()
    for origin, rotation in zip(_ORIGINS, rotations, strict=True):
        xyz += axes @ origin
        axes = axes @ rotation
    return xyz + reach_m * axes[:, 2], Rotation.from_matrix(axes) * _HAND


def _along_tool(pose, distance_m):
    xyz, rotation = pose
    return xyz + rotation.apply(np.array([0, 0, distance_m])), rotation


def _pose(pose):
    xyz, rotation = pose
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Expected a finite TCP position in metres")
    if not isinstance(rotation, Rotation) or not rotation.single or not np.isfinite(rotation.as_quat()).all():
        raise ValueError("Expected a single finite TCP rotation")
    return xyz, rotation


class PandaFrame:
    """Anchor the Panda reset to a measured UR pose. Yaw maps Panda axes into UR axes.

    The right yaw depends on the cameras (see rig.py), so there is no default.
    """

    def __init__(self, start_pose, *, yaw_deg, control=Control()):
        if not np.isfinite(yaw_deg):
            raise ValueError("Expected a finite base yaw")
        start, orientation = _pose(start_pose)
        self._base = Rotation.from_euler("z", yaw_deg, degrees=True)
        self._control = control
        home, hand = self._forward(PANDA_RESET)
        home = home + [0., 0., control.lift_m]
        self._offset = start - self._base.apply(home)
        self._tool = (self._base * hand).inv() * orientation

    def _forward(self, q):
        return _forward(q, self._control.reach_m)
