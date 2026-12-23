"""Observations and actions shared by the policy and run tests."""

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.pi05_droid.ur5e.policy import Observation


def sample(width=55.):
    pose = np.array([-.13, .49, .48]), Rotation.from_euler("x", np.pi)
    images = {"front": np.full((20, 40, 3), [240, 30, 20], dtype=np.uint8),
              "wrist": np.full((40, 20, 3), [0, 12, 199], dtype=np.uint8)}
    return Observation(pose, np.array([-1.5, -1.5, 1.5, -1.5, -1.5, 0.]), width, images)


def actions():
    chunk = np.zeros((15, 8), np.float32)
    chunk[:, 0] = .05
    chunk[0, 7], chunk[1, 7] = .5, .51
    return {"actions": chunk}
