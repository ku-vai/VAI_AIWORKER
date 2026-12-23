"""Cameras, control point and base yaw of a robot setup.

They belong together: the policy steers by its images, so the yaw is right only for
the cameras it was chosen with.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class View:
    """Camera position, the point it looks at and the direction at the top of its image (m)."""

    eye: tuple
    look: tuple
    up: tuple


@dataclass(frozen=True)
class Rig:
    yaw_deg: float  # Panda base axes to UR base axes
    tcp_z_m: float  # control point along the tool axis from the flange, moved by the policy
    front: View     # in the UR base frame
    wrist: View     # in the flange frame


# The top of DROID's wrist image points along Panda -X at the start pose. The wrist cameras of
# the simulation and of the real robot have UR +X at the top, which takes a half turn.
YAW_DEG = 180.
SIM_RIG = Rig(
    yaw_deg=YAW_DEG,
    tcp_z_m=0.,
    front=View(eye=(.70, .97, .68), look=(-.08, .26, .32), up=(0, 0, 1)),
    wrist=View(eye=(.145, 0, .015), look=(0, 0, .255), up=(1, 0, 0)),
)
