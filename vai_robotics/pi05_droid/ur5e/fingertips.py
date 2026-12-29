"""How high the RG2 fingers reach above the table when the hand is tilted or open."""

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.rg2_visual import OPEN_WIDTH_MM, rg2_angle
from .scene import build_model


_WIDTHS_MM = np.linspace(0., OPEN_WIDTH_MM, 45)
_DOWN = Rotation.from_euler("x", 180, degrees=True)


class Fingertips:
    """The outlines of both fingers in the frame of the flange, for every width of the gripper."""

    def __init__(self):
        model = build_model(objects=False)
        data = mujoco.MjData(model)
        flange = data.site("attachment_site")
        outlines, places = [], []
        for name in ("rg2_left_finger", "rg2_right_finger"):
            body = model.body(name)
            points = np.vstack([self._vertices(model, geom) for geom in range(model.ngeom)
                                if model.geom_bodyid[geom] == body.id and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH])
            outline, place = None, []
            for width in _WIDTHS_MM:
                data.qpos[6:12] = rg2_angle(width)
                mujoco.mj_kinematics(model, data)
                axes = flange.xmat.reshape(3, 3)
                if outline is None:  # The fingers only shift while the gripper moves. They do not turn.
                    turn = axes.T @ data.body(name).xmat.reshape(3, 3)
                    outline = (points @ turn.T)[ConvexHull(points).vertices]
                place.append(axes.T @ (data.body(name).xpos - flange.xpos))
            outlines.append(outline)
            places.append(np.array(place))
        self._outlines, self._places = outlines, places

    @staticmethod
    def _vertices(model, geom):
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        turn = np.empty(9)
        mujoco.mju_quat2Mat(turn, model.geom_quat[geom])
        return model.mesh_vert[start:start + model.mesh_vertnum[mesh]] @ turn.reshape(3, 3).T + model.geom_pos[geom]

    def _lowest(self, flange, width_mm):
        """Height in metres of the lowest point of the fingers, relative to the flange."""
        up = flange.inv().apply([0., 0., 1.])
        return min((outline @ up).min() + np.array([np.interp(width_mm, _WIDTHS_MM, axis) for axis in place.T]) @ up
                   for outline, place in zip(self._outlines, self._places))

    def rise_m(self, flange, tcp, width_mm):
        """How much higher the fingertips are than on a closed gripper that points straight down, for the same TCP height.

        `flange` is the flange's orientation in the base frame and `tcp` the TCP's position in the flange's frame.
        """
        above = lambda turn, width: self._lowest(turn, width) - turn.apply(tcp)[2]
        return float(above(flange, width_mm) - above(_DOWN, 0.))
