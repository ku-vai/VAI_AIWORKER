"""UR5e policy simulation with contact between the RG2, a table and a block."""

from contextlib import ExitStack

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.controllers import (
    MAX_ANGULAR_SPEED, MAX_LINEAR_SPEED, MAX_POSITION_LEAD, MAX_ROTATION_LEAD, bounded_vector,
)
from vai_robotics.ur5e.rg2 import RG2
from vai_robotics.ur5e.rg2_visual import OPEN_WIDTH_MM, RG2Preview, rg2_angle, rg2_width_mm
from vai_robotics.ur5e.servo import JOINT_SPEED, arm_target

from .. import DROID_HZ
from .rig import SIM_RIG
from .scene import ARM, BLOCK_START_M, DRIVE, build_model


_SUBSTEPS = 3  # Keep each RG2 update below its 50 ms time cap.
_TICK_S = 1 / (DROID_HZ * _SUBSTEPS)
_GRIP_LEAD_MM = 10.  # setpoint lead that saturates the drive when an object blocks the fingers


def _aim(view):
    """Return the unit forward and up vectors of a camera."""
    forward = np.subtract(view.look, view.eye)
    forward /= np.linalg.norm(forward)
    up = view.up - np.dot(view.up, forward) * forward
    return forward, up / np.linalg.norm(up)


class Simulation:
    """Follow base-frame targets of the rig's control point. The RG2 can push, grasp and lift the block.

    Leave out the table and block to preview a real robot from its measured joints.
    """

    def __init__(self, *, objects=True, rig=SIM_RIG):
        self._objects = objects
        self._rig = rig
        self._tcp = np.array([0., 0., rig.tcp_z_m])

    def __enter__(self):
        self._model = build_model(objects=self._objects)
        self._data = mujoco.MjData(self._model)
        self._resources = ExitStack()
        self._renderer = None
        self.reset()
        return self

    def __exit__(self, *exc):
        self._resources.close()

    def reset(self, *, joints=None, width_mm=OPEN_WIDTH_MM):
        """Start an episode from the home pose or from measured joints, with the block in place."""
        if not 0 <= width_mm <= RG2.MAX_FEEDBACK_WIDTH_MM:
            raise ValueError("Invalid RG2 aperture in millimetres.")
        width_mm = min(width_mm, OPEN_WIDTH_MM)
        model, data = self._model, self._data
        if joints is not None:
            joints = np.asarray(joints, dtype=float)
            low, high = model.actuator_ctrlrange[ARM].T
            if joints.shape != (6,) or not np.all((low <= joints) & (joints <= high)):
                raise ValueError("Simulation needs six joint angles within UR5e limits (radians).")
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        if joints is not None:
            data.qpos[ARM] = data.ctrl[ARM] = joints
        data.qpos[DRIVE:DRIVE + 6] = data.ctrl[DRIVE] = rg2_angle(width_mm)
        mujoco.mj_forward(model, data)
        self._grip = RG2Preview()
        self._grip.reset(width_mm)
        self._grip.update(0., None, None, None)
        self._ticks = 0
        self._target = self.pose()

    def _flange(self):
        site = self._data.site("attachment_site")
        return site.xpos.copy(), Rotation.from_matrix(site.xmat.reshape(3, 3))

    def pose(self):
        """Position and rotation of the control point in the UR base frame."""
        xyz, rot = self._flange()
        return xyz + rot.apply(self._tcp), rot

    def joints(self):
        return self._data.qpos[ARM].copy()

    def width_mm(self):
        """Measured fingertip aperture. It stays at the object's width while grasping."""
        return rg2_width_mm(self._data.qpos[DRIVE])

    def qpos(self):
        """Arm, gripper and block state for a viewer that loads the same scene."""
        return self._data.qpos.copy()

    def block_lift_mm(self):
        return 1000 * (self._data.body("block").xpos[2] - BLOCK_START_M[2])

    def step(self, pose, closed):
        """Advance one 15 Hz policy interval, applying the teleop TCP speed limits."""
        if not isinstance(closed, (bool, np.bool_)):
            raise ValueError("Expected a boolean gripper target.")
        xyz, rot = self._target
        position = np.asarray(pose[0], dtype=float)
        if position.shape != (3,):
            raise ValueError("Expected a three-dimensional position.")
        # Rate-limit against the previous command, then limit the lead over physical feedback.
        xyz = xyz + bounded_vector(position - xyz, MAX_LINEAR_SPEED / DROID_HZ)
        angle = bounded_vector((pose[1] * rot.inv()).as_rotvec(), MAX_ANGULAR_SPEED / DROID_HZ)
        measured, orientation = self.pose()
        xyz = measured + bounded_vector(xyz - measured, MAX_POSITION_LEAD)
        lead = (Rotation.from_rotvec(angle) * rot * orientation.inv()).as_rotvec()
        self._target = xyz, Rotation.from_rotvec(bounded_vector(lead, MAX_ROTATION_LEAD)) * orientation
        data = self._data
        for _ in range(_SUBSTEPS):
            xyz, rot = self._target
            data.ctrl[ARM] = arm_target(self._model, data, "attachment_site", xyz - rot.apply(self._tcp), rot,
                                        data.ctrl[ARM], max_step=JOINT_SPEED * _TICK_S)
            self._ticks += 1
            now = self._ticks * _TICK_S
            width = self._grip.update(now, None, closed, closed, open_width_mm=OPEN_WIDTH_MM)
            data.ctrl[DRIVE] = rg2_angle(width)
            mujoco.mj_step(self._model, data, nstep=round((now - data.time) / self._model.opt.timestep))
            # Fingers stopped by an object hold the setpoint back, so reopening starts at once.
            measured = self.width_mm()
            self._grip.width_mm = float(np.clip(width, measured - _GRIP_LEAD_MM, measured + _GRIP_LEAD_MM))

    def images(self):
        """Render RGB views from a fixed tripod and a camera rigidly attached to the flange."""
        if self._renderer is None:
            self._renderer = self._resources.enter_context(mujoco.Renderer(self._model, height=240, width=320))
        renderer = self._renderer
        renderer.update_scene(self._data)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        xyz, rot = self._flange()
        images = {}
        for name, view in (("front", self._rig.front), ("wrist", self._rig.wrist)):
            eye, (forward, up) = np.asarray(view.eye), _aim(view)
            if name == "wrist":
                eye, forward, up = xyz + rot.apply(eye), rot.apply(forward), rot.apply(up)
            for camera in renderer.scene.camera:
                camera.pos[:], camera.forward[:], camera.up[:] = eye, forward, up
            images[name] = renderer.render()
        return images
