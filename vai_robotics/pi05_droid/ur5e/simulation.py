"""UR5e policy simulation with contact between the RG2, a table and a block."""

from contextlib import ExitStack

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.controllers import (
    MAX_ANGULAR_SPEED, MAX_LINEAR_SPEED, MAX_POSITION_LEAD, MAX_ROTATION_LEAD, bounded_vector,
)
from vai_robotics.ur5e.rg2 import RG2
from vai_robotics.ur5e.rg2_visual import OPEN_WIDTH_MM, RG2Preview

from .. import DROID_HZ
from .scene import ARM, BLOCK_START_M, DRIVE, build_model, rg2_angle, rg2_width_mm


_SUBSTEPS = 3  # Keep each RG2 update below its 50 ms time cap.
_TICK_S = 1 / (DROID_HZ * _SUBSTEPS)
_JOINT_SPEED = 1.5     # rad/s and DLS damping of the teleoperation simulator's position servo
_DLS_DAMPING = .002 ** 2
_GRIP_LEAD_MM = 10.    # setpoint lead that saturates the drive when an object blocks the fingers


class Simulation:
    """Follow base-frame flange targets. The RG2 can push, grasp and lift the block.

    Starting from measured joints previews a real robot, so that scene has no table or block.
    """

    def __init__(self, *, joints=None, width_mm=OPEN_WIDTH_MM):
        self._initial_q = None if joints is None else np.array(joints, dtype=float)
        if not 0 <= width_mm <= RG2.MAX_FEEDBACK_WIDTH_MM:
            raise ValueError("Invalid RG2 aperture in millimetres.")
        self._initial_width = min(width_mm, OPEN_WIDTH_MM)

    def __enter__(self):
        self._model = build_model(objects=self._initial_q is None)
        self._data = mujoco.MjData(self._model)
        if self._initial_q is not None:
            lo, hi = self._model.actuator_ctrlrange[ARM].T
            q = self._initial_q
            if q.shape != (6,) or not np.all((lo <= q) & (q <= hi)):
                raise ValueError("Simulation needs six joint angles within UR5e limits (radians).")
        self._resources = ExitStack()
        self._renderer = None
        self.reset()
        return self

    def __exit__(self, *exc):
        self._resources.close()

    def reset(self):
        """Return the arm, gripper and block to the start of an episode."""
        model, data = self._model, self._data
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        if self._initial_q is not None:
            data.qpos[ARM] = data.ctrl[ARM] = self._initial_q
        data.qpos[DRIVE:DRIVE + 6] = data.ctrl[DRIVE] = rg2_angle(self._initial_width)
        mujoco.mj_forward(model, data)
        self._grip = RG2Preview()
        self._grip.reset(self._initial_width)
        self._grip.update(0., None, None, None)
        self._ticks = 0
        self._target = self.pose()

    def pose(self):
        site = self._data.site("attachment_site")
        return site.xpos.copy(), Rotation.from_matrix(site.xmat.reshape(3, 3))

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

    def _servo(self, xyz, rotation):
        """Apply one bounded differential IK update to the six arm position actuators."""
        model, data = self._model, self._data
        position, orientation = self.pose()
        error = np.r_[xyz - position, (rotation * orientation.inv()).as_rotvec()]
        jacobian = np.empty((6, model.nv))
        mujoco.mj_jacSite(model, data, jacobian[:3], jacobian[3:], data.site("attachment_site").id)
        arm = jacobian[:, ARM]
        change = data.qpos[ARM] + arm.T @ np.linalg.solve(arm @ arm.T + _DLS_DAMPING * np.eye(6), error) - data.ctrl[ARM]
        # Scale all six joints together to preserve the Cartesian direction.
        limit = _JOINT_SPEED * _TICK_S
        change *= limit / max(limit, np.abs(change).max())
        data.ctrl[ARM] = np.clip(data.ctrl[ARM] + change, *model.actuator_ctrlrange[ARM].T)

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
            self._servo(*self._target)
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
        xyz, rot = self.pose()
        views = {
            "front": (np.array([.70, .97, .68]), [-.08, .26, .32], [0, 0, 1]),
            "wrist": (xyz + rot.apply([.145, 0, .015]), xyz + rot.apply([0, 0, .255]), rot.apply([1, 0, 0])),
        }
        images = {}
        for name, (eye, look, vertical) in views.items():
            forward = look - eye
            forward /= np.linalg.norm(forward)
            up = vertical - np.dot(vertical, forward) * forward
            up /= np.linalg.norm(up)
            for camera in renderer.scene.camera:
                camera.pos[:], camera.forward[:], camera.up[:] = eye, forward, up
            images[name] = renderer.render()
        return images
