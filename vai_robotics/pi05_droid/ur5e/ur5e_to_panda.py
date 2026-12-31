"""Encode UR5e observations and recorded episodes in the DROID Panda convention."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from vai_robotics.ur5e.controllers import MAX_TICK_INTERVAL
from vai_robotics.ur5e.rg2 import RG2
from vai_robotics.ur5e.rg2_visual import OPEN_WIDTH_MM
from .. import DROID_HZ
from .kinematics import PANDA_HIGH, PANDA_LOW, PANDA_RESET, RAD_PER_ACTION, PandaFrame, _along_tool, _pose


def _closure(width_mm):
    width = np.asarray(width_mm, dtype=float)
    if not np.all((0 <= width) & (width <= RG2.MAX_FEEDBACK_WIDTH_MM)):
        raise ValueError("Missing or invalid RG2 aperture in mm")
    return np.maximum(0., 1. - width / OPEN_WIDTH_MM)


def _actions(joints, target_width_mm, response=(1., 0.)):
    """Return the commands that make a robot with this response follow the joints, and where they were cut to 1."""
    steps = np.diff(joints, axis=0)
    invalid = np.flatnonzero(np.max(np.abs(steps), axis=1) > RAD_PER_ACTION * (1. + 1e-6))
    if invalid.size:
        raise ValueError(f"Panda action at step {invalid[0]} exceeds {RAD_PER_ACTION} rad per 15 Hz step")
    pull, momentum = response
    previous = np.vstack([np.zeros_like(steps[:1]), steps[:-1]])
    velocity = (steps - momentum * previous) / (pull * RAD_PER_ACTION)
    clipped = np.max(np.abs(velocity), axis=1) > 1. + 1e-6
    return np.column_stack([np.clip(velocity, -1., 1.), _closure(target_width_mm)]).astype(np.float32), clipped


class UR5eToPanda(PandaFrame):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last = PANDA_RESET
        self._last_pose = None

    def joint_position(self, pose):
        """Use the same deterministic IK branch for policy queries and recorded observations."""
        xyz, orientation = _pose(pose)
        target = self._base.inv().apply(xyz - self._offset)
        rotation = self._base.inv() * orientation * self._tool.inv()

        # Following the last solution needs these values, since they decide where the seventh axis ends up.
        # They are those of the training data, https://github.com/JiyunJang-24/PolaRIS-ILIAD, real_xemb.
        near, turn_weight = (self._last, .2) if self._control.continuous else (PANDA_RESET, 1.)

        def residual(q):
            point, hand = self._forward(q)
            # A weak prior resolves the redundant seventh axis.
            return np.concatenate([point - target, turn_weight * (hand * rotation.inv()).as_rotvec(), 1e-3 * (q - near)])

        if self._control.continuous:
            seed = np.clip(near, PANDA_LOW + 1e-6, PANDA_HIGH - 1e-6)
            result = least_squares(residual, seed, bounds=(PANDA_LOW, PANDA_HIGH), ftol=1e-10, xtol=1e-10)
        else:
            # The prior is so weak that the search slows down before it settles. Stopping early makes the joints jump.
            result = least_squares(residual, near, bounds=(PANDA_LOW, PANDA_HIGH), max_nfev=500,
                                   ftol=1e-13, xtol=1e-10, gtol=1e-13)
        distance = np.linalg.norm(result.fun[:3])
        angle = np.linalg.norm(result.fun[3:6]) / turn_weight
        if distance > .0005 or angle > .002:
            raise ValueError(f"Virtual Panda IK cannot reach measured TCP "
                             f"(error {distance * 1000:.2f} mm, {np.rad2deg(angle):.2f} deg)")
        self._last = result.x
        return result.x

    def state(self, pose, width_mm):
        """Return float32 [seven Panda angles in rad, observed gripper closure]."""
        closure = _closure(width_mm)
        if closure.ndim:
            raise ValueError("Expected one measured RG2 width")
        if self._control.continuous:
            self._follow(pose)
        return np.r_[self.joint_position(pose), closure].astype(np.float32)

    def _follow(self, pose):
        """Pass through poses between the last observation and this one.

        The seventh axis depends on the path. The training data has every step of it, a run only every eighth.
        """
        xyz, rotation = _pose(pose)
        if self._last_pose is not None:
            start, turn = self._last_pose
            turns = Slerp([0, 1], Rotation.concatenate([turn, rotation]))
            for part in (.25, .5, .75):
                self.joint_position((start + part * (xyz - start), turns(part)))
        self._last_pose = xyz.copy(), rotation

    def action(self, pose, next_pose, target_width_mm):
        """Encode one 1/15 s TCP transition and the contemporaneous RG2 command."""
        if np.ndim(target_width_mm):
            raise ValueError("Expected one RG2 target width")
        joints = np.stack([self.joint_position(pose), self.joint_position(next_pose)])
        return _actions(joints, target_width_mm)[0][0]


@dataclass(frozen=True)
class PandaEpisode:
    """Aligned training rows, one per complete transition. Source indices are episode-local."""

    timestamps: np.ndarray
    source_indices: np.ndarray
    joint_position: np.ndarray
    gripper_position: np.ndarray
    actions: np.ndarray
    clipped: np.ndarray  # The demonstration was faster than the response allows, so the action was cut to 1.
    path: np.ndarray  # joint positions including the one after the last transition


def convert_recording(elapsed_s, eef_pose_wxyz, state, action, *, yaw_deg, fingertip_offset_m=0., response=(1., 0.)):
    """Convert one UR5e LeRobot episode to 15 Hz rows for pi05_droid_finetune.

    Both Cartesian and joint controllers record actual TCP poses and RG2 widths.
    Infer arm labels from successive measured TCPs, keeping the recorded gripper
    command and camera index at or before each observation. Never cross episodes.

    `response` and `fingertip_offset_m` mean the same as when a policy runs. Actions for training need
    FRANKA_RESPONSE: the public checkpoint outputs the commands given to DROID's Franka, not the distance it
    covered. Fine-tuned weights can only be averaged with the public ones if both speak this language.
    """
    times = np.asarray(elapsed_s, dtype=float)
    if times.ndim == 2 and times.shape[1] == 1:
        times = times[:, 0]
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected strictly increasing finite elapsed times for a single episode")
    n = len(times)
    poses = np.asarray(eef_pose_wxyz, dtype=float)
    state = np.asarray(state, dtype=float)
    action = np.asarray(action, dtype=float)
    if poses.shape != (n, 7) or not np.isfinite(poses).all():
        raise ValueError("Expected finite (N, 7) measured TCP poses in xyz, wxyz order")
    if state.shape != (n, 7) or action.shape not in ((n, 7), (n, 8)):
        raise ValueError("Recording must include measured and commanded RG2 widths after arm state and action")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("Invalid state or action in UR5e recording")
    _closure(np.stack([state[:, -1], action[:, -1]]))
    times = times - times[0]
    # The UR5e controller releases its clutch after this timeout. Do not invent
    # intermediate training labels across the lost control interval.
    if np.any(np.diff(times) > MAX_TICK_INTERVAL + 1e-5):
        raise ValueError(f"Recording gap exceeds the UR5e control timeout ({MAX_TICK_INTERVAL} s)")
    # The recorder stores elapsed seconds as float32. Allow one ULP at the last timestamp.
    tolerance = float(np.spacing(np.float32(times[-1])))
    ticks = int(np.floor((times[-1] + tolerance) * DROID_HZ))
    if not ticks:
        raise ValueError("Episode is shorter than one 15 Hz step")
    grid = np.minimum(np.arange(ticks + 1) / DROID_HZ, times[-1])
    indices = np.searchsorted(times, grid[:-1] + tolerance, side="right") - 1
    xyz = np.column_stack([np.interp(grid, times, axis) for axis in poses[:, :3].T])
    rotations = Slerp(times, Rotation.from_quat(poses[:, 3:], scalar_first=True))(grid)
    xyz, rotations = _along_tool((xyz, rotations), fingertip_offset_m)
    converter = UR5eToPanda((xyz[0], rotations[0]), yaw_deg=yaw_deg)
    joints = np.empty((len(grid), 7))
    for i, pose in enumerate(zip(xyz, rotations, strict=True)):
        try:
            joints[i] = converter.joint_position(pose)
        except ValueError as error:
            raise ValueError(f"Step {i} at {grid[i]:.3f} s: {error}") from error
    actions, clipped = _actions(joints, action[indices, -1], response)
    measured = np.interp(grid[:-1], times, state[:, -1])
    return PandaEpisode(
        timestamps=grid[:-1],
        source_indices=indices,
        joint_position=joints[:-1].astype(np.float32),
        gripper_position=_closure(measured).astype(np.float32)[:, None],
        actions=actions,
        clipped=clipped,
        path=joints,
    )
