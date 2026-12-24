"""Explicitly selected UR5e, RG2 and RGB cameras of a real robot."""

from contextlib import ExitStack, contextmanager
import time

import numpy as np

from vai_robotics.ur5e.real import RealUR5e
from vai_robotics.ur5e.realsense import RealSenseCameras
from vai_robotics.ur5e.recording_camera import RecordingCameras
from vai_robotics.ur5e.rg2 import RG2
from .policy import Observation


@contextmanager
def connect(robot_ip, gripper_ip, *, front=None, wrist=None, front_serial=None, wrist_serial=None,
            wrist_exposure_ms=None, max_lead=None, **gripper):
    """Yield the arm, gripper and cameras once all of them deliver data. The arm starts receive-only."""
    if bool(front) != bool(wrist) or (front and (front == wrist or front_serial or wrist_serial)):
        raise ValueError("Select two separate ZMQ endpoints or use two local RealSense devices.")
    if front and wrist_exposure_ms is not None:
        raise ValueError("The exposure can only be set for local RealSense devices.")
    with ExitStack() as resources:
        arm = resources.enter_context(RealUR5e(robot_ip, enable_motion=False))
        # The driver stops the arm when a target is this far ahead. Its own values suit slow teleoperation.
        if max_lead:
            arm.MAX_POSITION_LEAD, arm.MAX_ANGLE_LEAD = max_lead  # m, rad
        grip = resources.enter_context(RG2(gripper_ip, **gripper))
        source = (RecordingCameras({"front": front, "wrist": wrist}) if front
                  else RealSenseCameras(front_serial, wrist_serial, wrist_exposure_ms))
        cameras = resources.enter_context(source)
        deadline = time.monotonic() + 4.
        while True:
            arm.pose()
            try:
                if grip.width_mm is None:
                    raise RuntimeError(f"Waiting for RG2 feedback: {grip.status}")
                cameras.snapshot()
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.04)
        yield arm, grip, cameras


@contextmanager
def feedback(robot_ip, gripper_ip, **cameras):
    """Yield a reader function. The caller never receives a hardware command interface."""
    with connect(robot_ip, gripper_ip, **cameras) as (arm, grip, cameras):
        def read():
            images = cameras.snapshot()
            pose, joints = arm.next_pose_and_joints()
            width = grip.width_mm
            if width is None:
                raise RuntimeError(f"Missing RG2 feedback: {grip.status}")
            return Observation(pose, joints, width, images)

        yield read
