"""Explicitly selected read-only UR5e + RG2 + RGB observation source."""

from contextlib import ExitStack, contextmanager
import time

from vai_robotics.ur5e.real import RealUR5e
from vai_robotics.ur5e.recording_camera import RecordingCameras
from vai_robotics.ur5e.rg2 import RG2
from .policy import Observation
from .realsense import RealSenseCameras


@contextmanager
def feedback(robot_ip, gripper_ip, *, front=None, wrist=None, front_serial=None, wrist_serial=None):
    """Yield a reader function. The caller never receives a hardware command interface."""
    if bool(front) != bool(wrist) or (front and (front == wrist or front_serial or wrist_serial)):
        raise ValueError("Select two separate ZMQ endpoints or use two local RealSense devices.")
    with ExitStack() as resources:
        arm = resources.enter_context(RealUR5e(robot_ip, enable_motion=False))
        grip = resources.enter_context(RG2(gripper_ip))
        source = (RecordingCameras({"front": front, "wrist": wrist}) if front
                  else RealSenseCameras(front_serial, wrist_serial))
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

        def read():
            images = cameras.snapshot()
            pose, joints = arm.next_pose_and_joints()
            width = grip.width_mm
            if width is None:
                raise RuntimeError(f"Missing RG2 feedback: {grip.status}")
            return Observation(pose, joints, width, images)

        yield read
