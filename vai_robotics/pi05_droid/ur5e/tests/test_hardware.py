"""Open the hardware connection with drivers that exist only in memory."""

from contextlib import nullcontext
import unittest
from unittest.mock import Mock, patch

import numpy as np

from vai_robotics.pi05_droid.ur5e import hardware
from vai_robotics.ur5e.realsense import CameraError
from .fake_robot import FakeArm, FakeGripper


class ConnectTest(unittest.TestCase):
    def test_waits_for_both_images_and_passes_them_on(self):
        images = {name: np.zeros((2, 4, 3), np.uint8) for name in ("front", "wrist")}

        class Cameras:
            waits = 2

            def snapshot(self):
                self.waits -= 1
                if self.waits >= 0:
                    raise RuntimeError("No fresh front frame.")
                return images

        with (patch.object(hardware, "RealUR5e", lambda *a, **k: nullcontext(FakeArm())),
              patch.object(hardware, "RG2", lambda *a, **k: nullcontext(FakeGripper())),
              patch.object(hardware, "RealSenseCameras", lambda *a: nullcontext(Cameras())),
              hardware.connect("arm", "gripper") as (_, _, cameras)):
            self.assertIs(cameras.snapshot(), images)

    def test_can_start_before_the_cameras_are_there(self):
        cameras = Mock()
        cameras.reopen.side_effect = CameraError("no D435i", "front", missing=True)
        with (patch.object(hardware, "RealUR5e", lambda *a, **k: nullcontext(FakeArm())),
              patch.object(hardware, "RG2", lambda *a, **k: nullcontext(FakeGripper())),
              patch.object(hardware, "RealSenseCameras", lambda *a: cameras), patch("builtins.print"),
              hardware.connect("arm", "gripper", await_cameras=False) as (_, _, opened)):
            self.assertIs(opened, cameras)
        cameras.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
