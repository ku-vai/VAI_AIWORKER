"""No USB hardware or RealSense installation is required."""

import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from vai_robotics.ur5e.realsense import RealSenseCameras


def device(serial, name, usb):
    result = Mock()
    result.supports.return_value = True
    result.get_info.side_effect = {"serial": serial, "name": name, "usb": usb}.__getitem__
    return result


def frame(number, data):
    frames = Mock()
    color = frames.get_color_frame.return_value
    color.get_frame_number.return_value = number
    color.get_data.return_value = data
    return frames


class RealSenseTest(unittest.TestCase):
    def setUp(self):
        self.rs = rs = Mock()
        self.enterContext(patch.dict(sys.modules, pyrealsense2=rs))
        rs.camera_info.configure_mock(serial_number="serial", name="name", usb_type_descriptor="usb")
        self.devices = [device("W", "Intel RealSense D405", "2.1"), device("F", "Intel RealSense D435I", "3.2")]
        rs.context.return_value.query_devices.return_value = self.devices
        self.front, self.wrist = Mock(), Mock()
        rs.pipeline.side_effect = [self.front, self.wrist]
        self.rgb = np.full((480, 640, 3), [1, 2, 3], dtype=np.uint8)
        for pipe in (self.front, self.wrist):
            pipe.wait_for_frames.side_effect = [frame(1, self.rgb), frame(2, self.rgb)]

    def test_pair_is_fresh_and_owns_its_pixels(self):
        with RealSenseCameras() as cameras:
            self.assertEqual(cameras.serials, {"front": "F", "wrist": "W"})
            self.assertEqual(cameras.fps, {"front": 30, "wrist": 15})
            images = cameras.snapshot()
            self.rgb[:] = 0
            for role in ("front", "wrist"):
                np.testing.assert_array_equal(images[role][0, 0], [1, 2, 3])
        for pipe in (self.front, self.wrist):
            pipe.poll_for_frames.assert_called_once()
            pipe.stop.assert_called_once()
        with self.assertRaises(RuntimeError):
            cameras.snapshot()

    def test_ambiguous_and_missing_devices_require_explicit_choice(self):
        self.devices.append(device("G", "Intel RealSense D435i", "3.2"))
        for serials in [(), ("G", "G"), ("missing", "W")]:
            with self.assertRaises(RuntimeError), RealSenseCameras(*serials):
                pass
        self.rs.pipeline.assert_not_called()
        self.front.start.side_effect = [RuntimeError("Unsupported rate"), None]
        with RealSenseCameras(front_serial="G") as cameras:
            self.assertEqual(cameras.fps["front"], 15)
            self.assertEqual(cameras.serials["front"], "G")

    def test_wrist_exposure_is_fixed_and_returned_to_automatic(self):
        option = self.rs.option
        front, wrist = (device.first_depth_sensor.return_value.set_option for device in self.devices[::-1])
        with RealSenseCameras(wrist_exposure_ms=33):
            self.assertEqual([call.args for call in wrist.call_args_list], [
                (option.enable_auto_exposure, 0), (option.exposure, 33000), (option.gain, 16)])
        wrist.assert_called_with(option.enable_auto_exposure, 1)
        front.assert_not_called()

    def test_reopens_after_a_disconnect_with_the_same_settings(self):
        option = self.rs.option
        with RealSenseCameras(wrist_exposure_ms=33) as cameras:
            self.front.stop.side_effect = RuntimeError("No device connected")
            self.devices[:] = [self.devices[0]]  # the front camera has not come back yet
            with self.assertRaisesRegex(RuntimeError, "front"):
                cameras.reopen()
            with self.assertRaises(RuntimeError):
                cameras.snapshot()
            self.devices.append(device("F", "Intel RealSense D435I", "3.2"))
            front, wrist = Mock(), Mock()
            for pipe in (front, wrist):
                pipe.wait_for_frames.side_effect = [frame(1, self.rgb), frame(2, self.rgb)]
            self.rs.pipeline.side_effect = [front, wrist]
            exposure = self.devices[0].first_depth_sensor.return_value.set_option
            exposure.reset_mock()
            cameras.reopen()
            exposure.assert_any_call(option.exposure, 33000)
            self.assertEqual(set(cameras.snapshot()), {"front", "wrist"})
        front.stop.assert_called_once()

    def test_restarts_both_cameras_before_opening_them_again(self):
        cameras = RealSenseCameras()
        self.devices.append(device("X", "Another camera", "3.2"))
        with patch.object(RealSenseCameras, "RESET_S", 0):
            cameras.reopen(reset=True)
        self.addCleanup(cameras.close)
        self.assertEqual([one.hardware_reset.called for one in self.devices], [True, True, False])
        self.assertEqual(set(cameras.snapshot()), {"front", "wrist"})

    def test_second_camera_start_failure_closes_first(self):
        self.wrist.start.side_effect = RuntimeError("Device busy")
        with self.assertRaisesRegex(RuntimeError, "wrist"), RealSenseCameras():
            pass
        self.front.stop.assert_called_once()

    def test_no_missing_duplicate_or_invalid_image_substitutions(self):
        with RealSenseCameras() as cameras:
            self.front.wait_for_frames.side_effect = [
                RuntimeError("Timeout"), frame(1, self.rgb), frame(2, self.rgb[:, :1]),
            ]
            for _ in range(3):
                with self.assertRaisesRegex(RuntimeError, "front"):
                    cameras.snapshot()

    def test_delayed_pair_is_rejected(self):
        with RealSenseCameras() as cameras, patch("vai_robotics.ur5e.realsense.time.monotonic",
                                                side_effect=[0., .3]):
            with self.assertRaisesRegex(RuntimeError, "Stale"):
                cameras.snapshot()
