import io
import pickle
import time
import unittest
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from vai_robotics.ur5e.realsense import CameraError
from vai_robotics.ur5e.recording_camera import LocalRecordingCameras, RecordingCameras, parse_camera_endpoints
from vai_robotics.ur5e.teleop import _parse_args
from vai_robotics.ur5e.window_requests import WindowRequests


def color_packet(*, stereo):
    pixels = np.zeros((4, 8, 3), dtype=np.uint8)
    pixels[:, :4, 0] = 255
    pixels[:, 4:, 2] = 255
    encoded = io.BytesIO()
    Image.fromarray(pixels).save(encoded, "PNG")
    return pickle.dumps({"cam": "wrist", "data": encoded.getvalue(), "format": "png",
                         "stereo": stereo, "stamp": 5.0})


class FakeUsbCameras:
    def __init__(self):
        self.error, self.resets, self.closed = CameraError("no D435i", "front", missing=True), [], False

    def snapshot(self):
        time.sleep(.005)
        if self.error:
            raise self.error
        return {name: np.full((4, 6, 3), value, np.uint8) for name, value in (("front", 1), ("wrist", 2))}

    def reopen(self, *, reset=False):
        self.resets.append(reset)
        if self.error and self.error.missing:
            raise self.error

    def close(self):
        self.closed = True


class PolicyRecordingTests(unittest.TestCase):
    REAL = ["--backend", "real", "--input", "quest", "--quest-host", "pc", "--robot-ip", "ur", "--for-pi05"]

    def wait_for(self, condition):
        deadline = time.monotonic() + 3
        while not condition():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.005)

    def ready(self, cameras):
        try:
            return cameras.snapshot()
        except RuntimeError:
            return None

    def test_window_opens_without_cameras_and_gets_them_later(self):
        usb, requests = FakeUsbCameras(), WindowRequests.for_cameras(self.enterContext(TemporaryDirectory()))
        with patch.object(LocalRecordingCameras, "RETRY_S", .01), LocalRecordingCameras(usb, requests=requests) as cameras:
            self.wait_for(lambda: len(usb.resets) > 2)
            with self.assertRaisesRegex(RuntimeError, "앞 카메라가 USB에 잡히지 않습니다"):
                cameras.snapshot()
            self.assertFalse(requests.state()["connected"])
            self.assertFalse(any(usb.resets))
            usb.error = None
            self.wait_for(lambda: self.ready(cameras))
            self.wait_for(lambda: requests.state()["connected"])
        self.assertTrue(usb.closed)

    def test_button_restarts_the_cameras_at_once_but_never_working_ones(self):
        usb, requests = FakeUsbCameras(), WindowRequests.for_cameras(self.enterContext(TemporaryDirectory()))
        usb.error = CameraError("no frame", "wrist")
        with patch.object(LocalRecordingCameras, "RETRY_S", 60), LocalRecordingCameras(usb, requests=requests) as cameras:
            self.wait_for(lambda: "손목 카메라는 연결돼" in (requests.state() or {}).get("message", ""))
            usb.error = None
            requests.ask("reconnect")
            self.wait_for(lambda: self.ready(cameras))
            self.assertEqual(usb.resets, [False, True])
            requests.ask("reconnect")
            time.sleep(.1)
            self.assertEqual((usb.resets, requests.take()), ([False, True], None))

    def test_usb_cameras_deliver_without_blocking_and_recover(self):
        usb = FakeUsbCameras()
        usb.error = None
        with patch.object(LocalRecordingCameras, "RETRY_S", .01), LocalRecordingCameras(usb) as cameras:
            self.wait_for(lambda: self.ready(cameras))
            images = cameras.snapshot()
            self.assertEqual({name: image[0, 0, 0] for name, image in images.items()}, {"front": 1, "wrist": 2})
            usb.error = CameraError("disconnected", "front")
            self.wait_for(lambda: len(usb.resets) > 1)
            usb.error = None
            self.wait_for(lambda: self.ready(cameras))

    def test_conditions_come_from_the_experiment_file(self):
        from vai_robotics.pi05_droid.ur5e.experiment import Experiment

        with patch.dict("os.environ", DISPLAY=":0"):
            args = _parse_args([*self.REAL, "--gripper-ip", "rg2", "--record-task", "Lift the block"])
            spacemouse = ["--input", "spacemouse", "--gripper-ip", "rg2"]  # Its window cannot choose a task.
            for extra in ([], spacemouse,
                          ["--gripper-ip", "rg2", "--record-task", "x", "--record-camera", "wrist=tcp://cam:1"]):
                with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
                    _parse_args([*self.REAL, *extra])
        experiment = Experiment.load()
        self.assertEqual((args.initial_joints_deg, args.gripper_force_n, args.wrist_exposure_ms, args.open_width_mm),
                         (experiment.initial_joints_deg, experiment.gripper_force_n, experiment.wrist_exposure_ms, 110.))


class RecordingCameraTests(unittest.TestCase):
    def test_optional_sources_and_validation(self):
        with RecordingCameras(parse_camera_endpoints([])) as cameras:
            self.assertEqual(cameras.snapshot(), {})
            self.assertIsNone(cameras._thread)
        self.assertEqual(parse_camera_endpoints(["wrist=tcp://cam:5571"]), {"wrist": "tcp://cam:5571"})
        for specs in (["/tmp=tcp://cam:1"], ["wrist="], ["wrist=tcp://cam"], ["wrist=rtsp://cam:5"],
                      ["wrist=tcp://a:1", "wrist=tcp://b:2"]):
            with self.subTest(specs=specs), self.assertRaises(ValueError):
                parse_camera_endpoints(specs)

    def test_full_set_rgb_stereo_staleness_and_recovery(self):
        cameras = RecordingCameras({"left": "unused", "right": "unused"})
        with patch("vai_robotics.ur5e.recording_camera.time.monotonic", return_value=10) as clock:
            cameras._receive("left", color_packet(stereo=False))
            with self.assertRaisesRegex(RuntimeError, "Waiting for camera right"):
                cameras.snapshot()
            cameras._receive("right", color_packet(stereo=True))
            frames = cameras.snapshot()
            self.assertEqual(frames["left"].shape, (4, 8, 3))
            self.assertEqual(frames["right"].shape, (4, 4, 3))
            np.testing.assert_array_equal(frames["left"][0, 7], [0, 0, 255])
            np.testing.assert_array_equal(frames["right"][0, 0], [255, 0, 0])
            self.assertFalse(frames["right"].flags.writeable)
            clock.return_value += 1
            with self.assertRaisesRegex(RuntimeError, "stale"):
                cameras.snapshot()
            cameras._receive("left", pickle.dumps({"data": bytes}))
            with self.assertRaisesRegex(RuntimeError, "unsupported camera packet encoding"):
                cameras.snapshot()
            for name in cameras.endpoints:
                cameras._receive(name, color_packet(stereo=False))
            self.assertEqual(set(cameras.snapshot()), {"left", "right"})

    def test_receiver_with_in_process_ai_worker_publisher(self):
        import zmq

        endpoint = "inproc://demo-camera"
        with zmq.Context() as context, context.socket(zmq.PUB) as publisher:
            publisher.bind(endpoint)
            with patch.object(zmq, "Context", return_value=nullcontext(context)):
                with RecordingCameras({"wrist": endpoint}) as cameras:
                    packet = color_packet(stereo=False)
                    deadline = time.monotonic() + 2
                    while True:
                        publisher.send(packet)
                        time.sleep(.01)
                        try:
                            images = cameras.snapshot()
                        except RuntimeError:
                            if time.monotonic() >= deadline:
                                raise
                        else:
                            break
                    np.testing.assert_array_equal(images["wrist"][0, -1], [0, 0, 255])
                self.assertFalse(cameras._thread.is_alive())
