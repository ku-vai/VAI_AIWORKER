"""Synthetic ROS camera messages exercise metric depth, registration and timing without hardware."""

from __future__ import annotations

import base64
import os
import unittest
import zlib
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from . import capture, geometry, reader, transport

STAMP = 1_800_000_000_100_000_000
IP = "192.0.2.10"


def sample(stamp=STAMP):
    img = np.random.default_rng(39).integers(0, 256, (96, 320, 3), dtype=np.uint8)
    return {
        "rgb": pixels(img, "left", stamp),
        "info": {
            "frame": "left",
            "width": 320,
            "height": 96,
            "p": [200, 0, 152, 0, 0, 198, 47, 0, 0, 0, 1, 0],
            "stamp": stamp,
        },
        "base_from_camera": {"position": [0.4, 0, 1.5], "quaternion": [1, 0, 0, 0]},
        "depth": depth(np.full(img.shape[:2], 600, dtype="<u2"), stamp),
    }


def pixels(img, frame, stamp):
    return {"frame": frame, "data": base64.b64encode(cv2.imencode(".png", img)[1]).decode(), "stamp": stamp}


def depth(z, stamp=STAMP, encoding="16UC1", big=False):
    h, w = z.shape
    return {
        "width": w,
        "height": h,
        "step": z.strides[0],
        "encoding": encoding,
        "stamp": stamp,
        "frame": "left",
        "big": big,
        "data": base64.b64encode(zlib.compress(z.tobytes())).decode(),
    }


def decode(data, name="head", now=STAMP, with_depth=True):
    t = np.eye(4)
    t[2, 3] = 0.01
    return geometry.decode(name, data, with_depth, t, now)


class Cameras(unittest.TestCase):
    def test_wrist_colorizer_diagnostic_preserves_rgb_and_requires_metric_depth(self):
        header = SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0), frame_id="color")
        rgb = SimpleNamespace(header=header)
        raw = SimpleNamespace(header=SimpleNamespace(frame_id="depth", stamp=header.stamp), encoding="rgb8")
        info = SimpleNamespace(header=header)
        depth_info = SimpleNamespace(header=raw.header)
        topics = {"info": info, "raw": raw, "depth_info": depth_info}
        camera = reader.Reader.__new__(reader.Reader)
        camera.depth, camera.buffer = True, None
        camera.nearby = lambda name, key, ts, *args: topics.get(key)
        with patch.object(reader, "transform"), patch.object(reader, "camera_info"):
            with self.assertRaisesRegex(ValueError, "rgb8.*colorizer.enable.*false"):
                camera.view("wrist_left", rgb)
            raw.encoding = "16UC1"
            pair = camera.view("wrist_left", rgb)
            self.assertIs(pair["rgb"], rgb)
            self.assertIs(pair["depth"], raw)
            self.assertIn("camera_from_depth", pair)

    def test_registered_depth_scales_and_invalid_pixels(self):
        for kind, dtype, scale, big in (("32FC1", ">f4", 1, True), ("16UC1", "<u2", 1000, False)):
            with self.subTest(encoding=kind):
                z = np.full((96, 320), 0.6 * scale, dtype=dtype)
                z[20, 20] = np.nan if kind == "32FC1" else 0
                f = decode(dict(sample(), depth=depth(z, encoding=kind, big=big)))
                self.assertFalse(f.stereo_estimate)
                self.assertAlmostEqual(f.depth[47, 152], 0.6, places=5)
                self.assertIsNone(f.point("head", 20, 20)["xyz_mm"])
                np.testing.assert_allclose(f.point("head", 152, 47)["xyz_mm"], [400, 0, 910], atol=0.01)

    def test_wrist_rotation_keeps_pixel_and_3d_point_together(self):
        data = sample()
        z = np.full((96, 320), 700, dtype="<u2")
        z[29, 205] = 536
        data["depth"] = depth(z)
        original = decode(data)
        upright = decode(data, "wrist_left")
        self.assertEqual(upright.rgb.shape[:2], (320, 96))
        self.assertEqual(upright.depth.shape, (320, 96))
        np.testing.assert_allclose(upright.K, [[198, 0, 47], [0, 200, 167], [0, 0, 1]])
        before = original.point("left", 205, 29)
        after = upright.point("left", 29, 319 - 205)
        self.assertEqual(after["depth_mm"], 536)
        np.testing.assert_allclose(after["xyz_mm"], before["xyz_mm"])

    def test_rectified_stereo_plane_and_baseline(self):
        data = sample()
        del data["depth"]
        _, left = geometry.jpeg(data["rgb"])
        data["right"] = pixels(np.roll(left, -16, axis=1), "right", STAMP)
        data["right_info"] = deepcopy(data["info"])
        data["right_info"].update(frame="right")
        data["right_info"]["p"][3] = -12
        frame = decode(data)
        self.assertTrue(frame.stereo_estimate)
        self.assertGreater(np.count_nonzero(frame.depth), 0.5 * frame.depth.size)
        self.assertAlmostEqual(float(np.median(frame.depth[frame.depth > 0])), 0.75, places=3)
        # The full 48-disparity matcher omits these columns. Only accept real overlap.
        self.assertAlmostEqual(float(np.median(frame.depth[:, 34:48])), 0.75, places=3)
        self.assertFalse(frame.depth[:, :16].any())
        data["right"]["stamp"] += 2_000_000
        self.assertRaisesRegex(ValueError, "동일 시각", decode, data)
        data["right"]["stamp"] = STAMP
        data["right_info"]["p"][3] = 0
        self.assertRaisesRegex(ValueError, "거리", decode, data)

    def test_registration_retains_nearest_surface(self):
        k = np.eye(3)
        z = np.array([[1, 2, 0, 0]], np.float32)
        rgb_from_depth = np.eye(4)
        rgb_from_depth[0, 3] = 2
        target = geometry.register(z, k, rgb_from_depth, k, (1, 4))
        np.testing.assert_allclose(target, [[0, 0, 1, 0]])
        data = sample()
        data["depth_info"] = data["info"].copy()
        data["camera_from_depth"] = {"quaternion": [0, 0, 0, 1], "position": [0.003, 0, 0]}
        self.assertAlmostEqual(decode(data).depth[2, 5], 0.6, places=5)
        self.assertEqual(decode(data).depth[2, 0], 0)

    def test_reject_stale_misaligned_and_colorized_input(self):
        data = sample()
        self.assertRaises(ValueError, decode, data, "head", STAMP + 1_010_000_000)
        for key, changes in (
            ("info", {"frame": "wrong"}),
            ("info", {"width": 3200}),
            ("depth", {"stamp": STAMP - 36_000_000}),
            ("depth", {"encoding": "rgb8"}),
            ("depth", {"step": 24}),
            ("depth", {"frame": "not_aligned"}),
            ("base_from_camera", {"quaternion": [0, 0, 0, 0]}),
        ):
            with self.subTest(key=key, changes=changes):
                bad = deepcopy(data)
                bad[key].update(changes)
                self.assertRaises(ValueError, decode, bad)
        self.assertIsNone(decode(data, with_depth=False).depth)
        data["depth"] = depth(np.zeros((96, 320), dtype="<u2"))
        self.assertRaisesRegex(ValueError, "유효한 깊이", decode, data)

    @patch.object(geometry.time, "time_ns", return_value=STAMP)
    @patch.object(transport, "read")
    def test_missing_or_unsynchronized_camera_never_silently_downgrades(self, reader, _now):
        reader.return_value = {"frames": {"head": sample()}, "errors": {"wrist_left": "rgb8"}}
        args = IP, ["head", "wrist_left"], True, np.eye(4), Mock()
        self.assertRaisesRegex(RuntimeError, "wrist_left.*rgb8", capture, *args)
        reader.return_value = {
            "frames": {"head": sample(), "wrist_left": sample(STAMP - 200_000_000)},
            "errors": {},
        }
        self.assertRaisesRegex(RuntimeError, "100ms", capture, *args)
        reader.return_value["frames"]["wrist_left"] = sample(STAMP - 4_000_000)
        self.assertEqual(set(capture(*args)), {"head", "wrist_left"})

    @patch.object(transport.socket, "gethostbyname", return_value=IP)
    def test_transport_is_opt_in_and_tied_to_the_configured_robot(self, lookup):
        with patch.dict(os.environ, {"AGENTIC_SG2_SENSOR_SSH": ""}):
            self.assertRaises(RuntimeError, transport.command, IP, ["head", "color"])
        with patch.dict(os.environ, {"AGENTIC_SG2_SENSOR_SSH": "myrobot.local"}):
            self.assertRaises(RuntimeError, transport.command, "192.0.2.11", ["head", "color"])
            args = transport.command(IP, ["head", "color"])
            self.assertIn("StrictHostKeyChecking=yes", args)
            self.assertIn("BatchMode=yes", args)
            self.assertNotIn("create_publisher", args[-1])
            self.assertNotIn("create_client", args[-1])
        lookup.assert_called_with("myrobot.local")
        self.assertRaises(ValueError, transport.read, IP, ["other"], True, Mock())
