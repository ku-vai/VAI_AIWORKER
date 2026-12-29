import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

from vai_robotics.ur5e.camera_alignment import (
    HEIGHT, USUAL_POSE, WIDTH, CameraEstimator, CameraPose, Correction, Demonstration, SharedFrontImage,
)
from vai_robotics.ur5e.shared_image import SharedImage
from vai_robotics.ur5e.window_requests import WindowRequests


START = np.radians([2.008, -86.590, 101.755, -102.798, -88.754, -.432])


def moved(pose, *, right=0., forward=0., up=0., pan_right=0., tilt_up=0., clockwise=0.):
    """Move the camera by hand: metres and degrees, seen from behind it."""
    cos, sin = np.cos(pose.pan), np.sin(pose.pan)
    x, y, z = pose.position
    return CameraPose((x + right * sin + forward * cos, y - right * cos + forward * sin, z + up),
                      pose.pan - np.radians(pan_right), pose.tilt + np.radians(tilt_up), pose.roll - np.radians(clockwise))


class CorrectionTest(unittest.TestCase):
    def test_correction_undoes_the_movement_of_the_camera(self):
        self.assertTrue(Correction.between(USUAL_POSE, USUAL_POSE).aligned)
        for move, name, value in (
            (dict(right=.02), "right_mm", -20), (dict(forward=.02), "forward_mm", -20), (dict(up=.02), "up_mm", -20),
            (dict(pan_right=2), "pan_right_deg", -2), (dict(tilt_up=2), "tilt_up_deg", -2),
            (dict(clockwise=2), "roll_clockwise_deg", -2),
        ):
            with self.subTest(move=move):
                correction = Correction.between(moved(USUAL_POSE, **move), USUAL_POSE)
                self.assertFalse(correction.aligned)
                self.assertGreater(correction.shift_px, 3)
                for other in ("right_mm", "forward_mm", "up_mm", "pan_right_deg", "tilt_up_deg", "roll_clockwise_deg"):
                    self.assertAlmostEqual(getattr(correction, other), value if other == name else 0, places=6)

    def test_image_moves_against_the_camera(self):
        point = [[-.5, -.1, 0.]]
        u, v = USUAL_POSE.project(point)[0]
        self.assertLess(moved(USUAL_POSE, pan_right=2).project(point)[0][0], u)
        self.assertLess(moved(USUAL_POSE, right=.02).project(point)[0][0], u)
        self.assertGreater(moved(USUAL_POSE, tilt_up=2).project(point)[0][1], v)
        middle = [np.array(USUAL_POSE.position) - USUAL_POSE.axes[:, 2] + .1 * USUAL_POSE.axes[:, 1]]
        self.assertAlmostEqual(USUAL_POSE.project(middle)[0][0], WIDTH / 2)
        self.assertLess(USUAL_POSE.project(middle)[0][1], HEIGHT / 2)
        self.assertLess(moved(USUAL_POSE, clockwise=5).project(middle)[0][0], WIDTH / 2)


class EstimatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.estimator = CameraEstimator()
        except Exception as error:
            raise unittest.SkipTest(f"needs an offscreen renderer: {error}")
        cls.addClassCleanup(cls.estimator.close)

    def picture(self, pose, joints=START):
        import mujoco

        estimator = self.estimator
        estimator._place(pose, joints)
        renderer = mujoco.Renderer(estimator.model, HEIGHT, WIDTH)
        try:
            renderer.update_scene(estimator.data, camera="front_estimate")
            image = np.minimum(renderer.render() * 1.4, 255).astype(np.uint8)  # as bright as the real caps
        finally:
            renderer.close()
        image[~estimator.outline(pose, joints)[0]] = 20  # The sky of the model is as blue as the caps.
        return image

    def test_finds_small_and_large_movements_from_the_picture(self):
        reference = self.estimator.estimate(self.picture(USUAL_POSE), START, USUAL_POSE)
        self.assertTrue(Correction.between(reference, USUAL_POSE).shift_px < 4)
        for move in (dict(right=.03, up=-.02, pan_right=1.5, clockwise=1), dict(pan_right=-5), dict(pan_right=4, tilt_up=-3)):
            with self.subTest(move=move):
                actual = moved(USUAL_POSE, **move)
                found = self.estimator.estimate(self.picture(actual), START, reference)
                self.assertIsNotNone(found)
                measured, expected = Correction.between(found, reference), Correction.between(actual, USUAL_POSE)
                for name, unit in (("right_mm", 5), ("forward_mm", 5), ("up_mm", 5), ("pan_right_deg", .5),
                                   ("tilt_up_deg", .5), ("roll_clockwise_deg", .5)):
                    self.assertAlmostEqual(getattr(measured, name), getattr(expected, name), delta=unit)

    def test_does_not_answer_without_the_robot(self):
        rng = np.random.default_rng(0)
        for image in (np.full((HEIGHT, WIDTH, 3), 90, np.uint8), rng.integers(0, 255, (HEIGHT, WIDTH, 3), np.uint8)):
            self.assertIsNone(self.estimator.estimate(image, START, USUAL_POSE))

    def test_window_shows_directions_only_for_a_current_estimate(self):
        self.enterContext(patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        import cv2  # noqa: F401
        from vai_robotics.ur5e.camera_alignment_view import Reading
        from vai_robotics.ur5e.panel.camera_alignment import AlignmentWindow
        from vai_robotics.ur5e.panel.window import _panel_application

        self.app = _panel_application()
        image = self.picture(USUAL_POSE)
        window = AlignmentWindow(Demonstration(Path("task/eef"), 3, image, START))
        self.addCleanup(window.close)

        def show(reading):
            window.show_reading(reading)
            window._show_newest()

        correction = Correction.between(moved(USUAL_POSE, pan_right=-1.5), USUAL_POSE)
        show(Reading(image, None, correction))
        self.assertEqual([label.text() for label in window.rows[0]], ["→ 오른쪽으로 돌리기", "1.5°"])
        self.assertEqual(window.rows[1][0].text(), "맞음")
        good = Correction.between(USUAL_POSE, USUAL_POSE)
        show(Reading(image, None, good))
        self.assertEqual(window.state.text(), "시연과 같습니다")
        show(Reading(image, None, good, off_start_deg=30.))
        self.assertEqual(window.state.text(), "거의 맞습니다")
        self.assertFalse(window.home.isEnabled())
        folder = self.enterContext(TemporaryDirectory())
        requests, cameras = WindowRequests.for_return(folder), WindowRequests.for_cameras(folder)
        window._source = Mock(return_requests=requests, camera_requests=cameras)
        cameras.publish(connected=False, busy=False, message="앞 카메라가 USB에 잡히지 않습니다.")
        window._check()
        self.assertIn("USB", window.note.text())
        self.assertFalse(window.reconnect.isHidden())
        window.reconnect.click()
        self.assertEqual(cameras.take(), "reconnect")
        cameras.publish(connected=True, busy=False, message="")
        window._check()
        self.assertTrue(window.reconnect.isHidden())
        for dry_run, phase, caption, action in ((True, "idle", "시작 자세로 이동", None),
                                                (False, "idle", "시작 자세로 이동", "home"),
                                                (False, "returning", "이동 중지", "cancel_home")):
            requests.publish(dry_run=dry_run, phase=phase, message="")
            window._check()
            self.assertEqual((window.home.text(), window.home.isEnabled()), (caption, action is not None))
            window.home.click()
            self.assertEqual(requests.take(), action)
        window.show_page("http://127.0.0.1:8090")
        code = window.code.pixmap().toImage()
        self.assertGreater(code.width(), 100)
        show(Reading(image, None, None))
        self.assertEqual((window.state.text(), window.rows[0][0].text()), ("잴 수 없음", "–"))


class PageTest(unittest.TestCase):
    def test_phone_sees_the_newest_reading_and_nothing_else(self):
        import cv2
        from vai_robotics.ur5e.camera_alignment_page import AlignmentPage
        from vai_robotics.ur5e.camera_alignment_view import Reading

        def get(path):
            with urlopen(page.url + path, timeout=5) as answer:
                return answer.read()

        image = np.full((HEIGHT, WIDTH, 3), (200, 30, 30), np.uint8)
        demonstration = Demonstration(Path("task/eef"), 3, np.full_like(image, 100), START)
        with AlignmentPage(demonstration, "127.0.0.1", 0) as page:
            self.assertIn("앞 카메라", get("/").decode())
            with self.assertRaises(HTTPError) as missing:
                get("/image")
            missing.exception.close()
            reading = Reading(image, None, Correction.between(moved(USUAL_POSE, pan_right=-1.5), USUAL_POSE))
            page.show_reading(reading)
            state = json.loads(get("/state"))
            self.assertEqual(state["rows"][0], ["좌우 방향", "→ 오른쪽으로 돌리기", "1.5°", False])
            for query, red in (("", 200), ("?compare", 150)):
                shown = cv2.imdecode(np.frombuffer(get("/image" + query), np.uint8), cv2.IMREAD_COLOR)
                self.assertAlmostEqual(int(shown[0, 0, 2]), red, delta=4)
            reading.at -= 5
            self.assertEqual(json.loads(get("/state"))["tone"], "error")
            page.show_error("끊김")
            self.assertEqual(json.loads(get("/state"))["note"], "끊김")
            with self.assertRaises(HTTPError) as missing:
                get("/../camera_alignment.py")
            self.assertEqual(missing.exception.code, 404)
            missing.exception.close()


class SharedFrontImageTest(unittest.TestCase):
    def test_follows_the_recording_window_when_it_is_opened_again(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        source = SharedFrontImage(root)
        self.assertIsNone(source.read())
        for name, value in (("ur5e-images-a", 1), ("ur5e-images-b", 2)):
            (root / name).mkdir()
            shared = SharedImage(root / name / "front", (HEIGHT, WIDTH, 3), create=True)
            shared.write(np.full((HEIGHT, WIDTH, 3), value, np.uint8))
            self.assertEqual(source.read()[0, 0, 0], value)
            self.assertIsNone(source.read())
            shared._header[0]["stamp"] -= 5  # The window was closed.


if __name__ == "__main__":
    unittest.main()
