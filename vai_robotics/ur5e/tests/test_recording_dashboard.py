import json
import os
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtWidgets import QApplication

from vai_robotics.ur5e.realsense import IMAGE_SHAPE
from vai_robotics.ur5e.recording_camera import LocalRecordingCameras
from vai_robotics.ur5e.shared_image import DEFAULT_VIEW, SharedImage, shared_images
from vai_robotics.ur5e.window_requests import WindowRequests
from vai_robotics.ur5e.teleop import _dashboard_images, _parse_args


SHAPES = {"front": IMAGE_SHAPE, "wrist": IMAGE_SHAPE, "scene": (60, 80, 3)}
RECORDING = dict(state="idle", frames=0, episodes=3, root="/tmp/demos", task="Put the toy in the pot.", message="",
                 can_start=True, can_home=True, can_select_pose=True, pose_source="configured",
                 return_joints_deg=[0.] * 6, return_phase="idle", return_message="")


class SharedImageTest(unittest.TestCase):
    def test_reader_gets_each_image_once_and_never_an_incomplete_one(self):
        with shared_images({"front": (4, 6, 3)}) as images:
            writer = images["front"]
            reader = SharedImage(writer.path, writer.shape)
            self.assertIsNone(reader.read())
            self.assertIsNone(reader.age)
            writer.write(np.full((4, 6, 3), 7, np.uint8))
            np.testing.assert_array_equal(reader.read(), 7)
            self.assertIsNone(reader.read())
            self.assertLess(reader.age, 1)
            writer.write(np.full((4, 6, 3), 8, np.uint8))
            writer._header[0]["sequence"] += 1  # Another write has begun.
            self.assertIsNone(reader.read())
            reader.view = 1., 2., 3.
            self.assertEqual(writer.view, (1., 2., 3.))
            path = writer.path
        self.assertFalse(path.exists())

    def test_recording_cameras_also_show_their_images(self):
        class Cameras:
            def reopen(self, *, reset=False):
                pass

            def close(self):
                pass

            def snapshot(self):
                time.sleep(.01)
                return {"front": np.full(IMAGE_SHAPE, 1, np.uint8), "wrist": np.full(IMAGE_SHAPE, 2, np.uint8)}

        names = {name: SHAPES[name] for name in ("front", "wrist")}
        with shared_images(names) as images, LocalRecordingCameras(Cameras(), images=images):
            deadline = time.monotonic() + 2
            while images["wrist"].age is None and time.monotonic() < deadline:
                time.sleep(.01)
            shown = {name: SharedImage(image.path, image.shape).read() for name, image in images.items()}
        for name, value in (("front", 1), ("wrist", 2)):
            if shown[name] is not None:  # None if the thread was writing at that moment.
                np.testing.assert_array_equal(shown[name], value)


class DashboardTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        from vai_robotics.ur5e.panel.dashboard import RecordingDashboard

        self.app = QApplication.instance() or QApplication([])
        self.addCleanup(self.app.setFont, self.app.font())
        self.images = self.enterContext(shared_images(SHAPES))
        self.panel = RecordingDashboard(
            images={name: (str(image.path), image.shape) for name, image in self.images.items()}, simulation=False,
            device_name="Quest 3 · right", dry_run=True, open_width_mm=110., robot_ip="192.0.2.1", quest_reverse_xy=True)
        self.addCleanup(self.panel.close)
        self.buttons = self.panel.recording.buttons

    def show(self, recording=None, **state):
        values = dict(dry_run=False, clutch="놓음", measured=([1, 2, 3], [0, 0, 0]), target=None,
                      gripper="RG2 110.0 mm", operator_state="ready", recording={**RECORDING, **(recording or {})})
        self.panel.refresh(**{**values, **state})
        self.app.processEvents()

    def test_recording_buttons_send_the_requests_of_the_settings_panel(self):
        self.show()
        self.assertEqual(self.panel.task_label.text(), RECORDING["task"])
        self.assertFalse(self.buttons["save"].isEnabled())
        self.buttons["start"].click()
        self.assertEqual(self.panel.take_operator_events(), {"record": "start"})
        self.assertFalse(self.buttons["start"].isEnabled())
        self.panel.recording_result(recording={**RECORDING, "state": "recording", "frames": 617})
        self.assertEqual(self.panel.recording.clock.text(), "0:12.3")
        self.assertTrue(self.panel.tiles["front"].recording)
        self.buttons["save"].click()
        self.assertEqual(self.panel.take_operator_events(), {"record": "save"})
        self.show(dict(return_phase="returning"))
        self.buttons["cancel_home"].click()

    def test_lost_camera_is_named_and_can_be_connected_again(self):
        requests = WindowRequests.for_cameras(self.images["front"].path.parent)
        self.panel._show_cameras()
        self.assertTrue(self.panel.camera_card.isHidden())
        requests.publish(connected=False, busy=False, message="앞 카메라가 USB에 잡히지 않습니다.")
        self.panel._show_cameras()
        self.assertFalse(self.panel.camera_card.isHidden())
        self.assertIn("앞 카메라", self.panel.camera_problem.text())
        self.panel.reconnect_button.click()
        self.assertEqual(requests.take(), "reconnect")
        requests.publish(connected=False, busy=True, message="재시작")
        self.panel._show_cameras()
        self.assertFalse(self.panel.reconnect_button.isEnabled())
        requests.publish(connected=True, busy=False, message="")
        self.panel._show_cameras()
        self.assertTrue(self.panel.camera_card.isHidden())

    def test_tasks_are_chosen_from_the_list_or_typed(self):
        tasks = [dict(task="Put the toy in the pot.", episodes=30), dict(task="Fold the towel.", episodes=2)]
        page, task = self.panel.task_page, self.panel.task_button
        self.show(dict(tasks=tasks))
        task.click()
        self.assertEqual(self.panel.pages.currentIndex(), 2)
        self.assertEqual([page.list.itemWidget(page.list.item(i)).text() for i in range(2)],
                         ["Put the toy in the pot.\n시연 30개", "Fold the towel.\n시연 2개"])
        self.assertFalse(page.add.isEnabled())
        page.list.itemClicked.emit(page.list.item(1))
        self.assertEqual(self.panel.take_operator_events(), {"task": "Fold the towel."})
        self.assertEqual(self.panel.pages.currentIndex(), 2)  # until the control loop confirms it
        self.show(dict(tasks=tasks, task="Fold the towel."))
        self.assertEqual((self.panel.pages.currentIndex(), self.panel.task_label.text()), (0, "Fold the towel."))
        task.click()
        page.text.setText("  Open the  drawer. ")
        page.add.click()
        self.assertEqual(self.panel.take_operator_events(), {"task": "Open the drawer."})
        self.show(dict(tasks=tasks, task_error="거의 같은 태스크가 이미 있습니다."))
        self.assertTrue(page.error.isVisible())
        self.show(dict(tasks=tasks, state="recording", frames=5))
        self.assertEqual(self.panel.pages.currentIndex(), 0)
        self.assertFalse(task.isEnabled())

    def test_real_run_needs_the_confirmation_of_the_control_loop(self):
        self.show(dry_run=True)
        self.panel.run_button.click()
        self.assertEqual(self.panel.take_operator_events(), {"mode": False})
        self.assertTrue(self.panel.dry_button.isChecked())
        self.panel.mode_result(dry_run=False)
        self.assertTrue(self.panel.run_button.isChecked())

    def test_errors_are_visible_on_the_recording_page(self):
        self.panel.pages.setCurrentIndex(1)
        self.panel._begin_switch("mode", False, "REAL RUN")
        self.panel.mode_result(dry_run=True, message="Robot is in protective stop.")
        self.assertEqual(self.panel.pages.currentIndex(), 0)
        self.assertTrue(self.panel.message_label.isVisible())
        self.show(dict(state="error", message="Camera front: stale frame"))
        self.assertEqual(self.panel.recording.note.text(), "Camera front: stale frame")

    def test_tiles_show_new_images_and_mark_old_ones(self):
        front = self.panel.tiles["front"]
        self.assertTrue(front.stale)
        self.images["front"].write(np.full(IMAGE_SHAPE, 200, np.uint8))
        front.update_image()
        self.assertFalse(front.stale)
        self.assertEqual(front.grab().toImage().pixelColor(front.rect().center()).red(), 200)
        self.images["front"]._header[0]["stamp"] -= 1
        front.update_image()
        self.assertTrue(front.stale)

    def test_tiles_keep_their_shape_and_do_not_overlap(self):
        self.show()
        for width, height in ((1500, 700), (1000, 900), (2400, 800)):
            self.panel.window.resize(width, height)
            self.app.processEvents()
            for tile in reversed(self.panel.stage.tiles):
                self.panel.stage.enlarge(tile)
                shapes = [t.geometry() for t in self.panel.stage.tiles]
                for i, shape in enumerate(shapes):
                    self.assertAlmostEqual(shape.width() / shape.height(), 4 / 3, delta=.02)
                    self.assertTrue(self.panel.stage.rect().adjusted(-1, -1, 1, 1).contains(shape))
                    self.assertFalse(any(shape.intersects(other) for other in shapes[i + 1:]))

    def test_dragging_turns_the_robot_view(self):
        scene = self.panel.tiles["scene"]
        self.assertEqual(self.images["scene"].view, DEFAULT_VIEW)
        for kind, handler, x in ((QEvent.MouseButtonPress, scene.mousePressEvent, 10),
                                 (QEvent.MouseMove, scene.mouseMoveEvent, 60)):
            handler(QMouseEvent(kind, QPointF(QPoint(x, 10)), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        self.assertAlmostEqual(self.images["scene"].view[0], DEFAULT_VIEW[0] - 20)


class DashboardChoiceTest(unittest.TestCase):
    def test_only_quest_recordings_for_the_policy_use_it(self):
        common = ["--backend", "real", "--robot-ip", "192.0.2.1", "--gripper-ip", "192.0.2.2"]
        policy = ["--for-pi05", "--record-task", "Pick up the toy"]
        quest = ["--input", "quest", "--quest-host", "192.0.2.3"]
        for options, expected in ((quest + policy, True), (quest, False), (["--input", "spacemouse"] + policy, False)):
            with self.subTest(options=options), patch.dict(os.environ, DISPLAY=":0"):
                from contextlib import ExitStack

                with ExitStack() as stack:
                    images = _dashboard_images(_parse_args(common + options), stack)
                    self.assertEqual(images is not None, expected)


class SceneViewTest(unittest.TestCase):
    def test_viewer_process_draws_the_measured_robot_without_a_window(self):
        code = """
import json, sys, time
import numpy as np
from scipy.spatial.transform import Rotation
from vai_robotics.ur5e.real_viewer import RealViewer
from vai_robotics.ur5e.shared_image import DEFAULT_VIEW, shared_images

pictures = []
with shared_images({"scene": (120, 160, 3)}) as images:
    scene = images["scene"]
    scene.view = DEFAULT_VIEW
    with RealViewer(image=scene) as viewer:
        for q in ([0, -1.5, 1.7, -1.8, -1.5, 0], [1, -1.5, 1.7, -1.8, -1.5, 0]):
            end, picture = time.monotonic() + 15, None
            changed = time.monotonic() + (0 if not pictures else .5)
            while time.monotonic() < end and (picture is None or time.monotonic() < changed):
                viewer.update(q=q, measured_tcp=(np.array([-.4, -.1, .3]), Rotation.identity()), dry_run=False,
                              target=None, gripper_width_mm=110.)
                new = scene.read()
                picture = new if new is not None else picture
                time.sleep(.02)
            pictures.append(picture)
        alive = viewer.is_running()
print(json.dumps([alive, float(pictures[0].std()), float(np.abs(pictures[0].astype(int) - pictures[1]).max())]))
"""
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                                env={**os.environ, "MUJOCO_GL": "osmesa"})
        self.assertEqual(result.returncode, 0, result.stderr)
        alive, contrast, change = json.loads(result.stdout.splitlines()[-1])
        self.assertTrue(alive)
        self.assertGreater(contrast, 5)
        self.assertGreater(change, 30)


if __name__ == "__main__":
    unittest.main()
