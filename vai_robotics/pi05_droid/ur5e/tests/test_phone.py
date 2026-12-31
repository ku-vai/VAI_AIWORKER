"""Check the page that shows a run on a phone."""

from io import BytesIO
import json
import time
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from PIL import Image

from vai_robotics.pi05_droid.ur5e.phone import RunPage, SharedWindow


STATUS = dict(phase="executing", xyz_mm=[-490.2, 10., 80.], width_mm=60.4, gripper_locked=False,
              filtered=dict(actions=16, height=dict(count=3), wall=dict(count=0)))
PANEL = dict(prompt="Put it in the pot.", index=2, total=100)


class PhoneTest(unittest.TestCase):
    def setUp(self):
        self.page = self.enterContext(RunPage("model-a", "127.0.0.1", 0, "first task"))
        self.window = Mock()
        self.window.poll.return_value = []
        self.shared = SharedWindow(self.window, self.page)
        self.images = {name: np.full((48, 64, 3), value, np.uint8) for name, value in (("front", 200), ("wrist", 50))}

    def get(self, path):
        with urlopen(self.page.url + path, timeout=5) as answer:
            return answer.read()

    def state(self):
        return json.loads(self.get("/state"))

    def assert_refused(self, code, path, **request):
        with self.assertRaises(HTTPError) as error:
            urlopen(self.page.url + path, timeout=5, **request)
        self.assertEqual(error.exception.code, code)
        error.exception.close()

    def test_shows_what_the_window_shows(self):
        self.assertIn("정책 실행", self.get("/").decode())
        self.assertEqual((self.state()["tone"], self.state()["model"]), ("wait", "model-a"))
        self.assert_refused(503, "/image/front")
        self.shared.live(STATUS, self.images, note="hello", camera_error="", observation=PANEL)
        self.shared.live(STATUS, self.images, note="hello", camera_error="", observation=None)
        self.assertEqual(self.window.live.call_count, 2)
        state = self.state()
        self.assertEqual((state["state"], state["task"], state["note"]), ("실행 중", "Put it in the pot.", "hello"))
        self.assertEqual(dict(state["rows"]), {"추론": "2 / 100", "TCP (mm)": "-490, 10, 80", "그리퍼": "60 mm",
                                               "제한에 걸린 액션": "height 3"})
        for name, value in (("front", 200), ("wrist", 50)):
            shown = np.asarray(Image.open(BytesIO(self.get(f"/image/{name}"))))
            self.assertAlmostEqual(int(shown[0, 0, 0]), value, delta=3)

    def test_missing_images_and_a_silent_program_are_not_shown_as_live(self):
        self.shared.live(dict(STATUS, phase="idle", gripper_locked=True, width_mm=None), None, note="Stopped.",
                         camera_error="No camera.", observation=None)
        state = self.state()
        self.assertEqual((state["state"], state["note"], state["locked"]), ("멈춤", "Stopped. No camera.", True))
        self.assert_refused(503, "/image/front")
        self.shared.live(STATUS, self.images, note="", camera_error="", observation=None)
        at, *rest = self.page._live
        self.page._live = at - 2, *rest
        self.assertEqual(self.state()["tone"], "error")
        self.assert_refused(503, "/image/front")

    def send(self, command, *, key=None, phone="a", **content):
        """Return the HTTP status."""
        key = self.page.control_url.partition("#")[2] if key is None else key
        data = json.dumps(dict(key=key, phone=phone, command=command, **content)).encode()
        try:
            with urlopen(self.page.url + "/command", data=data, timeout=5) as answer:
                return answer.status
        except HTTPError as error:
            error.close()
            return error.code

    def live(self, phase):
        self.shared.live(dict(STATUS, phase=phase), self.images, note="", camera_error="", observation=None)

    def test_commands_need_the_key_and_an_idle_robot(self):
        self.assertEqual(self.send("reset"), 409)  # The state is still unknown.
        self.live("idle")
        self.assertTrue(self.state()["idle"])
        for key in ("", "wrong", "é"):
            for command in ("run", "reset", "gripper", "stop"):
                self.assertEqual(self.send(command, key=key, task="reach"), 403)
        self.assertEqual([self.send("run", task=" "), self.send("run", task="a" * 301), self.send("video")], [400] * 3)
        self.assertEqual(self.shared.poll(), [])
        self.assertEqual(self.send("run", task=" Put it\nin the pot. "), 200)
        self.assertEqual(self.send("reset"), 409)  # The first command has not been handled.
        self.assertEqual(self.shared.poll(), [{"run": "Put it in the pot."}])
        self.live("executing")
        self.assertEqual([self.send(name, task="b") for name in ("run", "reset", "gripper")], [409] * 3)
        self.assertEqual(self.send("stop"), 200)
        self.assertEqual(self.shared.poll(), [{"stop": True}])
        self.live("idle")
        for name in ("reset", "gripper"):
            self.assertEqual(self.send(name), 200)
            self.assertEqual(self.shared.poll(), [{name: True}])

    def test_a_motion_stops_when_the_phone_that_started_it_goes_silent(self):
        def silent():
            self.page._heard -= 3.
            return self.shared.poll()

        self.live("idle")
        self.assertEqual(self.send("run", task="reach"), 200)
        self.shared.poll()
        self.live("executing")
        self.page._heard -= 1.9
        self.get("/state?phone=a")
        self.assertLess(time.monotonic() - self.page._heard, 1.)
        self.page._heard -= 3.
        self.get("/state?phone=b")  # Another phone that only watches does not keep the robot going.
        self.assertIn("stop", self.shared.poll()[0])
        self.assertEqual(silent(), [])
        self.live("idle")
        self.send("reset")
        self.shared.poll()
        self.window.poll.return_value = [{"run": "from the window"}]
        self.shared.poll()
        self.window.poll.return_value = []
        self.assertEqual(silent(), [])  # The window watches over its own runs.

    def test_serves_no_other_files(self):
        for path in ("/phone.py", "/../phone.py", "/image/front/x", "/stop"):
            self.assert_refused(404, path)
        self.assert_refused(400, "/", data=b"{}")
        self.assert_refused(400, "/command", data=b"[1]")
        self.window.live.assert_not_called()


if __name__ == "__main__":
    unittest.main()
