"""Check task editing and the pipe protocol without opening a window."""

import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import glfw
import numpy as np

from vai_robotics.pi05_droid.ur5e import task_window
from vai_robotics.pi05_droid.ur5e.task_window import TaskLine, draw_task_bar, open_task_window


# Stands in for the window process: replies to each received event with scripted requests.
_PEER = """
import json, sys
script = json.loads(sys.argv[1])
print("ready", flush=True)
for line in sys.stdin:
    event = json.loads(line)["event"]
    for request in script.pop(event, []):
        print(json.dumps(request), flush=True)
    if event == "end" and "end" not in script and not script:
        break
"""


# Draws the real window on GLFW's off-screen platform and measures what a user would see.
_RENDER = """
import base64, io
from unittest.mock import patch
import glfw, mujoco, numpy as np
from PIL import Image
from vai_robotics.pi05_droid.ur5e.task_window import _Window

glfw.init_hint(glfw.PLATFORM, glfw.PLATFORM_NULL)
assert glfw.init()
glfw.window_hint(glfw.CONTEXT_CREATION_API, glfw.OSMESA_CONTEXT_API)
window = _Window("reach")

def picture():
    with patch.object(glfw, "swap_buffers"):
        window.render()
    width, height = glfw.get_framebuffer_size(window.handle)
    pixels = np.empty((height, width, 3), np.uint8)
    mujoco.mjr_readPixels(pixels, None, mujoco.MjrRect(0, 0, width, height), window.context)
    return pixels[::-1]

def button_position():
    x0, y0, x1, y1 = window._bar_parts["button"]
    return window._bar_origin[0] + x0 + 8, window._bar_origin[1] + (y0 + y1) // 2

def button_colour(pixels):
    x, y = button_position()
    return pixels[y, x].tolist()

def observation(colour):
    png = io.BytesIO()
    Image.new("RGB", (448, 224), colour).save(png, format="PNG")
    return dict(index=1, total=2, horizon=8, prompt="reach", joints=[0.] * 7, closure=0.,
                images=base64.b64encode(png.getvalue()).decode())

def share(pixels, colour):
    return (np.abs(pixels.astype(int) - colour).max(-1) < 3).mean()

window.receive({"event": "ready"})
assert button_colour(picture()) == [104, 228, 199], "RUN is not visible"
window.submit()
window.receive({"event": "start"})
window.receive({"event": "step", "qpos": window.data.qpos.tolist(), "observation": observation((250, 0, 250))})
pixels = picture()
assert button_colour(pixels) == [217, 88, 79], "STOP is not visible"
assert share(pixels, (250, 0, 250)) > .05, "policy images are not visible"
# A new run must replace the images of the previous one.
window.receive({"event": "start"})
assert share(picture(), (250, 0, 250)) == 0
window.receive({"event": "step", "qpos": window.data.qpos.tolist(), "observation": observation((0, 250, 250))})
pixels = picture()
assert share(pixels, (0, 250, 250)) > .05 and share(pixels, (250, 0, 250)) == 0, "stale policy images"
# The button follows a window that only changes height, although the bar itself is not redrawn.
width, height = glfw.get_window_size(window.handle)
glfw.set_window_size(window.handle, width, height - 60)
assert button_colour(picture()) == [217, 88, 79]
with patch.object(glfw, "get_cursor_pos", return_value=button_position()):
    window._on_button(None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
assert window.state == "idle", "clicking STOP does nothing after resizing"
window.receive({"event": "step", "qpos": [9.] * 19, "observation": None})
assert window.state == "idle" and window.data.qpos[0] < 9, "a stopped run still moves the robot"
window.close()
"""


class TaskWindowTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MUJOCO_GL") == "osmesa", "Set MUJOCO_GL=osmesa for software rendering.")
    def test_task_bar_and_policy_images_are_visible(self):
        result = subprocess.run([sys.executable, "-c", _RENDER], env={**os.environ, "MUJOCO_GL": "glfw"},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_editing(self):
        line = TaskLine("Pick up the block.")
        line.insert("p")  # The suggested task is selected, so typing replaces it.
        self.assertEqual(line.text, "p")
        line.insert("ush it\n")
        self.assertEqual(line.text, "push it")
        for key in (glfw.KEY_HOME, glfw.KEY_DELETE):
            line.press(key)
        line.insert("P")
        line.press(glfw.KEY_END)
        line.press(glfw.KEY_BACKSPACE)
        line.press(glfw.KEY_LEFT)
        line.insert("n")
        self.assertEqual(line.text, "Push ni")
        line.select_all()
        line.press(glfw.KEY_LEFT_SHIFT)
        self.assertTrue(line.selected)
        line.press(glfw.KEY_BACKSPACE)
        self.assertEqual((line.text, line.cursor, line.selected), ("", 0, False))
        line.press(glfw.KEY_BACKSPACE)
        line.insert("x" * 500)
        self.assertEqual(len(line.text), TaskLine.LIMIT)

    def test_bar_shows_long_and_korean_tasks(self):
        for text in ("", "Pick up the red block.", "x" * TaskLine.LIMIT, "빨간 블록을 집어"):
            for scale in (.65, 1.5):
                image, field, button = draw_task_bar(TaskLine(text), "Finished.", "RUN AGAIN", 900, scale)
                self.assertEqual(image.shape, (round(116 * scale), 900, 3))
                self.assertLess(field[2], button[0])
                self.assertLessEqual(button[2], 900)

    def test_requests_interrupt_a_run_and_closing_ends_the_session(self):
        script = {"ready": [{"run": "reach"}], "step": [{"stop": True}, {"run": "grasp"}], "end": []}
        with patch.object(task_window, "spawn_window", side_effect=lambda module, task: subprocess.Popen(
                [sys.executable, "-c", _PEER, json.dumps(script)], text=True,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE)):
            with open_task_window("reach") as window:
                tasks = window.tasks()
                self.assertEqual(next(tasks), "reach")
                while window.show(np.zeros(19)):
                    pass
                window.finish("Stopped.")
                self.assertEqual(next(tasks), "grasp")
                window.finish("Finished.")
                self.assertEqual(list(tasks), [])
                window.show(np.zeros(19))  # Writing to the closed window is harmless.

    def test_missing_display_is_reported(self):
        environment = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
        with patch.dict(os.environ, environment, clear=True), self.assertRaisesRegex(RuntimeError, "task window"):
            with patch.object(task_window, "spawn_window", side_effect=lambda module, task: subprocess.Popen(
                    [sys.executable, "-m", module, task], text=True, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)), open_task_window("reach"):
                pass


if __name__ == "__main__":
    unittest.main()
