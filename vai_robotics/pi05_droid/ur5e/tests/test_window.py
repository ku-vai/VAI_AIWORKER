"""Check task editing and the pipe protocol without opening a window."""

import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import glfw
import numpy as np

from vai_robotics.pi05_droid.ur5e import window as window_module
from vai_robotics.pi05_droid.ur5e.panel import draw_task_bar
from vai_robotics.pi05_droid.ur5e.window import open_window
from vai_robotics.pi05_droid.ur5e.window_app import TaskLine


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
from vai_robotics.pi05_droid.ur5e.window_app import App

glfw.init_hint(glfw.PLATFORM, glfw.PLATFORM_NULL)
assert glfw.init()
glfw.window_hint(glfw.CONTEXT_CREATION_API, glfw.OSMESA_CONTEXT_API)
window = App("reach", interactive=True, model_name="toy-alpha1")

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
window.context.free()
glfw.destroy_window(window.handle)

# A given run is shown once and then repeated with the images that belong to each step.
window = App("reach", interactive=False, model_name="toy-alpha1")
assert not window.start_replay(), "nothing to replay yet"
window.receive({"event": "start"})
start = window.data.qpos.tolist()
colours = (250, 0, 250), (0, 250, 250)
for step in range(4):
    seen = observation(colours[step // 2]) if step % 2 == 0 else None
    window.receive({"event": "step", "qpos": [step / 10, *start[1:]], "observation": seen})
assert window.start_replay()
for step in (0, 1, 2, 3, 0):
    window.next_step = 0.
    window.update()
    assert window.data.qpos[0] == step / 10
    assert share(picture(), colours[step // 2]) > .05, "replay shows the images of another step"
assert button_colour(picture()) == [104, 228, 199], "PAUSE is not visible"
with patch.object(glfw, "get_cursor_pos", return_value=button_position()):
    window._on_button(None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
window.next_step = 0.
window.update()
assert window.paused and window.data.qpos[0] == 0, "PAUSE does not stop the replay"
window._on_key(None, glfw.KEY_P, 0, glfw.PRESS, 0)
window.update()
assert window.data.qpos[0] == .1, "P does not resume the replay"
window.close()
"""


# Draws the window of a real run the same way and clicks its buttons.
_RENDER_REAL = _RENDER[:_RENDER.index("def observation")].replace("window_app import App", "real_window_app import RealApp as App") + """
import contextlib, json

def frame(name, colour):
    data = io.BytesIO()
    Image.new("RGB", (640, 480), colour).save(data, format="PNG")
    return name, base64.b64encode(data.getvalue()).decode()

def live(phase, images=True, error="", video=False, locked=False, now=0., actions=0):
    window.receive(dict(status=dict(phase=phase, qpos=window.data.qpos.tolist(), xyz_mm=[1., 2., 3.], width_mm=None, video=video,
                                    gripper_locked=locked, filtered=dict(
                                        actions=actions, height=dict(unit="mm", count=3, largest=12., now=now))),
                        images=dict([frame("front", (250, 0, 250)), frame("wrist", (0, 250, 250))]) if images else None,
                        note="", camera_error=error, observation=None))
    return picture()

def click(part):
    x0, y0, x1, y1 = window._bar_parts[part]
    position = window._bar_origin[0] + (x0 + x1) / 2, window._bar_origin[1] + (y0 + y1) / 2
    said = io.StringIO()
    with patch.object(glfw, "get_cursor_pos", return_value=position), contextlib.redirect_stdout(said):
        window._on_button(None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
    return [json.loads(line) for line in said.getvalue().splitlines()]

def share(pixels, colour):
    return (np.abs(pixels.astype(int) - colour).max(-1) < 3).mean()

pixels = live("loading")
with patch.object(window, "_draw_sign"):
    without = picture()
changed = np.argwhere((pixels != without).any(-1))
assert len(changed) > 200, "the model's name is not visible"
assert changed[:, 0].max() < window._bar_origin[1], "the model's name covers the task bar"
assert button_colour(pixels) == [217, 88, 79], "STOP is not visible"
assert min(share(pixels, (250, 0, 250)), share(pixels, (0, 250, 250))) > .1, "cameras are not visible"
assert "button1" not in window._bar_parts or not click("button1"), "START works without a model"
live("idle")
assert click("button1") == [{"run": "reach"}] and click("button2") == [{"reset": True}]
assert click("button3") == [{"gripper": True}]
assert not click("button4"), "VIDEO works without a recording"
live("idle", video=True)
assert click("button4") == [{"video": True}]
said = io.StringIO()
with contextlib.redirect_stdout(said):
    window._on_key(None, glfw.KEY_ENTER, 0, glfw.PRESS, 0)
assert not said.getvalue(), "Enter starts the robot"
for phase in ("idle", "executing"):
    live(phase)
    assert click("button") == [{"stop": True}]
assert not any(click(f"button{i}") for i in range(1, 5)), "a button other than STOP works during a run"
window.phone = "http://192.0.2.104:8090/#aB3-aB3_aB3x"
import cv2
pixels = live("idle")
height, width = pixels.shape[:2]
corner = pixels[height // 2:height * 4 // 5, width * 3 // 4:width * 6 // 7].repeat(4, 0).repeat(4, 1)
assert cv2.QRCodeDetector().detectAndDecode(corner)[0] == window.phone, "the QR code cannot be read"
window.phone = ""
alarm = share(live("idle", locked=True), (217, 88, 79)) - share(live("idle"), (217, 88, 79))
assert alarm > .005, "a locked gripper is not visible"
counted = live("idle", actions=8)
assert (counted != live("idle")).any(-1).sum() > 500, "the filtered actions are not visible"
assert share(live("executing", actions=8, now=12.), (255, 184, 77)) > share(counted, (255, 184, 77)), "a limit at work is not highlighted"
pixels = live("idle", images=False, error="stale frame")
assert share(pixels, (250, 0, 250)) == share(pixels, (0, 250, 250)) == 0, "an old camera image is still visible"
window.close()
"""


def _pipe(*args):
    return subprocess.Popen([sys.executable, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=0)


class WindowTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MUJOCO_GL") == "osmesa", "Set MUJOCO_GL=osmesa for software rendering.")
    def test_task_bar_and_policy_images_are_visible(self):
        for script in (_RENDER, _RENDER_REAL):
            result = subprocess.run([sys.executable, "-c", script], env={**os.environ, "MUJOCO_GL": "glfw"},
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
                image, field, (button,) = draw_task_bar(TaskLine(text), "Finished.", ("RUN AGAIN",), 900, scale)
                self.assertEqual(image.shape, (round(116 * scale), 900, 3))
                self.assertLess(field[2], button[0])
                self.assertLessEqual(button[2], 900)

    def test_requests_interrupt_a_run_and_closing_ends_the_session(self):
        script = {"ready": [{"run": "reach"}], "step": [{"stop": True}, {"run": "grasp"}], "end": []}
        with patch.object(window_module, "_spawn", side_effect=lambda options, module: _pipe("-c", _PEER, json.dumps(script))):
            with open_window("reach", interactive=True, model_name="toy") as window:
                tasks = window.tasks()
                self.assertEqual(next(tasks), "reach")
                while window.show(np.zeros(19)):
                    pass
                window.finish("Stopped.")
                self.assertEqual(next(tasks), "grasp")
                window.finish("Finished.")
                self.assertEqual(list(tasks), [])
                window.show(np.zeros(19))  # Writing to the closed window is harmless.

    def test_window_outlives_a_finished_run_but_not_a_failed_one(self):
        peer = "import sys; print('ready', flush=True); sys.stdin.read(); sys.exit(7)"
        with patch.object(window_module, "_spawn", side_effect=lambda options, module: _pipe("-c", peer)) as spawn:
            with open_window("reach", interactive=False, model_name="toy") as window:
                process = window._process
                self.assertTrue(window.show(np.zeros(19)))
            self.assertEqual(process.wait(timeout=5), 7)  # It ended by itself, at the end of the stream.
            with self.assertRaisesRegex(ValueError, "policy"), open_window("reach", interactive=False, model_name="toy") as window:
                process = window._process
                raise ValueError("policy")
            self.assertLess(process.returncode, 0)
            self.assertEqual(spawn.call_count, 2)

    def test_missing_display_is_reported(self):
        environment = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
        module = "vai_robotics.pi05_droid.ur5e.window_app"
        with patch.dict(os.environ, environment, clear=True), self.assertRaisesRegex(RuntimeError, "MuJoCo window"), \
                patch.object(window_module, "_spawn", side_effect=lambda options, module: _pipe("-m", module, options)), \
                open_window("reach", interactive=True, model_name="toy"):
            pass


if __name__ == "__main__":
    unittest.main()
