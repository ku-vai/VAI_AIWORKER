"""Type a task, run it and run it again in one MuJoCo window.

The native MuJoCo viewer has no text field and binds letters to display options,
so this mode draws its own window. The policy stays loaded in the parent process.
"""

from contextlib import contextmanager
import json
import os
from queue import Empty, Queue
import sys
from threading import Thread
import time

import glfw
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .. import DROID_HZ
from .viewer import _font, observation_panel, panel_size, set_default_view, spawn_window


class TaskWindow:
    """Policy side of the window. Simulation states go out, run and stop requests come back."""

    def __init__(self, process):
        self._process = process
        self._requests = Queue()
        Thread(target=self._receive, daemon=True).start()

    def _receive(self):
        for line in self._process.stdout:
            self._requests.put(json.loads(line))
        self._requests.put(None)  # The window is closed.

    def _send(self, event, **content):
        try:
            print(json.dumps(dict(content, event=event), allow_nan=False), file=self._process.stdin, flush=True)
        except BrokenPipeError:
            pass  # _receive reports the closed window.

    def tasks(self):
        """Yield every requested task until the window is closed."""
        self._send("ready")
        while (request := self._requests.get()) is not None:
            if "run" in request:
                self._send("start")
                yield request["run"]

    def show(self, qpos, *, observation=None):
        """Display one step. Return False once the user stops, restarts or closes the window."""
        self._send("step", qpos=qpos.tolist(), observation=observation)
        return self._requests.empty()

    def finish(self, note):
        self._send("end", note=note)


@contextmanager
def open_task_window(task):
    process = spawn_window(__name__, task)
    try:
        if process.stdout.readline().strip() != "ready":
            raise RuntimeError("Cannot open the task window. Check the desktop display or omit --interactive.")
        yield TaskWindow(process)
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait()
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass


class TaskLine:
    """Single-line editor. Selecting all lets the next character replace the previous task."""

    LIMIT = 200

    def __init__(self, text=""):
        self.text = text
        self.select_all()

    def select_all(self):
        self.cursor = len(self.text)
        self.selected = bool(self.text)

    def insert(self, added):
        if self.selected:
            self.text, self.cursor, self.selected = "", 0, False
        added = "".join(c for c in added if c.isprintable())[:self.LIMIT - len(self.text)]
        self.text = self.text[:self.cursor] + added + self.text[self.cursor:]
        self.cursor += len(added)

    def press(self, key):
        if self.selected and key in (glfw.KEY_BACKSPACE, glfw.KEY_DELETE):
            self.text, self.cursor = "", 0
        elif key == glfw.KEY_BACKSPACE and self.cursor:
            self.text = self.text[:self.cursor - 1] + self.text[self.cursor:]
            self.cursor -= 1
        elif key == glfw.KEY_DELETE:
            self.text = self.text[:self.cursor] + self.text[self.cursor + 1:]
        elif key == glfw.KEY_LEFT:
            self.cursor = max(0, self.cursor - 1)
        elif key == glfw.KEY_RIGHT:
            self.cursor = min(len(self.text), self.cursor + 1)
        elif key == glfw.KEY_HOME:
            self.cursor = 0
        elif key == glfw.KEY_END:
            self.cursor = len(self.text)
        elif key != glfw.KEY_BACKSPACE:
            return  # Not an editing key. Keep the selection.
        self.selected = False


def draw_task_bar(line, status, button, width, scale):
    """Return the RGB task bar with its text field and button rectangles, in pixels from its top left."""
    px = lambda value: round(value * scale)
    bar = Image.new("RGB", (width, px(116)), "#10202d")
    draw = ImageDraw.Draw(bar)
    draw.text((px(20), px(12)), status, fill="#a9bfd3", font=_font(px(20), not status.isascii()))

    top, bottom = px(48), px(100)
    push = (width - px(190), top, width - px(20), bottom)
    draw.rounded_rectangle(push, px(8), fill="#d9584f" if button == "STOP" else "#68e4c7")
    draw.text(((push[0] + push[2]) / 2, (top + bottom) / 2), button, anchor="mm", font=_font(px(21)),
              fill="#ffffff" if button == "STOP" else "#10202d")

    field = (px(20), top, push[0] - px(14), bottom)
    draw.rounded_rectangle(field, px(8), fill="#0a151e", outline="#68e4c7", width=max(1, px(2)))
    font = _font(px(24), not line.text.isascii())
    inner = Image.new("RGB", (field[2] - field[0] - px(28), bottom - top - px(12)), "#0a151e")
    text = ImageDraw.Draw(inner)
    middle, caret = inner.height / 2, font.getlength(line.text[:line.cursor])
    left = min(0, inner.width - px(4) - caret)  # Scroll long tasks to keep the caret visible.
    if line.selected:
        text.rectangle((left, 0, left + font.getlength(line.text), inner.height), fill="#28566a")
    if line.text:
        text.text((left, middle), line.text, anchor="lm", font=font, fill="#f1f7fb")
    else:
        text.text((px(8), middle), "Describe the task in English", anchor="lm", font=font, fill="#5d7387")
    text.rectangle((left + caret, 0, left + caret + max(1, px(2)), inner.height), fill="#68e4c7")
    bar.paste(inner, (field[0] + px(14), top + px(6)))
    return np.asarray(bar), field, push


def _request(**message):
    print(json.dumps(message), flush=True)


class _Window:
    """The 3D scene, the policy inputs on the right and the task bar at the bottom."""

    def __init__(self, task):
        from .scene import build_model

        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        glfw.window_hint(glfw.SAMPLES, 4)
        width, height = glfw.get_video_mode(glfw.get_primary_monitor()).size
        self.handle = glfw.create_window(width * 2 // 3, height * 2 // 3, "UR5e | pi05_droid", None, None)
        if not self.handle:
            raise SystemExit("Cannot create the task window.")
        glfw.set_window_size_limits(self.handle, 800, 500, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(self.handle)
        glfw.swap_interval(1)
        self.scene = mujoco.MjvScene(self.model, maxgeom=2000)
        self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.camera, self.options = mujoco.MjvCamera(), mujoco.MjvOption()
        set_default_view(self.camera)

        self.line = TaskLine(task)
        self.state = "loading"  # then idle, starting or running
        self.waiting = False    # a task was entered before the model was ready
        self.note = ""
        self.last_task = None
        self.next_step = 0.
        self._images = {}
        self._bar_origin, self._bar_parts = (0, 0), {}
        self._drag = None
        self._cursor = glfw.get_cursor_pos(self.handle)
        self._reset_scene()
        glfw.set_key_callback(self.handle, self._on_key)
        glfw.set_char_callback(self.handle, lambda _, code: self.line.insert(chr(code)))
        glfw.set_mouse_button_callback(self.handle, self._on_button)
        glfw.set_cursor_pos_callback(self.handle, self._on_move)
        glfw.set_scroll_callback(self.handle, lambda _, dx, dy: self._move_camera(mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -.05 * dy))

    def close(self):
        self.context.free()
        glfw.terminate()

    def _reset_scene(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_forward(self.model, self.data)
        self.observation = None

    @property
    def busy(self):
        return self.waiting or self.state in ("starting", "running")

    def submit(self):
        """Run the entered task from the start position, replacing a run in progress."""
        task = self.line.text.strip()
        if not task:
            self.note = "Enter a task first."
            return
        self.last_task = task
        if self.state == "loading":
            self.waiting = True
        else:
            self.state, self.next_step = "starting", 0.
        _request(run=task)

    def stop(self):
        if self.busy:
            if self.state != "loading":
                self.state = "idle"
            self.waiting, self.note, self.next_step = False, "Stopped.", 0.
            _request(stop=True)

    def receive(self, message):
        event = message["event"]
        if event == "ready":
            self.state, self.waiting = "starting" if self.waiting else "idle", False
        elif event == "start":
            self._reset_scene()
            self.state = "running"
        elif self.state != "running":
            return  # Discard buffered steps of a run that was stopped or replaced.
        elif event == "step":
            self.data.qpos[:] = message["qpos"]
            mujoco.mj_forward(self.model, self.data)
            self.observation = message["observation"] or self.observation
            self.next_step = max(self.next_step + 1 / DROID_HZ, time.monotonic())
        else:
            self.state, self.note = "idle", message["note"]

    def _on_key(self, _, key, scancode, action, mods):
        if action == glfw.RELEASE:
            return
        if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            if action == glfw.PRESS:
                self.submit()
        elif key == glfw.KEY_ESCAPE:
            self.stop()
        elif mods & glfw.MOD_CONTROL:
            if key == glfw.KEY_A:
                self.line.select_all()
            elif key == glfw.KEY_C:
                glfw.set_clipboard_string(self.handle, self.line.text)
            elif key == glfw.KEY_V:
                self.line.insert((glfw.get_clipboard_string(self.handle) or b"").decode("utf-8", "ignore"))
        else:
            self.line.press(key)

    def _on_button(self, _, button, action, mods):
        if action == glfw.RELEASE:
            self._drag = None
            return
        ratio = glfw.get_framebuffer_size(self.handle)[0] / glfw.get_window_size(self.handle)[0]
        x, y = (value * ratio - start for value, start in zip(glfw.get_cursor_pos(self.handle), self._bar_origin))
        part = next((name for name, (x0, y0, x1, y1) in self._bar_parts.items() if x0 <= x <= x1 and y0 <= y <= y1), None)
        if part is None:
            self._drag = button
        elif part == "field":
            self.line.select_all()
        elif part == "button":
            self.stop() if self.busy else self.submit()

    def _on_move(self, _, x, y):
        dx, dy = x - self._cursor[0], y - self._cursor[1]
        self._cursor = x, y
        if self._drag is not None:
            height = glfw.get_window_size(self.handle)[1]
            action = {glfw.MOUSE_BUTTON_LEFT: mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                      glfw.MOUSE_BUTTON_RIGHT: mujoco.mjtMouse.mjMOUSE_MOVE_V}.get(self._drag, mujoco.mjtMouse.mjMOUSE_ZOOM)
            self._move_camera(action, dx / height, dy / height)

    def _move_camera(self, action, dx, dy):
        mujoco.mjv_moveCamera(self.model, action, dx, dy, self.scene, self.camera)

    def _status(self):
        if self.state == "loading":
            return "Loading the model..." + (" Your task starts when it is ready." if self.waiting else "")
        if self.state == "starting":
            return "Starting..."
        if self.state == "running":
            progress = f"{self.observation['index']} / {self.observation['total']}" if self.observation else ""
            return f"Running  {progress}     Esc: stop     Enter: restart"
        return f"{self.note}     Enter: run from the start position".strip()

    def _draw(self, name, key, x, y, build):
        """Draw an RGB image at a top-left pixel position, rebuilding it only when its key changes."""
        if self._images.get(name, (None,))[0] != key:
            image = build()
            self._images[name] = key, image.shape[1], image.shape[0], np.flipud(image).ravel()
        _, width, height, pixels = self._images[name]
        area = mujoco.MjrRect(x, glfw.get_framebuffer_size(self.handle)[1] - y - height, width, height)
        # mjr_render leaves depth testing on, which hides pixels drawn next. A 2D rectangle turns it off.
        mujoco.mjr_rectangle(area, 0, 0, 0, 1)
        mujoco.mjr_drawPixels(pixels, None, area, self.context)

    def render(self):
        width, height = glfw.get_framebuffer_size(self.handle)
        if min(width, height) < 100:
            return  # minimized
        mujoco.mjv_updateScene(self.model, self.data, self.options, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.scene, self.context)

        panel_width, panel_height = panel_size(width, height)
        obs = self.observation
        if obs:
            self._draw("panel", (obs, width, height), width - panel_width - 12, (height - panel_height) // 2,
                       lambda: observation_panel(obs, width, height))
        scale = min(1.5, max(.65, height / 1440))
        button = "STOP" if self.busy else "RUN AGAIN" if self.line.text.strip() == self.last_task else "RUN"
        bar_width, bar_height, status = width - panel_width - 36, round(116 * scale), self._status()

        def build():
            image, field, push = draw_task_bar(self.line, status, button, bar_width, scale)
            self._bar_parts = dict(field=field, button=push, background=(0, 0, bar_width, bar_height))
            return image

        self._bar_origin = 12, height - bar_height - 12
        self._draw("bar", (self.line.text, self.line.cursor, self.line.selected, status, button, bar_width, scale),
                   *self._bar_origin, build)
        glfw.swap_buffers(self.handle)


def main(task=""):
    if not glfw.init() or not glfw.get_primary_monitor():
        raise SystemExit("The task window requires an active desktop display.")
    window = _Window(task)
    messages = Queue(maxsize=DROID_HZ)  # Keep the policy at most about a second ahead of the picture.
    pipe = os.dup(sys.stdin.fileno())

    def receive():
        # A daemon reader must not hold Python's sys.stdin lock at exit.
        with os.fdopen(pipe, encoding="utf-8") as stream:
            for line in stream:
                messages.put(json.loads(line))
        messages.put(None)

    Thread(target=receive, daemon=True).start()
    print("ready", flush=True)
    try:
        while not glfw.window_should_close(window.handle):
            glfw.wait_events_timeout(1 / 60)
            while time.monotonic() >= window.next_step:
                try:
                    message = messages.get_nowait()
                except Empty:
                    break
                if message is None:
                    return  # The policy process has ended.
                window.receive(message)
            window.render()
    finally:
        window.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
