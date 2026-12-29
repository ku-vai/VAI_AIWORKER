"""The MuJoCo window: the 3D scene, the policy inputs on the right and the task bar at the bottom.

window.py starts this module. The native MuJoCo viewer has no text field and binds letters
to display options, so the window is drawn here.
"""

import json
import os
from queue import Empty, Queue
import sys
from threading import Thread
import time

import glfw
import mujoco
import numpy as np

from .. import DROID_HZ
from .panel import BAR_HEIGHT, draw_observation, draw_sign, draw_task_bar, panel_size
from .scene import build_model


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


def request(**message):
    print(json.dumps(message), flush=True)


class App:
    """Run entered tasks repeatedly, or show one given run and replay it."""

    objects = True  # show the table and block of the simulation

    def __init__(self, task, *, interactive, model_name):
        self.interactive = interactive
        self.model_name = model_name  # of the policy
        self.model = build_model(objects=self.objects)
        self.data = mujoco.MjData(self.model)
        glfw.window_hint(glfw.SAMPLES, 4)
        width, height = glfw.get_video_mode(glfw.get_primary_monitor()).size
        self.handle = glfw.create_window(width * 2 // 3, height * 2 // 3, f"UR5e | {model_name}", None, None)
        if not self.handle:
            raise SystemExit("Cannot create the MuJoCo window.")
        glfw.set_window_size_limits(self.handle, 800, 500, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(self.handle)
        glfw.swap_interval(1)
        self.scene = mujoco.MjvScene(self.model, maxgeom=2000)
        self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.camera, self.options = mujoco.MjvCamera(), mujoco.MjvOption()
        self.camera.lookat[:] = [-.08, .32, .32]
        self.camera.azimuth, self.camera.elevation, self.camera.distance = -130., -23., 1.45

        self.line = TaskLine(task)
        self.state = "loading"  # then idle, starting and running, or running and replay
        self.waiting = False    # a task was entered before the model was ready
        self.note = ""
        self.last_task = None
        self.next_step = 0.
        self.frames = []        # (qpos, observation) of the given run
        self.frame = 0
        self.paused = False
        self._images = {}
        self._bar_origin, self._bar_parts = (0, 0), {}
        self._drag = None
        self._cursor = glfw.get_cursor_pos(self.handle)
        self._reset_scene()
        glfw.set_key_callback(self.handle, self._on_key)
        if interactive:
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
        request(run=task)

    def stop(self):
        if self.busy:
            if self.state != "loading":
                self.state = "idle"
            self.waiting, self.note, self.next_step = False, "Stopped.", 0.
            request(stop=True)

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
            self._show(message["qpos"], message["observation"] or self.observation)
            if not self.interactive:
                self.frames.append((message["qpos"], self.observation))
        else:
            self.state, self.note = "idle", message["note"]

    def _show(self, qpos, observation):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        self.observation = observation
        self.next_step = max(self.next_step + 1 / DROID_HZ, time.monotonic())

    def start_replay(self):
        """Repeat the finished run. Return False if there is nothing to show."""
        if self.frames:
            self.state = "replay"
        return bool(self.frames)

    def update(self):
        """Advance whatever moves without a message."""
        if self.state == "replay" and not self.paused and time.monotonic() >= self.next_step:
            self._show(*self.frames[self.frame])
            self.frame = (self.frame + 1) % len(self.frames)

    def _on_key(self, _, key, scancode, action, mods):
        if action == glfw.RELEASE:
            return
        if not self.interactive:
            if key == glfw.KEY_P and action == glfw.PRESS:
                self.paused = not self.paused
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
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
        elif not self.interactive:
            if part == "button" and self.state == "replay":
                self.paused = not self.paused
        elif part == "field":
            self.line.select_all()
        elif part == "button":
            self._press_button()
        else:
            self._press_other(part)

    def _press_other(self, part):
        """React to buttons that only some windows have."""

    def _press_button(self):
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
            if not self.interactive:
                return f"LIVE  {progress}     {len(self.frames) / DROID_HZ:.1f} s"
            return f"Running  {progress}     Esc: stop     Enter: restart"
        if self.state == "replay":
            step = self.frame or len(self.frames)
            return f"{'PAUSED' if self.paused else 'REPLAY'}     {step / DROID_HZ:.1f} s     P: pause or resume"
        return f"{self.note}     Enter: run from the start position".strip()

    def _buttons(self):
        if not self.interactive:
            return "" if self.state != "replay" else "PLAY" if self.paused else "PAUSE",
        return "STOP" if self.busy else "RUN AGAIN" if self.line.text.strip() == self.last_task else "RUN",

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

    def _draw_scene(self, width, height):
        self._draw_model(mujoco.MjrRect(0, 0, width, height))
        self._draw_sign("MODEL", self.model_name, 12, 12, height)

    def _draw_sign(self, title, text, x, y, height, **style):
        scale = min(1.5, max(.65, height / 1440))
        self._draw(title, (text, scale), x, y, lambda: draw_sign(title, text, scale, **style))

    def _draw_model(self, area):
        mujoco.mjv_updateScene(self.model, self.data, self.options, None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(area, self.scene, self.context)

    def render(self):
        width, height = glfw.get_framebuffer_size(self.handle)
        if min(width, height) < 100:
            return  # minimized
        self._draw_scene(width, height)
        panel_width, panel_height = panel_size(width, height)
        obs = self.observation
        if obs:
            self._draw("panel", (obs, width, height), width - panel_width - 12, (height - panel_height) // 2,
                       lambda: draw_observation(obs, width, height))
        scale = min(1.5, max(.65, height / 1440))
        bar_width, bar_height = width - panel_width - 36, round(BAR_HEIGHT * scale)
        status, buttons = self._status(), self._buttons()

        def build():
            image, field, places = draw_task_bar(self.line, status, buttons, bar_width, scale,
                                                 editable=self.interactive)
            # Later buttons are looked up as button1, button2 and so on.
            names = ["button", *(f"button{i}" for i in range(1, len(places)))]
            self._bar_parts = dict(zip(names, places), field=field, background=(0, 0, bar_width, bar_height))
            return image

        self._bar_origin = 12, height - bar_height - 12
        self._draw("bar", (self.line.text, self.line.cursor, self.line.selected, status, buttons, bar_width, scale),
                   *self._bar_origin, build)
        glfw.swap_buffers(self.handle)


def main(options, make_app=App):
    if not glfw.init() or not glfw.get_primary_monitor():
        raise SystemExit("The MuJoCo window requires an active desktop display.")
    app = make_app(**json.loads(options))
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
        while not glfw.window_should_close(app.handle):
            glfw.wait_events_timeout(1 / 60)
            while app.state != "replay" and time.monotonic() >= app.next_step:
                try:
                    message = messages.get_nowait()
                except Empty:
                    break
                if message is not None:
                    app.receive(message)
                elif app.interactive or not app.start_replay():
                    return  # The policy process has ended.
            app.update()
            app.render()
    finally:
        app.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
