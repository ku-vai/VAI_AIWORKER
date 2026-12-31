"""The window of a real robot run: live cameras, measured pose, policy inputs, START, STOP and RESET,
GRIP RESET to restart a locked gripper, and VIDEO to open the recording of the last run.

All but STOP only react to a mouse click. Esc and losing the keyboard focus stop the robot,
so that Esc always works while it moves. STOP keeps a place of its own, where a second click
cannot start anything.
"""

import base64
from io import BytesIO
import sys
import time

import glfw
import mujoco
from PIL import Image

from .panel import BAR_HEIGHT, draw_camera, draw_filtered, draw_phone, panel_size
from .window_app import App, main, request


_REPORT_S = .1    # The control loop stops the robot when these reports stop.
_STALE_S = .5
_GAP = 12


class RealApp(App):
    objects = False

    def __init__(self, task, *, interactive, model_name, phone=""):
        super().__init__(task, interactive=interactive, model_name=model_name)
        self.views = {"front": None, "wrist": None}
        self.status, self.camera_error = None, ""
        self.phone = phone  # address of the page for phones, with the key that allows control
        self._received = self._reported = 0.
        self.camera.distance = 1.05
        glfw.set_window_size_limits(self.handle, 1100, 620, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.set_window_title(self.handle, f"UR5e | {model_name} | REAL ROBOT")
        glfw.set_window_focus_callback(self.handle, lambda _, focused: None if focused else self.stop())

    @property
    def busy(self):
        return self.state not in ("loading", "idle")

    def submit(self):
        pass  # Enter does not move a real robot.

    def stop(self):
        request(stop=True)  # Always sent, since the displayed state is slightly old.

    def _press_button(self):
        self.stop()

    def _press_other(self, part):
        if self.state != "idle":
            return
        task = self.line.text.strip()
        if part == "button1" and task:
            request(run=task)
        elif part == "button2":
            request(reset=True)
        elif part == "button3":
            request(gripper=True)
        elif part == "button4" and self.status["video"]:
            request(video=True)

    def receive(self, message):
        self._received = time.monotonic()
        self.note, self.camera_error = message["note"], message["camera_error"]
        self.observation = message["observation"] or self.observation
        for name in self.views:
            image = (message["images"] or {}).get(name)
            self.views[name] = image and Image.open(BytesIO(base64.b64decode(image))).convert("RGB")
        if message["status"]:
            self.status = message["status"]
            self.state = self.status["phase"]
            self.data.qpos[:] = self.status["qpos"]
            mujoco.mj_forward(self.model, self.data)

    def update(self):
        now = time.monotonic()
        if now - self._reported >= _REPORT_S:
            self._reported = now
            request(alive=True)
        if now - self._received > _STALE_S:
            self.views = dict.fromkeys(self.views)

    def _status(self):
        if self.status is None:
            return "Connecting..."
        x, y, z = self.status["xyz_mm"]
        width = self.status["width_mm"]
        measured = f"TCP {x:.0f}, {y:.0f}, {z:.0f} mm    RG2 " + ("?" if width is None else f"{width:.0f} mm")
        state = {"loading": "Loading the model...", "idle": "Stopped", "opening": "RESET: opening the gripper",
                 "returning": "RESET: moving"}.get(self.state, f"RUNNING ({self.state})")
        hint = "    Esc: stop" if self.busy else ""
        return f"{state}{hint}    {measured}    {self.note}"

    def _buttons(self):
        if self.state != "idle":
            return "STOP", "", "", "", ""
        return "STOP", "START", "RESET", "GRIP RESET", "VIDEO" if self.status["video"] else ""

    def _draw_scene(self, width, height):
        """Cameras side by side, with the measured arm and the model's name below."""
        mujoco.mjr_rectangle(mujoco.MjrRect(0, 0, width, height), .063, .125, .176, 1)
        left = width - panel_size(width, height)[0] - 2 * _GAP
        bar = round(BAR_HEIGHT * min(1.5, max(.65, height / 1440))) + 2 * _GAP
        view_width = (left - 2 * _GAP) // 2
        view_height = min(view_width * 3 // 4, (height - bar) * 3 // 5)
        below = height - bar - view_height - 2 * _GAP
        self._draw_model(mujoco.MjrRect(_GAP, bar, left - _GAP, below))
        self._draw_sign("MODEL", self.model_name, 2 * _GAP, view_height + 3 * _GAP, height)
        if self.status and self.status["filtered"]["actions"]:
            scale, filtered = min(1.5, max(.65, height / 1440)), self.status["filtered"]
            self._draw("filtered", (filtered, scale), 2 * _GAP, view_height + 4 * _GAP + round(41 * scale),
                       lambda: draw_filtered(filtered, scale))
        if self.status and self.status["gripper_locked"]:
            self._draw_sign("GRIPPER LOCKED", "Free it, then press GRIP RESET", 2 * _GAP,
                            height - bar - 5 * _GAP, height, alarm=True)
        if self.phone and below > 120:
            limit = min(below - 2 * _GAP, round(320 * min(1.5, max(.65, height / 1440))))
            sign = draw_phone(self.phone, limit)
            self._draw("phone", (self.phone, limit), left - sign.shape[1] - _GAP, view_height + 3 * _GAP, lambda: sign)
        for i, (name, image) in enumerate(self.views.items()):
            self._draw(name, (image, self.camera_error, view_width, view_height), _GAP + i * (view_width + _GAP), _GAP,
                       lambda: draw_camera(name.upper(), image, view_width, view_height, self.camera_error))


if __name__ == "__main__":
    main(*sys.argv[1:], make_app=RealApp)
