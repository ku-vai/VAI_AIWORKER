"""Show and control a real robot run on a phone, next to the window.

Everyone who can open the page can watch. Commands need the key in the address of the QR code, which
changes with every start of the program. A motion started on a phone stops when that phone goes silent,
just as one started in the window stops when the window does.
"""

from hmac import compare_digest
from pathlib import Path
from secrets import token_urlsafe
import threading
import time
from urllib.parse import parse_qs

from vai_robotics.ur5e.phone_page import PhonePage

from .window import jpeg


_STALE_S = 1.
_PHONE_TIMEOUT_S = 2.  # Wi-Fi can hold up a phone's requests for a moment.
_MAX_TASK = 300
_STATES = {"loading": ("모델 불러오는 중", "wait"), "idle": ("멈춤", "idle"), "opening": ("RESET: 그리퍼 여는 중", "run"),
           "returning": ("RESET: 시작 자세로 이동 중", "run")}


class RunPage(PhonePage):
    """Give it everything that `Window.live` gets. It keeps only the newest and never waits for a phone."""

    def __init__(self, model_name, host, port, task=""):
        super().__init__(Path(__file__).with_suffix(".html"), host, port)
        self._model_name, self._task = model_name, task
        self._key = token_urlsafe(9)
        self.control_url = f"{self.url}/#{self._key}"  # Browsers do not send the part after "#".
        self._requests, self._starter, self._heard = [], None, 0.
        self._lock = threading.Lock()
        self._live = self._panel = None
        self._pictures = {}  # name: the image and its JPEG, which several phones share

    def live(self, status, images, *, note="", camera_error="", observation=None):
        with self._lock:
            self._live = time.monotonic(), status, images or {}, note, camera_error
            self._panel = observation or self._panel

    def command(self, content):
        """Queue a request of a phone for the control loop, in the form that the window uses."""
        key, name, phone = (str(content.get(k, "")) for k in ("key", "command", "phone"))
        if not compare_digest(key.encode(), self._key.encode()):
            return 403
        task = " ".join(str(content.get("task", "")).split())
        request = dict(stop=dict(stop=True), run=dict(run=task), reset=dict(reset=True),
                       gripper=dict(gripper=True)).get(name)
        if request is None or not phone or name == "run" and not 0 < len(task) <= _MAX_TASK:
            return 400
        with self._lock:
            if name != "stop":
                if not self._idle():
                    return 409
                if name != "gripper":
                    self._starter, self._heard = phone, time.monotonic()
            self._requests.append(request)
        print(f"Phone: {name}")
        return 200

    def _idle(self):
        at, status = self._live[:2] if self._live else (0., None)
        return bool(status) and status["phase"] == "idle" and time.monotonic() - at <= _STALE_S and not self._requests

    def take(self, *, window_starts):
        """Return the new requests. `window_starts` tells that the window has just started a motion itself."""
        with self._lock:
            requests, self._requests = self._requests, []
            if window_starts:
                self._starter = None
            if self._starter and time.monotonic() - self._heard > _PHONE_TIMEOUT_S:
                self._starter = None
                requests.append(dict(stop=True, why="The phone does not respond."))
        return requests

    def state(self, query):
        phone = parse_qs(query).get("phone", [""])[0]
        with self._lock:
            if phone and phone == self._starter:
                self._heard = time.monotonic()
            idle = self._idle()
            live, panel = self._live, self._panel
        shown = dict(model=self._model_name, state="연결하는 중", tone="wait", note="", rows=[], task=self._task, locked=False, idle=idle)
        if live is None:
            return shown
        at, status, images, note, camera_error = live
        shown["note"] = " ".join(filter(None, (note, camera_error)))
        if panel:
            shown["task"] = panel["prompt"]
        if time.monotonic() - at > _STALE_S:
            return dict(shown, state="PC 프로그램이 응답하지 않음", tone="error")
        if status is None:
            return shown
        shown["state"], shown["tone"] = _STATES.get(status["phase"], ("실행 중", "run"))
        shown["locked"] = bool(status["gripper_locked"])
        x, y, z = status["xyz_mm"]
        width = status["width_mm"]
        rows = [["추론", f"{panel['index']} / {panel['total']}"]] if panel else []
        rows += [["TCP (mm)", f"{x:.0f}, {y:.0f}, {z:.0f}"], ["그리퍼", "?" if width is None else f"{width:.0f} mm"]]
        cut = [f"{name} {kind['count']}" for name, kind in status["filtered"].items() if name != "actions" and kind["count"]]
        if status["filtered"]["actions"]:
            rows.append(["제한에 걸린 액션", ", ".join(cut) or "없음"])
        return dict(shown, rows=rows)

    def picture(self, name, query):
        with self._lock:
            image = self._live[2].get(name) if self._live and time.monotonic() - self._live[0] <= _STALE_S else None
            known = self._pictures.get(name)
        if image is None:
            return None
        if known is None or known[0] is not image:
            known = image, jpeg(image)
            with self._lock:
                self._pictures[name] = known
        return known[1]


class SharedWindow:
    """The window, with a copy of all it shows for the page."""

    def __init__(self, window, page):
        self._window, self._page = window, page

    def poll(self):
        requests = self._window.poll()
        starts = any(request and ("run" in request or "reset" in request) for request in requests)
        return requests + self._page.take(window_starts=starts)

    def live(self, status, images, **content):
        self._window.live(status, images, **content)
        self._page.live(status, images, **content)
