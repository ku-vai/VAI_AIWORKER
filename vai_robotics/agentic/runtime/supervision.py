"""Per-run operator link for continuous, foreground-supervised SG2 execution."""
from __future__ import annotations

import secrets
import threading
import time


class OperatorLink:
    """Only the launching page can keep a run alive. Any local page can stop it."""

    TIMEOUT = 1.5

    def __init__(self, token: str, stop: threading.Event):
        self._token = token
        self._stop = stop
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._closed = threading.Event()
        self._deadline = time.monotonic() + self.TIMEOUT
        self.expired = False
        self.focus_lost = False
        self._focused = False
        self._planning = False
        self._waiting = False
        self._watcher = threading.Thread(target=self._watch, name="sg2-operator", daemon=True)
        self._watcher.start()

    def _remaining(self):
        # Called under _lock. A late heartbeat can never restart a stopped run.
        remaining = self._deadline - time.monotonic()
        if remaining <= 0 and not self._closed.is_set() and not self._stop.is_set():
            self.expired = True
            self._stop.set()
        return remaining

    def pulse(self, token, *, focused=True, resume=False):
        with self._lock:
            if (not isinstance(token, str) or not secrets.compare_digest(token.encode(), self._token.encode())
                    or type(focused) is not bool or self._closed.is_set() or self._stop.is_set()
                    or self._remaining() <= 0):
                raise ValueError("실물 실행 화면과 연결이 일치하지 않거나 실행이 중지되었습니다.")
            if resume:
                if not self._waiting or not focused:
                    raise ValueError("실행한 화면에서 대기 중인 동작만 계속할 수 있습니다.")
                self._waiting = False
            self._focused = focused
            # A visible, unfocused dashboard can monitor inference. It cannot
            # initiate motion, renew a moving robot's deadline or start a return.
            if not focused and not self._planning:
                self.focus_lost = True
                return
            self.focus_lost = False
            self._deadline = time.monotonic() + self.TIMEOUT
            if focused:
                self._ready.set()

    def planning(self):
        with self._lock:
            self._planning = True

    def before_motion(self, check, on_wait):
        """If a plan arrived while unfocused, refocusing alone must not move the robot."""
        notified = False
        while True:
            check()
            with self._lock:
                if self._focused and not self._waiting:
                    self._planning = False
                    return
                self._waiting = True
            if not notified:
                on_wait()
                notified = True
            self._stop.wait(.02)

    def _watch(self):
        # Also cancel while a planner is blocked waiting for a model response.
        while True:
            with self._lock:
                remaining = self._remaining()
            if remaining <= 0 or self._stop.is_set() or self._closed.wait(remaining):
                return

    def wait_for_page(self, check):
        while not self._ready.wait(.02):
            check()
        check()

    def check(self):
        # The control loop does not depend on the watcher being scheduled on time.
        with self._lock:
            self._remaining()

    def close(self):
        self._closed.set()
        self._watcher.join()
