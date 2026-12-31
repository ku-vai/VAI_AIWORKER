"""The camera alignment window as a page for a phone. It only shows images and texts and accepts no commands."""

import threading
import time
from dataclasses import asdict
from pathlib import Path

from .camera_alignment_view import STALE, STALE_S, Guide, describe, draw
from .phone_page import PhonePage


class AlignmentPage(PhonePage):
    def __init__(self, demonstration, host, port):
        super().__init__(Path(__file__).with_suffix(".html"), host, port)
        self._demonstration = demonstration
        self._lock = threading.Lock()
        self._reading, self._guide = None, Guide("재는 중", "", "adjust")

    def show_reading(self, reading):
        guide = describe(reading, self._demonstration)
        with self._lock:
            self._reading, self._guide = reading, guide

    def show_error(self, message):
        with self._lock:
            self._guide = Guide("잴 수 없음", message, "error")

    def state(self, query):
        with self._lock:
            reading, guide = self._reading, self._guide
        if reading is not None and guide.tone != "error" and time.monotonic() - reading.at > STALE_S:
            guide = Guide("잴 수 없음", STALE, "error")
        return {**asdict(guide), "demonstration": self._demonstration.name}

    def picture(self, name, query):
        """Return the newest image as JPEG, or None before the first one."""
        import cv2

        with self._lock:
            reading = self._reading
        if reading is None:
            return None
        image = draw(reading, self._demonstration, compare="compare" in query)
        return cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
