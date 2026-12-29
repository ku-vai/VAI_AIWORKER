"""The camera alignment window as a page for a phone. It only shows images and texts and accepts no commands."""

import json
import socket
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .camera_alignment_view import STALE, STALE_S, Guide, describe, draw


_PAGE = Path(__file__).with_suffix(".html")


def address_towards(host):
    """This computer's address in the network of `host`. Nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((host, 9))
        return probe.getsockname()[0]


class AlignmentPage:
    def __init__(self, demonstration, host, port):
        self._demonstration = demonstration
        self._lock = threading.Lock()
        self._reading, self._guide = None, Guide("재는 중", "", "adjust")
        self._server = ThreadingHTTPServer((host, port), self._handler())
        self._server.daemon_threads = True
        self.url = f"http://{host}:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, name="camera alignment page", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def show_reading(self, reading):
        guide = describe(reading, self._demonstration)
        with self._lock:
            self._reading, self._guide = reading, guide

    def show_error(self, message):
        with self._lock:
            self._guide = Guide("잴 수 없음", message, "error")

    def state(self):
        with self._lock:
            reading, guide = self._reading, self._guide
        if reading is not None and guide.tone != "error" and time.monotonic() - reading.at > STALE_S:
            guide = Guide("잴 수 없음", STALE, "error")
        return {**asdict(guide), "demonstration": self._demonstration.name}

    def picture(self, *, compare):
        """Return the newest image as JPEG, or None before the first one."""
        import cv2

        with self._lock:
            reading = self._reading
        if reading is None:
            return None
        image = draw(reading, self._demonstration, compare=compare)
        return cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def _handler(page):
        class Handler(BaseHTTPRequestHandler):
            timeout = 10

            def do_GET(self):
                url = urlsplit(self.path)
                if url.path == "/":
                    self._send("text/html; charset=utf-8", _PAGE.read_bytes())
                elif url.path == "/state":
                    self._send("application/json", json.dumps(page.state()).encode())
                elif url.path == "/image":
                    picture = page.picture(compare="compare" in url.query)
                    self._send("image/jpeg", picture) if picture else self.send_error(503)
                else:
                    self.send_error(404)

            def _send(self, kind, body):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except ConnectionError:
                    pass  # The phone left the page.

            def log_message(self, *args):
                pass

        return Handler
