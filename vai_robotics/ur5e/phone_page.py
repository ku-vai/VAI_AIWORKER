"""Serve a page for phones in the robot's network. It shows images and texts, and may accept commands."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


PORT = 8090
_MAX_COMMAND = 4096  # bytes


def address_towards(host):
    """This computer's address in the network of `host`. Nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((host, 9))
        return probe.getsockname()[0]


class PhonePage:
    """The page is an HTML file, which asks for /state as JSON and for the JPEG images /image or /image/<name>."""

    def __init__(self, html, host, port):
        self._html = html
        self._server = ThreadingHTTPServer((host, port), self._handler())
        self._server.daemon_threads = True
        self.url = f"http://{host}:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, name="phone page", daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def state(self, query):
        """Return what the page shows as text. Called in a thread for each request."""
        raise NotImplementedError

    def picture(self, name, query):
        """Return an image as JPEG, or None if there is none. Called in a thread for each request."""
        raise NotImplementedError

    def command(self, content):
        """Take what a phone sent as JSON and return an HTTP status. A page only shows things unless it defines this."""
        return 501

    def _handler(page):
        class Handler(BaseHTTPRequestHandler):
            timeout = 10

            def do_GET(self):
                url = urlsplit(self.path)
                _, kind, *name = url.path.split("/")
                if url.path == "/":
                    self._send("text/html; charset=utf-8", page._html.read_bytes())
                elif url.path == "/state":
                    self._send("application/json", json.dumps(page.state(url.query)).encode())
                elif kind == "image" and len(name) < 2:
                    picture = page.picture("".join(name), url.query)
                    self._send("image/jpeg", picture) if picture else self.send_error(503)
                else:
                    self.send_error(404)

            def do_POST(self):
                try:
                    content = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), _MAX_COMMAND)))
                except (ValueError, OSError):
                    content = None
                status = page.command(content) if isinstance(content, dict) and self.path == "/command" else 400
                self._send("application/json", b"{}") if status == 200 else self.send_error(status)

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
