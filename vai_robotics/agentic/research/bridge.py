"""One loopback-only study provider with a separate simulator observation sink."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading

from ..runtime.study_io import stringify


def sse(message, usage, model):
    delta = {k: v for k, v in message.items() if k in ("role", "content") and v is not None}
    calls = message.get("tool_calls")
    if calls:
        delta["tool_calls"] = [dict(item, index=i) for i, item in enumerate(calls)]
    request = "chatcmpl-" + secrets.token_hex(10)
    for part, reason in ((delta, None), ({}, "tool_calls" if calls else "stop")):
        event = dict(id=request, model=model, object="chat.completion.chunk",
                     choices=[dict(index=0, delta=part, finish_reason=reason)])
        if usage and reason:
            event["usage"] = usage
        yield ("data: " + stringify(event) + "\n\n").encode()
    yield b"data: [DONE]\n\n"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Do not log per-trial URL capabilities or any model data.

    def do_POST(self):
        server = self.server
        if self.path not in (server.camera_path, server.model_path) or server.error is not None:
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 256 * 1024**2:
                raise ValueError("연구 실행기 메시지의 크기가 잘못되었습니다.")
            data = json.loads(self.rfile.read(size))
            if self.path == server.camera_path:
                server.transcript.frame(data)
                self.send_response(204)
                self.end_headers()
                return
            with server.model_lock:
                response = server.transcript.respond(data)
            if not server.streaming:
                body = stringify(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            message, usage = response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for line in sse(message, usage, data["model"]):
                self.wfile.write(line)
        except Exception as exc:
            server.error = exc
            try:
                self.send_error(400)
            except OSError:
                pass


@contextmanager
def bridge(transcript, *, streaming=True):
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.transcript = transcript
        server.streaming = streaming
        server.model_lock = threading.Lock()
        server.error = None
        server.camera_path = "/" + secrets.token_urlsafe(32) + "/observe"
        root = "/" + secrets.token_urlsafe(32) + "/v1"
        server.model_path = root + "/chat/completions"
        server.base_url = f"http://127.0.0.1:{server.server_port}{root}"
        listener = threading.Thread(target=server.serve_forever, daemon=True)
        listener.start()
        try:
            yield server
        finally:
            server.shutdown()
            listener.join()
