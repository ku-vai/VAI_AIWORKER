"""Policy side of the MuJoCo window, which runs in a process of its own.

Simulation states go out and run or stop requests come back, one JSON object per line.
The separate process keeps the window's OpenGL context away from offscreen rendering and JAX.
"""

from base64 import b64encode
from contextlib import contextmanager
from io import BytesIO
import json
import os
from select import select
import subprocess
import sys

from PIL import Image


def _spawn(options, module="window_app"):
    # Unbuffered pipes let select() see every request that has not been read.
    return subprocess.Popen(
        [sys.executable, "-m", f"{__package__}.{module}", options], env={**os.environ, "MUJOCO_GL": "glfw"},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, start_new_session=True,
    )


class Window:
    """Without `interactive`, the window shows one given task and then replays it."""

    def __init__(self, process, *, interactive):
        self._process = process
        self.interactive = interactive

    def _send(self, event, **content):
        data = memoryview((json.dumps(dict(content, event=event), allow_nan=False) + "\n").encode())
        try:
            while data:
                data = data[self._process.stdin.write(data):]
        except BrokenPipeError:
            pass  # The window is closed, which show() and tasks() report.

    def start(self):
        """Clear the scene for a new run."""
        self._send("start")

    def tasks(self):
        """Yield every requested task until the window is closed."""
        self._send("ready")
        while line := self._process.stdout.readline():
            if "run" in (request := json.loads(line)):
                self.start()
                yield request["run"]

    def show(self, qpos, *, observation=None):
        """Display one step. Return False once the user stops, restarts or closes the window."""
        self._send("step", qpos=qpos.tolist(), observation=observation)
        return not select([self._process.stdout], [], [], 0)[0]  # A closed window is readable as end of file.

    def finish(self, note):
        self._send("end", note=note)

    def poll(self):
        """Return the requests received since the last call, ending with None once the window is closed."""
        requests = []
        while select([self._process.stdout], [], [], 0)[0]:
            line = self._process.stdout.readline()
            requests.append(json.loads(line) if line else None)
            if not line:
                break
        return requests

    def live(self, status, images, **content):
        """Display the state and camera images of a real robot."""
        self._send("live", status=status, images=images and {k: b64encode(jpeg(v)).decode("ascii") for k, v in images.items()}, **content)


def jpeg(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


@contextmanager
def open_window(task, *, interactive, model_name, module="window_app", **options):
    """Open the window. A finished replay stays on screen after this process releases the GPU."""
    process = _spawn(json.dumps(dict(task=task, interactive=interactive, model_name=model_name, **options)), module)
    keep = False
    try:
        if process.stdout.readline().strip() != b"ready":
            raise RuntimeError("Cannot open the MuJoCo window. Check the desktop display or run without a window.")
        yield Window(process, interactive=interactive)
        keep = not interactive
    finally:
        if not keep:
            if process.poll() is None:
                process.terminate()
            process.wait()
        process.stdin.close()  # The window starts its replay at the end of this stream.
        process.stdout.close()
