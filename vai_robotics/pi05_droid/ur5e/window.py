"""Policy side of the MuJoCo window, which runs in a process of its own.

Simulation states go out and run or stop requests come back, one JSON object per line.
The separate process keeps the window's OpenGL context away from offscreen rendering and JAX.
"""

from contextlib import contextmanager
import json
import os
from select import select
import subprocess
import sys


def _spawn(*args):
    # Unbuffered pipes let select() see every request that has not been read.
    return subprocess.Popen(
        [sys.executable, "-m", f"{__package__}.window_app", *args], env={**os.environ, "MUJOCO_GL": "glfw"},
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


@contextmanager
def open_window(task, *, interactive):
    """Open the window. A finished replay stays on screen after this process releases the GPU."""
    process = _spawn(json.dumps(dict(task=task, interactive=interactive)))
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
