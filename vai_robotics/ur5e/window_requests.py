"""Let another window or process of the same user ask the recording program for something and see its state.

The files lie next to the program's shared images. Requests for the arm get the same checks as the buttons of the
recording window, so the arm moves only in REAL RUN.
"""

import json
import os
import time
from pathlib import Path


class WindowRequests:
    MAX_AGE_S = 1.  # Nothing may happen because of a click that nobody expects any more.

    def __init__(self, folder, name, actions):
        self._request, self._state = Path(folder) / f"{name}-request", Path(folder) / f"{name}-state"
        self._actions = actions
        self._published = None

    @classmethod
    def for_return(cls, folder):
        return cls(folder, "return", ("home", "cancel_home"))

    @classmethod
    def for_cameras(cls, folder):
        return cls(folder, "camera", ("reconnect",))

    @staticmethod
    def _write(path, value):
        new = path.with_suffix(".new")
        new.write_text(json.dumps(value))
        new.replace(path)

    @staticmethod
    def _read(path):
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    def ask(self, action):
        self._write(self._request, {"action": action, "at": time.monotonic()})

    def take(self):
        """Return the action asked for since the last call, or None."""
        if not self._request.exists():
            return None
        request = self._read(self._request)
        self._request.unlink(missing_ok=True)
        if request is None or request.get("action") not in self._actions:
            return None
        return request["action"] if 0 <= time.monotonic() - request.get("at", 0.) <= self.MAX_AGE_S else None

    def publish(self, **state):
        if state != self._published:
            self._write(self._state, {**state, "pid": os.getpid()})
            self._published = state

    def state(self):
        """Return what the program published last, or None if it no longer runs."""
        state = self._read(self._state)
        return state if state is not None and Path(f"/proc/{state.get('pid')}").exists() else None
