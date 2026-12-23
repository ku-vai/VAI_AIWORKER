"""Latest SG2 state. The controller never queues frames or waits for a web client."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import json
import threading
import time

import numpy as np

STREAM_HZ = 40


@dataclass(frozen=True)
class JointFrame:
    init: dict
    seq: int
    t: float
    q: np.ndarray | None
    vertices: np.ndarray | None

    @cached_property
    def payload(self):
        # Encode only frames actually sampled by a viewer. Share JSON across viewers.
        return json.dumps(dict(type="pose", session=self.init["session"], seq=self.seq, t=self.t,
                               q=self.q.tolist() if self.q is not None else None,
                               vertices=self.vertices.ravel().round(6).tolist() if self.vertices is not None else None),
                          separators=(",", ":"), allow_nan=False)


class JointStream:
    """q follows JOINT_NAMES: lift in metres, then head, arms and grippers in radians."""

    def __init__(self, joint_names):
        self.names = tuple(joint_names)
        self._lock = threading.Lock()
        self._latest = None

    def reset(self, session, mode, scene, q, cloth=None):
        init = dict(type="init", session=session, mode=mode, scene=scene, hz=STREAM_HZ,
                    joint_names=() if scene == "robolab" else self.names, faces=None, uv=None)
        vertices = None
        if cloth is not None and isinstance(cloth.vertices, np.ndarray):
            init.update(table_z_m=getattr(cloth, "table", .86), faces=cloth.faces.ravel().tolist(), uv=cloth.uv.ravel().tolist())
            vertices = cloth.vertices.copy()
        with self._lock:
            pose = None if mode == "real" or q is None else q.copy()
            self._latest = JointFrame(init, 0, time.monotonic(), pose, vertices)

    def publish(self, q, vertices=None, *, session=None):
        """Copy the accepted state before the next MuJoCo step mutates its buffers."""
        with self._lock:
            last = self._latest
            if session is not None and session != last.init["session"]:
                return
            if q is not None and (np.shape(q) != (len(self.names),) or not np.isfinite(q).all()):
                return
            if vertices is not None and not np.isfinite(vertices).all():
                return
            if (np.array_equal(last.q, q)
                    and (last.vertices is vertices or np.array_equal(last.vertices, vertices))):
                return
            self._latest = JointFrame(last.init, last.seq + 1, time.monotonic(),
                                      None if q is None else np.array(q, copy=True),
                                      None if vertices is None else vertices.copy())

    def latest(self):
        with self._lock:
            return self._latest
