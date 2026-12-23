"""Save a policy run as a trajectory, a simulated video and the policy's input images."""

from contextlib import ExitStack
import json

import av
import numpy as np

from .. import DROID_HZ


class RunRecorder:
    """Write to a new directory. Camera images of a real robot are never passed in."""

    def __init__(self, path):
        self._path = path

    def __enter__(self):
        self._path.mkdir(parents=True, exist_ok=False)
        with ExitStack() as resources:
            self._log = resources.enter_context((self._path / "trajectory.jsonl").open("w", encoding="utf-8"))
            self._video = resources.enter_context(av.open(str(self._path / "simulation.mp4"), "w"))
            self._stream = self._video.add_stream("libx264", rate=DROID_HZ)
            self._stream.width, self._stream.height = 640, 240
            self._stream.pix_fmt = "yuv420p"
            resources.callback(self._encode, None)
            self._resources = resources.pop_all()
        return self

    def __exit__(self, *exc):
        return self._resources.__exit__(*exc)

    def _encode(self, frame):
        for packet in self._stream.encode(frame):
            self._video.mux(packet)

    def policy_input(self, index, png):
        """Save the image pair of one prediction and return its path relative to the run."""
        name = f"observations/{index:06d}.png"
        (self._path / "observations").mkdir(exist_ok=True)
        (self._path / name).write_bytes(png)
        return name

    def frame(self, images):
        self._encode(av.VideoFrame.from_ndarray(np.hstack((images["front"], images["wrist"])), format="rgb24"))

    def prediction(self, record):
        print(json.dumps(record, allow_nan=False), file=self._log, flush=True)
