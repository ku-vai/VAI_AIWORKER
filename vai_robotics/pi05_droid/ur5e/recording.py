"""Save policy runs as trajectories, videos and the policy's input images."""

from contextlib import ExitStack
from datetime import datetime
from fractions import Fraction
import json
from queue import Queue
from threading import Thread
import time

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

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


class RealRecorder:
    """Save every run of a real robot to its own directory, with both cameras side by side.

    All files are written by one background thread, so a slow disk never delays the robot.
    Frames are dropped when that thread falls behind.
    """

    _MAX_WAITING = 30
    _SIZE = 1280, 520  # two camera images above one line of text

    def __init__(self, root, settings):
        self._root, self._settings = root, settings
        self._queue = Queue()
        self._thread = Thread(target=self._write, name="recorder")
        self.last_video = None  # the newest finished video

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._queue.put(None)
        self._thread.join()

    def start(self, task):
        self._queue.put((self._start, time.monotonic(), task))

    def frame(self, status, images):
        """Add the camera images with the robot state measured at the same time."""
        if self._queue.qsize() < self._MAX_WAITING:
            self._queue.put((self._frame, time.monotonic(), status, images))

    def prediction(self, index, record, png):
        self._queue.put((self._prediction, time.monotonic(), index, record, png))

    def finish(self, note, filtered=None):
        """End the run. `filtered` counts the actions that the limits changed."""
        self._queue.put((self._finish, time.monotonic(), note, filtered))

    def _write(self):
        self._files = None
        while job := self._queue.get():
            try:
                if job[0] == self._start or self._files:
                    job[0](*job[1:])
            except Exception as exc:
                print(f"Recording stopped. {exc}")
                self._close()
        if self._files:
            self._finish(time.monotonic(), "Closed.")

    def _close(self):
        files, self._files = self._files, None
        if files:
            try:
                files.close()
            except Exception as exc:
                print(f"Recording incomplete. {exc}")

    def _start(self, now, task):
        self._close()
        started = datetime.now()
        self._path = self._root / f"real-{started:%Y%m%d-%H%M%S}"
        self._path.mkdir(parents=True)
        self._info = dict(task=task, started=started.isoformat(timespec="seconds"), **self._settings)
        self._save_info()
        self._began, self._pts, self._index = now, -1, 0
        self._font = ImageFont.load_default(20)
        with ExitStack() as files:
            self._predictions = files.enter_context((self._path / "trajectory.jsonl").open("w", encoding="utf-8"))
            self._states = files.enter_context((self._path / "states.jsonl").open("w", encoding="utf-8"))
            # Fragments keep the video readable even if the program is killed.
            self._video = files.enter_context(av.open(str(self._path / "video.mp4"), "w",
                                                      options={"movflags": "frag_keyframe+empty_moov"}))
            self._stream = self._video.add_stream("libx264", rate=DROID_HZ,
                                                  options={"preset": "veryfast", "g": str(2 * DROID_HZ)})
            self._stream.width, self._stream.height = self._SIZE
            self._stream.pix_fmt = "yuv420p"
            self._stream.codec_context.time_base = Fraction(1, 1000)
            files.callback(self._encode, None)
            self._files = files.pop_all()

    def _save_info(self):
        (self._path / "run.json").write_text(json.dumps(self._info, indent=2, ensure_ascii=False), encoding="utf-8")

    def _encode(self, frame):
        for packet in self._stream.encode(frame):
            self._video.mux(packet)

    def _frame(self, now, status, images):
        seconds = now - self._began
        print(json.dumps(dict(seconds=round(seconds, 3), **status)), file=self._states)
        pts = round(1000 * seconds)
        if not images or pts <= self._pts:
            return
        self._pts = pts
        picture = Image.new("RGB", self._SIZE)
        for i, name in enumerate(("front", "wrist")):
            picture.paste(Image.fromarray(images[name]).resize((640, 480)), (640 * i, 0))
        x, y, z = status["xyz_mm"]
        width = "?" if status["width_mm"] is None else f"{status['width_mm']:.0f}"
        ImageDraw.Draw(picture).text((12, 500), f"{seconds:5.1f} s    prediction {self._index}    {status['phase']}    "
                                     f"TCP {x:.0f}, {y:.0f}, {z:.0f} mm    RG2 {width} mm", anchor="lm", font=self._font)
        frame = av.VideoFrame.from_image(picture)
        frame.pts, frame.time_base = pts, Fraction(1, 1000)
        self._encode(frame)

    def _prediction(self, now, index, record, png):
        self._index = index
        name = f"observations/{index:06d}.png"
        (self._path / "observations").mkdir(exist_ok=True)
        (self._path / name).write_bytes(png)
        print(json.dumps(dict(seconds=round(now - self._began, 3), index=index, observation_image=name, **record),
                         allow_nan=False), file=self._predictions, flush=True)

    def _finish(self, now, note, filtered=None):
        self._info.update(seconds=round(now - self._began, 1), predictions=self._index, result=note)
        if filtered:
            self._info["filtered"] = filtered
        self._save_info()
        self._close()
        self.last_video = self._path / "video.mp4"
        print(f"Saved {self.last_video}")
