"""Timestamped frames and measured motion, encoded after control is released."""
from __future__ import annotations

from contextlib import ExitStack
import json
from itertools import groupby
import math
from pathlib import Path
import tempfile
import time

import av
import cv2
import numpy as np

FPS = 15


class LivePreview:
    """Publish the current frame without creating an experiment or a video spool."""

    def __init__(self, publish):
        self.capture = publish

    def measure(self, q, step):
        pass


def motion_frames(samples, real, fps=FPS):
    """Map video frame numbers to steps. Accumulate small changes, never across waits."""
    active = {}
    # SG2 arm encoders and grippers have different resolutions. Ignore lift/head.
    threshold = np.array([.003] * 14 + [.006] * 2) if real else 1e-8
    anchor = None
    for stamp, q, step in samples:
        # Simulators can also expose a single arm starting at joint zero (DROID).
        pos = np.asarray(q)[3:] if real else np.asarray(q)
        if anchor is None or step != prev_step or stamp - previous > .25:
            anchor, since = pos, stamp
        elif np.any(np.abs(pos - anchor) >= threshold):
            # A long stationary period preceding a slow movement isn't part of the motion.
            start = max(since, stamp - .15)
            for i in range(round(start * fps), round(stamp * fps) + 1):
                active[i] = step
            anchor, since = pos, stamp
        previous, prev_step = stamp, step
    return active


class _MP4:
    def __init__(self, path, shape, fps):
        self.container = av.open(str(path), mode="w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream("libx264", rate=fps)
        self.stream.height, self.stream.width = shape[:2]
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"preset": "veryfast", "crf": "20"}
        self.count = 0

    def write(self, bgr):
        frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        frame.pts = self.count
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.count += 1

    def close(self):
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()


class Recording:
    """A single frame producer (camera or renderer) and one control sample producer."""

    def __init__(self, folder, real, publish, *, fps=FPS, clock=time.monotonic):
        self.fps, self.clock = fps, clock
        self.folder, self.real, self.publish = folder, real, publish
        self.frames, self.samples = [], []
        self.raw = tempfile.TemporaryFile(dir=folder)
        self.start = self.clock()
        self.duration = None
        self.timeline = None

    def elapsed(self):
        return self.clock() - self.start if self.duration is None else self.duration

    def capture(self, jpeg):
        t = self.elapsed()
        self.raw.write(jpeg)
        self.frames.append((t, len(jpeg)))
        self.publish(jpeg)

    def measure(self, q, step):
        self.samples.append((self.elapsed(), q.copy(), step))

    def freeze(self):
        """Detach the simulation clock before another instruction can advance it."""
        if self.timeline is not None:
            return self.timeline
        self.duration = self.elapsed()
        self.clock = None
        if not self.frames:
            self.timeline = {}
            return self.timeline
        self.active = motion_frames(self.samples, self.real, self.fps)
        self.total = max(math.ceil(self.duration * self.fps), round(self.frames[-1][0] * self.fps) + 1,
                         max(self.active, default=0) + 1)
        spans = []
        offset = 0
        for _, group in groupby(enumerate(sorted(self.active)), lambda x: (x[1]-x[0], self.active[x[1]])):
            indices = [i for _, i in group]
            spans.append(dict(step=self.active[indices[0]], start=indices[0]/self.fps,
                              end=(indices[-1]+1)/self.fps, motion_start=offset/self.fps))
            offset += len(indices)
        self.timeline = dict(fps=self.fps, full_s=self.total/self.fps, motion_s=len(self.active)/self.fps, spans=spans)
        return self.timeline

    def finish(self):
        """Encode only frozen samples. Commit each file after its writer has closed."""
        with self.raw:
            if self.timeline is None:
                self.freeze()
            if not self.frames:
                raise ValueError("저장할 카메라 프레임이 없습니다.")
            joints = self.folder / "joints.tmp"
            with joints.open("w") as out:
                for t, q, step in self.samples:
                    out.write(json.dumps(dict(t=t, step=step, q=q.tolist()), allow_nan=False) + "\n")
            joints.replace(self.folder / "joints.jsonl")
            self._encode(self.total, self.active)
            return self.timeline

    def _encode(self, total, active):
        with tempfile.TemporaryDirectory(dir=self.folder, prefix=".encoding-") as tmp:
            staging = Path(tmp)
            self._write_video(staging, total, active)
            for path in staging.iterdir():
                path.replace(self.folder / path.name)

    def _write_video(self, staging, total, active):
        self.raw.seek(0)
        cursor = 0
        poster = sorted(active)[len(active)//2] if active else 0
        with ExitStack() as stack:
            for i in range(total):
                while cursor < len(self.frames) and (not cursor or round(self.frames[cursor][0] * self.fps) <= i):
                    jpeg = self.raw.read(self.frames[cursor][1])
                    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise ValueError("카메라 프레임 디코딩 실패")
                    cursor += 1
                if i == 0:
                    full = _MP4(staging / "full.mp4", bgr.shape, self.fps)
                    stack.callback(full.close)
                    if active:
                        motion = _MP4(staging / "motion.mp4", bgr.shape, self.fps)
                        stack.callback(motion.close)
                if i == poster:
                    (staging / "poster.jpg").write_bytes(jpeg)
                full.write(bgr)
                if i in active:
                    motion.write(bgr)
