"""Local video queue checks with synthetic SG2 observations and a gated encoder."""
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import av
import cv2
import numpy as np

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

from vai_robotics.agentic import __main__
from vai_robotics.agentic.runtime.experiments import Experiments
from vai_robotics.agentic.runtime.recording import Recording


class VideoQueue(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.jpeg = cv2.imencode(".jpg", np.zeros((32, 48, 3), dtype=np.uint8))[1].tobytes()
        robot = Mock(home=np.zeros(19))
        robot.render.return_value = self.jpeg
        target = robot.home.copy()
        target[-1] = .01
        robot.path.return_value = [(0, target)]
        grip = dict(kind="grip", hand="right", values=[1])
        planner = Mock(return_value=dict(actions=[grip], message="ok", observe_again=False))
        self.lab = Experiments(folder.name, {"A": planner}, robot_factory=lambda: robot)
        self.addCleanup(self.lab.close)

    def test_slow_encoder_frees_control_and_preserves_ratings(self):
        entered, resume = threading.Event(), threading.Event()
        write = Recording._write_video
        lab = self.lab

        def slow(rec, staging, total, active):
            (staging / "full.mp4").write_bytes(b"partial")
            entered.set()
            if not resume.wait(10):
                raise TimeoutError("encoder gate")
            write(rec, staging, total, active)

        with patch.object(Recording, "_write_video", slow):
            try:
                lab.start(lab.session, "first", ["A"])
                first = lab.future
                self.assertTrue(entered.wait(3))
                lab.pool.submit(lambda: None).result(3)  # Only the control queue should be idle.
                self.assertFalse(lab.busy)
                trial, = lab.summaries()
                self.assertEqual(trial["video_status"], "encoding")
                self.assertEqual(trial["status"], "completed")
                self.assertGreater(trial["motion_s"], 0)
                folder = lab.root / trial["id"]
                self.assertFalse((folder / "full.mp4").exists())
                lab.rate(trial["id"], "success")
                self.assertEqual(json.loads((folder / "result.json").read_text())["rating"], "success")
                lab.start(lab.session, "follow up", ["A"])
                lab.pool.submit(lambda: None).result(3)
                session = lab.new_session("sim")
                lab.start(session, "compare", ["A"], repeats=2, compare=True)
                lab.pool.submit(lambda: None).result(3)
                state = lab.snapshot()
                self.assertFalse(state["busy"])
                self.assertEqual((state["encoding_count"], state["media_revision"]), (4, 0))
                self.assertFalse(first.done())
                self.assertFalse(lab.future.done())
            finally:
                resume.set()
            lab.future.result(5)
        self.assertTrue(first.done())
        self.assertEqual(lab.snapshot()["live"], state["live"])
        self.assertEqual((lab.encoding_count, lab.media_revision), (0, 4))
        self.assertTrue(all(r["video_status"] == "ready" for r in lab.summaries()))
        record = json.loads((folder / "result.json").read_text())
        self.assertEqual((record["rating"], record["video_status"]), ("success", "ready"))
        for name in ("motion.mp4", "full.mp4"):
            with av.open(str(folder / name)) as video:
                self.assertTrue(list(video.decode(video=0)))

    def test_clock_does_not_advance_while_waiting_for_encoder(self):
        clock = Mock(return_value=8.0)
        rec = Recording(self.lab.root, False, Mock(), fps=10, clock=clock)
        rec.capture(self.jpeg)
        clock.return_value = 8.5
        info = rec.freeze()
        clock.side_effect = AssertionError("read from a later simulation")
        rec.finish()
        self.assertEqual(info["full_s"], .5)
        self.assertEqual(rec.elapsed(), .5)
        with av.open(str(self.lab.root / "full.mp4")) as video:
            self.assertEqual(len(list(video.decode(video=0))), 5)

    def test_close_releases_robot_before_draining_encoder(self):
        lab = self.lab
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()
        lab.robot.close.side_effect = closed.set
        encode = Recording._encode

        def wait(rec, total, active):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("encoder gate")
            encode(rec, total, active)

        with patch.object(Recording, "_encode", wait):
            lab.start(lab.session, "test", ["A"])
            self.assertTrue(entered.wait(3))
            closer = threading.Thread(target=lab.close)
            closer.start()
            try:
                self.assertTrue(closed.wait(3))
                self.assertTrue(closer.is_alive())
                with self.assertRaises(ValueError):
                    lab.start(lab.session, "test", ["A"])
            finally:
                release.set()
                closer.join(5)
        self.assertFalse(closer.is_alive())
        self.assertTrue(lab.future.done())
        self.assertEqual(lab.summaries()[0]["video_status"], "ready")

    def test_failed_encode_keeps_control_result_and_returns_cli_error(self):
        def fail(rec, staging, total, active):
            (staging / "motion.mp4").write_bytes(b"partial")
            raise OSError("encoder failed")

        with patch.object(Recording, "_write_video", fail), \
                patch.object(sys, "argv", ["agentic", "--instruction", "test", "--model", "A"]), \
                patch.object(__main__, "codex_models", return_value=[]), \
                patch("vai_robotics.agentic.runtime.experiments.Experiments", return_value=self.lab):
            self.assertEqual(__main__.main(), 1)
        record, = self.lab.gallery()
        self.assertEqual((record["status"], record["video_status"]), ("completed", "failed"))
        self.assertIn("encoder failed", record["video_error"])
        self.assertEqual((self.lab.encoding_count, self.lab.media_revision), (0, 1))
        folder = self.lab.root / record["id"]
        self.assertFalse(list(folder.rglob("*.mp4")))
        self.assertEqual(json.loads((folder / "result.json").read_text())["video_status"], "failed")

    def test_interrupted_recording_does_not_stay_pending_on_restart(self):
        lab = self.lab
        lab.start(lab.session, "test", ["A"])
        lab.future.result(5)
        lab.close()
        record, = lab.gallery()
        path = lab.root / record["id"] / "result.json"
        path.write_text(json.dumps(dict(record, video_status="encoding", rating="success")))
        restored = Experiments(lab.root, {}, robot_factory=lambda: lab.robot)
        self.addCleanup(restored.close)
        trial, = restored.summaries()
        self.assertEqual((restored.encoding_count, trial["rating"], trial["video_status"]), (0, "success", "failed"))
        self.assertEqual(json.loads(path.read_text())["video_status"], "failed")
