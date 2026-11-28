from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from vai_robotics.ur5e.teleop import run_teleop
from vai_robotics.ur5e.teleop_events import teleop_event_log


class TeleopEventLogTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.errors = self.enterContext(redirect_stderr(StringIO()))

    def test_sessions_create_separate_logs_with_ordered_timestamped_events(self):
        for _ in range(2):
            with teleop_event_log(self.directory) as record:
                record("Clutch active")
                record("Holding · release")

        paths = list(self.directory.glob("teleop-*.log"))
        self.assertEqual(len(paths), 2)
        for path in paths:
            self.assertIn(str(path), self.output.getvalue())
            lines = path.read_text().splitlines()
            self.assertEqual([line.split(" ", 1)[1] for line in lines], ["Clutch active", "Holding · release"])
            for line in lines:
                stamp = line.split(" ", 1)[0]
                self.assertRegex(stamp, r"\.\d{3}[+-]\d{2}:\d{2}$")
                self.assertIsNotNone(datetime.fromisoformat(stamp).utcoffset())

    def test_unavailable_directory_keeps_session_running(self):
        occupied = self.directory / "file"
        occupied.touch()
        with teleop_event_log(occupied) as record:
            record("Clutch active")
        self.assertIn("log unavailable", self.errors.getvalue())

    def test_disk_write_failure_does_not_replace_session_error(self):
        with patch("vai_robotics.ur5e.teleop_events.NamedTemporaryFile") as open_file:
            stream = open_file.return_value
            stream.write.side_effect = OSError("disk full")
            with self.assertRaisesRegex(ValueError, "session failure"):
                with teleop_event_log(self.directory) as record:
                    record("Clutch active")
                    raise ValueError("session failure")
            stream.__exit__.assert_called_once()
        self.assertIn("disk full", self.errors.getvalue())

    def test_loop_exit_reasons_and_cleanup_are_preserved(self):
        for running, result, reason in (
            (False, None, "viewer closed or disconnected"),
            (True, False, "panel closed or disconnected"),
            (True, KeyboardInterrupt(), "KeyboardInterrupt"),
            (True, RuntimeError("command failed"), "RuntimeError · command failed"),
        ):
            with self.subTest(reason=reason):
                directory = self.directory / reason.split()[0]
                backend = Mock()
                backend.is_running.return_value = running
                with patch("vai_robotics.ur5e.teleop.teleop_event_log", return_value=teleop_event_log(directory)), \
                     patch("vai_robotics.ur5e.teleop.TeleopSession") as session:
                    if isinstance(result, BaseException):
                        session.return_value.step.side_effect = result
                        with self.assertRaises(type(result)):
                            run_teleop(Mock(), backend, sim=True)
                    else:
                        session.return_value.step.return_value = result
                        run_teleop(Mock(), backend, sim=True)
                backend.hold.assert_called_once()
                events = next(directory.glob("teleop-*.log")).read_text().splitlines()
                self.assertIn("Session started · SIM RUN", events[0])
                self.assertTrue(events[-1].endswith(f"Session ended · {reason}"))
