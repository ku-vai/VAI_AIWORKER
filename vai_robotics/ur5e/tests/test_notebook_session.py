"""Check the live dashboard output produced by the notebook launcher."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from vai_robotics.ur5e.notebook_session import run_session


class NotebookSessionTest(unittest.TestCase):
    def run_notebook(self, lines, web_dashboard):
        log = "\n".join(lines)
        command = [sys.executable, "-c", f"print({log!r})"]
        with patch("vai_robotics.ur5e.notebook_session.display") as display, redirect_stdout(io.StringIO()):
            run_session(command, cwd=None, web_dashboard=web_dashboard)
        return display

    def test_only_embed_the_announced_session_once(self):
        line = "UR5e 웹 대시보드: http://127.0.0.1:8772/"
        output = self.run_notebook(["Quest Browser: https://127.0.0.1:8443/", line, line], True)
        output.assert_called_once()
        markup = output.call_args.args[0].data
        self.assertIn('src="http://127.0.0.1:8772/"', markup)
        self.assertIn('href="http://127.0.0.1:8772/"', markup)
        self.assertNotIn("8443", markup)
        self.assertIn("종료", output.return_value.update.call_args.args[0].data)

    def test_desktop_mode_only_prints_session_output(self):
        self.run_notebook(["UR5e 웹 대시보드: http://127.0.0.1:8765/"], False).assert_not_called()
