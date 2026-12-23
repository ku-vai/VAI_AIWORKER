"""Codex thread isolation with a local fake process. No CLI or provider requests."""
import json
import subprocess
import threading
import unittest
from unittest.mock import MagicMock, patch

from vai_robotics.agentic.runtime import planners

A = "0194ba0a-a150-7122-8b1f-111111111111"
B = "0194ba0a-a150-7122-8b1f-222222222222"
REPLY = ' \r\n{"observed": true}\r\n'


def started(thread):
    return json.dumps(dict(type="thread.started", thread_id=thread)).encode() + b"\n"


class PersistentCodex(unittest.TestCase):
    def setUp(self):
        self.base = planners.Codex("test-model")
        self.stop = threading.Event()
        self.events = started(A)
        self.answer = REPLY
        self.calls = []
        self.popen = self.enterContext(patch.object(planners.subprocess, "Popen", side_effect=self.process))

    def process(self, command, *, cwd, stdout, stdin, stderr):
        self.assertEqual(stdin, subprocess.PIPE)
        self.assertEqual(stderr, subprocess.PIPE)
        self.assertEqual(command[-1], "-")
        self.assertNotIn("--last", command)
        self.assertNotIn("--all", command)
        self.assertEqual(command[command.index("--model")+1], "test-model")
        self.assertEqual(command[command.index("--sandbox")+1], "read-only")
        self.assertIn("--ignore-user-config", command)
        self.assertIn("--skip-git-repo-check", command)
        self.assertIn('web_search="disabled"', command)
        disabled = [command[i+1] for i, arg in enumerate(command) if arg == "--disable"]
        self.assertEqual(disabled, ["shell_tool", "apps"])
        schema = json.loads((cwd / command[command.index("--output-schema")+1]).read_text())
        images = [(cwd / command[i+1]).read_bytes() for i, arg in enumerate(command) if arg == "--image"]
        if "--ephemeral" in command:
            self.assertNotIn("--json", command)
            self.assertEqual(stdout, subprocess.DEVNULL)
        else:
            self.assertIn("--json", command)
            self.assertEqual(stdout, subprocess.PIPE)
            self.assertEqual(command[command.index("-C")+1], str(cwd))
        (cwd / command[command.index("--output-last-message")+1]).write_bytes(self.answer.encode())
        proc = MagicMock()
        proc.__enter__.return_value = proc
        proc.communicate.return_value = (self.events, b"")
        proc.poll.return_value = proc.returncode = 0
        self.calls.append((command, cwd, schema, images, proc))
        return proc

    def test_first_turn_and_resume_keep_images_schema_effort_and_only_final_output(self):
        trial = self.base.for_trial()
        self.assertIsInstance(trial, planners.TextPlanner)
        self.events += b'{"type":"item.completed","item":{"type":"reasoning","text":"private"}}\n'
        schema = {"type": "object", "properties": {"observed": {"type": "boolean"}}}
        for index, frames in enumerate(([b"a", b"b", b"a"], [b"new"], None)):
            raw = {}
            text = f"turn {index}"
            result = trial(text, frames, self.stop, schema=schema, effort="high", raw=raw)
            self.assertEqual(result, {"observed": True})
            self.assertEqual(raw, dict(input=text, output=REPLY, thread_id=A, resumed=index != 0))
            cmd, cwd, actual_schema, images, proc = self.calls[-1]
            self.assertFalse(cwd.exists())
            self.assertEqual(actual_schema, schema)
            self.assertEqual(images, frames or [])
            self.assertEqual(proc.communicate.call_args.kwargs["input"], text.encode())
            self.assertIn('model_reasoning_effort="high"', cmd)
            if index:
                resume = cmd.index("resume")
                self.assertLess(cmd.index("--sandbox"), resume)
                self.assertLess(cmd.index("-C"), resume)
                self.assertEqual(cmd[resume+1], A)
            else:
                self.assertNotIn("resume", cmd)
        self.assertEqual(len({entry[1] for entry in self.calls}), 3)

    def test_interleaved_trials_and_default_planner_share_no_history(self):
        first, second = self.base.for_trial(), self.base.for_trial()
        for trial, thread in ((first, A), (second, B), (first, A), (second, B)):
            self.events = started(thread)
            trial("prompt", None, self.stop)
        for i, (cmd, *_) in enumerate(self.calls):
            if i < 2:
                self.assertNotIn("resume", cmd)
            else:
                self.assertEqual(cmd[cmd.index("resume")+1], A if i == 2 else B)
        raw = {}
        self.base("isolated", b"jpg", self.stop, raw=raw)
        self.assertEqual(raw, dict(input="isolated", output=REPLY))
        self.assertIn("--ephemeral", self.calls[-1][0])
        self.assertNotIn("resume", self.calls[-1][0])

    def test_never_resumes_by_name_fallback_or_message_content(self):
        fake = b'{"type":"item.completed","thread_id":"' + A.encode() + b'"}\n'
        for events in (b"", fake, b"malformed\n", started("--last"), started(A.replace("-", "")),
                       started(A+"\n"), started(None), started([A]), started(A)+started(B)):
            with self.subTest(events=events):
                self.events = events
                raw = {}
                with self.assertRaises(RuntimeError):
                    self.base.for_trial()("prompt", None, self.stop, raw=raw)
                self.assertNotIn("thread_id", raw)
                self.assertNotIn("output", raw)
        self.assertTrue(all("resume" not in cmd for cmd, *_ in self.calls))

    def test_unexpected_thread_after_resume_is_rejected(self):
        trial = self.base.for_trial()
        trial("begin", None, self.stop)
        self.events = started(B)
        with self.assertRaises(RuntimeError):
            trial("resume", None, self.stop)
        self.events = started(A)
        trial("retry", None, self.stop)
        self.assertNotIn(B, self.calls[-1][0])
        self.assertIn(A, self.calls[-1][0])

    def test_invalid_reply_retains_raw_output_and_thread(self):
        self.answer = "invalid json\n"
        raw = {}
        with self.assertRaises(json.JSONDecodeError):
            self.base.for_trial()("prompt", None, self.stop, raw=raw)
        self.assertEqual(raw, dict(input="prompt", output=self.answer, thread_id=A, resumed=False))

    def test_cancellation_and_deadline_kill_and_reap(self):
        proc = self.popen.return_value.__enter__.return_value
        self.popen.side_effect = None
        proc.poll.return_value = None
        trial = self.base.for_trial()
        self.stop.set()
        with self.assertRaises(planners.Cancelled):
            trial("stop", None, self.stop)
        self.stop.clear()
        with patch.object(planners.time, "monotonic", side_effect=[0., 181.]), self.assertRaises(TimeoutError):
            trial("late", None, self.stop)
        self.assertEqual((proc.kill.call_count, proc.wait.call_count), (2, 2))

    def test_process_error_does_not_log_events_or_adopt_thread(self):
        proc = self.popen.return_value.__enter__.return_value
        self.popen.side_effect = None
        proc.poll.return_value = proc.returncode = 1
        proc.communicate.return_value = started(A) + b"private", b"ERROR private"
        raw = {}
        with self.assertRaises(RuntimeError) as raised:
            self.base.for_trial()("prompt", None, self.stop, raw=raw)
        self.assertNotIn("private", str(raised.exception))
        self.assertEqual(raw, dict(input="prompt", resumed=False))
