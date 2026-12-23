"""Exercise study transports locally, without credentials, simulators or model usage."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import psutil
from aiohttp import web
from aiohttp.test_utils import TestServer

from vai_robotics.agentic.research import bridge
from vai_robotics.agentic.research.amp1 import runner
from vai_robotics.agentic.research.amp1.transcript import attach_results
from vai_robotics.agentic.research.astranomy.transcript import DecisionLimit, Transcript
from vai_robotics.agentic.runtime import codex_tools, study_io
from vai_robotics.agentic.runtime.planners import Cancelled, ChatCompletions


def function(name, arguments, call_id):
    return dict(type="function", id=call_id, function=dict(name=name, arguments=arguments))


class StudyIO(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_public_transcript_keeps_exact_messages_and_shared_files(self):
        image = "data:image/png;base64," + base64.b64encode(b"encoded input").decode()
        payload = {"messages": [{"role": "system", "content": "Only these instructions."},
                                {"role": "assistant", "thinking": "private", "encrypted_content": "private",
                                 "reasoning_content": "private", "content": "public"},
                                {"role": "user", "content": [image, image]}]}
        images, raw = study_io.store_request(self.directory, 3, payload)
        self.assertEqual(len(images), 2)
        self.assertEqual(images[0], images[1])
        self.assertEqual((self.directory / images[0]).read_bytes(), b"encoded input")
        self.assertEqual(list(self.directory.glob("input-*.png")), [self.directory / images[0]])
        stored = study_io.load_input(self.directory, 3, dict(raw=raw))["raw"]["input"]
        self.assertNotIn("private", stored)
        self.assertNotIn("base64", stored)
        self.assertEqual(json.loads(stored)["messages"][0], payload["messages"][0])
        self.assertEqual(payload["messages"][-1]["content"], [image, image])
        self.assertNotIn("input", study_io.load_input(self.directory, 4, dict(raw=raw))["raw"])
        (self.directory / "request-2.json.gz").symlink_to(self.directory / raw["request_file"])
        turn = dict(raw={"request_file": "request-2.json.gz"})
        self.assertIs(study_io.load_input(self.directory, 2, turn), turn)
        with self.assertRaises(ValueError):
            study_io.store_request(self.directory, 1, "data:image/svg+xml;base64,QQ==")

    def test_tool_outputs_match_call_ids_and_can_arrive_out_of_order(self):
        calls = study_io.tool_calls(dict(tool_calls=[function("python", '{"code":"x=2"}', "one"),
                                                   function("view_image", "broken", "two")]))
        attach_results(calls, [dict(role="tool", tool_call_id="two",
                                    content=[dict(type="text", text="file"), dict(type="image_url")]),
                               dict(role="tool", tool_call_id="stale", content="ignore"),
                               dict(role="tool", tool_call_id="one", content="stdout")])
        self.assertEqual(calls[0]["arguments"], {"code": "x=2"})
        self.assertEqual(calls[0]["result"], "stdout")
        self.assertEqual(calls[1]["arguments"], {"raw":"broken"})
        self.assertEqual(calls[1]["result"], "file")
        self.assertEqual(calls[1]["summary"], "이미지 1장 반환")

    def test_model_boundary_uses_only_study_messages_and_tools(self):
        from vai_robotics.agentic.runtime.planners import Codex
        payload = dict(messages=[dict(role="system", content="Original system"), dict(role="user", content="goal"),
                                 dict(role="assistant", content="tool request"),
                                 dict(role="tool", content=[dict(type="text", text="stdout")])],
                       tools=[dict(type="function", function=dict(name="python", parameters={"type":"object"}))])
        with patch.object(codex_tools, "isolated_server") as isolated:
            study_io.complete(Codex("selected"), payload, Mock(), "high")
            server = isolated.return_value.__enter__.return_value
            self.assertEqual(server.start.call_args.args[:3], ("selected", "high", "Original system"))
            self.assertEqual(server.start.call_args.args[3][0]["name"], "python")
            _, _, inputs, history = server.query.call_args.args
            self.assertEqual(inputs, [dict(type="text", text="stdout")])
            self.assertEqual([h["content"][0]["text"] for h in history], ["goal", "tool request"])

    def test_rejected_decisions_and_tool_replies_do_not_bypass_limit(self):
        record = dict(turns=[], persistent=True, limits=dict(turns=3), robolab={"steps":0}, model_s=0.)
        trace = Transcript(self.directory, record, Mock(), Mock(), Mock(), Mock(), Mock())
        trace.configure(Mock(policy="agentic"), self.directory)
        trace.session = Mock()
        for i in range(3):
            trace.begin(dict(input=["view"]), "instructions", [dict(name="move")], thread="a")
            trace.finish(dict(content="", tool_calls=[function("move", "{}", str(i))]))
            trace.respond(dict(kind="result", payload=dict(status="rejected", error="unreachable")))
        with self.assertRaises(DecisionLimit):
            trace.respond(dict(kind="agentic", payload={}, options={}))
        with self.assertRaises(DecisionLimit):
            trace.begin({}, "", [])
        self.assertEqual(len(record["turns"]), 3)
        self.assertTrue(all(t["rejected"] == "unreachable" for t in record["turns"]))
        self.assertEqual([t["raw"]["resumed"] for t in record["turns"]], [False, True, True])
        self.assertFalse((self.directory / "request-4.json.gz").exists())

    def test_amp_startup_refusal_explains_gpu_usage_without_exposing_log(self):
        refusal = ("amp eval robolab: error: --gpus 0: refused, GPU 0 NVIDIA RTX GPU-private: "
                   "48.0 GiB, 11.5 GiB used: 11.5 GiB already in use (>= 4 GiB)")
        command = [sys.executable, "-c", f"import sys; print({refusal!r}, file=sys.stderr); sys.exit(2)"]
        with self.assertRaises(RuntimeError) as failure:
            runner._run_process(command, os.environ.copy(), self.directory, self.directory,
                                self.directory.parent, Mock(error=None), Mock())
        message = str(failure.exception)
        for value in ("GPU 0", "11.5 GiB", "4 GiB 미만"):
            self.assertIn(value, message)
        self.assertNotIn("GPU-private", message)
        self.assertNotIn("--check", message)

    def test_unrelated_usage_error_does_not_claim_gpu_is_busy(self):
        log = self.directory / "eval.log"
        log.write_text("amp eval robolab: error: unknown parameter private-value\n")
        message = runner._failure_message(2, log)
        self.assertIn("종료 코드 2", message)
        self.assertNotIn("private-value", message)
        log.write_text("amp eval robolab: error: nvidia-smi not found\n")
        self.assertIn("nvidia-smi", runner._failure_message(2, log))
        log.write_text("amp eval robolab: error: --gpus 0: no such GPU (1)\n")
        self.assertIn("GPU 0", runner._failure_message(2, log))

    def test_abort_preserves_original_reason_and_stops_a_detached_child(self):
        pid_file = self.directory / "child.pid"
        child = ("from pathlib import Path;import os,time;"
                 f"Path({str(pid_file)!r}).write_text(str(os.getpid()));time.sleep(15)")
        command = [sys.executable, "-c", "import subprocess,sys,time;"
                   f"subprocess.Popen([sys.executable, '-c', {child!r}],start_new_session=True);time.sleep(15)"]
        deadline = time.monotonic()+5

        def stop():
            if pid_file.is_file():
                raise Cancelled()
            if time.monotonic() > deadline:
                raise TimeoutError()

        with self.assertRaises(Cancelled):
            runner._run_process(command, os.environ.copy(), self.directory, self.directory,
                                self.directory.parent, Mock(error=None), stop)
        child_pid = int(pid_file.read_text())
        self.assertFalse(psutil.pid_exists(child_pid) and psutil.Process(child_pid).status() != psutil.STATUS_ZOMBIE)

    def test_cleanup_timeout_never_masks_user_stop(self):
        with patch.object(runner, "_stop", side_effect=subprocess.TimeoutExpired("cleanup", 1)), \
                patch.object(subprocess, "Popen") as process:
            process.return_value.poll.return_value = None
            with self.assertRaises(Cancelled):
                runner._run_process(["mock"], {}, self.directory, self.directory,
                                    self.directory.parent, Mock(error=None), Mock(side_effect=Cancelled()))

    def test_score_is_not_inferred_from_model_report(self):
        path = self.directory / "robolab/merged/only"
        path.mkdir(parents=True)
        score = dict(task_name="BowlStackingLeftOnRightTask", instruction="my test", success=False)
        record = dict(task=score["task_name"], instruction=score["instruction"], robolab={}, assessment="success")
        (path / "episode_results.jsonl").write_text(json.dumps(score))
        runner._score(self.directory, record)
        self.assertIs(record["benchmark_success"], False)
        record["instruction"] = "unrelated"
        with self.assertRaises(ValueError):
            runner._score(self.directory, record)


class LocalAPI(unittest.IsolatedAsyncioTestCase):
    async def test_openai_compatible_requests_and_chunked_tool_responses(self):
        sent = []
        calls = [function("python", '{"code":"x"}', "one"), function("finish_episode", "{}", "two")]

        async def provider(request):
            payload = await request.json()
            sent.append((payload, request.headers.get("Authorization")))
            if not payload["stream"]:
                message = dict(role="assistant", content=None, reasoning_content="hidden", tool_calls=calls)
                return web.json_response(dict(choices=[dict(message=message)], usage={"total_tokens": 6}))
            response = web.StreamResponse(headers={"Content-Type":"text/event-stream"})
            await response.prepare(request)
            messages = list(bridge.sse(dict(role="assistant", content=None, tool_calls=calls),
                                       {"total_tokens": 6}, "study"))
            event = json.loads(messages[0][6:])
            event["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] = '{"code":'
            rest = dict(choices=[dict(delta=dict(tool_calls=[dict(index=0, function=dict(arguments='"x"}'))]))])
            await response.write(("data: "+json.dumps(event)+"\n\ndata: "+json.dumps(rest)+"\n\n").encode())
            for line in messages[1:]:
                await response.write(line)
            return response

        app = web.Application()
        app.router.add_post("/v1/chat/completions", provider)
        server = await self.enterAsyncContext(TestServer(app))
        planner = ChatCompletions("study", str(server.make_url("/v1")))
        for stream in (False, True):
            payload = dict(model="study", messages=[dict(role="user", content="task")], tools=[], stream=stream)
            with patch.dict(os.environ, AI_WORKER_API_KEY="test-only"):
                reply, usage = await study_io._chat(planner, payload)
            self.assertEqual(reply, dict(role="assistant",content=None,tool_calls=calls))
            self.assertEqual(usage, dict(total_tokens=6))
            self.assertEqual(sent[-1], (payload, "Bearer test-only"))
            self.assertNotIn("test-only", json.dumps(payload))
