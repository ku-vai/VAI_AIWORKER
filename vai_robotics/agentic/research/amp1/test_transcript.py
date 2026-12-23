"""AMP's Chat bridge, including native and Code Mode Codex tool responses."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from ...runtime import codex_tools, study_io
from ...runtime.planners import Cancelled, ChatCompletions, Codex
from .runner import _report_accepted
from .transcript import Transcript


IMAGE = "data:image/jpeg;base64,YWJj"
TOOLS = ["python", "view_image", "finish_episode", "submit_report"]


def payload():
    return dict(model="ignored", messages=[dict(role="system", content="AMP"), dict(role="user", content="start")],
                tools=[dict(function=dict(name=name, parameters={})) for name in TOOLS])


def tool_result(data, identifier, content):
    data["messages"].extend([dict(role="assistant", content="<tool_call>old request</tool_call>"),
                             dict(role="tool", tool_call_id=identifier, content=content)])


def tool(rpc_id, identifier, name="python"):
    return dict(id=rpc_id, method="item/tool/call",
                params=dict(threadId="test", turnId="t", tool=name, callId=identifier, arguments={}))


class AmpTranscript(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.record = dict(limits={"turns": 600}, amp1={"effort": "high"}, turns=[], model_s=0.,
                           robolab={"steps": 0})
        self.requests = []
        self.responses = []
        self.publish = Mock()
        self.check = Mock()
        self.process = self.enterContext(patch.object(codex_tools.subprocess, "Popen"))
        self.enterContext(patch.object(codex_tools.AppServer, "_read"))
        self.enterContext(patch.object(codex_tools.AppServer, "send", autospec=True, side_effect=self.rpc))

    def rpc(self, server, **msg):
        self.requests.append(msg)
        if "method" in msg and "id" in msg:
            result = {"thread/start": {"thread": {"id": "test"}}, "turn/start": {"turn": {"id": "t"}}}
            server.inbox.put(dict(id=msg["id"], result=result.get(msg["method"], {})))
        if msg.get("method") == "turn/start" or "result" in msg:
            for response in self.responses.pop(0):
                server.inbox.put(response)

    def trace(self, planner=None):
        rec = Mock()
        rec.elapsed.return_value = 0.
        return Transcript(self.folder, self.record, planner or Codex("selected"), rec, self.check, self.publish, Mock())

    def test_live_thread_links_native_results_images_and_report(self):
        self.responses = [[tool(0, "a")], [tool(4, "b", "finish_episode")], [tool(6, "c", "submit_report")]]
        data = payload()
        with self.trace() as trace:
            message, _ = trace.respond(data)
            self.assertEqual(message["tool_calls"][0]["id"], "a")
            self.assertFalse(any("result" in msg for msg in self.requests))
            tool_result(data, "a", [dict(type="text", text="wrist"), dict(type="image_url", image_url={"url": IMAGE})])
            trace.respond(data)
            # Even if AMP has trimmed the transcript, the live tool ID still matches.
            data = payload()
            tool_result(data, "b", "episode over")
            data["messages"].append(dict(role="user", content="report now"))
            trace.respond(data)
            self.assertTrue(trace.reporting)
            trace.report_accepted()
            self.process.return_value.stdin.close.assert_called_once()
        self.process.assert_called_once()
        self.process.return_value.stdin.close.assert_called_once()
        self.assertEqual([m.get("method") for m in self.requests],
                         ["initialize", "initialized", "thread/start", "turn/start", None, None])
        self.assertEqual(self.requests[2]["params"]["model"], "selected")
        self.assertEqual(self.requests[4], dict(id=0, result=dict(success=True, contentItems=[
            dict(type="inputText", text="wrist"), dict(type="inputImage", imageUrl=IMAGE)])))
        self.assertEqual([b["text"] for b in self.requests[5]["result"]["contentItems"]], ["episode over", "report now"])
        turns = self.record["turns"]
        self.assertEqual([t["raw"]["thread_id"] for t in turns], ["test"] * 3)
        self.assertEqual([t["raw"]["resumed"] for t in turns], [False, True, True])
        self.assertEqual([len(t["images"]) for t in turns], [0, 1, 0])
        self.assertEqual(turns[0]["tool_calls"][0]["result"], "wrist")
        self.assertEqual([x.kwargs["phase"] for x in self.publish.call_args_list if x.kwargs.get("reply")],
                         ["tools", "tools", "evaluating"])
        stored = json.loads(study_io.load_input(self.folder, 3, turns[2])["raw"]["input"])
        self.assertEqual(stored["messages"], data["messages"][-2:])

    def test_code_mode_pixels_never_become_base64_text_or_lose_queued_calls(self):
        self.responses = [[tool(0, "exec-one"), tool(1, "exec-two")], [], [tool(2, "exec-three")]]
        data = payload()
        with self.trace() as trace:
            trace.respond(data)
            tool_result(data, "exec-one", [dict(type="image_url", image_url={"url": IMAGE}),
                                           dict(type="text", text="camera")])
            message, _ = trace.respond(data)
            self.assertEqual(message["tool_calls"][0]["id"], "exec-two")
            tool_result(data, "exec-two", "[the tool call failed]\ntry again")
            trace.respond(data)
        injection, first, second = self.requests[-3:]
        self.assertEqual(injection["method"], "thread/inject_items")
        self.assertEqual(injection["params"]["items"][0]["content"], [dict(type="input_image", image_url=IMAGE)])
        self.assertEqual(first["result"]["contentItems"], [dict(type="inputText", text="camera")])
        self.assertFalse(second["result"]["success"])
        self.assertEqual([first["id"], second["id"]], [0, 1])
        self.assertEqual(len(self.record["turns"][-1]["images"]), 0)

    def test_wrong_call_id_cannot_acknowledge_another_call(self):
        self.responses = [[tool(0, "new")]]
        with self.assertRaisesRegex(ValueError, "결과 ID"), self.trace() as trace:
            data = payload()
            trace.respond(data)
            tool_result(data, "stale", "ignored")
            trace.respond(data)
        self.assertFalse(any("result" in msg for msg in self.requests))
        self.process.return_value.stdin.close.assert_called_once()

    def test_nudge_after_text_continues_same_thread_and_cancel_closes_pending_call(self):
        self.responses = [[dict(method="turn/completed", params=dict(turn=dict(id="t", status="completed")))],
                          [tool(0, "a")]]
        with self.assertRaises(Cancelled), self.trace() as trace:
            data = payload()
            trace.respond(data)
            data["messages"] += [dict(role="assistant", content=""), dict(role="user", content="continue")]
            trace.respond(data)
            self.check.side_effect = Cancelled
            tool_result(data, "a", "late")
            trace.respond(data)
        methods = [msg.get("method") for msg in self.requests]
        self.assertEqual(methods.count("thread/start"), 1)
        self.assertEqual(methods.count("turn/start"), 2)
        self.assertEqual(self.requests[-1]["params"]["input"], [dict(type="text", text="continue")])
        self.process.return_value.stdin.close.assert_called_once()

    def test_api_still_gets_full_transcript(self):
        data = payload()
        api = ChatCompletions("custom", "http://localhost")
        answer = dict(role="assistant", content=None, tool_calls=[dict(id="a", function=dict(name="python", arguments="{}"))])
        with self.trace(api) as trace, patch.object(study_io, "complete", return_value=(answer, None)) as complete:
            trace.respond(data)
            tool_result(data, "a", "done")
            trace.respond(data)
        self.assertEqual([m["role"] for m in complete.call_args.args[1]["messages"]], ["system", "user", "assistant", "tool"])
        self.process.assert_not_called()

    def test_only_confirmed_report_ends_session(self):
        path = self.folder / "arm/agentic/episodes/_live_1/trace/agent.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text('{"kind":"agent.tool.result","data":{"is_error":true}}\n{"kind":"agent.run.end"')
        self.assertFalse(_report_accepted(self.folder))
        path.write_text("x"*10000 + '\n{"kind":"agent.run.end","data":{"end_reason":"report"}}\n')
        self.assertTrue(_report_accepted(self.folder))
