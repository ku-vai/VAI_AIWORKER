"""Observe AMP's public model requests, tool replies and DROID state transitions."""
from __future__ import annotations

from contextlib import ExitStack
import time

from ..episode import Episode
from ...runtime import codex_tools, study_io
from ...runtime.planners import Codex


def result_text(content):
    if isinstance(content, str):
        return content
    return "\n".join(b["text"] for b in content if b["type"] == "text")


def attach_results(calls, messages):
    # Match by ID. Older messages may be compacted, and a model can return several tools.
    results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
    for call in calls:
        content = results.get(call["id"])
        if content is None:
            continue
        call["result"] = result_text(content)
        if isinstance(content, list):
            count = sum(b.get("type") == "image_url" for b in content)
            if count:
                call["summary"] = f"이미지 {count}장 반환"


def latest_input(messages):
    """AMP can compact older exchanges and append a separate end-of-episode notice."""
    start = len(messages)
    while start and messages[start-1]["role"] in ("tool", "user"):
        start -= 1
    current = messages[start:]
    if not current or any(m["role"] != "user" for m in current[1:]):
        raise ValueError("AMP의 최신 입력과 도구 결과 순서를 확인하세요.")
    return current


class Transcript(Episode):
    def __enter__(self):
        # The AMP HTTP bridge uses a new request handler for every call. The
        # App Server belongs to the episode, including the final report phase.
        self.resources = ExitStack()
        self.codex = None
        self.reporting = False
        return self

    def __exit__(self, *exc):
        self.resources.close()

    def report_accepted(self):
        # There will be no more HTTP calls. Close the pending tool before Code
        # Mode can resume on its own while Isaac runs the remaining scoring steps.
        with self.lock:
            self.reporting = False
            self.resources.close()

    def _continue_codex(self, current, effort):
        first = current[0]
        content = [block for message in current for block in codex_tools.blocks(message)]
        if first["role"] == "tool":
            # ml-amp's OpenAI Chat transport prefixes failed tool outputs.
            failed = result_text(first["content"]).startswith("[the tool call failed]")
            return self.codex.reply(first["tool_call_id"], content, success=not failed)
        # Initial instruction, or AMP's nudge after a completed text-only turn.
        return self.codex.query(self.planner.model, effort, content, [])

    def respond(self, payload):
        self.check()
        with self.lock:
            record, turns = self.record, self.record["turns"]
            messages = payload["messages"]
            schema = payload.get("tools", [])
            effort = record["amp1"]["effort"]
            if not turns and isinstance(self.planner, Codex):
                self.codex = self.resources.enter_context(codex_tools.isolated_server(self.check))
            current = latest_input(messages) if self.codex else messages
            if turns:
                attach_results(turns[-1].get("tool_calls", []), current)
                self.publish(turns[-1])
            else:
                if harness := record["amp1"].get("harness"):
                    from .policy import load

                    policy = load(harness)
                    policy.verify(messages, schema)
                    record["amp1"].update(policy.metadata)
                record.update(prompt=messages[0]["content"], schema=schema)
                if self.codex:
                    if messages[0]["role"] != "system" or current[0]["role"] != "user":
                        raise ValueError("AMP의 최초 시스템 지침 또는 작업 입력이 누락되었습니다.")
                    self.codex.start(self.planner.model, effort, record["prompt"], codex_tools.dynamic_tools(schema))
            # Use the model configured by the operator, never a name from an incoming request.
            payload["model"] = self.planner.model
            request = payload
            if self.codex and turns:
                # The thread already has the prompt, tool definitions and previous images.
                request = dict(model=self.planner.model, messages=current)
            images, raw = study_io.store_request(self.folder, len(turns)+1, request)
            if self.codex:
                raw.update(thread_id=self.codex.thread, resumed=bool(turns))
            turn = dict(images=images, raw=raw, start=self.rec.elapsed(), control_step=self.episode["steps"],
                        context=dict(roles=[m["role"] for m in request["messages"]],
                                     tools=[t["function"]["name"] for t in schema]))
            self.begin_turn(turn)
            started = time.monotonic()
            try:
                if self.codex:
                    message, usage = self._continue_codex(current, effort), None
                else:
                    message, usage = study_io.complete(self.planner, payload, self.check, effort)
            finally:
                turn["model_s"] = time.monotonic() - started
                record["model_s"] += turn["model_s"]
            self.check()
            raw["output"] = study_io.stringify(message)
            if usage:
                raw["usage"] = usage
            calls = turn["tool_calls"] = study_io.tool_calls(message)
            turn["proposal"] = message
            text = message.get("content") or ""
            for call in calls:
                if call["name"] == "submit_report" and isinstance(call["arguments"], dict):
                    outcome = call["arguments"].get("outcome_belief")
                    if isinstance(outcome, str):
                        record["assessment"] = outcome
                if call["name"] == "finish_episode" and isinstance(call["arguments"], dict):
                    text = text or str(call["arguments"].get("reason", ""))
            turn["plan"] = dict(message=text[:600], actions=[])
            self.reporting = any(c["name"] == "submit_report" for c in calls)
            phase = "evaluating" if self.reporting else "tools" if calls else "planning"
            self.publish(turn, reply=True, phase=phase, message=text[:600])
            return message, usage
