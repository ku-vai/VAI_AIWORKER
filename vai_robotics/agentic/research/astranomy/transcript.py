"""Record native Direct requests and Agent-EEF decisions as dashboard turns."""
import base64
from dataclasses import fields
import time

import cv2
import numpy as np

from ...runtime import study_io
from ...runtime.planners import Codex
from ..episode import Episode
from .session import codex_session


class DecisionLimit(Exception):
    """The dashboard budget includes policy retries that the client does not count."""


class Transcript(Episode):
    def configure(self, preset, memory):
        self.preset, self.memory = preset, memory
        self.session = self.turn = None
        self.text = []
        if preset.policy == "agentic":
            self.action_kind = "droid_joints"

    def begin(self, payload, system, tools, *, thread=None):
        self.check()
        record = self.record
        if len(record["turns"]) >= record["limits"]["turns"]:
            raise DecisionLimit()
        record.update(prompt=system, schema=tools)
        number = len(record["turns"]) + 1
        images, raw = study_io.store_request(self.folder, number, payload)
        if thread:
            raw.update(thread_id=thread, resumed=number > 1 and record["persistent"])
        self.text = []
        self.turn = dict(images=images, raw=raw, start=self.rec.elapsed(), control_step=self.episode["steps"],
                         tool_calls=[], context=dict(tools=[t.get("function", t)["name"] for t in tools]))
        self.begin_turn(self.turn)
        self.started = time.monotonic()

    def call(self, call):
        self.turn["tool_calls"].append(call)
        self.publish(self.turn)

    def returned_images(self, call, images):
        files, _ = study_io.store_request(self.folder, None, images)
        self.turn["images"].extend(files)
        call.update(summary=f"이미지 {len(files)}장 반환", images=files)

    def finish(self, message, usage=None):
        self.check()
        turn = self.turn
        turn["model_s"] = time.monotonic() - self.started
        self.record["model_s"] += turn["model_s"]
        turn["raw"]["output"] = study_io.stringify(message)
        if usage:
            turn["raw"]["usage"] = usage
        turn["proposal"] = message
        if not turn["tool_calls"]:
            turn["tool_calls"] = study_io.tool_calls(message)
        text = message.get("content") or ""
        for call in turn["tool_calls"]:
            if isinstance(call["arguments"], dict):
                text = text or str(call["arguments"].get("reason", ""))
        turn["plan"] = dict(message=text[:600], actions=[])
        self.publish(turn, reply=True, phase="checking", message=text[:600])

    def _direct(self, payload):
        payload["model"] = self.planner.model
        self.begin(payload, payload["messages"][0]["content"], payload["tools"])
        message, usage = study_io.complete(self.planner, payload, self.check, self.preset.effort)
        self.finish(message, usage)
        return dict(model=self.planner.model, choices=[dict(index=0, message=message,
                    finish_reason="tool_calls" if message.get("tool_calls") else "stop")], usage=usage)

    def _agentic(self, payload, values):
        from policies.ai_native.agentic.runtime_options import RuntimeOptions
        if self.session is None:
            if values.get("observation_offsets") is not None:
                values["observation_offsets"] = tuple(values["observation_offsets"])
            options = RuntimeOptions(**{f.name: values[f.name] for f in fields(RuntimeOptions)})
            if isinstance(self.planner, Codex):
                self.session = codex_session(self, self.memory, options)
            else:
                from .chat import ChatSession
                self.session = ChatSession(self, self.memory, options)
        for obs in payload["observations"]:
            for name, encoded in obs["images"].items():
                data = np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8)
                obs["images"][name] = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        name, arguments = self.session.query(payload)
        meta = self.session.last_metadata
        if isinstance(self.planner, Codex):
            calls = [{k: c[k] for k in ("id", "name", "arguments")} for c in self.turn["tool_calls"]]
            self.finish(dict(content="".join(self.text), tool_calls=calls), meta.get("token_usage"))
        return dict(name=name, arguments=arguments,
                    metadata={k: meta[k] for k in ("token_usage", "timing", "usage_updates") if k in meta})

    def respond(self, event):
        self.check()
        kind, payload = event["kind"], event.get("payload")
        if kind in ("agentic", "direct") and len(self.record["turns"]) >= self.record["limits"]["turns"]:
            raise DecisionLimit()
        if kind == "direct" and self.preset.policy == "direct":
            return self._direct(payload)
        if kind == "agentic" and self.preset.policy == "agentic":
            return self._agentic(payload, event["options"])
        if kind == "result":
            self.session.record_host_result(payload)
            if self.turn:
                self.turn.setdefault("host_results", []).append(payload)
                if payload.get("status") == "rejected":
                    self.turn["rejected"] = payload.get("error")
                self.publish(self.turn)
            return {}
        if kind == "limit":
            self.record["stop_reason"] = "turn_limit"
            self.update(phase="evaluating")
            return {}
        raise ValueError("알 수 없는 NVIDIA 정책 요청입니다.")
