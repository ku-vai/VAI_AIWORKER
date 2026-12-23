"""One reproducible policy episode, including public requests, replies and executed actions."""

from __future__ import annotations

import base64
import time
from contextlib import ExitStack

from ...runtime import codex_tools, study_io
from ...runtime.planners import ChatCompletions, Codex, TextPlanner


class LimitReached(Exception):
    """A normal end condition, not a hardware or model failure."""


def image_block(data, fmt="jpeg"):
    url = "data:image/" + fmt + ";base64," + base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def text_block(text):
    return {"type": "text", "text": text}


def trim_images(messages, max_images=80, max_encoded=18_000_000):
    """When an API replay fills up, retain the image paths for later view_image calls."""
    images = []
    for message in messages:
        blocks = message.get("content")
        if message["role"] != "tool" or not isinstance(blocks, list):
            continue
        label = ""
        for i, block in enumerate(blocks):
            if block["type"] == "text":
                label = block["text"].removeprefix("image ").split(" ", 1)[0].rstrip(":")
            if block["type"] == "image_url":
                size = len(block["image_url"]["url"].partition(",")[2])
                images.append((blocks, i, label, size))
    size = sum(row[-1] for row in images)
    if len(images) <= max_images and size <= max_encoded:
        return 0
    count = 0
    for blocks, i, label, amount in images:
        if len(images) - count <= max_images * 3 // 4 and size <= max_encoded * 3 // 4:
            break
        blocks[i] = text_block(f"Earlier image omitted. Use view_image with {label} to open it again.")
        count += 1
        size -= amount
    return count


class Session:
    def __init__(self, folder, record, planner, rec, check, publish, update, stop):
        self.folder, self.record, self.planner, self.rec = folder, record, planner, rec
        self.check, self.publish, self.update, self.stop = check, publish, update, stop
        self.turns = record["turns"]
        self.actions = []
        self.stack = ExitStack()
        self.server = None
        self.messages = []
        self.effort = next(
            (record[k]["effort"] for k in ("amp1", "research", "baseline") if "effort" in record.get(k, {})),
            "high",
        )
        self.options = record.get("configuration", {}).get("parameters", {})

    def __enter__(self):
        return self

    def __exit__(self, exc, value, tb):
        self.stack.close()
        return exc is LimitReached

    @property
    def turns_left(self):
        return self.record["limits"]["turns"] - len(self.turns)

    @property
    def steps_left(self):
        return self.record["limits"]["steps"] - len(self.actions)

    def end(self, reason):
        self.record["stop_reason"] = reason
        raise LimitReached()

    def begin(self, raw, images, context, *, schema=None, views=()):
        self.check()
        if self.turns_left <= 0:
            self.end("turn_limit")
        info = {
            "raw": raw,
            "images": images,
            "image_views": list(views),
            "context": context,
            "start": self.rec.elapsed(),
            "control_step": len(self.actions),
        }
        if schema is not None:
            info["schema"] = schema
        self.turns.append(info)
        self.publish(
            info,
            phase="planning",
            turn=len(self.turns),
            step=None,
            executed=len(self.actions),
            message="",
            study_request={k: self.record[k] for k in ("prompt", "schema", "limits")},
        )
        return info

    def generate(self, info, fn):
        self.check()
        t = time.monotonic()
        try:
            answer = fn()
        finally:
            info["model_s"] = time.monotonic() - t
            self.record["model_s"] += info["model_s"]
            self.publish(info)
        self.check()
        info["proposal"] = answer
        info["raw"].setdefault("output", study_io.stringify(answer))
        return answer

    def answered(self, info, message):
        info["plan"] = {"message": str(message or "")[:600], "actions": []}
        self.publish(info, reply=True, phase="tools", message=info["plan"]["message"])

    def ask(self, prompt, schema, *, role, frames=None, context=None):
        """An independent structured call, with only the history chosen by this study."""
        if not self.turns:
            self.record.update(prompt=prompt, schema=schema)
        frames = frames or {}
        images = [study_io.store_image(self.folder, data) for data in frames.values()]
        raw = {
            "format": "structured",
            "input": self.planner.input_text(prompt, schema) if isinstance(self.planner, TextPlanner) else prompt,
        }
        info = self.begin(raw, images, dict(context or {}, role=role), views=frames, schema=schema)
        opts = {"schema": schema}
        if isinstance(self.planner, TextPlanner):
            opts.update(raw=raw, effort=self.effort)
        reply = self.generate(
            info, lambda: self.planner(prompt, list(frames.values()) or None, self.stop, **opts)
        )
        info["tool_calls"] = [{"name": role, "arguments": reply}]
        self.answered(info, reply.get("message") or role if isinstance(reply, dict) else role)
        return reply

    def feedback(self, result, *, turn=None, summary=None):
        info = turn or self.turns[-1]
        call = info["tool_calls"][-1]
        call["result"] = result if isinstance(result, str) else study_io.stringify(result)
        if summary:
            call["summary"] = summary
        self.publish(info, executed=len(self.actions), actions=self.actions.copy())

    def completion(self, payload, *, role):
        """Keep the original completion contract for providers that support it."""
        from .completion import request

        payload = dict(payload, model=self.planner.model)
        if not self.turns:
            self.record.update(
                prompt=payload["prompt"]
                if isinstance(payload["prompt"], str)
                else "Candidate continuation scoring",
                schema={},
            )
        _, raw = study_io.store_request(self.folder, len(self.turns) + 1, payload)
        info = self.begin(raw, [], {"role": role})
        response = self.generate(info, lambda: study_io.checked(request(self.planner, payload), self.check))
        info["tool_calls"] = [{"name": role, "arguments": {}}]
        self.answered(info, role)
        return response["choices"]

    def _turn(self, incoming, failed, payload):
        if self.server:
            msg = incoming[0]
            blocks = [b for m in incoming for b in codex_tools.blocks(m)]
            if msg["role"] == "tool":
                if len(incoming) != 1:
                    raise ValueError("Codex 요청 한 건에 해당하는 도구 결과가 필요합니다.")
                return self.server.reply(msg["tool_call_id"], blocks, success=not failed)
            return self.server.query(self.planner.model, self.effort, blocks, [])
        if isinstance(self.planner, ChatCompletions):
            answer, usage = study_io.complete(self.planner, payload, self.check, self.effort)
            if usage:
                self.turns[-1]["raw"]["usage"] = usage
            return answer
        # An in-process backend for deterministic tests and research replays.
        return self.planner(payload, None, self.stop, schema=payload["tools"])

    def converse(self, incoming, *, views=(), failed=False):
        """Use a single Codex thread or a faithful tool-call replay for a chat endpoint."""
        self.check()
        if not self.turns_left:
            self.end("turn_limit")
        initial = not self.turns
        prompt, tools = self.record["prompt"], self.record["schema"]
        if initial:
            self.messages = [{"role": "system", "content": prompt}]
            if isinstance(self.planner, Codex):
                self.server = self.stack.enter_context(codex_tools.isolated_server(self.check))
                self.server.start(self.planner.model, self.effort, prompt, codex_tools.dynamic_tools(tools))
        self.messages.extend(incoming)
        omitted = 0 if self.server else trim_images(self.messages)
        request = {"model": self.record["model"], "messages": list(self.messages), "tools": tools}
        if self.server and not initial:
            request = {"model": self.record["model"], "messages": incoming}
        images, raw = study_io.store_request(self.folder, len(self.turns) + 1, request)
        if self.server:
            raw.update(thread_id=self.server.thread, resumed=not initial)
        new = min(len(images), len(views))
        # Replayed frames remain in the raw request but are never labelled as fresh observations.
        info = self.begin(
            raw,
            images[-new:] if new else [],
            {
                "roles": [m["role"] for m in request["messages"]],
                "replayed_images": len(images) - new,
                "omitted_images": omitted,
                "tools": [t["function"]["name"] for t in tools],
            },
            views=views[-new:] if new else [],
        )
        reply = self.generate(info, lambda: self._turn(incoming, failed, request))
        if not isinstance(reply, dict) or reply.get("role") != "assistant":
            raise ValueError("AMP1 모델 응답에서 assistant 메시지를 찾을 수 없습니다.")
        if self.server:
            self.messages.clear()
        else:
            self.messages.append(reply)
        info["tool_calls"] = study_io.tool_calls(reply)
        self.answered(info, reply.get("content"))
        return info
