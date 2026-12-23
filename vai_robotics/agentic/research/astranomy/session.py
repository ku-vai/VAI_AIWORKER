"""Observe the pinned Agent-EEF Codex session without adding model instructions."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import time

from ...runtime.planners import LOCAL_CLI


def local_input(block, workspace):
    if block.get("type") != "localImage":
        return block
    path = Path(block["path"]).resolve()
    if not path.is_relative_to(workspace.resolve()):
        raise ValueError("NVIDIA 관측 이미지가 현재 실행 폴더 바깥에 있습니다.")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = "png" if path.suffix == ".png" else "jpeg"
    return dict(block, path=f"data:image/{mime};base64,{data}")


class ObservedTransport:
    """Pass every request and response through the upstream transport. Record only public I/O."""

    def __init__(self, transport, trace):
        self.transport = transport
        self.trace = trace
        self.history = []
        self.calls = {}
        with (transport.workspace / "rpc_in.jsonl").open() as stream:
            self.setup = next(item["params"] for line in stream
                              if (item := json.loads(line)).get("method") == "thread/start")

    def request(self, method, params, timeout):
        if method == "thread/inject_items":
            self.history = [item for item in params["items"] if item.get("type") != "reasoning"]
        if method == "turn/start":
            inputs = [local_input(b, self.transport.workspace) for b in params["input"]]
            system = self.setup["baseInstructions"]
            tools = self.setup["dynamicTools"]
            payload = dict(baseInstructions=system, developerInstructions=self.setup["developerInstructions"],
                           dynamicTools=tools, history=self.history, input=inputs, model=params["model"],
                           effort=params["effort"])
            self.trace.begin(payload, system, tools, thread=params["threadId"])
        return self.transport.request(method, params, timeout)

    def next_message(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            self.trace.check()
            try:
                msg = self.transport.next_message(min(.2, max(0, deadline-time.monotonic())))
                break
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise
        if msg.get("method") == "item/agentMessage/delta":
            self.trace.text.append(msg["params"]["delta"])
        if msg.get("method") == "item/tool/call":
            params = msg["params"]
            args = params["arguments"]
            call = dict(name=params["tool"], id=params["callId"], arguments=args)
            self.calls[msg["id"]] = call
            self.trace.call(call)
        return msg

    def reply(self, identifier, result):
        call = self.calls.pop(identifier, None)
        if call is not None:
            contents = result.get("contentItems", [])
            call["result"] = "\n".join(c["text"] for c in contents if c.get("type") == "inputText")
            images = [c["imageUrl"] for c in contents if c.get("type") == "inputImage"]
            if images:
                self.trace.returned_images(call, images)
            self.trace.publish(self.trace.turn)
        self.transport.reply(identifier, result)

    def close(self):
        self.transport.close()


def codex_session(trace, workspace, options):
    from policies.ai_native.agentic.session import CodexAgentEEFSession
    from policies.ai_native.agentic.specs import make_droid_spec

    class RecordedSession(CodexAgentEEFSession):
        def _new_session(self):
            current = super()._new_session()
            # The checkout names one reference model. The operator's selection is
            # deliberately varied here and recorded separately from that reference.
            current.model = trace.planner.model
            start = current._start

            def observed_start():
                details = start()
                if not isinstance(current.transport, ObservedTransport):
                    current.transport = ObservedTransport(current.transport, trace)
                return details

            current._start = observed_start
            return current

    p = trace.preset
    cli = os.getenv("AI_WORKER_CODEX", str(LOCAL_CLI) if LOCAL_CLI.is_file() else "codex")
    return RecordedSession(spec=make_droid_spec(), model_id=f"{p.model}-{p.effort}",
                           allow_model_requests=True, memory_root=workspace,
                           command=[cli, "app-server", "--stdio", "--disable", "apps", "--disable", "plugins"],
                           options=options, image_size=p.spec()["image_size"][0], prompt_family=p.geometry)
