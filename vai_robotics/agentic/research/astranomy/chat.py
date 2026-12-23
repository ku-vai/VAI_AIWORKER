"""Chat Completions adapter for the published Agent-EEF observations and tools.

This explicit replay provider is a separate experimental condition. The Codex
path uses the upstream thread and the upstream memory tools directly.
"""
from ...runtime import study_io


def _message_input(blocks):
    parts = []
    for block in blocks:
        if block["type"] in ("text", "input_text", "inputText", "output_text"):
            parts.append({"type": "text", "text": block["text"]})
        else:
            url = block.get("imageUrl") or block.get("image_url")
            if not url:
                url = f"data:{block['mimeType']};base64,{block['data']}"
            parts.append({"type": "image_url", "image_url": {"url": url, "detail": "high"}})
    return parts


def _history(items):
    for item in items:
        kind = item["type"]
        if kind == "message":
            yield dict(role=item["role"], content=_message_input(item["content"]))
        elif kind == "function_call":
            function = dict(name=item["name"], arguments=item["arguments"])
            yield dict(role="assistant", content=None, tool_calls=[
                dict(type="function", id=item["call_id"], function=function)])
        elif kind == "function_call_output":
            yield dict(role="tool", tool_call_id=item["call_id"], content=item["output"])


class ChatSession:
    def __init__(self, trace, workspace, options):
        from policies.ai_native.agentic.app_server import EpisodeMemory, memory_tool_specs
        from policies.ai_native.agentic.history_channels import ChannelHistory
        from policies.ai_native.agentic.joint_actions import action_tools
        from policies.ai_native.agentic.specs import make_droid_spec
        self.trace, self.options = trace, options
        self.spec = make_droid_spec()
        self.last_metadata = {}
        self.previous = []
        self.memory = EpisodeMemory(workspace, policy="agent-eef-droid", episode_idx=0, env_id=0)
        self.channels = (ChannelHistory(text=options.history_text, images=options.history_images)
                         if options.history_channels else None)
        self.tools = action_tools(self.spec, options)
        self.action_names = frozenset(t["function"]["name"] for t in self.tools)
        if options.memory_tools:
            self.tools += [dict(type="function", function=dict(
                name=t["name"], description=t["description"], parameters=t["inputSchema"]))
                for t in memory_tool_specs()]

    def query(self, request):
        from policies.ai_native.agentic.app_server import MAX_MEMORY_CALLS_PER_TURN, MemoryToolError
        from policies.ai_native.agentic.history_channels import ACTION_ACK
        from policies.ai_native.agentic.session import observation_blocks

        trace, p = self.trace, self.trace.preset
        blocks = observation_blocks(request, spec=self.spec, image_size=p.spec()["image_size"][0],
                                    include_goal=not self.previous, options=self.options)
        self.memory.record_prompt(blocks)
        messages = self.previous.copy()
        if self.channels:
            self.channels.select(request["policy"]["input"]["control_steps"])
            messages = list(_history(self.channels.items))
        messages.append(dict(role="user", content=_message_input(blocks)))
        for _ in range(MAX_MEMORY_CALLS_PER_TURN+1):
            payload = dict(model=trace.planner.model, messages=messages, tools=self.tools,
                           tool_choice="required", reasoning_effort=p.effort)
            trace.begin(payload, blocks[0]["text"], self.tools)
            reply, usage = study_io.complete(trace.planner, payload, trace.check, p.effort)
            trace.finish(reply, usage)
            messages.append(reply)
            calls = trace.turn["tool_calls"]
            if len(calls) != 1:
                raise ValueError("Agentic 응답에는 한 번에 한 도구 호출이 필요합니다.")
            call, = calls
            name, args = call["name"], call["arguments"]
            if name in self.action_names:
                messages.append(dict(role="tool", tool_call_id=call["id"], content=ACTION_ACK))
                if self.channels:
                    generated = []
                    if reply.get("content"):
                        generated.append(dict(type="message", role="assistant", content=[
                            dict(type="output_text", text=reply["content"])]))
                    generated.extend([
                        dict(type="function_call", name=name, arguments=study_io.stringify(args), call_id=call["id"]),
                        dict(type="function_call_output", call_id=call["id"], output=ACTION_ACK)])
                    self.channels.append(blocks, generated, self.action_names)
                elif self.options.persistent_history:
                    self.previous = messages
                return name, args
            if not self.options.memory_tools:
                raise ValueError("이 정책은 기억 도구를 지원하지 않습니다.")
            try:
                result = self.memory.call(name, args)
            except MemoryToolError as exc:
                result = [dict(type="inputText", text=str(exc))]
            call["result"] = "\n".join(c["text"] for c in result if c["type"] == "inputText")
            trace.publish(trace.turn)
            messages.append(dict(role="tool", tool_call_id=call["id"], content=_message_input(result)))
        raise ValueError("관측 이력 조회 한도에 도달했습니다.")

    def record_host_result(self, payload):
        self.memory.record_event("host_result", payload)

    def close(self):
        self.previous.clear()
