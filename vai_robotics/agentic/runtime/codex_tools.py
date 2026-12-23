"""Codex App Server transport for study-defined messages and function schemas.

The study owns the prompt, history and tools. The adapter never executes model code
or acknowledges a proposal as executed. Event streams are ephemeral.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import tempfile
import threading
import time

from .planners import LOCAL_CLI


def dynamic_tools(tools):
    return [dict(type="function", name=f["name"], description=f.get("description", ""),
                 inputSchema=f["parameters"], deferLoading=False)
            for tool in tools for f in [tool["function"]]]


def blocks(message, *, history=False):
    """Represent the same text and images in App Server's two input formats."""
    parts = message["content"]
    if isinstance(parts, str):
        parts = [dict(type="text", text=parts)]
    content = []
    for part in parts:
        if part["type"] == "text":
            text = "output_text" if message["role"] == "assistant" else "input_text"
            content.append(dict(type=text if history else "text", text=part["text"]))
        elif part["type"] == "image_url":
            url = part["image_url"]["url"]
            if not url.startswith("data:image/"):
                raise ValueError("로컬로 제공된 관측 이미지만 사용할 수 있습니다.")
            if history:
                content.append(dict(type="input_image", image_url=url))
            else:
                content.append(dict(type="image", url=url))
        else:
            raise ValueError("지원하지 않는 Codex 입력 형식입니다.")
    return content


def history_items(messages):
    # Only for isolated requests. Live tools use the pending JSON-RPC exchange.
    return [dict(type="message", role="assistant" if m["role"] == "assistant" else "user",
                 content=blocks(m, history=True)) for m in messages]


class AppServer:
    """One local stdio connection. No rpc logs, host commands or fallback models."""

    def __init__(self, directory, check, timeout):
        self.check = check
        self.cwd = str(directory)
        self.timeout = timeout
        self.serial = 0
        self.pending = None
        self.deferred = deque()
        self.inbox = queue.SimpleQueue()
        cli = os.getenv("AI_WORKER_CODEX", str(LOCAL_CLI) if LOCAL_CLI.is_file() else "codex")
        command = [cli, "app-server", "--stdio", "-c", 'web_search="disabled"']
        for feature in ("shell_tool", "view_image", "apps", "plugins", "multi_agent", "sleep_tool",
                        "skip_host_skill_discovery"):
            command += ["--enable" if feature == "skip_host_skill_discovery" else "--disable", feature]
        self.process = subprocess.Popen(command, cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, start_new_session=True)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.inbox.put(json.loads(line))
        except (OSError, ValueError):
            pass
        finally:
            self.inbox.put(None)

    def close(self):
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
            except ProcessLookupError:
                self.process.wait()
        self.reader.join(timeout=2)
        self.process.stdout.close()
        self.process.stdin.close()

    def send(self, **request):
        self.check()
        self.process.stdin.write(json.dumps(request, ensure_ascii=False).encode() + b"\n")
        self.process.stdin.flush()

    def events(self):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            self.check()
            try:
                event = self.inbox.get(timeout=.15)
            except queue.Empty:
                continue
            if event is None:
                raise RuntimeError("Codex App Server가 연결을 종료했습니다. 설치와 로그인을 확인하세요.")
            yield event
        raise TimeoutError("Codex App Server 응답 시간이 초과되었습니다.")

    def request(self, method, **params):
        self.serial += 1
        self.send(method=method, id=self.serial, params=params)
        for event in self.events():
            if "method" not in event and event.get("id") == self.serial:
                if "error" in event:
                    raise RuntimeError(f"Codex {method} · {event['error'].get('message', '')[:300]}")
                return event["result"]
            # A second dynamic call can be in flight while the first adds its images.
            if "id" in event or event.get("method") in ("item/agentMessage/delta", "turn/completed"):
                self.deferred.append(event)

    def start(self, model, effort, instructions, tools):
        self.request("initialize", clientInfo={"name": "agentic", "version": "1"},
                     capabilities={"experimentalApi": True})
        self.send(method="initialized", params={})
        result = self.request("thread/start", model=model, cwd=self.cwd, approvalPolicy="never",
                              sandbox="read-only", ephemeral=True, environments=[], allowProviderModelFallback=False,
                              baseInstructions=instructions, developerInstructions="", dynamicTools=tools,
                              config={"model_reasoning_effort": effort, "tools.update_plan.enabled": False,
                                      "project_doc_max_bytes": 0, "mcp_servers": {}, "web_search": "disabled"})
        if result.get("model", model) != model or result.get("reasoningEffort", effort) != effort:
            raise RuntimeError("Codex가 선택한 모델 또는 추론 강도가 요청과 다릅니다.")
        self.thread = result["thread"]["id"]
        self.names = {t["name"] for t in tools}

    def query(self, model, effort, inputs, history):
        if self.pending is not None:
            raise RuntimeError("진행 중인 Codex 도구 호출의 결과가 필요합니다.")
        if history:
            self.request("thread/inject_items", threadId=self.thread, items=history)
        result = self.request("turn/start", threadId=self.thread, model=model, effort=effort, input=inputs,
                              summary="none", approvalPolicy="never",
                              sandboxPolicy={"type": "readOnly", "networkAccess": False})
        return self._next_message(result["turn"]["id"])

    def reply(self, call_id, content, *, success):
        """Continue the suspended turn only after the simulator returned this call's result."""
        if self.pending is None or self.pending[1] != call_id:
            raise ValueError("Codex의 진행 중인 도구 호출과 결과 ID가 일치하지 않습니다.")
        rpc_id, _, turn_id = self.pending
        # In Code Mode the nested tool (exec-…) returns a string. Passing image
        # URLs through text() truncates base64 and hides the pixels. Queue the
        # frames on this thread before unblocking the call, without steering or
        # starting another turn. Native function calls accept inline image items.
        if call_id.startswith("exec-"):
            images = [dict(type="input_image", image_url=b["url"]) for b in content if b["type"] == "image"]
            if images:
                self.request("thread/inject_items", threadId=self.thread,
                             items=[dict(type="message", role="user", content=images)])
                content = [b for b in content if b["type"] == "text"]
        items = [dict(type="inputText", text=b["text"]) if b["type"] == "text"
                 else dict(type="inputImage", imageUrl=b["url"]) for b in content]
        self.send(id=rpc_id, result=dict(success=success, contentItems=items))
        self.pending = None
        return self._next_message(turn_id)

    def _turn_events(self):
        while self.deferred:
            self.check()
            yield self.deferred.popleft()
        yield from self.events()

    def _next_message(self, turn_id):
        parts = []
        for msg in self._turn_events():
            method, params = msg.get("method"), msg.get("params", {})
            if params.get("threadId", self.thread) != self.thread or params.get("turnId", turn_id) != turn_id:
                continue
            if method == "item/tool/call":
                name = params["tool"]
                if name not in self.names or params.get("namespace"):
                    raise ValueError("Codex가 연구 정책에 등록되지 않은 도구를 호출했습니다.")
                args = params["arguments"]
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                # The RPC request ID (which may be 0) is distinct from the public tool call ID.
                self.pending = (msg["id"], params["callId"], turn_id)
                call = dict(id=params["callId"], type="function", function=dict(name=name, arguments=args))
                return dict(role="assistant", content="".join(parts) or None, tool_calls=[call])
            if method == "item/agentMessage/delta":
                parts.append(params["delta"])
            if method == "turn/completed" and params["turn"].get("id") == turn_id:
                turn = params["turn"]
                if turn["status"] != "completed":
                    detail = (turn.get("error") or {}).get("message", "")
                    raise RuntimeError(f"Codex 응답 실패 · {detail[:200]}")
                return dict(role="assistant", content="".join(parts))
            if method and "id" in msg:
                raise ValueError(f"정책에 없는 Codex 요청입니다. {method}")


@contextmanager
def isolated_server(check, timeout=600):
    with tempfile.TemporaryDirectory(prefix="agentic-tools-") as work:
        connection = AppServer(Path(work), check, timeout)
        try:
            yield connection
        finally:
            connection.close()


def complete(planner, payload, check, effort):
    messages = payload["messages"]
    if messages[0]["role"] != "system" or messages[-1]["role"] not in ("tool", "user"):
        raise ValueError("정책의 시스템 지침 또는 관측 입력이 누락되었습니다.")
    with isolated_server(check) as server:
        server.start(planner.model, effort, messages[0]["content"], dynamic_tools(payload["tools"]))
        return server.query(planner.model, effort, blocks(messages[-1]), history_items(messages[1:-1]))
