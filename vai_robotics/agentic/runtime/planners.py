"""Model adapters. All responses go through the same bounded action vocabulary."""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

from .model_inputs import DEFAULT_INPUTS, model_prompt

DEFAULT_MODEL = "gpt-6.3-astra"
LOCAL_CLI = Path(__file__).resolve().parents[3] / ".cache/ai-worker/codex/bin/codex"
REAL_STEPS, REAL_TURNS = 120, 120
REAL_BATCH_STEPS = 12
MAX_REAL_BUDGET = 1000
SIM_STEPS, SIM_TURNS = 24, 8
SHIRT_STEPS, SHIRT_TURNS = 64, 12
AGENTIC_TURNS = {"shirt": 120, "robolab": 240, "tabletop": 50}
MAX_AGENTIC_TURNS = 1000


def trial_limits(mode, scene, policy=None, *, agentic_turns=None, real_turns=None, real_steps=None):
    sg2_budget = mode == "real" or (scene == "shirt" and policy == "amp1")
    for value in (real_turns, real_steps):
        if value is not None and (not sg2_budget or type(value) is not int or not 1 <= value <= MAX_REAL_BUDGET):
            raise ValueError(f"SG2 모델 호출과 동작 한도는 각각 1~{MAX_REAL_BUDGET} 사이 정수로 지정하세요.")
    if sg2_budget:
        return dict(steps=real_steps or REAL_STEPS, turns=real_turns or REAL_TURNS)
    if policy in ("saycan", "inner-monologue", "code-as-policies"):
        return dict(steps={"robolab":600, "tabletop":100, "shirt":64}[scene], turns=300)
    if scene == "tabletop":
        turns = (agentic_turns or AGENTIC_TURNS[scene]) if policy == "agentic" else (120 if policy == "amp1" else 15)
        return dict(steps=turns, turns=turns)
    if policy == "agentic" and scene in AGENTIC_TURNS:
        turns = agentic_turns if agentic_turns is not None else AGENTIC_TURNS[scene]
        # A shirt turn issues one waypoint. DROID holds one target for up to five
        # simulator ticks and still stops at the benchmark's own episode horizon.
        return dict(steps=turns if scene == "shirt" else 5 * turns, turns=turns)
    if policy == "amp1" and scene == "robolab":
        return dict(steps=None, turns=600, wall_s=21600)
    if scene == "shirt":
        return dict(steps=SHIRT_STEPS, turns=SHIRT_TURNS)
    if scene == "robolab":
        return dict(steps=600, turns=40)
    return dict(steps=SIM_STEPS, turns=SIM_TURNS)


SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["message", "actions", "observe_again"],
    "properties": {
        "message": {"type": "string"},
        "observe_again": {"type": "boolean"},
        "actions": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["kind", "hand", "values"],
            "properties": {
                "kind": {"type": "string", "enum": ["move", "rotate", "grip", "restore"]},
                "hand": {"type": "string", "enum": ["left", "right", "both"]},
                "values": {"type": "array", "items": {"type": "number"}},
            },
        }},
    },
}
PROMPT = model_prompt("arm", DEFAULT_INPUTS)

class Cancelled(Exception):
    """Operator stopped this trial."""


def validate_plan(plan, remaining=REAL_BATCH_STEPS):
    if (not isinstance(plan, dict) or set(plan) != set(SCHEMA["required"])
            or not isinstance(plan["message"], str) or len(plan["message"]) > 600
            or type(plan["observe_again"]) is not bool
            or not isinstance(plan["actions"], list) or len(plan["actions"]) > remaining
            or (plan["observe_again"] and not plan["actions"])):
        raise ValueError("계획 형식 또는 남은 동작 수를 확인하세요.")
    for action in plan["actions"]:
        if (not isinstance(action, dict) or set(action) != {"kind", "hand", "values"}
                or action["hand"] not in ("left", "right", "both")):
            raise ValueError("동작 또는 팔 지정이 올바르지 않습니다.")
        kind, values = action["kind"], action["values"]
        if not isinstance(kind, str):
            raise ValueError("동작 종류가 올바르지 않습니다.")
        size = {"move": 3, "rotate": 3, "grip": 1, "restore": 0}.get(kind)
        if (not isinstance(values, list) or len(values) != size
                or any(type(v) not in (float, int) or abs(v) > 120 or not math.isfinite(v) for v in values)
                or (kind == "grip" and not 0 <= values[0] <= 100)
                or math.hypot(*values) > (30 if kind == "rotate" else 120)):
            raise ValueError(f"허용 범위를 벗어난 동작입니다 ({kind}).")
    return plan


def codex_models():
    """The local CLI cache is optional. Never switch a failed request to another model."""
    names = [DEFAULT_MODEL]
    try:
        home = Path(os.getenv("CODEX_HOME", Path.home() / ".codex"))
        for m in json.loads((home / "models_cache.json").read_text())["models"]:
            if m.get("visibility") == "list" and "image" in m.get("input_modalities", []):
                names.append(m["slug"])
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return list(dict.fromkeys(names))


class TextPlanner:
    """Capture only model-facing text, before parsing or validating the reply."""

    def input_text(self, prompt, schema):
        return prompt

    def generate(self, text, jpeg, stop, schema, *, effort=None):
        raise NotImplementedError

    def __call__(self, prompt, jpeg, stop, *, schema=SCHEMA, raw=None, effort=None):
        text = self.input_text(prompt, schema)
        if raw is not None:
            raw["input"] = text
        options = {"effort": effort} if effort else {}
        reply = self.generate(text, jpeg, stop, schema, **options)
        if raw is not None and isinstance(reply, str):
            raw["output"] = reply
        return json.loads(reply)


def image_list(jpeg):
    if jpeg is None:
        return []
    return jpeg if isinstance(jpeg, list) else [jpeg]


def _validated_thread_id(value):
    try:
        if isinstance(value, str) and str(uuid.UUID(value)) == value.lower():
            return value
    except ValueError:
        pass
    raise RuntimeError("Codex 대화 ID가 유효하지 않습니다.")


def _codex_thread(events, expected):
    """Read only the authoritative thread ID. Never persist or echo the JSONL stream."""
    found = None
    for line in events.splitlines():
        try:
            event = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(event, dict) or event.get("type") != "thread.started":
            continue
        value = _validated_thread_id(event.get("thread_id"))
        if found is not None or (expected is not None and value != expected):
            raise RuntimeError("Codex 대화 ID가 현재 실험과 일치하지 않습니다.")
        found = value
    if found is None:
        raise RuntimeError("Codex가 대화 ID를 반환하지 않았습니다.")
    return found


class Codex(TextPlanner):
    """Isolated calls by default. Each stateful policy trial owns exactly one CLI thread."""

    def __init__(self, model, *, _persistent=False):
        self.model = model
        self._persistent = _persistent
        self._thread_id = None

    def for_trial(self) -> TextPlanner:
        return Codex(self.model, _persistent=True)

    def __call__(self, prompt, jpeg, stop, *, schema=SCHEMA, raw=None, effort=None):
        if self._persistent and raw is not None:
            raw["resumed"] = self._thread_id is not None
        try:
            return super().__call__(prompt, jpeg, stop, schema=schema, raw=raw, effort=effort)
        finally:
            if self._thread_id is not None and raw is not None:
                raw["thread_id"] = self._thread_id

    def generate(self, text, jpeg, stop, schema, *, effort=None):
        with tempfile.TemporaryDirectory(prefix="sg2-plan-") as directory:
            work = Path(directory)
            (work / "plan.json").write_text(json.dumps(schema))
            cmd = [
                os.getenv("AI_WORKER_CODEX", str(LOCAL_CLI) if LOCAL_CLI.is_file() else "codex"),
                "exec", "--sandbox", "read-only",
            ]
            # exec owns the sandbox and cwd flags. A resumed turn gets a new empty cwd.
            if self._persistent:
                cmd.extend(["-C", str(work)])
            if self._thread_id is not None:
                cmd.extend(["resume", _validated_thread_id(self._thread_id)])
            cmd.extend([
                "--json" if self._persistent else "--ephemeral",
                "--skip-git-repo-check", "--ignore-user-config", "--disable", "shell_tool", "--disable", "apps",
                "-c", 'web_search="disabled"', "--model", self.model,
                "--output-schema", "plan.json", "--output-last-message", "answer.json",
            ])
            if effort:
                cmd.extend(["-c", "model_reasoning_effort=" + json.dumps(effort)])
            for i, image in enumerate(image_list(jpeg)):
                name = f"scene-{i:03}.jpg" if i else "scene.jpg"
                (work / name).write_bytes(image)
                cmd.extend(["--image", name])
            cmd.append("-")
            stdout = subprocess.PIPE if self._persistent else subprocess.DEVNULL
            with subprocess.Popen(cmd, cwd=work, stdin=subprocess.PIPE, stdout=stdout, stderr=subprocess.PIPE) as proc:
                try:
                    deadline = time.monotonic() + 180
                    data = text.encode()
                    while True:
                        if stop.is_set():
                            raise Cancelled()
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Codex 응답 제한 시간 180초를 넘겼습니다.")
                        try:
                            events, err = proc.communicate(input=data, timeout=.25)
                            break
                        except subprocess.TimeoutExpired:
                            data = None
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            if proc.returncode:
                lines = [] if self._persistent else [s for s in err.decode(errors="replace").splitlines() if "ERROR" in s]
                detail = lines[-1][:320] if lines else f"exit {proc.returncode}"
                raise RuntimeError(f"Codex {self.model} 실패. codex login 및 모델을 확인하세요. {detail}")
            if self._persistent:
                self._thread_id = _codex_thread(events, self._thread_id)
            # Preserve line endings and all whitespace in the CLI's final message.
            return (work / "answer.json").read_bytes().decode("utf-8")


class ChatCompletions(TextPlanner):
    """Optional multimodal Chat Completions endpoint configured by the server operator."""

    def __init__(self, model, base_url):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"

    def input_text(self, prompt, schema):
        return prompt + "\nJSON schema: " + json.dumps(schema)

    def generate(self, text, jpeg, stop, schema, *, effort=None):
        import aiohttp
        import asyncio

        async def generate():
            content = [{"type": "text", "text": text}]
            for frame in image_list(jpeg):
                image = "data:image/jpeg;base64," + base64.b64encode(frame).decode()
                content.append({"type": "image_url", "image_url": {"url": image}})
            body = {"model": self.model, "messages": [{"role": "user", "content": content}]}
            if effort:
                body.update(reasoning_effort=effort, max_completion_tokens=8192)
            key = os.getenv("AI_WORKER_API_KEY")
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as client:
                async with client.post(self.url, json=body, headers=headers, allow_redirects=False) as r:
                    if r.status != 200:
                        raise RuntimeError(f"모델 API 오류 (HTTP {r.status})")
                    response = await r.json()
                    return response["choices"][0]["message"]["content"]

        async def run():
            task = asyncio.create_task(generate())
            while not task.done():
                if stop.is_set():
                    task.cancel()
                    raise Cancelled()
                await asyncio.wait([task], timeout=.25)
            return task.result()

        return asyncio.run(run())
