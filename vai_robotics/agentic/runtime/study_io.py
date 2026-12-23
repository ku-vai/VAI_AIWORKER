"""Store study requests without inline pixels or secrets and call the chosen backend."""
from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import json
import os
import re

import aiohttp

from . import codex_tools
from .planners import ChatCompletions, Codex

IMAGE_NAME = r"input-[a-f0-9]{64}\.(?:jpg|png|webp)"
MEDIA_TYPES = {"jpeg": "jpg", "jpg": "jpg", "png": "png", "webp": "webp"}


def stringify(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def store_image(folder, data, extension="jpg"):
    name = f"input-{hashlib.sha256(data).hexdigest()}.{MEDIA_TYPES[extension]}"
    if not (folder / name).exists():
        (folder / name).write_bytes(data)
    return name


def store_request(folder, number, payload):
    """Persist in model order, including repeated images. Keep large histories off the poll path."""
    images = []

    def replace(value):
        if isinstance(value, (list, tuple)):
            return [replace(v) for v in value]
        if isinstance(value, dict):
            return {k: replace(v) for k, v in value.items() if k not in ("reasoning_content", "thinking", "encrypted_content")}
        if isinstance(value, str) and value.startswith("data:image/"):
            header, _, encoded = value.partition(",")
            match = re.fullmatch(r"data:image/(jpeg|jpg|png|webp);base64", header)
            if not match:
                raise ValueError("첨부 이미지 형식을 확인하세요.")
            data = base64.b64decode(encoded, validate=True)
            name = store_image(folder, data, match[1])
            images.append(name)
            return name
        return value

    request = replace(payload)
    if number is None:
        return images, request
    # Images from previous observations are deliberately shared across turns.
    path = folder / f"request-{number}.json.gz"
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=2) as stream:
        stream.write(stringify(request))
    return images, {"format": "study", "request_file": path.name}


def load_input(folder, number, turn):
    raw = turn.get("raw", {})
    name = f"request-{number}.json.gz"
    if raw.get("request_file") != name:
        return turn
    path = folder / name
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        return turn
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return dict(turn, raw=dict(raw, input=stream.read()))


def tool_calls(message):
    calls = []
    for item in message.get("tool_calls") or []:
        fn = item["function"]
        args = fn["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"raw": args}
        calls.append(dict(id=item.get("id"), name=fn["name"], arguments=args))
    return calls


async def _chat(planner, payload):
    key = os.getenv("AI_WORKER_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as client:
        async with client.post(planner.url, json=payload, headers=headers, allow_redirects=False) as r:
            if r.status != 200:
                raise RuntimeError(f"모델 API 오류 (HTTP {r.status})")
            if not payload.get("stream"):
                result = await r.json()
                reply = result["choices"][0]["message"]
                return {k: reply[k] for k in ("role", "content", "tool_calls") if k in reply}, result.get("usage")
            content, calls, usage = [], {}, None
            async for raw in r.content:
                if not raw.startswith(b"data:"):
                    continue
                line = raw[5:].strip()
                if line == b"[DONE]":
                    break
                event = json.loads(line)
                if "error" in event:
                    raise RuntimeError("모델 API가 응답을 중단했습니다.")
                usage = event.get("usage") or usage
                if not event.get("choices"):
                    continue
                delta = event["choices"][0].get("delta", {})
                content.append(delta.get("content") or "")
                for chunk in delta.get("tool_calls") or []:
                    item = calls.setdefault(chunk["index"], dict(type="function", function={"name": "", "arguments": ""}))
                    if chunk.get("id"):
                        item["id"] = chunk["id"]
                    for key in ("name", "arguments"):
                        item["function"][key] += (chunk.get("function") or {}).get(key) or ""
            if not calls and not any(content):
                raise RuntimeError("모델 API가 응답을 반환하지 않았습니다.")
            message = dict(role="assistant", content="".join(content) or None)
            if calls:
                message["tool_calls"] = [calls[n] for n in sorted(calls)]
            return message, usage


def complete(planner, payload, check, effort):
    """The study supplies the full provider request. Never append a global user message or schema."""
    if isinstance(planner, Codex):
        return codex_tools.complete(planner, payload, check, effort), None
    if not isinstance(planner, ChatCompletions):
        raise ValueError("연구 도구를 지원하는 Codex 또는 Chat Completions 모델을 선택하세요.")

    return checked(_chat(planner, payload), check)


def checked(request, check):
    """Cancel an in-flight provider request when the operator stops the experiment."""
    async def run():
        task = asyncio.create_task(request)
        try:
            while not task.done():
                check()
                await asyncio.wait([task], timeout=.2)
            return task.result()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    return asyncio.run(run())
