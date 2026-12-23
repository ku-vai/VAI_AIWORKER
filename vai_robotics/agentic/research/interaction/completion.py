"""Legacy text completion endpoint for literal notebook generation and scoring."""

import os

import aiohttp


async def request(planner, payload):
    key = os.getenv("AI_WORKER_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    if not planner.url.endswith("/chat/completions"):
        raise ValueError("Chat Completions 기본 주소를 확인하세요.")
    url = planner.url.removesuffix("/chat/completions") + "/completions"
    async with (
        aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as client,
        client.post(url, json=payload, headers=headers, allow_redirects=False) as response,
    ):
        if response.status != 200:
            raise RuntimeError(f"모델이 요청한 /completions 형식을 지원하는지 확인하세요. HTTP {response.status}")
        data = await response.json()
        if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
            raise TypeError("Completion 응답 형식이 잘못되었습니다.")
        return {k: data[k] for k in ("choices", "usage", "model") if k in data}
