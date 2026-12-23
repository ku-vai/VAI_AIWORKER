"""Optional line-oriented completion API for the public Tabletop dialogue format."""

import json
import re

from ...benchmarks.tabletop.catalog import PLACES

# The paper specifies the object relations and skills. Token caps are local transport limits.
GOAL = re.compile(r"(?:the )?(.+?) is on (?:top of )?(?:the )?(.+?)\.?$", re.IGNORECASE)
MOVE = re.compile(r"pick (?:up )?(?:the )?(.+?) and place it (?:on|in|at) (?:the )?(.+?)\.?$", re.IGNORECASE)


def relation(world, line, pattern):
    if not isinstance(line, str):
        raise TypeError("블록과 목표가 있는 문장이 필요합니다.")
    match = pattern.fullmatch(line.strip())
    if not match:
        raise ValueError("논문의 목표 또는 동작 문장 형식을 확인하세요.")
    pick, place = (name.lower() for name in match.groups())
    if (
        pick not in world.names
        or not pick.endswith(" block")
        or pick == place
        or place not in (*world.names, *PLACES)
    ):
        raise ValueError("장면에 없는 물체가 포함된 문장입니다.")
    return {"pick": pick, "place": place}


def line(s, prompt, role, limit):
    result = s.completion({"prompt": prompt, "temperature": 0, "max_tokens": limit, "stop": ["\n"]}, role=role)
    return result[0]["text"].strip()


def goals(world, transcript):
    s = world.s
    text = line(s, transcript + "\nRobot thought: Goal state is", "monologue.goals", 384)
    items = json.loads(text.removesuffix("."))
    if not isinstance(items, list) or len(items) > 100:
        raise ValueError("하위 목표 목록 형식을 확인하세요.")
    result = [relation(world, item, GOAL) for item in items]
    s.feedback(result, summary="하위 목표 " + str(len(result)) + "개")
    return result, text


def action(world, transcript):
    text = line(world.s, transcript + "\nRobot action:", "monologue.plan", 96)
    if text.lower().rstrip(".") in ("", "none", "done", "done()", "stop", "finish") or text.startswith("==="):
        return {"done": True}
    return dict(done=False, **relation(world, text, MOVE))
