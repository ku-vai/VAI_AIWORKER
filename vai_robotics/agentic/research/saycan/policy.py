"""SayCan with public pick/place skills, or dynamically proposed robot-specific skills."""

from __future__ import annotations

from ...benchmarks.tabletop import catalog, prompts
from ..interaction.kernel import InvalidCall
from ..interaction.structured import (
    NUMBER,
    TEXT,
    action_type,
    array,
    obj,
    sensor_context,
    stringify,
    task,
)
from .scoring import fuse, score

DONE = "done()"
COLORS = ("blue", "red", "green", "yellow")
LOCATIONS = ("top left corner", "top right corner", "middle", "bottom left corner", "bottom right corner")


def table_options(world):
    names = world.names
    picks = [c + " block" for c in COLORS]
    places = [*picks, *(c + " bowl" for c in COLORS)]
    if world.s.record["task"] == "saycan-demo":
        places.extend(LOCATIONS)
    else:
        picks.extend(n for n in names if n.endswith(" block") and n not in picks)
        places.extend(n for n in names if n not in places)
        places.extend(catalog.PLACES)
    available = set(names) | set(catalog.PLACES)
    return [
        {
            "label": f"robot.pick_and_place({a}, {b})",
            "actions": [{"pick": a, "place": b}],
            "affordance": int(a != b and a in available and b in available),
        }
        for a in picks
        for b in places
    ]


def demonstration(world):
    text = prompts.read("saycan")["gpt3_context"]
    if world.s.options["describe_objects"]:
        text += "\nobjects = [" + ", ".join(world.names) + "]"
    else:
        text = "\n".join(line for line in text.split("\n") if "objects =" not in line)
    return text + "\n# " + task(world.s) + "\n"


def propose(world, history):
    s = world.s
    n = s.options["candidates"]
    limit = min(8, s.steps_left)
    prompt = (
        f"Propose {n} distinct short robot skills available in this scene. For each give a short label, "
        f"a sequence of 1 to {limit} actions and the probability of physically succeeding in [0,1]. "
        "Include useful alternatives. Estimate physical success independently of language relevance.\n"
        + world.action_spec
        + "\nInstruction: "
        + task(s)
        + "\nHistory: "
        + stringify(history)
        + "\n"
        + sensor_context(world)
    )
    item = obj(label=TEXT, actions=array(action_type(world)), affordance=dict(NUMBER, minimum=0, maximum=1))
    options = s.ask(
        prompt,
        obj(skills=dict(array(item), minItems=n, maxItems=n)),
        role="saycan.propose",
        frames=world.images(),
    )["skills"]
    if not isinstance(options, list) or len(options) != n:
        raise ValueError("동작 후보 수를 확인하세요.")
    seen = {DONE}
    checks = []
    for skill in options:
        label, p = skill["label"], skill["affordance"]
        if (
            not isinstance(label, str)
            or not label.strip()
            or label in seen
            or "\n" in label
            or len(label) > 300
            or type(p) not in (int, float)
            or not 0 <= p <= 1
        ):
            raise ValueError("서로 다른 기술 이름과 0~1 사이 실행 가능성이 필요합니다.")
        seen.add(label)
        try:
            checked = world.act(skill["actions"], False, s.turns[-1])
        except InvalidCall as exc:
            checked = {"accepted": False, "error": str(exc)}
        checks.append(checked)
    candidates = [
        dict(skill, affordance=skill["affordance"] if check["accepted"] else 0.0)
        for skill, check in zip(options, checks, strict=True)
    ]
    s.feedback(checks, summary=f"후보 {len(checks)}개 검사")
    return candidates


def execute(world, chosen):
    s, turn = world.s, world.s.turns[-1]
    call = {"name": "saycan.execute", "arguments": {"skill": chosen["label"], "actions": chosen["actions"]}}
    turn["tool_calls"].append(call)
    try:
        result = world.act(chosen["actions"], True, turn)
    except InvalidCall as exc:
        result = {"accepted": False, "error": str(exc)}
        call["failed"] = True
    s.feedback(result, summary=chosen["label"])
    return result


def run(world, preset):
    s = world.s
    params = s.options
    text = demonstration(world) if world.tabletop else "# " + task(s) + "\n"
    plan, history = [], []
    for _ in range(params["max_decisions"]):
        if not s.steps_left:
            s.end("step_limit")
        options = table_options(world) if world.tabletop else propose(world, history)
        options.append({"label": DONE, "actions": [], "affordance": params["done_prior"]})
        labels = [c["label"] for c in options]
        language = score(s, text, labels)
        winner, rows = fuse(labels, language, [c["affordance"] for c in options], params)
        turn = s.turns[-1]
        label = labels[winner] if winner is not None else None
        turn["plan"]["message"] = label or "No supported skill"
        turn["decision"] = {
            "selected": label,
            "candidates": rows,
            "scoring": s.record["configuration"]["scoring"],
        }
        s.feedback({"selected": label, "scores": rows}, summary=turn["plan"]["message"])
        if winner is None:
            s.record["stop_reason"] = "no_feasible_skill"
            break
        if label == DONE:
            break
        chosen = options[winner]
        text += label + "\n"
        if params.get("plan_first"):
            plan.append(chosen)
        else:
            result = execute(world, chosen)
            history.append({"skill": label, "result": result})
            if not result["accepted"] and world.tabletop:
                text += "# " + result["error"] + "\n"
    else:
        s.record["stop_reason"] = "decision_limit"
    for chosen in plan:
        if not s.steps_left:
            s.end("step_limit")
        execute(world, chosen)
