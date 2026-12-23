"""Decision-time histories for the physical SG2's single camera and bounded wrist commands."""
from copy import deepcopy

from ...runtime.model_inputs import model_prompt
from ...runtime.planners import REAL_BATCH_STEPS, SCHEMA, validate_plan
from .presets import DESCRIPTIONS, REPORT


def window(p):
    return 1 if len(p.offsets) == 1 else 3


def spec(p):
    result = dict(source=REPORT, description=DESCRIPTIONS[p.id], text=p.text, visual=p.visual,
                  feedback=p.feedback, planning=p.planning, horizon=[1, 1 if p.policy == "agentic" else REAL_BATCH_STEPS])
    if p.policy == "direct":
        result["observation_window"] = window(p)
        if window(p) > 1:
            result["description"] = "이번 작업의 최근 관측을 최대 3회까지 보고 동작 묶음을 생성합니다."
            if p.effort == "xhigh":
                result["description"] += " 추론 강도는 xhigh입니다."
    elif p.id == "agentic":
        result["description"] = "이번 작업의 전체 이력을 유지하고, 한 동작씩 실행한 뒤 다시 관측합니다."
    return result


def schema(p):
    result = deepcopy(SCHEMA)
    result["properties"]["actions"]["maxItems"] = 1 if p.policy == "agentic" else REAL_BATCH_STEPS
    return result


def prompt(p, inputs):
    text = model_prompt("arm", inputs)
    if "image" in inputs:
        text += "Images are ordered by observation turn, oldest first. The last image is current.\n"
    if p.policy == "direct":
        return text + "Predict a bounded sequence directly from the supplied observations.\n"
    text += "Issue at most one action. Request another observation to continue after it.\n"
    if p.planning == "explicit":
        text += "Give a short task-level plan or update in message.\n"
    elif p.planning == "discourage":
        text += "Report observations only in message. Do not write a plan.\n"
    if p.feedback and ("joints" in inputs or "observation" in inputs):
        text += "tracking_error is the new measurement minus the previous target, in the same units.\n"
    return text


def _tracking_error(context, last, robot):
    target = last["waypoints"][-1]["q"]
    if "joints" in context:
        return dict(joints={k: round(v - t, 6) for (k, v), t in zip(context["joints"].items(), target, strict=True)})
    if "observation" in context:
        import numpy as np
        expected = robot.observe(np.asarray(target))
        return {hand: dict(wrist_mm=[round(x - t, 2) for x, t in
                                     zip(state["wrist_mm"], expected[hand]["wrist_mm"], strict=True)],
                           closure_percent=round(state["closure_percent"] - expected[hand]["closure_percent"], 2))
                for hand, state in context["observation"].items()}
    return None


def observe(p, context, record, robot):
    """Return prior decisions whose images should be attached, in input order."""
    turns = record["turns"]
    if p.policy == "direct":
        prior = turns[-(window(p)-1):] if window(p) > 1 else []
        if prior and ("joints" in context or "observation" in context):
            context["previous_observations"] = [
                {key: t["context"][key] for key in ("joints", "observation") if key in t["context"]}
                for t in prior]
        return prior
    if p.feedback and turns and turns[-1].get("waypoints"):
        error = _tracking_error(context, turns[-1], robot)
        if error:
            context["tracking_error"] = error
    if record["persistent"]:
        return []
    if p.text == "full" and turns:
        context["prior_replies"] = [t["proposal"] for t in turns]
    return turns if p.visual == "full" else []


def decode(p, response, remaining, **_):
    return validate_plan(response, min(remaining, 1 if p.policy == "agentic" else REAL_BATCH_STEPS))
