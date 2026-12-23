"""Manual DROID control for RoboLab. Named research policies own their model requests."""
from __future__ import annotations

import json
import math
import time

from ...runtime.planners import TextPlanner

HZ = 15
HORIZON = 15
JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)] + ["gripper_closed"]
VIEWS = ("left", "right", "wrist")
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["message", "assessment", "actions"],
    "properties": {
        "message": {"type": "string"},
        "assessment": {"type": "string", "enum": ["acting", "satisfied", "partial", "blocked"]},
        "actions": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
    },
}


def prompt(inputs):
    text = """Control one DROID Franka arm with a Robotiq two-finger gripper. Use only the supplied observations.
Return JSON with message, assessment and actions.
Each action is exactly [dx,dy,dz,rx,ry,rz,grip] for one 1/15 s control step.
Use relative translation in metres (norm <= 0.10) and rotation vector in radians (norm <= 0.5).
Robot base axes: +X forward, +Y left, +Z up. Native differential IK scales both vectors by 0.5.
Gripper command is absolute in [0,1]: values above 0.5 close, otherwise open.
Use assessment acting with 1 to 15 consecutive actions and then observe again.
To finish return actions [] and assessment satisfied, partial or blocked based on the observation.
"""
    if "image" in inputs:
        text += "Images in order: external left, external right, wrist. Re-evaluate using each new observation.\n"
    if "joints" in inputs:
        text += "Arm joints are in radians. gripper_closed is the measured closure fraction (0 open, 1 closed).\n"
    return text


def decode(response, remaining):
    """Validate the entire batch before sending the first control step."""
    if (not isinstance(response, dict) or set(response) != set(SCHEMA["required"])
            or not isinstance(response["message"], str) or len(response["message"]) > 600
            or not isinstance(response["actions"], list)):
        raise ValueError("Return exactly message (<=600 characters), assessment and actions.")
    rows, assessment = response["actions"], response["assessment"]
    if len(rows) > min(remaining, HORIZON):
        raise ValueError(f"Send at most {min(remaining, HORIZON)} actions this turn.")
    if (rows and assessment != "acting") or (not rows and assessment not in ("satisfied", "partial", "blocked")):
        raise ValueError("Only acting can include actions. Finishing requires an empty array.")
    actions = []
    for row in rows:
        if (not isinstance(row, list) or len(row) != 7
                or any(type(v) not in (int, float) or not -1 <= v <= 1 for v in row)
                or math.hypot(*row[:3]) > .10 or math.hypot(*row[3:6]) > .5 or row[6] < 0):
            raise ValueError("Use seven finite numbers: translation norm <=0.10, rotation norm <=0.5, grip in [0,1].")
        actions.append(dict(kind="droid", values=row))
    return dict(response, actions=actions)


def manual_observation(record, observation, frames):
    context = {"instruction": record["instruction"]}
    step = observation["step"]
    attachments = []
    if "image" in record["inputs"]:
        context.update(image_steps=[step], image_views=list(VIEWS))
        attachments = [(f"policy-{step}-{view}.jpg", jpeg) for view, jpeg in zip(VIEWS, frames, strict=True)]
    if "joints" in record["inputs"]:
        context["joints"] = dict(zip(JOINT_NAMES, observation["q"], strict=True))
    return context, attachments


def infer(folder, record, planner, observation, frames, *, start, stop, publish_turn, rejection):
    """Publish the exact selected inputs before the blocking model call."""
    context, attachments = manual_observation(record, observation, frames)
    if rejection:
        context["last_rejection"] = rejection
    names, images = [], []
    for name, jpeg in attachments:
        path = folder / name
        if not path.exists():
            path.write_bytes(jpeg)
        names.append(name)
        images.append(jpeg)
    text = record["prompt"]
    text += json.dumps(context, ensure_ascii=False, allow_nan=False)
    schema = record["schema"]
    raw = {"input": planner.input_text(text, schema) if isinstance(planner, TextPlanner) else text}
    turn = dict(context=context, images=names, control_step=observation["step"], start=start, raw=raw)
    record["turns"].append(turn)
    publish_turn(turn, phase="planning", turn=len(record["turns"]), step=None,
                 executed=observation["step"], message="")
    options = {"raw": raw} if isinstance(planner, TextPlanner) else {}
    started = time.monotonic()
    try:
        response = planner(text, images or None, stop, schema=schema, **options)
        json.dumps(response, allow_nan=False)
        turn["proposal"] = response
        return turn, response
    finally:
        turn["model_s"] = time.monotonic() - started
        record["model_s"] += turn["model_s"]
        publish_turn(turn, phase="checking")
