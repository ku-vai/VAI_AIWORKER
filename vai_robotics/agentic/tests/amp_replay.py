"""Public tool messages and small valid camera frames for offline manipulation tests."""

import json
from uuid import uuid4

import cv2
import numpy as np


def call(name, **args):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": uuid4().hex, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        ],
    }


def cell(code):
    return call("python", code=code)


def done():
    return call("finish_episode", reason="observation complete")


def report():
    return call(
        "submit_report",
        outcome_belief="unsure",
        interpretation="test",
        plan="",
        steps=[],
        key_images=[],
        diagnosis="offline",
        lessons="",
    )


def image(value,width=32,height=24):
    return cv2.imencode(".png", np.full((height, width, 3), value, dtype=np.uint8))[1].tobytes()
