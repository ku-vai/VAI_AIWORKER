"""Small JSON response contracts shared by study-specific planners."""

from ...runtime.study_io import stringify

TEXT = {"type": "string"}
NUMBER = {"type": "number"}
BOOL = {"type": "boolean"}


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def array(item):
    return {"type": "array", "items": item}


def choices(values):
    return {"type": "string", "enum": list(values)}


def task(session):
    instruction = session.record["instruction"]
    suffix = session.options.get("suffix")
    return instruction + ("\n" + suffix if suffix else "")


def sensor_context(world):
    return "State: " + stringify(world.observe()) + "\nCamera order: " + ", ".join(world.views)


def action_type(world):
    if world.s.record["scene"] == "shirt":
        return obj(left=array(NUMBER), right=array(NUMBER), seconds=NUMBER)
    if world.s.record["scene"] == "robolab":
        return array(NUMBER)
    return obj(
        kind=choices(("move", "rotate", "grip", "restore")),
        hand=choices(("left", "right", "both")),
        values=array(NUMBER),
    )
