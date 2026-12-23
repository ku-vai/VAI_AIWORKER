"""Host-side implementations of the public 2D workspace APIs."""

import math

from ...benchmarks.tabletop.catalog import COLORS, CORNERS, PLACES
from ..interaction.kernel import InvalidCall

SIDES = ("top side", "right side", "bottom side", "left side")
PARSERS = ("parse_obj_name", "parse_position", "parse_question", "transform_shape_pts")
TOOLS = (
    "get_bbox",
    "get_obj_pos",
    "get_color",
    "is_obj_visible",
    "denormalize_xy",
    "put_first_on_second",
    "get_obj_names",
    "get_corner_name",
    "get_side_name",
    "say",
    *PARSERS,
)


def xy(point):
    if (
        not isinstance(point, list)
        or len(point) != 2
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
    ):
        raise InvalidCall("A finite XY point is required.")
    return point


def table_call(world, name, args, kwargs, turn):
    if not isinstance(args, list) or not isinstance(kwargs, dict) or not isinstance(name, str):
        raise InvalidCall("Invalid workspace call.")
    if kwargs:
        keys = {
            "put_first_on_second": ["arg1", "arg2"],
            "denormalize_xy": ["pos_normalized"],
            "say": ["msg"],
            "get_corner_name": ["pos"],
            "get_side_name": ["pos"],
        }.get(name, ["obj_name"])
        remaining = keys[len(args) :]
        if set(kwargs) != set(remaining):
            raise InvalidCall("Invalid keyword arguments.")
        args = args + [kwargs[k] for k in remaining]
    if name == "get_obj_names" and not args:
        return world.names
    if name == "get_robot_pos" and not args:
        return world.table.tip()[:2].tolist()
    if name in ("get_corner_positions", "get_side_positions") and not args:
        return [PLACES[k][:2] for k in (CORNERS if name == "get_corner_positions" else SIDES)]
    if name == "put_first_on_second" and len(args) == 2:
        pick, place = args
        if isinstance(pick, list):
            poses = world.poses()
            pick_xy = xy(pick)
            pick = min((k for k in poses if k.endswith(" block")), key=lambda k: math.dist(poses[k][:2], pick_xy))
            if math.dist(poses[pick][:2], pick_xy) > 0.025:
                raise InvalidCall("No block at this pick point.")
        if not world.s.steps_left:
            world.s.end("step_limit")
        world.act([{"pick": pick, "place": place}], True, turn)
        return None
    if len(args) == 1:
        arg = args[0]
        if name == "say" and isinstance(arg, str):
            turn["plan"]["message"] = arg[:600]
            return None
        if name == "denormalize_xy":
            x, y = xy(arg)
            return [x * 0.5 - 0.25, y * 0.5 - 0.75]
        if name in ("get_corner_name", "get_side_name"):
            point = xy(arg)
            return min(
                CORNERS if name == "get_corner_name" else SIDES, key=lambda k: math.dist(point, PLACES[k][:2])
            )
        if name == "is_obj_visible":
            return arg in world.names
        if isinstance(arg, str) and (arg in world.names or arg in PLACES):
            if name == "get_obj_pos":
                return (world.poses().get(arg) or PLACES[arg])[:2]
            if name == "get_color" and arg in world.names:
                return [*(v / 255 for v in bytes.fromhex(COLORS[arg.split()[0]])), 1.0]
            if name == "get_bbox" and arg in world.names:
                table = world.table
                lower, upper = table.p.getAABB(table.objects[arg], physicsClientId=table.client)
                return [*lower[:2], *upper[:2]]
    raise InvalidCall(f"Invalid object or arguments to {name[:80]}.")
