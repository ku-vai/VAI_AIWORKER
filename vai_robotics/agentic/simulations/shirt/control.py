"""Waypoint schema and validation for the bimanual cloth simulation."""

# This schema describes the actuator interface of the cloth simulator. There is
# no task vocabulary. The model controls both hands independently on each tick.
SHIRT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["message", "assessment", "actions"],
    "properties": {
        "message": {"type": "string"},
        "assessment": {"type": "string", "enum": ["acting", "satisfied", "partial", "blocked"]},
        "actions": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["left", "right", "seconds"],
            "properties": {
                "left": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                "right": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                "seconds": {"type": "number"},
            },
        }},
    },
}


def validate_waypoints(plan, remaining, *, min_seconds=.16):
    if (not isinstance(plan, dict) or set(plan) != set(SHIRT_SCHEMA["required"])
            or not isinstance(plan["message"], str) or len(plan["message"]) > 600
            or plan["assessment"] not in SHIRT_SCHEMA["properties"]["assessment"]["enum"]
            or not isinstance(plan["actions"], list) or len(plan["actions"]) > remaining
            or bool(plan["actions"]) != (plan["assessment"] == "acting")):
        raise ValueError(f"양손 경유점 형식 또는 남은 개수({remaining})를 확인하세요.")

    def within(value, low, high):
        return type(value) in (int, float) and low <= value <= high

    for i, action in enumerate(plan["actions"], 1):
        if (not isinstance(action, dict) or set(action) != {"left", "right", "seconds"}
                or not within(action["seconds"], min_seconds, 4)):
            raise ValueError(f"{i}번 경유점에는 양손과 {min_seconds:.3g}~4초의 시간이 필요합니다.")
        for hand in ("left", "right"):
            point = action[hand]
            if (not isinstance(point, list) or len(point) != 4
                    or not all(within(v, *bounds) for v, bounds in
                               zip(point, ((180, 630), (-315, 315), (6, 430), (0, 100))))):
                raise ValueError(f"{i}번 {hand} 집게의 [X, Y, 높이, 닫힘 %]가 범위를 벗어났습니다.")
    return plan
