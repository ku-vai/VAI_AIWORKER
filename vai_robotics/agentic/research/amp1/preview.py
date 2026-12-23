"""Describe an SG2 preview in the AMP1 SDK's units, with no access to execution."""

import numpy as np

from ...robots.sg2 import tcp
from ...robots.sg2.robot import ARMS, GRIPS


def describe(robot, body, joints, path=None, *, error=None):
    """The top-level TCP follows the first requested EE, as in AMP's multi-arm plan."""
    group = body.get("ee_waypoints")
    if isinstance(group, dict):
        lead = next((h for h in group if h in ARMS and group[h]), "left")
    else:
        lead = body.get("ee", "left")
    issues = []
    if error is not None:
        message = str(error)
        kind = "unreachable" if " IK " in message else "rejected"
        issues.append(dict(severity="error", kind=kind, message=message))
    # No samples of a rejected trajectory are executable. Give it an empty
    # time axis just like PlanResult.to_json does for an empty trajectory.
    times = np.cumsum(path.durations).tolist() if path else []
    fields = dict(ok=not issues, kind="plan", issues=issues, n_steps=len(times), t=times,
                  duration=times[-1] if times else 0., min_duration=path.minimum if path else 0.)
    arms = {h: dict(**fields, ee=h, tcp_fk=[], q=[], gripper=[]) for h in ARMS}
    full = []
    for _, q in path or ():
        robot._place(q)
        if joints:
            full.append(q[3:17].tolist())
        for h, state in arms.items():
            state["tcp_fk"].append(tcp.pose7(tcp.tcp(robot, h)))
            state["gripper"].append(float(q[GRIPS[h]] / 1.1))
            if joints:
                state["q"].append(q[ARMS[h]].tolist())
    result = dict(arms[lead], q=full, accepted=not issues, executed=False,
                  request=body, schedule="simultaneous")
    if isinstance(group, dict):
        result["arms"] = arms
    if issues:
        result["message"] = issues[0]["message"]
    return result
