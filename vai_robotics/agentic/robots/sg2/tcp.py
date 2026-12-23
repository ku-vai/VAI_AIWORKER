"""SG2 Pose7 conversion, FK and checked two-arm waypoint planning. No transport."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .robot import ARMS, GRIPS, JOINT_NAMES
from utils import get_sg2_wrist_local_T

# Model axes: closing along link y, approach along -z. Pose7 uses TCP x/z.
TOOL = np.array([[0., 1., 0., 0.], [1., 0., 0., 0.], [0., 0., -1., -.19], [0., 0., 0., 1.]])
CONTROL = {h: np.linalg.inv(TOOL) @ get_sg2_wrist_local_T(h) for h in ARMS}
JOINT_SPEED = math.radians(15)
STROKE_M = .106926


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite number.")
    return float(value)


def vector(values, size):
    if type(values) is not list or len(values) != size:
        raise ValueError(f"Expected {size} numbers.")
    return np.array([number(v) for v in values])


def matrix(pose):
    p = vector(pose, 7)
    if abs(np.linalg.norm(p[3:])-1) > 1e-3:
        raise ValueError("Expected a unit quaternion [qw,qx,qy,qz].")
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(np.roll(p[3:], -1)).as_matrix()
    t[:3, 3] = p[:3]
    return t


def pose7(transform):
    quat = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return np.r_[transform[:3, 3], np.roll(quat, 1)].tolist()


def tcp(robot, hand):
    body = robot.env.data.body(f"arm_{hand[0]}_link7")
    t = np.eye(4)
    t[:3, :3] = body.xmat.reshape(3, 3)
    t[:3, 3] = body.xpos
    return t @ TOOL


def effector(robot, q, hand):
    t = tcp(robot, hand)
    ee = t.copy()
    ee[:3, 3] -= .11 * t[:3, 2]
    closure = float(np.clip(q[GRIPS[hand]] / 1.1, 0., 1.))
    inner = robot.env.data.body(f"gripper_{hand[0]}_l2").xpos
    outer = robot.env.data.body(f"gripper_{hand[0]}_r2").xpos
    # Distal pad inner faces are 3.96 mm in from each link centre.
    gap = float(np.clip(np.linalg.norm(inner - outer) - .00792, 0., STROKE_M))
    return dict(ee_pose=pose7(ee), tcp_pose=pose7(t), gripper_cmd=closure,
                gripper_measured=closure, gripper_gap_m=gap,
                q_slice=[0, 7] if hand == "left" else [7, 14])


def arm_limits(robot, hand):
    return np.asarray([robot.env.model.joint(JOINT_NAMES[i]).range for i in ARMS[hand]]).T


def links(robot, hand):
    return [robot.env.data.body(f"arm_{hand[0]}_link{i}").xpos.tolist() for i in range(1, 8)]


def solve(robot, q, hand, target):
    robot._place(q)
    ik = robot.solvers[hand].solve(robot.env, target @ CONTROL[hand])
    if not ik["success"]:
        raise ValueError(f"{hand} IK · {ik['reason']}")
    return ik


class Path(list):
    """Checked joint samples with their requested minimum travel times in seconds."""

    def __init__(self):
        super().__init__()
        self.durations = []
        self.minimum = 0.

    def add(self, robot, index, before, after, duration):
        robot.check(before, after)
        minimum = float(np.max(np.abs(after-before))) / JOINT_SPEED
        self.minimum += minimum
        self.append((index, after))
        self.durations.append(max(minimum, duration))


def schedule(body, maximum):
    """Check the full input before any IK or state transition."""
    if not isinstance(body, dict) or set(body) - {"waypoints", "ee", "ee_waypoints", "interp", "speed_scale"}:
        raise ValueError("Expected a TCP waypoint plan.")
    if body.get("interp", "minjerk") not in ("minjerk", "linear"):
        raise ValueError("Use minjerk or linear interpolation.")
    if body.get("speed_scale") is not None and number(body["speed_scale"]) != 1.:
        raise ValueError("SG2 uses its fixed device speed limit. Specify times on the waypoints.")
    if "ee_waypoints" in body:
        if "ee" in body or "waypoints" in body:
            raise ValueError("Ambiguous arm selection.")
        sets = body["ee_waypoints"]
    else:
        selected = body.get("ee", "left")
        if not isinstance(selected, str):
            raise ValueError("Expected an end effector name.")
        sets = {selected: body.get("waypoints")}
    if type(sets) is not dict or not sets or not sets.keys() <= ARMS.keys():
        raise ValueError("Use left or right end effectors.")
    times = set()
    for items in sets.values():
        if type(items) is not list or not 1 <= len(items) <= maximum:
            raise ValueError(f"Expected 1 to {maximum} waypoints.")
        last = 0.
        for item in items:
            if (not isinstance(item, dict) or not {"t","pos","quat"} <= item.keys()
                    or item.keys() - {"t","pos","quat","gripper"}):
                raise ValueError("Use a timed TCP waypoint from rh.waypoint.")
            t = number(item["t"])
            if t <= last:
                raise ValueError("Waypoint times must be increasing and positive.")
            last = t
            times.add(t)
            vector(item["pos"], 3)
            vector(item["quat"], 4)
            matrix(item["pos"] + item["quat"])
            if "gripper" in item and not 0 <= number(item["gripper"]) <= 1:
                raise ValueError("Gripper must be in [0,1].")
    if len(times) > maximum:
        raise ValueError(f"At most {maximum} distinct waypoint times left.")
    return sets, sorted(times)


def interpolate(start, end, u):
    result = np.eye(4)
    delta = Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T)
    result[:3, :3] = Rotation.from_rotvec(u * delta.as_rotvec()).as_matrix() @ start[:3, :3]
    result[:3, 3] = (1 - u) * start[:3, 3] + u * end[:3, 3]
    return result


def plan(robot, q, body, maximum, check):
    sets, timeline = schedule(body, maximum)
    robot._place(q)
    starts = {h: tcp(robot, h) for h in sets}
    for h in sets:
        robot.solvers[h].capture_reference(robot.env.data.qpos)
    tracks = {h: [(0., starts[h], float(q[GRIPS[h]]))] for h in sets}
    for h, items in sets.items():
        for wp in items:
            track = tracks[h]
            target = matrix(wp["pos"] + wp["quat"])
            delta = target[:3, 3] - track[-1][1][:3, 3]
            angle = Rotation.from_matrix(target[:3, :3] @ track[-1][1][:3, :3].T).magnitude()
            if np.linalg.norm(delta) > .12000001 or angle > math.radians(30.00001):
                raise ValueError(f"{h}: use consecutive TCP waypoints within 120 mm and 30 degrees.")
            track.append((wp["t"], target, wp["gripper"]*1.1 if "gripper" in wp else track[-1][2]))

    def at(h, t):
        track = tracks[h]
        for (a, first, g0), (b, last, g1) in zip(track, track[1:]):
            if t <= b:
                u = min(1., max(0., (t-a)/(b-a)))
                if body.get("interp", "minjerk") == "minjerk":
                    u = u**3 * (10 - 15*u + 6*u*u)
                return interpolate(first, last, u), g0 + u*(g1-g0)
        return track[-1][1:]

    path, actions = Path(), []
    previous = 0.
    for index, end in enumerate(timeline):
        count = 1
        targets = {}
        for h in sets:
            start, _ = at(h, previous)
            goal, grip = at(h, end)
            distance = np.linalg.norm(start[:3, 3] - goal[:3, 3])
            angle = Rotation.from_matrix(goal[:3, :3] @ start[:3, :3].T).magnitude()
            count = max(count, math.ceil(distance/.02), math.ceil(angle/math.radians(8)))
            targets[h] = [*pose7(goal), grip/1.1]
        seconds = end - previous
        actions.append(dict(kind="tcp", hand="both" if len(sets)==2 else next(iter(sets)),
                            targets=targets, seconds=seconds))
        for i in range(1, count+1):
            check()
            candidate = q.copy()
            for h in sets:
                goal, grip = at(h, previous + seconds*i/count)
                robot._place(q)
                if not np.allclose(tcp(robot, h), goal, rtol=0, atol=1e-7):
                    candidate[ARMS[h]] = solve(robot, q, h, goal)["qpos_used_best"]
                candidate[GRIPS[h]] = grip
            path.add(robot, index, q, candidate, seconds/count)
            q = candidate
        previous = end
    return path, actions
