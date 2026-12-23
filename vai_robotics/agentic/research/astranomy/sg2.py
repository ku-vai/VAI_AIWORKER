"""Adapt the Astranomy observation and target interfaces to the SG2 cloth simulator."""
from copy import deepcopy
import math

import numpy as np

from vai_robotics.agentic.research.protocol import HZ, VIEWS
from vai_robotics.agentic.simulations.shirt.control import SHIRT_SCHEMA, validate_waypoints

from .history import select_history

HANDS = ("left", "right")


def schema(preset):
    result = deepcopy(SHIRT_SCHEMA)
    actions = result["properties"]["actions"]
    row = actions["items"]
    row["required"].remove("seconds")
    del row["properties"]["seconds"]
    if preset.policy == "agentic":
        actions["maxItems"] = 1
        row["required"].append("hold_steps")
        row["properties"]["hold_steps"] = {"type": "integer", "minimum": 1, "maximum": 5}
    else:
        actions["maxItems"] = preset.horizon[1]
    return result


def prompt(p):
    lines = [
        "Control the FFW-SG2.",
        "Images are ordered by image_steps, each step showing left, right, then left wrist. Control is 15 Hz.",
        "Each row commands both left and right fingertip centers [x, y, z, grip] simultaneously.",
        "Base frame in mm: X forward [180,630], Y left [-315,315], Z up above the table [6,430].",
        "Orientation is controlled by IK. Rotation matrices map hand axes to base axes. Grip is absolute: 0 open, 1 closed.",
        "Return JSON only. Use assessment acting with actions, or satisfied, partial or blocked with [] to finish.",
    ]
    if "gripper" in p.geometry:
        lines.append("The opposing pads close along hand-local Y. Their center is 223 mm along link 7 local -Z from the wrist.")
    if "camera" in p.geometry:
        lines.append("Pinhole cameras 384x216, fx=fy=187.06 px, cx=192, cy=108. Camera poses are in base axes.")
    if p.policy == "direct":
        lines.append("Joint units are m for the lift and radians otherwise. action_count_if_acting gives [min, max] rows.")
        lines.append("Each issued row lasts exactly one tick. Each tip translation is capped at 20 mm per tick.")
        if p.action == "relative_eef":
            lines.append("Use xyz offsets in the latest measured hand frame from the SAME measured tip for every row.")
        elif p.action == "delta_eef":
            lines.append("Use xyz increments in the latest measured hand axes from the previous target, starting at the measured tip.")
        else:
            lines.append("Use absolute xyz in base axes.")
    else:
        lines.append("Send one absolute xyz target in base axes and hold_steps (1..5). IK interpolates over these ticks.")
        if p.planning == "explicit":
            lines.append("Include a brief high-level task plan in message and update its progress after each observation.")
        elif p.planning == "discourage":
            lines.append("Do not give plans, subgoals or checklists. Report only observations and measurements.")
    return "\n".join(lines) + "\n"


def tracking_error(turn):
    actual = turn["actual"][-1]["fingertips"]
    target = turn["plan"]["actions"][-1]
    return {hand: dict(error_mm=[round(a-b, 3) for a, b in zip(actual[hand][:3], target[hand][:3])],
                       commanded_grip=target[hand][3]/100, measured_grip=actual[hand][3]/100)
            for hand in HANDS}


class Policy:
    """Select explicit replay or continue a trial-scoped Codex thread."""

    def __init__(self, preset, folder):
        self.p, self.folder = preset, folder
        self.samples = {}

    def sample(self, device, tick, joint_names):
        if tick not in self.samples:
            _, q, vertices = device.frames[tick]
            images, cameras, poses = device.view.policy_views(q, vertices)
            names = [f"policy-{tick}-{view}.jpg" for view in VIEWS]
            for name, data in zip(names, images, strict=True):
                (self.folder / name).write_bytes(data)
            state = dict(control_step=tick, eef=poses)
            if self.p.policy == "direct":
                state["joints"] = dict(zip(joint_names, q.round(6).tolist(), strict=True))
            if "camera" in self.p.geometry:
                state["cameras"] = cameras
            self.samples[tick] = names, images, state
        return self.samples[tick]

    def observe(self, record, device, remaining):
        p, turns = self.p, record["turns"]
        now = len(device.frames) - 1
        threaded = record.get("persistent") and p.policy == "agentic"
        steps, prior = ([now], []) if threaded else select_history(p, turns, now)
        context = dict(image_steps=steps, proprioception=[])
        if not threaded or not turns:
            context["instruction"] = record["instruction"]
        names, images = [], []
        for tick in steps:
            files, frames, state = self.sample(device, tick, record["joint_names"])
            names.extend(files)
            images.extend(frames)
            if p.policy == "direct":
                context["proprioception"].append(state)
        if p.policy == "direct":
            context["action_count_if_acting"] = [p.horizon[0], min(p.horizon[1], remaining)] if remaining else [0, 0]
        else:
            context["proprioception"].append(state)
            if prior:
                context["prior_replies"] = [dict(control_step=t["control_step"], reply=t["proposal"]) for t in prior]
            if turns and p.feedback and turns[-1].get("actual"):
                context["tracking"] = tracking_error(turns[-1])
        if turns and turns[-1].get("rejected"):
            context["last_rejection"] = turns[-1]["rejected"]
        return context, images, names

    def decode(self, reply, remaining, state):
        """Resolve offsets first, then apply the published Direct per-step translation bound."""
        p = self.p
        if not isinstance(reply, dict) or not isinstance(reply.get("actions"), list) or not reply["actions"]:
            return validate_waypoints(reply, remaining)
        direct = p.policy == "direct"
        if direct and not p.horizon[0] <= len(reply["actions"]) <= p.horizon[1]:
            raise ValueError(f"Direct requires {p.horizon[0]}–{p.horizon[1]} targets.")
        if not direct and len(reply["actions"]) != 1:
            raise ValueError("Agentic requires one target.")
        origin = {h: np.array(state["eef"][h]["tip_mm"], dtype=float) for h in HANDS}
        target, applied = origin.copy(), origin.copy()
        actions = []
        for row in reply["actions"]:
            expected = {"left", "right"} if direct else {"left", "right", "hold_steps"}
            if not isinstance(row, dict) or set(row) != expected:
                raise ValueError("Invalid target fields.")
            ticks = row.get("hold_steps", 1)
            if type(ticks) is not int or not 1 <= ticks <= 5:
                raise ValueError("hold_steps must be an integer from 1 to 5.")
            action = {"seconds": ticks / HZ}
            for hand in HANDS:
                point = row[hand]
                if (not isinstance(point, list) or len(point) != 4 or point[3] not in (0, 1)
                        or not all(type(v) in (int, float) and abs(v) <= 1000 and math.isfinite(v) for v in point)):
                    raise ValueError(f"{hand} requires [x_mm,y_mm,z_mm,0 or 1].")
                xyz = np.array(point[:3], dtype=float)
                if p.action != "eef":
                    anchor = origin[hand] if p.action == "relative_eef" else target[hand]
                    xyz = anchor + np.array(state["eef"][hand]["rotation"]) @ xyz
                target[hand] = xyz
                diff = xyz - applied[hand]
                if direct and np.linalg.norm(diff) > 20:
                    xyz = applied[hand] + diff * (20 / np.linalg.norm(diff))
                applied[hand] = xyz
                action[hand] = [*xyz.tolist(), point[3]*100]
            actions.append(action)
        return validate_waypoints({**reply, "actions": actions}, remaining, min_seconds=1/HZ)
