"""FFW-SG2 implementation of AMP1 Basic. Only the checked executor can issue commands."""

from __future__ import annotations

import math
import time

import numpy as np

from ...robots.sg2 import tcp
from ...robots.sg2.robot import ARMS, JOINT_NAMES
from ...runtime.planners import validate_plan
from ..interaction.kernel import InvalidCall
from . import preview
from .sensing.frame import WORKSPACES

QUERIES = frozenset(("fk", "ik", "ik_batch", "check", "check_batch", "robot"))
COMMANDS = frozenset(("execute", "preview", "gripper", "hold", "home"))


def budget(session):
    # SG2 accounts in accepted actions. Do not report fictional simulator seconds.
    return dict(step=len(session.actions), steps_left=session.steps_left,
                max_steps=session.record["limits"]["steps"], unit="action",
                motion_s_left=None, wall_left_min=None, idle_timeout_s=None)


def camera_info(obs, views, preset):
    cameras, description = {}, []
    for name in views:
        params = obs.get("calibration", {}).get(name, obs.get("image_sizes", {}).get(name, {"width": None, "height": None}))
        cameras[name] = params
        info = dict(name=name, width=params["width"], height=params["height"],
                    role="wrist" if name.startswith("wrist_") else "scene", depth=preset.depth)
        if info["role"] == "wrist":
            info["ee"] = name.split("_", 1)[1]
        description.append(info)
    return cameras, description


def workspace(scene):
    return {"support": "table", "box": [n for pair in WORKSPACES[scene] for n in pair]}


def observation(world, obs, preset):
    cameras, description = camera_info(obs, world.views, preset)
    obs.pop("image_sizes", None)
    obs.update(ok=True, info_mode="standard", episode=world.s.record.get("number", 1),
               instruction=world.s.record["instruction"], cameras=cameras, mode="awaiting_plan",
               publishing=False, execution=None, last_chunk=None, plan_executing=False,
               control_dt=1 / 480 if world.tabletop else world.control_dt,
               frame_seq=obs.get("capture", 0), **budget(world.s))
    if "perception_notes" in obs:
        # The SG2 has no verified held-object identification. Never use cloth ground truth.
        obs["held"] = None
    if world.tabletop:
        if "objects" in obs and "perception_notes" not in obs:
            obs["object_names"] = obs.pop("objects")
        obs["embodiment"] = dict(name="UR5e", cameras=description, workspace=workspace("tabletop"),
                                 action_space={"preview/execute": [{"pick": "block name", "place": "target name or [x,y] m"}]})
    return obs


class SG2Interface:
    """The same measurements, coordinates, action budget and guards on SIM and REAL."""

    def __init__(self, world, preset):
        self.world, self.s, self.robot = world, world.s, world.robot
        self.preset = preset
        self.joints = "joints" in self.s.record["inputs"]
        self.last_chunk = None

    def describe(self, obs):
        w, robot = self.world, self.robot
        q = w.observation_q
        robot._place(q)
        arms, tools, effectors = [], [], {}
        for h, ids in ARMS.items():
            low, high = tcp.arm_limits(robot, h)
            arms.append(dict(name=h, joints=[JOINT_NAMES[i] for i in ids], q_min=low.tolist(),
                             q_max=high.tolist(), q_home=w.initial[ids].tolist() if self.joints else None))
            tools.append(dict(name=h, arm=h, closing_axis="x", approach_axis="z", tcp_offset=.11,
                              wrist_camera=f"wrist_{h}" if f"wrist_{h}" in w.views else None,
                              gripper=dict(kind="parallel_jaw", model="SG2 linkage",
                                           stroke_m=tcp.STROKE_M, max_width_m=tcp.STROKE_M,
                                           closed_empty=1., held_below=None,
                                           tip_reach_m={"open": .0045, "closing": .03293})))
            effectors[h] = tcp.effector(robot, q, h)
            effectors[h]["wrist_camera"] = tools[-1]["wrist_camera"]
        _, cameras = camera_info(obs, w.views, self.preset)
        obs["embodiment"] = dict(name="FFW-SG2", physical=w.real, frame="sg2_control",
                                 cameras=cameras, arms=arms, end_effectors=tools,
                                 workspace=workspace("arm"), motion_limits={
                                     "waypoints_per_cell": self.preset.horizon[1],
                                     "translation_m": .12, "rotation_deg": 30,
                                     "max_joint_speed_rad_s": tcp.JOINT_SPEED})
        obs["robot"] = dict(effectors["left"], tcp_offset=tools[0]["tcp_offset"], end_effectors=effectors)
        if self.joints:
            obs["robot"].update(q=q[3:17].tolist(), q_home=w.initial[3:17].tolist(),
                                q_min=arms[0]["q_min"] + arms[1]["q_min"],
                                q_max=arms[0]["q_max"] + arms[1]["q_max"])
        obs["last_chunk"] = self.last_chunk
        return obs

    def _query(self, op, body, q, hand, scene):
        robot = self.robot
        if op == "ik_batch":
            return {"results": [self._query("ik", dict(body, tcp=p), q, hand, scene)
                                for p in body["tcps"]]}
        if op == "check_batch":
            return {"results": [self._query("check", dict(body, q=p), q, hand, scene)
                                for p in body["qs"]]}
        self.s.check()
        q = q.copy()
        supplied = body.get("seed" if op == "ik" else "q")
        if supplied is not None:
            part = ARMS[hand] if len(supplied) == 7 else list(range(3, 17))
            q[part] = tcp.vector(supplied, len(part))
        if op == "ik" or (op == "check" and "tcp" in body):
            robot._place(q)
            robot.solvers[hand].capture_reference(robot.env.data.qpos)
            try:
                solution = tcp.solve(robot, q, hand, tcp.matrix(body["tcp"]))
            except ValueError as exc:
                return dict(reachable=False, solutions=[], collision_free=False, contacts=[], message=str(exc))
            q[ARMS[hand]] = solution["qpos_used_best"]
            if op == "ik":
                lo, hi = tcp.arm_limits(robot, hand)
                margin = np.minimum(q[ARMS[hand]]-lo, hi-q[ARMS[hand]]).min()
                return dict(reachable=True, solutions=[dict(q=q[3:17].tolist(),
                            pos_err_mm=solution["position_error_m"]*1000,
                            rot_err_deg=math.degrees(solution["rotation_error_rad"]),
                            limit_margin_rad=float(margin))])
        if op == "check":
            try:
                robot.check(q, q)
            except ValueError as exc:
                return dict(reachable=False, in_limits=False, collision_free=False, contacts=[], message=str(exc))
            contacts = []
            if scene:
                for oid, item in scene.state.perception.objects.items():
                    if oid not in body.get("ignore", []) and not robot.outside_arms(q, item.points[:, :3]).all():
                        contacts.append({"link": "arm/gripper", "obstacle": oid, "clearance_m": 0.})
            return dict(reachable=True, in_limits=True, collision_free=not contacts, contacts=contacts,
                        held_geometry_checked=False)
        robot._place(q)
        if op == "fk":
            result = dict(tcp.effector(robot, q, hand), links=tcp.links(robot, hand))
            if self.joints:
                result["q"] = q[3:17].tolist()
            return result
        from amp.harnesses._sdk_amp1_basic.robolab_harness.render import spheres_from_links

        spheres = [spheres_from_links(tcp.links(robot, h)) for h in ARMS]
        return dict(ok=True, spheres=np.concatenate(spheres).tolist(), approximate=True)

    def request(self, op, body, broker):
        if not isinstance(body, dict):
            raise InvalidCall("Expected an SDK request.")
        hand = body.get("ee", "left")
        if not isinstance(hand, str) or hand not in ARMS and not (op == "gripper" and hand == "*"):
            raise InvalidCall("Expected a left or right end effector.")
        if op not in QUERIES | COMMANDS:
            raise InvalidCall("Unsupported operation.")
        # Failure of feedback, camera health, the stop signal or a real motion
        # must propagate to the trial. Only invalid proposals may be retried.
        before = time.monotonic()
        q = self.world.read_pose()
        try:
            if op in QUERIES:
                if not self.joints and op in ("ik", "ik_batch"):
                    raise ValueError("Arm joint output is disabled for this session.")
                scene = broker.sensing.scene if broker.sensing and broker.sensing.frames else None
                return self._query(op, body, q, hand, scene)
            path, actions = self._plan(op, body, hand, broker, q)
        except (ValueError, TypeError, KeyError, OverflowError, IndexError) as exc:
            if op == "preview":
                return preview.describe(self.robot, body, self.joints, error=exc)
            raise InvalidCall(str(exc)) from exc

        if op == "preview":
            return preview.describe(self.robot, body, self.joints, path)
        broker.turn["planning_s"] = broker.turn.get("planning_s", 0.) + time.monotonic() - before
        if broker.sensing:
            broker.sensing.invalidate()
        reply = self.world.run_path(path, actions, True, broker.turn)
        broker.remaining -= len(actions)
        self.last_chunk = dict(chunk_id=len(self.s.actions), kind=op, status="done", n_steps=len(actions), message=None)
        return dict(reply, ok=True, last_chunk=self.last_chunk)

    def _plan(self, op, body, hand, broker, q):
        world = self.world
        maximum = min(broker.remaining, self.s.steps_left)
        if maximum < 1:
            raise InvalidCall("No action remaining in this cell or episode.")
        self.s.update(phase="checking")
        if op in ("execute", "preview"):
            path, actions = tcp.plan(self.robot, q, body, maximum, self.s.check)
        else:
            seconds = tcp.number(body["duration"])
            if seconds <= 0:
                raise InvalidCall("Expected a positive duration.")
            path = tcp.Path()
            if op == "hold":
                actions = [dict(kind="hold", hand="both", seconds=seconds)]
                path.add(self.robot, 0, q, q.copy(), seconds)
            else:
                if op == "gripper":
                    if type(body["closed"]) is not bool:
                        raise InvalidCall("Expected gripper closed as a boolean.")
                    action = dict(kind="grip", hand="both" if hand == "*" else hand,
                                  values=[100 if body["closed"] else 0])
                else:
                    action = dict(kind="restore", hand=hand, values=[])
                actions = [action]
                validate_plan(dict(message="", actions=actions, observe_again=False), maximum)
                result = self.robot.path(q, actions, world.initial, self.s.check)
                if not result:
                    result = [(0, q.copy())]
                for index, target in result:
                    path.add(self.robot, index, q, target, seconds / len(result))
                    q = target
        return path, actions
