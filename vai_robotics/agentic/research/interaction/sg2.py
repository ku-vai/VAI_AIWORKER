"""The only interface between a local study and the supervised SG2 executor."""

from __future__ import annotations

import math
import time

import numpy as np

from ...runtime.model_inputs import ARM_ACTIONS, observation_context
from ...runtime.planners import validate_plan
from ...simulations.shirt.control import validate_waypoints
from ..protocol import HEIGHT, HZ, VIEWS, WIDTH
from .kernel import InvalidCall

SHIRT_ACTIONS = """An action is a bimanual waypoint dict with left and right, both [x, y, z, closure],
and seconds from 0.16 to 4. Use millimetres in the table frame. x is forward in [180,630],
y is robot left in [-315,315], z is above the table in [6,430], closure is 0 open to 100 closed.
Keep the fingertips within 400 mm/s. IK manages rotation."""
FOCAL = HEIGHT / (2 * math.tan(math.pi / 6))


def project_point(probe, depths, poses):
    view, u, v = probe["view"], probe["u"], probe["v"]
    z = float(depths[view][v, u]) * 1000
    if not 0 < z < math.inf:
        return dict(**probe, depth_mm=None, xyz_mm=None)
    pose = poses[view]
    forward, up = np.array(pose["forward"]), np.array(pose["up"])
    right = np.cross(forward, up)
    ray = forward + ((u + 0.5 - WIDTH / 2) * right - (v + 0.5 - HEIGHT / 2) * up) / FOCAL
    pos = np.asarray(pose["position_mm"]) + z * ray
    return dict(**probe, depth_mm=round(z, 2), xyz_mm=pos.round(2).tolist())


class SG2:
    tabletop = False

    def __init__(self, session, device, robot, operator, history):
        self.s, self.device, self.robot = session, device, robot
        self.operator, self.history = operator, history
        self.r = session.record
        self.real = self.r["mode"] == "real"
        if self.real:
            from ...robots.sg2.execution import CONTROL_PERIOD_S

            self.control_dt = CONTROL_PERIOD_S
        else:
            self.control_dt = 1 / HZ
        self._sensor_read = None
        self.wrist_control = self.real or "amp1" in self.r
        self.views = list(self.r.get("camera_views", []) if self.wrist_control else VIEWS)
        self.action_spec = ARM_ACTIONS if self.wrist_control else SHIRT_ACTIONS
        self.initial, _ = self._measure()
        self.r["start_q"] = self.initial.tolist()

    def _measure(self):
        self.s.check()
        q, jpg = self.device.observe(self.s.check)
        self.robot.check_safety_box(q, "관찰 자세")
        return q.copy(), jpg

    def read_pose(self):
        """Read fresh, checked feedback independently of video cadence."""
        if not self.real:
            return self._measure()[0]
        q = self.device.read_pose(self.s.check)
        self.robot.check_safety_box(q, "관찰 자세")
        return q

    def observe(self, q=None):
        if q is None:
            q = self.read_pose()
        self.observation_q = q
        inputs = self.r["inputs"]
        obs = observation_context(inputs, q, self.r, self.robot, None if self.wrist_control else self.device)
        obs.update(cameras=self.views)
        if "amp1" in self.r and not self.r["amp1"].get("calibration"):
            sizes = self.device.image_sizes() if self.real else {k: (WIDTH, HEIGHT) for k in self.views}
            obs["image_sizes"] = {k: dict(width=sizes[k][0], height=sizes[k][1]) for k in self.views}
        if "history" in inputs:
            obs["history"] = self.history[-6:]
        if "executed" in inputs:
            obs["executed"] = self.s.actions.copy()
        if "budget" in inputs or not self.wrist_control:
            obs.update(remaining_actions=self.s.steps_left, remaining_calls=self.s.turns_left)
        return obs

    def images(self, views=None):
        views = self.views if views is None else views
        if not views:
            return {}
        if any(name not in self.views for name in views):
            raise InvalidCall("Camera is unavailable for this episode.")
        q, jpeg = self._measure()
        if self.real:
            return {k: jpeg if k == self.r["camera"] else self.device.wrist_frame(k) for k in views}
        return self.device.view.capture_views(q, self.device.frames[-1][2], views, set())[0]

    def capture(self, depth):
        from ..amp1.sensing.frame import Frame, pinhole, pose

        q = self.capture_q = self.observation_q = self.read_pose()
        if self.real:
            from ...robots.sg2.sensors import capture, transport

            def snapshot():
                if self._sensor_read is None:
                    self._sensor_read = self.s.stack.enter_context(
                        transport.session(self.device.ip, self.views, depth, self.s.check)
                    )
                return self._sensor_read()

            frames = capture(self.device.ip, self.views, depth, self.robot.base_transform(),
                             self.s.check, snapshot=snapshot)
            if depth:
                measured = self.robot.camera_joints(next(iter(frames.values())))
                if measured is not None:
                    self.capture_q = measured
            return frames
        images, poses, depths = self.device.view.capture_views(
            q, self.device.frames[-1][2], self.views, set(self.views) if depth else set()
        )
        k = pinhole(FOCAL, FOCAL, (WIDTH - 1) / 2, (HEIGHT - 1) / 2)
        frames = {}
        for name in self.views:
            spec = poses[name]
            transform = pose(np.asarray(spec["position_mm"]) * 0.001, spec["forward"], spec["up"])
            frames[name] = Frame(images[name], k, transform, depths[name] if depth else None, "MuJoCo")
        return frames

    def remove_robot(self, xyz):
        if not self.wrist_control:
            from ...simulations.shirt.simulation import ORIGIN

            xyz = xyz + ORIGIN
        return self.robot.outside_arms(self.capture_q, xyz, 0.028 if self.wrist_control else 0.004)

    def plan(self, actions, maximum):
        if not isinstance(actions, list) or not actions:
            raise InvalidCall("Expected a non-empty list of actions.")
        validate = validate_plan if self.wrist_control else validate_waypoints
        plan = {"message": "", "actions": actions}
        plan.update({"observe_again": False} if self.wrist_control else {"assessment": "acting"})
        try:
            validate(plan, min(maximum, self.s.steps_left))
        except ValueError as exc:
            raise InvalidCall(str(exc)) from exc
        q = self.read_pose()
        try:
            if self.wrist_control:
                return self.robot.path(q, actions, self.initial, self.s.check)
            return self.device.path(actions, self.s.check)
        except ValueError as exc:
            raise InvalidCall(str(exc)) from exc

    def act(self, actions, execute, turn, maximum=8):
        s = self.s
        s.update(phase="checking")
        path = self.plan(actions, maximum)
        return self.run_path(path, actions, execute, turn)

    def run_path(self, path, actions, execute, turn):
        s = self.s
        if not path:
            raise InvalidCall("The submitted path is empty.")
        if not execute:
            return {"accepted": True, "waypoints": len(path), "executed": False}
        s.check()
        offset = len(s.actions)
        if self.real:
            self.operator.before_motion(s.check, lambda: s.update(phase="awaiting_focus"))
            s.check()
        if self.wrist_control:
            turn.setdefault("waypoints", []).extend(
                {"step": offset + i, "q": target.tolist()} for i, target in path
            )
        turn.setdefault("motion_start", s.rec.elapsed())
        turn["plan"]["actions"].extend(actions)
        s.publish(turn, phase="moving", actions=s.actions + actions)
        s.check()
        started = time.monotonic()
        try:
            achieved = self.device.execute(path, offset, s.check, lambda step: s.update(step=step))
        finally:
            turn["execution_s"] = turn.get("execution_s", 0.0) + time.monotonic() - started
        s.check()
        if self.real:
            self.operator.planning()
        else:
            turn.setdefault("actual", []).extend(achieved)
            self.r["cloth_metrics"] = turn["cloth_metrics"] = self.device.shirt.metrics()
        s.actions.extend(actions)
        turn["motion_end"] = s.rec.elapsed()
        s.publish(turn, executed=len(s.actions), phase="tools", actions=s.actions.copy())
        return {"accepted": True, "executed": True, "actions": len(actions)}
