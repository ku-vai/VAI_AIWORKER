"""Adapt the official relative-IK worker to the shared research policy interface."""

from __future__ import annotations

import numpy as np

from ...research.interaction import run_policy
from ...research.interaction.kernel import InvalidCall
from ...research.interaction.session import Session
from . import policy
from .client import _observation


class Droid:
    tabletop = depth = False
    views = tuple(policy.VIEWS)
    action_spec = """Each DROID action is [dx,dy,dz,rx,ry,rz,grip] over 1/15 second.
Relative XYZ translation in metres (norm <= 0.10), rotation vector in radians (norm <= 0.5).
Base +X forward, +Y left, +Z up. Differential IK scales both by 0.5.
Grip is absolute in [0,1] with >0.5 closed. Measured joints are radians then closure fraction."""

    def __init__(self, s, worker):
        self.s, self.worker = s, worker
        self.episode = s.record["robolab"]
        self._read(worker.observe(), 0)
        self.episode.update(
            max_steps=self.state["max_steps"], environment_instruction=self.state.get("instruction")
        )
        limits = s.record["limits"]
        limits["steps"] = min(self.state["max_steps"], limits["steps"])
        s.record["start_q"] = self.state["q"]

    def _read(self, state, step):
        frames, self.jpeg = _observation(state, self.episode, step)
        self.frames = dict(zip(self.views, frames, strict=True))
        self.state = state
        self.s.record["end_q"] = state["q"]
        self.s.rec.capture(self.jpeg)

    def observe(self):
        return {"joints": dict(zip(policy.JOINT_NAMES, self.state["q"], strict=True)), "cameras": self.views}

    def images(self, views=None):
        if views is None:
            return self.frames
        return {key: self.frames[key] for key in views}

    def check_end(self):
        if self.state["success"] or self.state["truncated"]:
            self.s.record["benchmark_success"] = self.state["success"]
            self.episode["end_reason"] = "terminated" if self.state["success"] else "truncated"
            self.s.end("benchmark_" + self.episode["end_reason"])
        if self.s.steps_left == 0:
            self.s.end("step_limit")

    def act(self, actions, execute, turn, maximum=8):
        s = self.s
        self.check_end()
        try:
            plan = policy.decode(
                {"message": "", "assessment": "acting", "actions": actions}, min(s.steps_left, maximum)
            )
        except ValueError as exc:
            raise InvalidCall(str(exc)) from exc
        if not execute:
            return {"accepted": True, "executed": False, "actions": len(actions)}
        turn.setdefault("motion_start", s.rec.elapsed())
        for action in plan["actions"]:
            s.check()
            step = len(s.actions)
            s.publish(turn, phase="moving", step=step, actions=s.actions + [action])
            s.rec.measure(np.asarray(self.state["q"]), step)
            self._read(self.worker.observe(action["values"]), step + 1)
            s.rec.measure(np.asarray(self.state["q"]), step)
            s.actions.append(action)
            turn["plan"]["actions"].append(action)
            turn.setdefault("actual", []).append(
                {k: self.state[k] for k in ("step", "q", "ee_pos", "ee_quat", "success", "truncated")}
            )
            turn["motion_end"] = s.rec.elapsed()
            s.publish(turn, phase="tools", executed=len(s.actions))
            self.check_end()
        return {"accepted": True, "executed": True, "actions": len(actions)}


def rollout(folder, record, planner, preset, rec, worker, stop, check, update, publish_turn):
    with Session(folder, record, planner, rec, check, publish_turn, update, stop) as s:
        world = Droid(s, worker)
        world.check_end()
        run_policy(world, preset)
    world.episode.setdefault("end_reason", "limits" if record.get("stop_reason") else "model")
    update(benchmark_success=record["benchmark_success"], actions=s.actions)
    (folder / "final.jpg").write_bytes(world.jpeg)
