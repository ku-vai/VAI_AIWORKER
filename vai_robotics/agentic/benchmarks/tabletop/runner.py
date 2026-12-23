"""Execute one independent task from seed. Controllers never receive the evaluator or goal."""

from __future__ import annotations

import math
import random
import time

from ...research.interaction import run_policy
from ...research.interaction.kernel import InvalidCall
from ...research.interaction.session import Session
from ...runtime.planners import Cancelled
from ...runtime.recording import Recording
from . import catalog
from .physics import FPS, HZ, Table

ACTION_SPEC = """Each action is {"pick": block name, "place": target}. Use the exact name of a block,
bowl or landmark as a target, or [x, y] in metres. Workspace [-0.3, 0.3] x [-0.8, -0.2].
+x is right, +y is up the table in the image. One action is a physical pick and place."""


def preview_frame(task):
    table = Table(task["task"], task["seed"])
    try:
        return table.render()
    finally:
        table.close()


class Workspace:
    tabletop = True
    views = ("overhead",)
    action_spec = ACTION_SPEC

    def __init__(self, session, table):
        self.s, self.table = session, table
        self.table.motion = session.options.get("motion", "fixed")
        self.names = list(self.poses())
        self.rng = random.Random(session.record["seed"])

    def poses(self):
        return self.table.positions()

    def observe(self):
        return {"objects": self.names, "landmarks": list(catalog.PLACES), "cameras": list(self.views)}

    def remove_robot(self, xyz):
        return self.table.outside_robot(xyz)

    def capture(self, depth):
        return {"overhead": self.table.observation(depth)}

    def images(self, views=None):
        if views is not None and list(views) != list(self.views):
            raise InvalidCall("Use the overhead camera.")
        return {"overhead": self.table.render()}

    def resolve(self, action, poses):
        if not isinstance(action, dict) or set(action) != {"pick", "place"}:
            raise InvalidCall("Expected pick and place.")
        pick, goal = action["pick"], action["place"]
        if not isinstance(pick, str) or pick not in poses or not pick.endswith(" block"):
            raise InvalidCall("Pick an existing block.")
        if isinstance(goal, str):
            if goal == pick or goal not in poses and goal not in catalog.PLACES:
                raise InvalidCall("Use another object or an available landmark as target.")
            if self.s.options.get("skill") == "transporter":
                # Only membership is used. The visual skill obtains both coordinates from pixels.
                return None
            target = list(poses.get(goal) or catalog.PLACES[goal])
        elif (
            isinstance(goal, list)
            and len(goal) in (2, 3)
            and all(type(x) in (float, int) and math.isfinite(x) for x in goal)
        ):
            target = [*goal[:2], 0.0]
            # XY targets may identify the centre of another object.
            nearby = [v[2] for k, v in poses.items() if k != pick and math.dist(v[:2], goal[:2]) < 0.03]
            target[2] = max(nearby, default=0.0)
        else:
            raise InvalidCall("Target must be a name or an XY point.")
        if any(
            not (-0.30 <= p[0] <= 0.30 and -0.80 <= p[1] <= -0.20 and -0.02 <= p[2] <= 0.22)
            for p in (poses[pick], target)
        ):
            raise InvalidCall("Pick or place target is outside the workspace.")
        return poses[pick], target

    def act(self, actions, execute, turn, maximum=8):
        s = self.s
        if not isinstance(actions, list) or not 1 <= len(actions) <= min(maximum, s.steps_left):
            raise InvalidCall("Provide actions within the remaining step limit.")
        poses = self.poses()
        for action in actions:
            self.resolve(action, poses)
        if not execute:
            return {"accepted": True, "executed": False, "actions": len(actions)}
        for action in actions:
            s.check()
            step = len(s.actions)
            resolved = self.resolve(action, self.poses())
            if resolved is None:
                from .transporter import skill

                start, target = skill(self.table, s, action, step, turn)
            else:
                start, target = resolved
            s.check()
            noise = s.options.get("place_noise_mm", 0) / 1000
            if noise:
                for i in range(2):
                    target[i] += self.rng.gauss(0, noise)
            move = dict(kind="pick_place", **action)
            turn.setdefault("motion_start", s.rec.elapsed())
            turn["plan"]["actions"].append(move)
            s.actions.append(move)
            s.publish(turn, phase="moving", step=step, actions=s.actions.copy())
            s.rec.measure(self.table.q(), step)
            trace = {"step": step, "start": start, "target": target}
            try:
                self.table.manipulate(start, target, step)
            except ValueError as exc:
                trace["error"] = str(exc)
            finally:
                trace.update(positions=self.poses())
                turn.setdefault("actual", []).append(trace)
                turn["motion_end"] = s.rec.elapsed()
                s.publish(turn, phase="tools", executed=len(s.actions))
            if "error" in trace:
                raise InvalidCall(trace["error"])
        return {"accepted": True, "executed": True, "actions": len(actions)}


def run_trial(folder, record, planner, *, stop, check, publish, update, publish_turn, preset):
    started = time.monotonic()
    table = rec = None
    try:
        table = Table(record["task"], record["seed"])
        table.check = check
        record.update(
            start_q=table.q().tolist(),
            benchmark_success=None,
            tabletop={
                "engine": "PyBullet",
                "physics_hz": HZ,
                "initial": table.positions(),
                "success_threshold_mm": 40,
                "robot": "UR5e",
                "seed": record["seed"],
                "motion": record.get("configuration", {}).get("parameters", {}).get("motion", "fixed"),
            },
        )
        if record.get("configuration", {}).get("parameters", {}).get("skill") == "transporter":
            from . import weights

            weights.check()
            record["tabletop"].update(
                skill="transporter", weights={k: v[1] for k, v in weights.CHECKPOINTS.items()}
            )
        rec = Recording(
            folder,
            False,
            publish,
            fps=FPS,
            clock=lambda: record["model_s"] + record["tabletop"].get("skill_s", 0) + table.ticks / HZ,
        )

        def capture(q, step, jpeg):
            rec.measure(q, step)
            rec.capture(jpeg)

        table.capture = capture
        start = table.render()
        rec.capture(start)
        (folder / "initial.jpg").write_bytes(start)
        with Session(folder, record, planner, rec, check, publish_turn, update, stop) as session:
            run_policy(Workspace(session, table), preset)
        check()
        original = record.get("task_default", record["instruction"] == record["task_instruction"])
        if original:
            record["benchmark_success"] = catalog.score(
                record["task"], table.layout["goal"], table.positions()
            )
        record["tabletop"]["evaluation"] = "task" if original else "custom_instruction"
        update(benchmark_success=record["benchmark_success"])
    except Cancelled:
        record.update(status="stopped", stop_reason="operator_stop")
    except Exception as exc:  # noqa: BLE001 - persist the failure and release this trial's physics client.
        record.update(status="failed", error=str(exc) or type(exc).__name__)
    finally:
        if table is not None:
            try:
                if rec is not None:
                    record["end_q"] = table.q().tolist()
                    record["tabletop"]["final"] = table.positions()
                    end = table.render()
                    rec.capture(end)
                    (folder / "final.jpg").write_bytes(end)
            finally:
                table.close()
        record["elapsed_s"] = time.monotonic() - started
    if rec is None:
        record.update(video_status="failed", video_error="")
        return None
    try:
        record.update(rec.freeze())
    except Exception as exc:  # noqa: BLE001 - report an encoder failure separately from the outcome.
        rec.raw.close()
        record.update(video_status="failed", video_error=str(exc))
        return None
    if record["status"] == "completed" and not record["motion_s"]:
        record["status"] = "no_action"
    record.update(video_status="encoding", video_error="")
    return rec
