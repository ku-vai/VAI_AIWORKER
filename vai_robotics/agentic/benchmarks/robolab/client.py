"""Run the dashboard model loop against one official RoboLab DROID episode."""
from __future__ import annotations

import base64
import math
import time

import cv2
import numpy as np

from ...runtime.planners import Cancelled
from ...runtime.recording import Recording
from . import SUITES, policy
from .transport import Worker


def prepare(record, task, seed, preset=None):
    if task not in SUITES["full120"] or type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("등록된 RoboLab 과제와 유효한 시드를 선택하세요.")
    if record["mode"] != "sim" or record["scene"] != "robolab" or set(record["inputs"]) - {"image", "joints"}:
        raise ValueError("RoboLab은 시뮬레이션에서 카메라와 관절 입력만 지원합니다.")
    record.pop("wrist_bounds_mm", None)
    if preset is None:
        record.update(prompt=policy.prompt(record["inputs"]), schema=policy.SCHEMA)
    record.update(task=task, seed=seed, controller="droid_relative_ik",
                  camera="droid_triplet", joint_names=policy.JOINT_NAMES,
                  clock="simulation_plus_model", benchmark_success=None,
                  robolab=dict(task=task, seed=seed, control="relative", hz=policy.HZ, views=list(policy.VIEWS), steps=0))
    if preset and "configuration" not in record:
        from ...research.catalog import adapter
        _, runner = adapter(preset, "robolab")
        runner.prepare(record)


def _observation(event, episode, step):
    if (event.get("step") != step or event.get("task") != episode["task"] or event.get("seed") != episode["seed"]
            or event.get("control", "relative") != episode["control"]
            or event.get("hz") != policy.HZ or type(event.get("max_steps")) is not int or event["max_steps"] < 1
            or type(event.get("success")) is not bool or type(event.get("truncated")) is not bool):
        raise ValueError("RoboLab 환경 또는 제어 단계가 요청과 일치하지 않습니다.")
    for name, size in (("q", 8), ("ee_pos", 3), ("ee_quat", 4)):
        values = event.get(name)
        if (not isinstance(values, list) or len(values) != size
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
            raise ValueError("RoboLab 로봇 상태가 올바르지 않습니다.")
    frames, tiles = [], []
    for view in policy.VIEWS:
        data = base64.b64decode(event["images"][view], validate=True)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or not data.startswith(b"\xff\xd8"):
            raise ValueError("RoboLab 카메라 이미지를 읽을 수 없습니다.")
        frames.append(data)
        tiles.append(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA))
    jpeg = cv2.imencode(".jpg", cv2.hconcat(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
    episode.update(steps=step, truncated=event["truncated"], success=event["success"])
    return frames, jpeg


def _rollout(folder, record, planner, worker, rec, *, stop, check, update, publish_turn):
    episode = record["robolab"]
    state = worker.observe()
    frames, jpeg = _observation(state, episode, 0)
    episode.update(max_steps=state["max_steps"], environment_instruction=state.get("instruction"))
    limit = min(state["max_steps"], record["limits"]["steps"])
    record["limits"]["steps"] = limit
    record["start_q"] = record["end_q"] = state["q"]
    rec.capture(jpeg)
    actions, rejection = [], None
    for turn_index in range(record["limits"]["turns"]):
        check()
        if state["success"] or state["truncated"] or state["step"] >= limit:
            break
        remaining = limit - state["step"]
        turn, response = policy.infer(folder, record, planner, state, frames, start=rec.elapsed(), stop=stop,
                                      publish_turn=publish_turn, rejection=rejection)
        check()
        try:
            plan = policy.decode(response, remaining)
        except ValueError as exc:
            rejection = turn["rejected"] = str(exc)
            publish_turn(turn, reply=True, message=rejection)
            continue
        rejection = None
        turn["plan"] = plan
        publish_turn(turn, reply=True, message=plan["message"], actions=actions+plan["actions"])
        if not plan["actions"]:
            if plan.get("observe_again"):
                continue
            record["assessment"] = plan["assessment"]
            break
        turn.update(motion_start=rec.elapsed(), actual=[])
        publish_turn(turn, phase="moving")
        for action in plan["actions"]:
            check()
            step = state["step"]
            update(step=step)
            rec.measure(np.asarray(state["q"]), step)
            state = worker.observe(action["values"])
            frames, jpeg = _observation(state, episode, step+1)
            record["end_q"] = state["q"]
            rec.measure(np.asarray(state["q"]), step)
            rec.capture(jpeg)
            actions.append(action)
            actual = {key: state[key] for key in ("step", "q", "ee_pos", "ee_quat", "success", "truncated")}
            turn["actual"].append(actual)
            turn["motion_end"] = rec.elapsed()
            publish_turn(turn, executed=len(actions))
            if state["success"] or state["truncated"]:
                break
    if rejection:
        raise ValueError(rejection)
    # A model stopping or exhausting the local budget is not an evaluator verdict.
    if state["success"] or state["truncated"]:
        record["benchmark_success"] = state["success"]
        episode["end_reason"] = "terminated" if state["success"] else "truncated"
    else:
        episode["end_reason"] = "model" if "assessment" in record else "limits"
        if "assessment" not in record:
            record["stop_reason"] = "step_limit" if state["step"] >= limit else "turn_limit"
    update(benchmark_success=record["benchmark_success"], actions=actions)
    (folder / "final.jpg").write_bytes(jpeg)


def run_trial(folder, record, planner, *, stop, check, publish, update, publish_turn, preset=None):
    """Return a frozen recording for the existing asynchronous video encoder."""
    episode = record["robolab"]
    started = time.monotonic()
    rec = Recording(folder, False, publish, fps=policy.HZ,
                    clock=lambda: record["model_s"] + episode["steps"] / policy.HZ)
    try:
        if preset and "configuration" not in record:
            from ...research.catalog import adapter
            _, runner = adapter(preset, "robolab")
            runner.rollout(folder, record, planner, preset, rec, check, publish_turn, update)
        else:
            with Worker(episode["task"], episode["seed"], check,
                        variant=record.get("variant", "default")) as worker:
                if preset:
                    from .interaction import rollout
                    rollout(folder, record, planner, preset, rec, worker, stop, check, update, publish_turn)
                else:
                    _rollout(folder, record, planner, worker, rec, stop=stop, check=check, update=update,
                             publish_turn=publish_turn)
    except Cancelled:
        record.update(status="stopped")
    except Exception as exc:
        record.update(status="failed", error=str(exc) or type(exc).__name__)
    record["elapsed_s"] = time.monotonic() - started
    if not rec.frames and record["status"] in ("failed", "stopped"):
        # Startup failed or was cancelled before recording could begin.
        rec.raw.close()
        record.update(video_status="failed", video_error="")
        return None
    try:
        if not rec.frames:
            raise ValueError("RoboLab에서 받은 카메라 프레임이 없습니다.")
        record.update(rec.freeze())
    except Exception as exc:
        rec.raw.close()
        record.update(video_status="failed", video_error=str(exc) or type(exc).__name__)
        return None
    if record["status"] == "completed" and not record["motion_s"]:
        record["status"] = "no_action"
    record.update(video_status="encoding", video_error="")
    return rec
