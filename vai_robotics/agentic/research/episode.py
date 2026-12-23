"""Record observations independently of model attachments and policy calls."""
import threading

import numpy as np


class Episode:
    def __init__(self, folder, record, planner, rec, check, publish_turn, update):
        self.folder, self.record, self.planner = folder, record, planner
        self.rec, self.check, self.publish, self.update = rec, check, publish_turn, update
        self.episode = record["robolab"]
        self.actions = []
        self.action_kind = "droid_pose"
        self.lock = threading.RLock()
        self.last_image = None

    def begin_turn(self, turn):
        record = self.record
        record["turns"].append(turn)
        self.publish(turn, turn=len(record["turns"]), phase="planning", step=None, message="",
                     executed=len(self.actions), study_request={k: record[k] for k in ("prompt", "schema", "limits")})

    def frame(self, event):
        from ..benchmarks.robolab.client import _observation
        self.check()
        with self.lock:
            record, episode = self.record, self.episode
            step = len(self.actions) + int(self.last_image is not None)
            if (event["instruction"] != record["instruction"] or event["step"] != step
                    or event["task"] != record["task"]):
                raise ValueError("연구 실행기의 과제, 지시문 또는 스텝이 선택한 조건과 다릅니다.")
            event.update(control=episode["control"], hz=episode["hz"], seed=episode["seed"],
                         success=False, truncated=False)
            if step == 0:
                episode.update(max_steps=event["max_steps"], environment_instruction=event["instruction"])
                # This is the task deadline. It can be shorter than the selected decision budget.
                record["limits"]["steps"] = event["max_steps"]
                record["start_q"] = event["q"]
            else:
                command = np.asarray(event["action"], dtype=float)
                if command.shape != (8,) or not np.isfinite(command).all():
                    raise ValueError("DROID 실행 명령의 8개 값을 확인하세요.")
                turn = record["turns"][-1]
                turn.setdefault("motion_start", self.rec.elapsed())
                self.rec.measure(np.asarray(record["end_q"]), step-1)
            _, jpeg = _observation(event, episode, step)
            episode.pop("success", None)
            episode.pop("truncated", None)
            self.last_image = jpeg
            self.rec.capture(jpeg)
            record["end_q"] = event["q"]
            if step:
                self.rec.measure(np.asarray(event["q"]), step-1)
                command = dict(kind=self.action_kind, values=event["action"])
                self.actions.append(command)
                turn["plan"]["actions"].append(command)
                turn.setdefault("actual", []).append({k: event[k] for k in ("step", "q", "ee_pos", "ee_quat")})
                turn["motion_end"] = self.rec.elapsed()
                self.publish(turn, phase="moving", step=step-1, executed=step, actions=self.actions.copy())
