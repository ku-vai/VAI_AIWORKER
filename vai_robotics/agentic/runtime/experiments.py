"""Serialized sessions, trials and operator decisions shared by the web UI and CLI."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import copy
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from statistics import median
import threading
import time
import uuid

from ..benchmarks.robolab import catalog as robolab
from ..benchmarks.tabletop import catalog as tabletop
from ..research import catalog as studies
from ..research.amp1.sg2 import camera_views
from ..research.amp1.presets import recorded_condition
from ..research.interaction.kernel import kernel_info
from vai_robotics.agentic.research.protocol import HZ
from vai_robotics.agentic.robots.sg2.execution import RealRobot, Simulation
from vai_robotics.agentic.robots.sg2.surface import SurfaceCheck, TableHeight
from . import matrix
from .joints import JointStream
from .model_inputs import DEFAULT_INPUTS, INPUT_OPTIONS, model_prompt, observation_context, session_inputs
from .planners import Cancelled, ChatCompletions, REAL_BATCH_STEPS, SCHEMA, TextPlanner, trial_limits, validate_plan
from ..simulations.shirt.control import SHIRT_SCHEMA, validate_waypoints
from .recording import LivePreview, Recording
from .supervision import OperatorLink
from .study_io import store_image
from vai_robotics.agentic.robots.sg2.robot import SG2, JOINT_NAMES, wrist_bounds_mm


def uid():
    return uuid.uuid4().hex


def save(folder, record):
    temp = folder / "result.tmp"
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(folder / "result.json")


def reply_message(turn):
    # Rejected proposals can be malformed. Only expose the short public message.
    reply = turn.get("plan", turn.get("proposal"))
    message = reply.get("message") if isinstance(reply, dict) else None
    return message[:600] if isinstance(message, str) else ""


def tool_name(turn):
    if turn.get("tool_calls"):
        return ", ".join(call["name"] for call in turn["tool_calls"])
    proposal = turn.get("proposal")
    return proposal.get("tool") if isinstance(proposal, dict) else None


def amp1_timing(record):
    """Wall-clock stages. The video clock skips simulator computation."""
    captures = record["amp1"].get("captures", [])
    turns = record["turns"]
    calls = [t["model_s"] for t in turns if "model_s" in t]
    return dict(
        model_median_s=median(calls) if calls else None,
        captures=len(captures),
        capture_s=sum(c["capture_s"] for c in captures),
        warm_capture_median_s=median(c["capture_s"] for c in captures[1:]) if len(captures)>1 else None,
        processing_s=sum(c["processing_s"] for c in captures),
        preview_s=sum(e.get("elapsed_s", 0.) for t in turns for call in t.get("tool_calls", [])
                      for e in call.get("events", []) if e["name"] == "ep.preview"),
        planning_s=sum(t.get("planning_s", 0.) for t in turns),
        execution_s=sum(t.get("execution_s", 0.) for t in turns),
    )


class Experiments:
    def __init__(self, root, planners, *, robot_ip=None, camera="head", robot_factory=SG2, sg2_table=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.planners, self.robot_ip, self.camera = planners, robot_ip, camera
        self.table = None
        table_path = Path(sg2_table) if sg2_table is not None else self.root / "sg2-table.json"
        if robot_ip and (sg2_table is not None or table_path.exists()):
            self.table = TableHeight.read(table_path, robot_ip)
        self.lock = threading.RLock()
        self.record_lock = threading.Lock()
        self.probe_lock = threading.Lock()
        self.joint_stream = JointStream(JOINT_NAMES)
        self.stop = threading.Event()
        self._operator = None
        self._real_device = None
        self.busy = False
        self.closed = False
        self.media_revision = self.encoding_count = 0
        self.live = {}
        self._active_trial = None
        self.error = ""
        self.records = {}
        self._gallery_epoch = uid()
        self._gallery_revision = 0
        self._last_change = {}
        for path in self.root.glob("*/result.json"):
            record = json.loads(path.read_text())
            if path.parent.name == record["id"]:
                if record.get("video_status") == "encoding":
                    # The unnamed JPEG spool cannot survive a process restart.
                    record.update(video_status="failed", video_error="영상 저장 중 프로그램이 종료되었습니다.")
                    save(path.parent, record)
                elif "video_status" not in record:
                    ready = (path.parent / "full.mp4").is_file()
                    record.update(video_status="ready" if ready else "failed",
                                  video_error="" if ready else "저장된 영상이 없습니다.")
                record.setdefault("video_error", "")
                # Older RoboLab runs also reported a camera error on startup failure or cancellation.
                if (record.get("scene") == "robolab" and record["status"] in ("failed", "stopped")
                        and record["video_error"] == "RoboLab에서 받은 카메라 프레임이 없습니다."):
                    record["video_error"] = ""
                self.records[record["id"]] = record
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="agentic")
        self.media_pool = ThreadPoolExecutor(1, thread_name_prefix="agentic-video")
        self.robot = self.pool.submit(robot_factory).result()
        self.home = self.pool.submit(self.robot.render, self.robot.home).result()
        self.shirt_home = {}
        self.new_session("sim")

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.stop.set()
        try:
            self.pool.submit(self.robot.close).result()
        finally:
            self.pool.shutdown()
            self.media_pool.shutdown()

    def _reset(self, mode, scene, inputs, preset=None, task_info=None):
        shirt = None
        preview = None
        if scene != "tabletop" and getattr(self,"scene",None)=="tabletop":
            from ..benchmarks.tabletop.transporter import release
            release()
        if scene == "tabletop":
            from ..benchmarks.tabletop.runner import preview_frame
            preview = preview_frame(task_info)
        use_wrist = scene == "shirt" and preset is not None and preset.policy == "amp1"
        previous = getattr(self.robot, "surface", None)
        try:
            self.robot.surface = (SurfaceCheck(self.robot.env.model, self.table)
                                  if (mode == "real" or use_wrist) and self.table else None)
            if scene == "shirt":
                from ..simulations.shirt.simulation import TABLE, ShirtSimulation

                if use_wrist:
                    height = self.table.top_mm / 1000 if self.table else TABLE
                    shirt = ShirtSimulation(self.robot, fps=HZ, sg2=True, table_height=height)
                else:
                    shirt = ShirtSimulation(self.robot, fps=HZ) if preset else ShirtSimulation(self.robot)
                if use_wrist not in self.shirt_home:
                    self.shirt_home[use_wrist] = shirt.preview()
                preview = self.shirt_home[use_wrist]
        except BaseException:
            self.robot.surface = previous
            raise
        self.scene, self.shirt = scene, shirt
        self.task_info = task_info or {}
        self.inputs = inputs
        self.preset = preset
        self.mode, self.session = mode, uid()
        self.q = shirt.q.copy() if shirt else self.robot.home.copy()
        self.history = []
        self.frame = self.home if mode == "sim" and scene == "arm" else preview
        self.reset_joint_stream()

    def reset_joint_stream(self):
        """Publish only measured hardware poses. The configured home pose belongs to SIM."""
        self.joint_stream.reset(self.session, self.mode, self.scene,
                                self.q if self.mode == "sim" and self.scene in ("arm", "shirt") else None,
                                self.shirt.shirt if self.shirt else None)

    def new_session(self, mode, scene="arm", inputs=None, preset=None, *, task=None, seed=0, variant="default"):
        if mode not in ("sim", "real") or (mode == "real" and not self.robot_ip):
            raise ValueError("REAL은 --robot-ip 설정이 필요합니다.")
        if scene not in ("arm", "shirt", "robolab", "tabletop") or (mode == "real" and scene != "arm"):
            raise ValueError("티셔츠, Tabletop과 RoboLab은 시뮬레이션에서만 가능합니다.")
        if scene == "tabletop" and preset is None:
            preset = "saycan"
        selected = studies.local_preset(preset, mode, scene)
        if selected and scene == "shirt":
            if selected.policy == "amp1":
                inputs = session_inputs("real", "arm", inputs)
            elif inputs is not None:
                raise ValueError("프리셋에서는 모델 입력을 별도로 지정할 수 없습니다.")
            else:
                inputs = studies.preset_inputs(selected)
        inputs = session_inputs(mode, scene, inputs)
        # Docker discovery must not block the operator's state or stop requests.
        task_info = None
        if scene == "robolab":
            if selected and "image" not in inputs:
                raise ValueError("RoboLab 연구 정책에는 카메라 입력이 필요합니다.")
            task_info = robolab.selection(task, seed, variant)
        elif scene == "tabletop":
            if not selected:
                raise ValueError("Tabletop 정책을 선택하세요.")
            task_info = tabletop.selection(task, seed, variant)
        elif task is not None or seed != 0 or variant != "default":
            raise ValueError("과제, 시드, 지시문 유형은 벤치마크 세션에서만 지정하세요.")
        with self.lock:
            if self.closed or self.busy:
                raise ValueError("진행 중인 실험을 먼저 중지하세요.")
            self.pool.submit(self._reset, mode, scene, inputs, selected, task_info).result()
            self.manual_inputs = (list(DEFAULT_INPUTS) if scene == "shirt" and selected and selected.policy != "amp1"
                                  else list(inputs))
            self.live, self.error = {}, ""
            return self.session

    def _update(self, **values):
        with self.lock:
            self.live.update(values)

    @property
    def active_trial(self):
        """Read-only snapshot for on-demand inspection, separate from polled state."""
        with self.lock:
            return self._active_trial

    def _publish_turn(self, info, *, reply=False, study_request=None, **values):
        # Only the latest turn changes. Earlier turns can be shared across snapshots.
        turn = copy.deepcopy(info)
        with self.lock:
            if study_request:
                self._active_trial = dict(self._active_trial, **copy.deepcopy(study_request))
                self.live.update(limits=study_request["limits"].copy())
            self.live.update(values)
            previous = self._active_trial["turns"][:self.live["turn"]-1]
            self._active_trial = dict(self._active_trial, turns=(*previous, turn))
            if turn.get("raw", {}).get("format") in ("study","structured"):
                # In one Codex turn several tool requests/replies can arrive before the model finishes.
                self.live["tool_revision"] = sum(1 + ("result" in call) + len(call.get("events", ()))
                                                 for call in turn.get("tool_calls", ()))
                # Some upstream tools emit several commands after the initial model reply.
                if len(self.live.get("replies", [])) == self.live["turn"]:
                    self.live["replies"][-1].update(count=len(turn.get("plan", {}).get("actions", [])),
                                                   tool=tool_name(turn), message=reply_message(turn),
                                                   rejected=turn.get("rejected"))
            if reply:
                plan = turn.get("plan", {})
                self.live.setdefault("replies", []).append(dict(
                    tool=tool_name(turn),
                    preview=plan.get("preview"), message=reply_message(turn), count=len(plan.get("actions", [])),
                    rejected=turn.get("rejected"), assessment=plan.get("assessment"), model_s=turn["model_s"]))

    def snapshot(self):
        with self.lock:
            return dict(session=self.session, mode=self.mode, scene=self.scene, busy=self.busy, live=copy.deepcopy(self.live),
                        preset=self.preset.id if self.preset else None,
                        study=studies.study_id(self.preset.id) if self.preset else None,
                        supports_policies=studies.supports_policies(self.mode, self.scene),
                        shirt_control="sg2_wrist" if self.shirt and self.preset and self.preset.policy == "amp1" else "fingertips",
                        limits=trial_limits(self.mode, self.scene, "amp1" if self.shirt and self.preset and self.preset.policy == "amp1" else None),
                        inputs=list(self.inputs), manual_inputs=list(self.manual_inputs), input_options=INPUT_OPTIONS, default_inputs=list(DEFAULT_INPUTS),
                        error=self.error, models=list(self.planners), **self.task_info,
                        camera={"robolab":"droid","tabletop":"overhead"}.get(self.scene, self.camera),
                        wrist_bounds_mm=None if self.task_info else wrist_bounds_mm(),
                        sg2_table=self.table.describe() if self.table and self.robot.surface is not None else None,
                        real_enabled=bool(self.robot_ip), has_frame=self.frame is not None,
                        media_revision=self.media_revision, encoding_count=self.encoding_count,
                        gallery_cursor=self._cursor(), count=len(self.records))

    def gallery(self):
        with self.lock:
            return sorted(self.records.values(), key=lambda r: r["created"], reverse=True)

    def _cursor(self):
        return f"{self._gallery_epoch}.{self._gallery_revision}"

    def _remember(self, trial, record):
        # Called under the same lock as the visible count and encoding status.
        self.records[trial] = record
        self._gallery_revision += 1
        self._last_change[trial] = self._gallery_revision

    def gallery_changes(self, cursor):
        """Let active sweeps fetch only finished, encoded or rated trials since the last response."""
        epoch, _, value = cursor.partition(".")
        after = int(value) if epoch == self._gallery_epoch and value.isascii() and value.isdigit() and len(value)<16 else -1
        with self.lock:
            reset = not 0 <= after <= self._gallery_revision
            if reset:
                rows = self.gallery()
            else:
                rows = [self.records[k] for k, rev in self._last_change.items() if rev > after]
            cursor = self._cursor()
        return dict(reset=reset, cursor=cursor, trials=self.summaries(rows))

    def summaries(self, records=None):
        # Keep past session context, observations and dense waypoints in per-trial artifacts.
        fields = ("id", "group", "session", "created", "mode", "model", "instruction",
                  "status", "rating", "model_s", "motion_s", "full_s", "error", "spans",
                  "video_status", "video_error")
        return [dict({k: record[k] for k in fields},
                     scene=record.get("scene", "arm"), controller=record.get("controller"),
                     sg2_table=record.get("sg2_table"),
                     example=record.get("example",False),
                     preset=record.get("preset"), study=record.get("study", studies.study_id(record.get("preset"))),
                     configuration=record.get("configuration"),
                     repeat=record.get("repeat", 1), number=record.get("number"), total=record.get("total"),
                     persistent=record.get("persistent", False), history_mode=record.get("history_mode"),
                     elapsed_s=record.get("elapsed_s"), skill_s=record.get("tabletop",{}).get("skill_s"),
                     task_revision=record.get("task_revision"), task=record.get("task"), task_title=record.get("task_title"),
                     seed=record.get("seed"), variant=record.get("variant"),
                     seed_count=record.get("seed_count"), seed_start=record.get("seed_start"), task_default=record.get("task_default"),
                     task_instruction=record.get("task_instruction"), benchmark_success=record.get("benchmark_success"),
                     limits=record.get("limits"), stop_reason=record.get("stop_reason"), inputs=record.get("inputs"),
                     camera_views=record.get("camera_views"), amp1_condition=recorded_condition(record),
                     amp1_turn1_sha256=record.get("amp1",{}).get("turn1_sha256"),
                     amp1_timing=record.get("amp1_timing"),
                     local_kernel=record.get("local_kernel"),
                     fold_metrics=record.get("fold_metrics"),
                     cloth_metrics=record.get("cloth_metrics"), assessment=record.get("assessment"),
                     turns=[{"plan": t.get("plan"), "actual": t.get("actual"),
                             "tool": tool_name(t),
                             "model_s": t.get("model_s"), "rejected": t.get("rejected"),
                             "rejected_message": reply_message(t) if t.get("rejected") else None}
                            for t in record["turns"]])
                for record in (self.gallery() if records is None else records)]

    def rate(self, trial, rating):
        with self.record_lock:
            if trial not in self.records or rating not in ("success", "failure", None):
                raise ValueError("평가 대상을 확인하세요.")
            updated = dict(self.records[trial], rating=rating)
            save(self.root / trial, updated)
            with self.lock:
                self._remember(trial, updated)

    def _encode(self, trial, rec):
        try:
            rec.finish()
            error = ""
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        # Merge against the latest rating. Disk I/O must not hold the session lock.
        with self.record_lock:
            updated = dict(self.records[trial], video_status="failed" if error else "ready", video_error=error)
            try:
                save(self.root / trial, updated)
            except Exception as exc:
                updated.update(video_status="failed", video_error=f"영상 정보 저장 실패 · {exc}")
            with self.lock:
                self._remember(trial, updated)
                self.encoding_count -= 1
                self.media_revision += 1

    def csv(self):
        fields = ["group", "session", "id", "created", "mode", "scene", "controller", "study", "preset",
                  "model", "persistent", "history_mode", "repeat", "number", "total", "task", "seed", "variant",
                  "task_instruction", "task_revision", "benchmark_success", "turn_limit", "step_limit",
                  "turn_count", "stop_reason", "camera_views", "amp1_condition",
                  "instruction", "status", "assessment", "rating", "model_s", "motion_s", "full_s",
                  "elapsed_s", "error", "condition_id", "parameters", "changes", "scoring", "seed_start","seed_count","task_default","skill_s","example",
                  "local_kernel_sha256", "sensor_requests_per_cell", "amp1_turn1_sha256", "amp1_system_sha256",
                  "model_median_s", "captures", "capture_s", "warm_capture_median_s", "processing_s",
                  "preview_s", "planning_s", "execution_s"]
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for r in self.gallery():
            row = {key: r.get(key) for key in fields}
            row["study"] = r.get("study", studies.study_id(r.get("preset")))
            row["amp1_condition"]=recorded_condition(r)
            row["amp1_turn1_sha256"] = r.get("amp1",{}).get("turn1_sha256")
            row["amp1_system_sha256"] = r.get("amp1",{}).get("system_sha256")
            row.update(r.get("amp1_timing",{}))
            if kernel := r.get("local_kernel"):
                row["local_kernel_sha256"] = kernel["sha256"]
                cap = kernel["sensor_requests_per_cell"]
                row["sensor_requests_per_cell"] = "unlimited" if cap is None else cap
            row["camera_views"] = "|".join(r.get("camera_views", ()))
            row["skill_s"] = r.get("tabletop",{}).get("skill_s")
            if cfg := r.get("configuration"):
                row.update(condition_id=cfg["id"], scoring=cfg.get("scoring"),
                           **{k:json.dumps(cfg[k], ensure_ascii=False, sort_keys=True) for k in ("parameters","changes")})
            limits = r.get("limits") or {}
            row.update(turn_limit=limits.get("turns"), step_limit=limits.get("steps"), turn_count=len(r["turns"]))
            for key, value in row.items():
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    row[key] = "'" + value
            writer.writerow(row)
        return out.getvalue()

    def _ensure_idle(self, session):
        if self.closed or self.busy or session != self.session:
            raise ValueError("세션이 바뀌었거나 이미 작업이 진행 중입니다.")

    def probe_sensors(self, session, preset, wrist_cameras=None):
        from ..research.amp1.sensing.probe import probe

        def check():
            with self.lock:
                self._ensure_idle(session)

        with self.lock:
            check()
            p=studies.local_preset(preset,self.mode,self.scene)
            if self.mode!="real" or not p or p.policy!="amp1" or "image" not in self.inputs:
                raise ValueError("실물 AMP1 세션의 카메라 입력이 필요합니다.")
            views=camera_views(self.camera, [] if wrist_cameras is None and p.depth else wrist_cameras)
            if not self.probe_lock.acquire(blocking=False):
                raise ValueError("이미 센서를 확인하고 있습니다.")
        try:
            result=probe(self.robot_ip,views,p,self.robot,check)
            check()
            return result
        finally:
            self.probe_lock.release()

    def _begin(self, metadata, operator_token):
        # Called with the session lock held, after validating the requested operation.
        self.stop = threading.Event()
        if self.mode == "real":
            if not isinstance(operator_token, str) or not operator_token:
                raise ValueError("대시보드를 새로고침하고 실물 실행을 확인하세요.")
            self._operator = OperatorLink(operator_token, self.stop)
        elif operator_token is not None:
            raise ValueError("실물 연속 실행은 실물 세션에서만 가능합니다.")
        self.busy, self.error = True, ""
        self.live = dict(metadata, phase="starting", actions=[], step=None)

    def _finish(self):
        with self.lock:
            if self._operator is not None:
                self._operator.close()
                self._operator = None
            self._active_trial = None
            self.busy = False

    def bringup(self, session, *, operator_token):
        return self.manual_pose(session, "bringup", operator_token=operator_token)

    def inspect_pose(self, session, operation="reset"):
        """Inspect a fresh, server-sourced pose. Never request a control lease."""
        from ..robots.sg2.inspection import bringup_preview, read_feedback, shutdown_preview

        if operation not in ("reset", "bringup"):
            raise ValueError("확인할 수동 자세를 선택하세요.")

        def ensure_session():
            with self.lock:
                self._ensure_idle(session)
                if self.mode != "real" or self.scene != "arm" or not self.robot_ip:
                    raise ValueError("실물 FFW-SG2 세션에서만 관절값을 확인할 수 있습니다.")

        ensure_session()
        feedback = read_feedback(self.robot_ip)
        # Bringup also uses the normal collision guard. Keep its mutable FK data
        # on the same worker as motion and policy checks.
        with self.lock:
            ensure_session()
            preview = bringup_preview if operation == "bringup" else shutdown_preview
            future = self.pool.submit(preview, self.robot, feedback)
        result = future.result()
        ensure_session()
        return result

    def manual_pose(self, session, operation, *, operator_token, unfold=False):
        """A manual return is independent of the selected model, policy and trial history."""
        with self.lock:
            self._ensure_idle(session)
            if operation not in ("bringup", "reset") or (unfold and operation != "bringup"):
                raise ValueError("지원하지 않는 수동 자세입니다.")
            if self.mode != "real" or self.scene != "arm" or not self.robot_ip:
                raise ValueError("수동 자세 이동은 실물 FFW-SG2 세션에서만 가능합니다.")
            group = uid()
            target = "worker_shutdown" if operation == "reset" else "bringup"
            self._begin(dict(group=group, operation=operation, pose_target=target), operator_token)
            self.frame = None
            self.future = self.pool.submit(self._manual_pose, operation, unfold)
            return group

    def _manual_pose(self, operation, unfold=False):
        try:
            self._operator.wait_for_page(self._check)
            device = RealRobot(self.robot, self.robot_ip, self.camera, LivePreview(self._publish))
            try:
                device.publish_joints = self.joint_stream.publish
                device.open(self._check)
                self._update(phase="checking")
                if operation == "reset":
                    moved = device.reset_pose(self._check, lambda label: self._update(phase="moving", stage=label))
                elif unfold:
                    moved = device.bringup(self._check, lambda label: self._update(phase="moving", stage=label),
                                           unfold=True)
                else:
                    moved = device.bringup(self._check, lambda _: self._update(phase="moving"))
                self._check()
            finally:
                device.close()
            self._update(phase="completed" if moved else "no_action")
        except Cancelled:
            reason = "operator_link_lost" if self._operator.expired else "operator_stop"
            self._update(phase="stopped", stop_reason=reason)
        except Exception as exc:
            with self.lock:
                self.error = str(exc) or type(exc).__name__
                self.live.update(phase="failed")
        finally:
            self._finish()

    def start(self, session, instruction, models, repeats=1, compare=False, presets=None, *,
              persistent=False, preset=None, tasks=None, agentic_turns=None, operator_token=None,
              wrist_cameras=None, real_turns=None, real_steps=None, settings=None, variants=None, seed_count=1):
        with self.lock:
            self._ensure_idle(session)
            current = self.task_info.copy()
        # Look up any extra benchmark instructions outside the session lock.
        cases = matrix.task_cases(current, instruction, tasks, compare)
        with self.lock:
            self._ensure_idle(session)
            group = uid()
            jobs = matrix.jobs(group, cases, mode=self.mode, scene=self.scene, inputs=self.inputs,
                               default=self.preset, planners=self.planners, models=models,
                               repeats=repeats, compare=compare, preset=preset, presets=presets,
                               persistent=persistent, agentic_turns=agentic_turns,
                               real_turns=real_turns, real_steps=real_steps, settings=settings, variants=variants,
                               seed_count=seed_count)
            uses_wrists = False
            for setup, job in jobs:
                if not setup:
                    continue
                apple = setup.policy == "amp1"
                if apple:
                    from ..research.amp1.policy import load

                    load(setup.apple_harness)  # fail before opening a device or beginning a comparison
                if self.mode == "real":
                    enabled = self.inputs
                elif apple and self.scene == "shirt":
                    enabled = [key for key in self.manual_inputs if key in INPUT_OPTIONS["real"]]
                    job["inputs"] = enabled
                else:
                    continue
                if apple and setup.calibration and "image" not in enabled:
                    raise ValueError("AMP1 카메라 보정·깊이 조건에는 세션의 카메라 입력이 필요합니다.")
                if (apple or setup.id in studies.PROFILES) and "image" in enabled:
                    uses_wrists = True
                    wrists = [] if apple and setup.depth and wrist_cameras is None else wrist_cameras
                    job["camera_views"] = camera_views(self.camera, wrists)
            if wrist_cameras is not None and not uses_wrists:
                raise ValueError("손목 카메라를 지원하는 SG2 연구 정책과 카메라 입력을 선택하세요.")
            setup, metadata = jobs[0]
            self._begin(metadata, operator_token)
            self.future = Future()
            self.future.set_running_or_notify_cancel()
            self.pool.submit(self._run, jobs, compare, self.future)
            return group

    def control(self, group, action, token=None, *, focused=True):
        with self.lock:
            if not self.busy or group != self.live["group"]:
                raise ValueError("이미 종료된 실험입니다.")
            if action == "stop":
                self.stop.set()
            elif action in ("pulse", "resume") and self._operator is not None:
                self._operator.pulse(token, focused=focused, resume=action == "resume")
            else:
                raise ValueError("현재 요청과 일치하지 않는 제어 신호입니다.")

    def _check(self):
        if self._operator is not None:
            self._operator.check()
        if self.stop.is_set():
            raise Cancelled()

    def _run(self, jobs, compare, finished):
        try:
            for preset, metadata in jobs:
                with self.lock:
                    if self.stop.is_set():
                        return
                    if self.mode == "real":
                        # A policy switch must keep the measured robot, session and input choices.
                        self.preset = preset
                    elif self.scene in ("robolab","tabletop"):
                        # Each benchmark resets the task from the job's frozen seed.
                        # Keep the operator's session and selected base task unchanged.
                        self.frame = None
                        if not compare:
                            self.preset = preset
                    elif compare or self.preset != preset:
                        inputs = metadata.get("inputs", studies.preset_inputs(preset) if preset else self.manual_inputs)
                        self._reset("sim", self.scene, inputs, preset)
                    trial = uid()
                    self.live = dict(metadata, id=trial, phase="starting", actions=[], step=None)
                folder = self.root / trial
                folder.mkdir()
                model = metadata["model"]
                # Never put the stateful adapter in the shared model registry.
                planner = self.planners[model]
                if metadata["persistent"]:
                    planner = planner.for_trial()
                record = dict(metadata, id=trial, session=self.session, mode=self.mode,
                              limits=metadata["limits"].copy(),
                              planner=type(planner).__name__, scene=self.scene,
                              inputs=list(metadata.get("inputs", self.inputs)), created=datetime.now(timezone.utc).isoformat(),
                              model_s=0., rating=None, status="completed", error="", turns=[],
                              motion_s=0., full_s=0., spans=[])
                if preset:
                    if self.scene in ("robolab","tabletop"):
                        record["inputs"] = studies.local_spec(preset, self.scene)["inputs"]
                    token_limit = 8192 if isinstance(planner, ChatCompletions) else None
                    record.update(studies.trial_fields(preset, model, token_limit, persistent=metadata["persistent"],
                                                       scene=self.scene, inputs=record["inputs"]))
                    if preset.policy == "code-as-policies" or (preset.policy == "amp1" and self.scene != "robolab"):
                        record["local_kernel"] = kernel_info(amp=preset.policy == "amp1")
                if self.scene == "robolab":
                    from ..benchmarks.robolab.client import prepare, run_trial
                    prepare(record, record["task"], record["seed"], preset)
                elif self.scene == "tabletop":
                    from ..benchmarks.tabletop.runner import run_trial
                    record.update(camera="overhead", clock="simulation_plus_model")
                else:
                    record.update(camera=self.camera if self.mode == "real" else "mujoco",
                                  wrist_bounds_mm=wrist_bounds_mm(), joint_names=JOINT_NAMES)
                    if self.mode == "real":
                        record.update(real_execution="continuous", operator_timeout_s=OperatorLink.TIMEOUT)
                    if self.table and self.robot.surface is not None:
                        record["sg2_table"] = self.table.describe()
                    if "amp1" in record:
                        record.update(camera=self.camera, camera_views=record.get("camera_views", []))
                        record["amp1"].pop("wrist_cameras", None)
                        record["amp1"].update(views=record["camera_views"], adapter="sg2")
                    if not preset:
                        record.update(prompt=model_prompt(self.scene, self.inputs),
                                      schema=SHIRT_SCHEMA if self.shirt else SCHEMA)
                with self.lock:
                    self._active_trial = copy.deepcopy(dict(record, turns=()))
                if self.scene in ("robolab","tabletop"):
                    rec = run_trial(folder, record, planner, preset=preset, stop=self.stop, check=self._check,
                                    publish=self._publish, update=self._update, publish_turn=self._publish_turn)
                else:
                    rec = self._trial(folder, record, planner)
                try:
                    save(folder, record)
                except Exception:
                    if rec is not None:
                        rec.raw.close()
                    raise
                with self.lock:
                    self._remember(trial, record)
                    self._active_trial = None
                    if self.scene not in ("robolab","tabletop") and record["status"] == "completed":
                        self.history.append(dict(instruction=record["instruction"], actions=self.live["actions"]))
                    self.live.update(phase=record["status"], step=None, stop_reason=record.get("stop_reason"))
                    if rec is not None:
                        self.encoding_count += 1
                        self.media_pool.submit(self._encode, trial, rec)
        except Exception as exc:
            with self.lock:
                self.error = str(exc) or type(exc).__name__
                self.live.update(phase="failed")
        finally:
            self._finish()
            # The single FIFO encoder reaches this marker after the group's last
            # video. CLI callers wait on it, while control can accept the next job.
            self.media_pool.submit(finished.set_result, None)

    def _publish(self, jpeg):
        self.frame = jpeg

    def wrist_frame(self, trial, camera):
        """Read only the active trial's selected cameras. Do not start a stream on HTTP GET."""
        with self.lock:
            if (not self.busy or not self._real_device or trial != self.live.get("id")
                    or camera not in self.live.get("camera_views", [])[1:]):
                return None
            try:
                return self._real_device.wrist_frame(camera)
            except RuntimeError:
                return None

    def _trial(self, folder, record, planner):
        real = self.mode == "real"
        if real:
            self.frame = None
        if self.shirt:
            device = self.shirt
            record.update(grasp="spring", clock="simulation_plus_model")
            if "amp1" in record:
                record["simulation"] = {"camera_rig": "mujoco_virtual", "table_z_m": device.shirt.table,
                                        "depth": "mujoco_z_buffer", "start": "sg2_home"}
            else:
                record.update(camera="sg2_virtual_triplet" if self.preset else "mujoco_dual",
                              controller="fingertips")
            rec = device.recording(folder, record, self._publish)
        else:
            rec = Recording(folder, real, self._publish)
            if real:
                device = RealRobot(self.robot, self.robot_ip, self.camera, rec,
                                   model_views=record.get("camera_views", ()))
            else:
                device = Simulation(self.robot, self.q, rec)
        device.publish_joints = self.joint_stream.publish
        started = time.monotonic()
        try:
            device.open(self._check)
            if real:
                with self.lock:
                    self._real_device = device
                self._operator.wait_for_page(self._check)
                self._operator.planning()
            if self.preset and (self.preset.policy == "amp1" or self.preset.id in studies.PROFILES):
                from ..research.interaction import rollout
                rollout(self, folder, record, planner, rec, device)
            else:
                self._plan_and_execute(folder, record, device, rec, planner)
        except Cancelled:
            record.update(status="stopped")
            if real:
                record["stop_reason"] = "operator_link_lost" if self._operator.expired else "operator_stop"
                if self._operator.expired:
                    if self._operator.focus_lost:
                        record["error"] = "실물 동작 중 실행 창이 비활성 상태여서 중지했습니다. 실행 창을 앞에 유지하세요."
                    else:
                        record["error"] = (f"실행 화면에서 {OperatorLink.TIMEOUT:g}초 동안 신호가 없어 중지했습니다. "
                                           "실행한 탭의 연결 상태를 확인하세요.")
        except Exception as exc:
            record.update(status="failed", error=str(exc) or type(exc).__name__)
        finally:
            if real:
                with self.lock:
                    self._real_device = None
            try:
                device.close()
            except Exception as exc:
                record.update(status="failed", error=record["error"] + f" 기록 종료 실패 · {exc}")
            if device.q is not None:
                record["end_q"] = device.q.tolist()
                if not real:
                    self.q = device.q.copy()
            record["elapsed_s"] = time.monotonic() - started
            if "amp1" in record:
                record["amp1_timing"] = amp1_timing(record)
        try:
            record.update(rec.freeze())
        except Exception as exc:
            rec.raw.close()
            record.update(video_status="failed", video_error=str(exc) or type(exc).__name__)
            return None
        if record["status"] == "completed" and not record["motion_s"]:
            record["status"] = "no_action"
        record.update(video_status="encoding", video_error="")
        return rec

    def _plan_and_execute(self, folder, record, device, rec, planner):
        actions = []
        policy = studies.create_policy(self.preset, folder, self._check) if self.shirt else None
        arm = studies.adapter(self.preset, "arm")[1] if self.mode == "real" and self.preset else None
        max_steps, max_turns = record["limits"]["steps"], record["limits"]["turns"]
        agentic = self.preset is not None and self.preset.policy == "agentic"
        rejected = None
        for turn in range(max_turns):
            self._check()
            q, jpeg = device.observe(self._check)
            if not turn:
                initial = q.copy()
                record["start_q"] = q.tolist()
            self.robot.check_safety_box(q, "관찰 자세")
            # Enforcement is independent of the optional model inputs.
            remaining = 0 if self.shirt and not agentic and turn == max_turns-1 else max_steps-len(actions)
            inputs = record["inputs"]
            if policy:
                if remaining < self.preset.horizon[0]:
                    remaining = 0
                context, jpeg, image_names = policy.observe(record, device, remaining)
            else:
                context = observation_context(inputs, q, record, self.robot, self.shirt)
                if "history" in inputs:
                    context["history"] = self.history[-6:]
                if "executed" in inputs:
                    context["executed"] = actions
                if "rejected_batch" in inputs:
                    context["rejected_batch"] = rejected
                if "budget" in inputs:
                    context.update(remaining_actions=remaining, remaining_turns=max_turns-turn)
                if arm:
                    prior = arm.observe(self.preset, context, record, self.robot)
                    if "image" in inputs:
                        previous = [t["images"][-1] for t in prior]
                        image_names = previous + [store_image(folder, jpeg)]
                        jpeg = [(folder / name).read_bytes() for name in previous] + [jpeg]
                    else:
                        jpeg, image_names = None, []
                elif "image" in inputs:
                    (folder / f"observation-{turn+1}.jpg").write_bytes(jpeg)
                else:
                    jpeg = None
            prompt = record["prompt"]
            if self.shirt and not policy and not remaining:
                prompt += "Final assessment only. Return empty actions and assess the observed outcome.\n"
            elif not self.shirt and turn == max_turns-1:
                prompt += "Final call. Set observe_again to false.\n"
            prompt += json.dumps(context, ensure_ascii=False, allow_nan=False)
            info = dict(context=context, start=rec.elapsed(), raw={"input": prompt})
            if policy:
                info.update(control_step=context["image_steps"][-1], images=image_names)
            elif arm:
                info.update(images=image_names)
            record["turns"].append(info)
            options = {"schema": record["schema"]} if self.shirt or arm else {}
            # Existing custom planners still accept the original dict-returning interface.
            if isinstance(planner, TextPlanner):
                info["raw"]["input"] = planner.input_text(prompt, record["schema"])
                options["raw"] = info["raw"]
                if self.preset:
                    options["effort"] = self.preset.effort
            self._publish_turn(info, phase="planning", turn=turn+1, step=None, executed=len(actions), message="")
            self._check()
            started = time.monotonic()
            try:
                response = planner(prompt, jpeg, self.stop, **options)
            finally:
                info["model_s"] = time.monotonic() - started
                record["model_s"] += info["model_s"]
                self._publish_turn(info)
            self._check()
            if self.shirt:
                self._update(phase="checking")
                try:
                    if policy:
                        plan = policy.decode(response, remaining, context["proprioception"][-1])
                        info["proposal"] = response
                    else:
                        plan = validate_waypoints(response, remaining)
                    path = device.path(plan["actions"], self._check) if plan["actions"] else []
                except ValueError as exc:
                    # Only the model may revise a rejected batch. Keep rejected
                    # waypoints out of the executed timeline and video chapters.
                    info["rejected"] = str(exc)
                    # Malformed API replies can contain NaN. Exclude non-JSON
                    # values from both the next observation and the trial log.
                    try:
                        json.dumps(response, allow_nan=False)
                    except (ValueError, TypeError):
                        raise exc from None
                    info["proposal"] = response
                    self._publish_turn(info, reply=True, message=str(exc))
                    if agentic and turn == max_turns-1:
                        record["stop_reason"] = "turn_limit"
                        if not actions:
                            record["status"] = "no_action"
                        return
                    if not remaining or (not agentic and turn >= max_turns-2):
                        raise
                    rejected = dict(reason=str(exc), proposal=response)
                    continue
                rejected = None
            elif arm:
                self._update(phase="checking")
                try:
                    plan = arm.decode(self.preset, response, remaining, info=info, last=turn == max_turns-1,
                                      preview=lambda batch: self.robot.path(q, batch, initial, self._check))
                except ValueError as exc:
                    info["rejected"] = str(exc)
                    self._publish_turn(info, reply=True, message=str(exc))
                    raise
                info["proposal"] = response
            else:
                plan = validate_plan(response, min(remaining, REAL_BATCH_STEPS) if self.mode == "real" else remaining)
            info["plan"] = plan
            self._publish_turn(info, reply=True, phase="checking", message=plan["message"],
                               actions=actions+plan["actions"])
            if not plan["actions"]:
                if plan.get("observe_again") and remaining:
                    continue
                if self.shirt:
                    record["assessment"] = plan["assessment"]
                if not actions:
                    record["status"] = "no_action"
                return
            if plan.get("observe_again") and (turn+1 >= max_turns or len(actions)+len(plan["actions"]) >= max_steps):
                raise ValueError("추가 관찰을 위한 동작 또는 호출 횟수가 부족합니다.")
            if not self.shirt:
                try:
                    path = self.robot.path(q, plan["actions"], initial, self._check)
                except ValueError as exc:
                    info["rejected"] = str(exc)
                    raise
                info["waypoints"] = [{"step": len(actions)+index, "q": target.tolist()} for index, target in path]
            if path:
                self._check()
                if self.mode == "real":
                    self._operator.before_motion(self._check, lambda: self._update(phase="awaiting_focus"))
                    self._check()
                info["motion_start"] = rec.elapsed()
                self._publish_turn(info, phase="moving")
                self._check()
                actual = device.execute(path, len(actions), self._check, lambda step: self._update(step=step))
                self._check()
                if self.mode == "real":
                    self._operator.planning()
                info["motion_end"] = rec.elapsed()
                if self.shirt:
                    info["actual"] = actual
                    record["cloth_metrics"] = info["cloth_metrics"] = device.shirt.metrics()
                self._publish_turn(info)
            actions = actions + plan["actions"]
            if self.mode == "real" and len(actions) == max_steps:
                record["stop_reason"] = "step_limit"
            if not self.shirt and not plan["observe_again"]:
                return
        if agentic:
            record["stop_reason"] = "turn_limit"
