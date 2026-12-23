"""Run the pinned NVIDIA evaluator with the selected dashboard provider."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from .. import checkouts
from ..bridge import bridge
from .native import commands
from .presets import REVISION
from .transcript import DecisionLimit, Transcript


def prepare(record):
    study = record["astranomy"]
    agent = study["policy"] == "agentic"
    record.update(task_revision=REVISION, controller="droid_joint_ik" if agent else "droid_absolute_ik")
    record["robolab"].update(control=record["controller"])
    study.update(provider=record["planner"], task_revision=REVISION, paper_replication=False,
                 custom_instruction=record["instruction"] != record["task_instruction"])
    if agent:
        study.update(max_llm_calls=record["limits"]["turns"])
        study.pop("max_completion_tokens", None)


def _launch(work, share, record, preset, server, model):
    mounted = f"{checkouts.MOUNT}/{checkouts.mounted('robolab-astranomy')}"
    remote = str(Path(checkouts.MOUNT) / work.relative_to(share))
    args = next(commands(preset.id, record["task"], [record["seed"]]))[1:]
    args[args.index("--instruction-type")+1] = record["variant"]
    args[args.index("--output-folder-name")+1] = remote + "/episode"
    if preset.policy == "agentic":
        args += ["--max-llm-calls", str(record["limits"]["turns"])]
    else:
        args[args.index("--model")+1] = model
    config = dict(args=args, task=record["task"], task_instruction=record["task_instruction"],
                  seed=record["seed"], instruction=record["instruction"], policy=preset.policy,
                  port=server.server_port, camera_path=server.camera_path, model_path=server.model_path)
    (work / "kit.json").write_text(json.dumps(config))
    shutil.copyfile(Path(__file__).with_name("kit.py"), work / "kit.py")
    container, python = checkouts.simulator()
    return ["docker", "exec", "-w", mounted, "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", f"PYTHONPATH={mounted}:{checkouts.MOUNT}/sdk311",
            container, python, "-u", remote + "/kit.py", "--inside"]


def _run(command, work, share, server, check):
    with (work / "kit.log").open("wb") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            while proc.poll() is None:
                check()
                if server.error:
                    raise server.error
                time.sleep(.15)
        except BaseException as exc:
            try:
                checkouts.stop_kit(work, share)
                proc.wait(timeout=3)
            except (OSError, subprocess.SubprocessError) as cleanup:
                exc.add_note(f"RoboLab 종료 처리 오류 · {cleanup}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            raise
    if server.error:
        raise server.error
    if proc.returncode:
        with (work / "kit.log").open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2)-12000))
            lines = stream.read().decode(errors="replace").splitlines()
        detail = next((s for s in reversed(lines) if "Error:" in s), "")
        raise RuntimeError(f"RoboLab {REVISION[:7]} 실행 실패 · {detail[:280] or proc.returncode}")


def _score(work, record):
    file = work / "episode/episode_results.jsonl"
    if not file.is_file():
        raise ValueError("NVIDIA 실행기의 RoboLab 판정 기록이 없습니다.")
    result = json.loads(file.read_text(), parse_constant=lambda _: None)
    if result.get("task_name") != record["task"] or type(result.get("success")) is not bool:
        raise ValueError("RoboLab 판정 기록이 현재 과제와 일치하지 않습니다.")
    record["benchmark_success"] = result["success"]
    record["robolab"].update(evaluation=result, success=result["success"], end_reason="evaluator")


def rollout(folder, record, planner, preset, rec, check, publish_turn, update):
    check()
    root = checkouts.checkout("robolab-astranomy")
    share = checkouts.shared_root()
    if not (share / checkouts.mounted("robolab-astranomy")).is_dir() or not (share / "sdk311").is_dir():
        raise RuntimeError(f"NVIDIA RoboLab 실행 환경을 설치하세요. {checkouts.SETUP}")
    if str(root) not in sys.path:
        sys.path.append(str(root))
    trace = Transcript(folder, record, planner, rec, check, publish_turn, update)
    with tempfile.TemporaryDirectory(dir=share / "work", prefix="nv-") as directory, \
            tempfile.TemporaryDirectory(prefix="agentic-memory-") as memory, bridge(trace, streaming=False) as server:
        work = Path(directory)
        trace.configure(preset, memory)
        cmd = _launch(work, share, record, preset, server, planner.model)
        try:
            _run(cmd, work, share, server, check)
            check()
            _score(work, record)
        except DecisionLimit:
            record.update(stop_reason="turn_limit")
            record["robolab"]["end_reason"] = "limits"
        finally:
            if trace.session:
                trace.session.close()
            if trace.last_image is not None:
                (folder / "final.jpg").write_bytes(trace.last_image)
        update(benchmark_success=record["benchmark_success"])
