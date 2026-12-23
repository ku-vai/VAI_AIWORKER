"""Discover installed benchmark tasks without starting Isaac or importing its packages."""
import json
import os
from pathlib import Path
import re
import subprocess

from . import SUITES


def docker_command():
    container = os.getenv("AGENTIC_ROBOLAB_CONTAINER", "robolab")
    root = os.getenv("AGENTIC_ROBOLAB_ROOT", "/home/robolab/RoboLab")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", container) or not root.startswith("/"):
        raise ValueError("RoboLab 컨테이너 이름과 저장소의 절대 경로를 확인하세요.")
    return ["docker", "exec", "-i", "-w", root, container, ".venv/bin/python", "-u"]


def catalog():
    # Only the explicit catalog request and new_session need Docker. Never probe on state polls.
    def unavailable(reason):
        return dict(available=False, reason=reason, tasks=[])

    try:
        script = Path(__file__).with_name("read_tasks.py").read_text()
        proc = subprocess.run([*docker_command(), "-c", script], capture_output=True, text=True, timeout=8)
        if proc.returncode:
            return unavailable("RoboLab 컨테이너가 실행 중인지, 저장소 경로와 .venv가 맞는지 확인하세요.")
        data = json.loads(proc.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return unavailable("Docker로 RoboLab 환경을 읽을 수 없습니다. 컨테이너 설정과 접근 권한을 확인하세요.")
    if not data["assets"]:
        return unavailable("RoboLab의 assets 폴더에 로봇, 장면, 물체 데이터를 설치하세요.")
    tasks = [data["tasks"][name] for name in sorted(SUITES["full120"]) if name in data["tasks"]]
    if not tasks:
        return unavailable("설치된 RoboLab에서 호환되는 벤치마크 과제를 찾지 못했습니다.")
    return dict(available=True, tasks=tasks, reason="", revision=data["revision"])


def selection(task, seed, variant, *, source=None):
    if not isinstance(task, str) or task not in SUITES["full120"]:
        raise ValueError("RoboLab-120 목록에서 과제를 선택하세요.")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("시드는 0부터 2147483647까지의 정수여야 합니다.")
    if variant not in ("default", "vague", "specific"):
        raise ValueError("지시문 유형을 확인하세요.")
    if source is None:
        source = catalog()
    if not source["available"]:
        raise ValueError(source["reason"])
    info = next((item for item in source["tasks"] if item["id"] == task), None)
    if not info or variant not in info["instruction"]:
        raise ValueError("설치된 RoboLab에 해당 과제 또는 지시문이 없습니다.")
    return dict(task=task, seed=seed, variant=variant, task_instruction=info["instruction"][variant],
                task_revision=source.get("revision"))
