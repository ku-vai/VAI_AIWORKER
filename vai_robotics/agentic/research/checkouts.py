"""Resolve the pinned research trees without importing either simulator into the UI."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

from ..benchmarks.robolab.catalog import docker_command
from .amp1.native import BENCHMARK_REVISIONS, REVISION as AMP
from .astranomy.presets import REVISION as ASTRANOMY

ROOT = Path(__file__).resolve().parents[3]
CACHE = Path(os.getenv("AGENTIC_RESEARCH_ROOT", ROOT / ".cache/agentic/research")).resolve()
MOUNT = "/workspace/.agentic-amp"
VERSIONS = {"ml-amp": AMP, "robolab-amp": BENCHMARK_REVISIONS["robolab"], "robolab-astranomy": ASTRANOMY}
SETUP = "python -m vai_robotics.agentic.research.setup"


def checkout(name):
    path = CACHE / name
    if path.is_dir():
        git = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
        if not git.returncode and git.stdout.strip() == VERSIONS[name]:
            return path
    raise RuntimeError(f"{name} {VERSIONS[name][:7]} 설치를 확인하세요. {SETUP}")


def mounted(name):
    return ("ml-amp-" if name == "ml-amp" else "robolab-") + VERSIONS[name][:7]


def simulator():
    _, _, _, _, root, container, _, _ = docker_command()
    return container, root + "/.venv/bin/python"


def shared_root():
    container, _ = simulator()
    template = '{{range .Mounts}}{{if eq .Destination "/workspace"}}{{.Source}}{{end}}{{end}}'
    proc = subprocess.run(["docker", "inspect", "-f", template, container], capture_output=True, text=True, timeout=8)
    source = proc.stdout.strip()
    if proc.returncode or not source.startswith("/"):
        raise RuntimeError("RoboLab 컨테이너의 /workspace 공유 폴더를 확인하세요.")
    return Path(source) / Path(MOUNT).name


def stop_kit(work, share):
    # Stopping docker exec on the host can leave Kit behind. Only signal the job
    # whose process arguments contain this trial's unique, private script path.
    # Docker may still be starting. The container checks this after publishing
    # its PID, so a cancellation before that point also stops the trial.
    (work / "cancelled").touch()
    pidfile = work / "kit.pid"
    if not pidfile.is_file():
        return
    pid = pidfile.read_text().strip()
    if not pid.isdecimal() or int(pid) < 2:
        return
    script = str(Path(MOUNT) / work.relative_to(share) / "kit.py")
    container, python = simulator()
    code = r"""import os, signal, sys, time
pid = int(sys.argv[1])
try:
    fd = os.pidfd_open(pid)
    args = open(f'/proc/{pid}/cmdline', 'rb').read().split(b'\x00')
    if args[2:4] == [sys.argv[2].encode(), b'--inside']:
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        time.sleep(1)
        signal.pidfd_send_signal(fd, signal.SIGKILL)
except (ProcessLookupError, FileNotFoundError):
    pass
"""
    subprocess.run(["docker", "exec", container, python, "-c", code, pid, script],
                   capture_output=True, timeout=8, check=True)
