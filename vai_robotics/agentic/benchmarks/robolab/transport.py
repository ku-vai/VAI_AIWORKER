"""One isolated Isaac episode, launched inside an existing RoboLab container."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import secrets
import select
import subprocess
import threading
import time

from .catalog import docker_command

SOURCE = Path(__file__).with_name("isaac_worker.py")
PREFIX = b"@@AGENTIC@@"
MAX_LINE = 8 * 1024 * 1024
STARTUP_TIMEOUT, STEP_TIMEOUT = 300, 60

# Killing docker exec alone detaches the Python process. Check its unique launch
# argument inside the container and use a pidfd where Python provides one.
_SIGNAL = """
import os, signal, sys
pid, launch, signum = sys.argv[1:]
try:
    fd = os.pidfd_open(int(pid)) if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal') else None
    with open('/proc/' + pid + '/cmdline', 'rb') as f:
        args = f.read().split(b'\\0')
    if args[2:4] == [b'-c', launch.encode()]:
        if fd is None:
            os.kill(int(pid), int(signum))
        else:
            signal.pidfd_send_signal(fd, int(signum))
except (FileNotFoundError, ProcessLookupError):
    pass
"""


class Worker:
    def __init__(self, task, seed, check, *, variant="default"):
        self.task, self.seed, self.check = task, seed, check
        self.variant = variant
        self.prefix = docker_command()
        self.events = queue.SimpleQueue()
        self.pid = None
        self.error = b""

    def __enter__(self):
        self.check()
        source = SOURCE.read_bytes()
        # Kit rejects a long argv. Read exactly the script bytes, leaving stdin
        # open for JSONL requests after Isaac initializes.
        self.launch = (f"import sys;exec(sys.stdin.buffer.read({len(source)})) "
                       f"# agentic_run_id={secrets.token_hex(12)}")
        command = [*self.prefix, "-c", self.launch, self.task, str(self.seed), self.variant]
        try:
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            raise RuntimeError("RoboLab Docker 실행에 실패했습니다.") from exc
        self.readers = [threading.Thread(target=target, daemon=True) for target in (self._events, self._logs)]
        for reader in self.readers:
            reader.start()
        try:
            os.set_blocking(self.proc.stdin.fileno(), False)
            self._write(source)
        except BaseException:
            self.close(interrupted=True)
            raise
        return self

    def _events(self):
        # Isaac and its dependencies also log to stdout, including partial lines.
        stream = self.proc.stdout
        try:
            while line := stream.readline(MAX_LINE + 1):
                _, marker, payload = line.partition(PREFIX)
                if not marker:
                    continue
                if len(line) > MAX_LINE:
                    raise ValueError("oversized event")
                event = json.loads(payload)
                if not isinstance(event, dict):
                    raise ValueError("invalid event")
                if event.get("event") == "pid":
                    pid = event.get("pid")
                    if self.pid is not None or type(pid) is not int or pid <= 1:
                        raise ValueError("invalid worker PID")
                    self.pid = pid
                else:
                    self.events.put(event)
        except (ValueError, OSError):
            self.events.put({"event": "error", "error": "RoboLab 응답 형식이 올바르지 않습니다."})
        finally:
            self.events.put(None)

    def _logs(self):
        # Drain stderr even when a planner is taking minutes to reply.
        while chunk := self.proc.stderr.read1(8192):
            self.error = (self.error + chunk)[-1024:]

    def _write(self, data):
        deadline = time.monotonic() + 10
        fd = self.proc.stdin.fileno()
        while data:
            self.check()
            if time.monotonic() >= deadline:
                raise TimeoutError("RoboLab 요청을 전송할 수 없습니다.")
            if select.select([], [fd], [], .1)[1]:
                data = data[os.write(fd, data):]

    def observe(self, action=None):
        if action is not None:
            self._write(json.dumps({"action": action}, allow_nan=False).encode() + b"\n")
        deadline = time.monotonic() + (STARTUP_TIMEOUT if action is None else STEP_TIMEOUT)
        while True:
            self.check()
            if time.monotonic() >= deadline:
                raise TimeoutError("RoboLab 시뮬레이터 응답 시간이 초과되었습니다.")
            try:
                event = self.events.get(timeout=.1)
            except queue.Empty:
                continue
            if event is None:
                detail = self.error.decode(errors="replace").strip().splitlines()
                raise RuntimeError("RoboLab이 예기치 않게 종료되었습니다. " + (detail[-1][:320] if detail else ""))
            if event.get("event") == "error":
                raise RuntimeError(f"RoboLab: {str(event.get('error'))[:600]}")
            if event.get("event") != "observation" or self.pid is None:
                raise RuntimeError("RoboLab 초기화 또는 관측 응답이 올바르지 않습니다.")
            return event

    def _signal(self, signum):
        if self.pid is None:
            return
        try:
            subprocess.run([*self.prefix, "-c", _SIGNAL, str(self.pid), self.launch, str(signum)],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=4, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def close(self, interrupted):
        self.proc.stdin.close()  # EOF requests a graceful Isaac shutdown.
        for timeout, signum in ((.5 if interrupted else 8, 15), (3, 9), (2, None)):
            try:
                self.proc.wait(timeout)
                break
            except subprocess.TimeoutExpired:
                if signum:
                    self._signal(signum)
                else:
                    self.proc.kill()
                    self.proc.wait()
        for reader in self.readers:
            reader.join()
        self.proc.stdout.close()
        self.proc.stderr.close()

    def __exit__(self, exc_type, exc, tb):
        self.close(interrupted=exc_type is not None)
