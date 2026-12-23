"""Optional read-only sensor channel. Only a locally configured, host-key-pinned robot can be read."""

from __future__ import annotations

import json
import os
import re
import select
import shlex
import socket
import struct
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

VIEWS = ("head", "wrist_left", "wrist_right")
READER = Path(__file__).with_name("reader.py")


def command(ip, args):
    target = os.environ.get("AGENTIC_SG2_SENSOR_SSH", "")
    if not re.fullmatch(r"(?:[a-zA-Z0-9_][\w.-]*@)?[a-zA-Z0-9][a-zA-Z0-9.-]*", target):
        raise RuntimeError("SG2 센서 연결용 AGENTIC_SG2_SENSOR_SSH를 설정하세요.")
    try:
        address = socket.gethostbyname(target.split("@")[-1])
    except OSError as exc:
        raise RuntimeError("AI Worker의 SSH 호스트에 연결할 수 없습니다.") from exc
    if address != ip:
        raise RuntimeError("카메라 호스트와 --robot-ip가 다릅니다.")
    remote = (
        "source /opt/ros/jazzy/setup.bash >/dev/null && "
        "source /root/ros2_ws/install/setup.bash >/dev/null && "
        "export ROS_DOMAIN_ID=30 RMW_IMPLEMENTATION=rmw_zenoh_cpp ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET && "
        "exec "
        + ("" if args[0] in ("stream", "session") else "timeout -k 1 10 ")
        + shlex.join(["python3", "-B", "-u", "-c", READER.read_text(), *args])
    )
    return [
        "ssh",
        "-T",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=4",
        "-o",
        "ServerAliveInterval=4",
        "-o",
        "ServerAliveCountMax=2",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ForwardAgent=no",
        target,
        shlex.join(["docker", "exec", "-i", "ai_worker", "bash", "-c", remote]),
    ]


@contextmanager
def worker(ip, args):
    proc = subprocess.Popen(
        command(ip, args), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
    )
    try:
        yield proc
    finally:
        proc.stdin.close()
        proc.stdout.close()
        if proc.poll() is None:
            try:
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)


def _selection(views, depth):
    if (
        not views
        or any(v not in VIEWS for v in views)
        or len(set(views)) != len(views)
        or type(depth) is not bool
    ):
        raise ValueError("유효한 카메라를 선택하세요.")
    return [",".join(views), "depth" if depth else "color"]


def _receive(proc, size, deadline, check):
    data = bytearray()
    while len(data) < size:
        check()
        if time.monotonic() > deadline:
            raise RuntimeError("SG2 관측 응답 시간 초과. 센서 연결을 확인하세요.")
        if select.select([proc.stdout], [], [], 0.05)[0]:
            chunk = os.read(proc.stdout.fileno(), min(65536, size - len(data)))
            if not chunk:
                raise RuntimeError("SG2 관측 채널이 끊겼습니다. AI Worker와 SSH 연결을 확인하세요.")
            data.extend(chunk)
    return data


@contextmanager
def session(ip, views, depth, check):
    """One bounded, serial request/response channel per trial, with no command socket."""
    check()
    with worker(ip, ["session", *_selection(views, depth)]) as proc:
        def snapshot():
            check()
            deadline = time.monotonic() + 14
            proc.stdin.write(b"R")
            proc.stdin.flush()
            size, = struct.unpack("!I", _receive(proc, 4, deadline, check))
            if not 0 < size <= 24 * 1024 * 1024:
                raise RuntimeError("SG2 관측 응답 크기를 확인하세요.")
            try:
                return json.loads(_receive(proc, size, deadline, check))
            except ValueError as exc:
                raise RuntimeError("카메라 응답을 해석하지 못했습니다.") from exc

        yield snapshot


def read(ip, views, depth, check):
    args = _selection(views, depth)
    check()
    deadline = time.monotonic() + 14
    data = bytearray()
    with worker(ip, args) as proc:
        while True:
            check()
            if time.monotonic() > deadline:
                raise RuntimeError("카메라 응답이 없습니다. AI Worker bringup과 센서 연결을 확인하세요.")
            if not select.select([proc.stdout], [], [], 0.08)[0]:
                continue
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > 24 * 1024 * 1024:
                raise RuntimeError("카메라 응답이 너무 큽니다.")
        if not data or proc.wait(timeout=2) != 0:
            raise RuntimeError("카메라 수신에 실패했습니다. AI Worker bringup, SSH와 ROS 연결을 확인하세요.")
    try:
        return json.loads(data)
    except ValueError as exc:
        raise RuntimeError("카메라 응답을 해석하지 못했습니다.") from exc


def video(ip, name, done):
    if name not in VIEWS:
        raise ValueError("카메라 이름을 확인하세요.")
    with worker(ip, ["stream", name]) as proc:
        buf = bytearray()
        while not done.is_set():
            if not select.select([proc.stdout], [], [], 0.08)[0]:
                continue
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("ROS 카메라 영상 연결이 끊겼습니다. AI Worker bringup과 SSH를 확인하세요.")
            buf.extend(chunk)
            while len(buf) >= 12:
                size, ts = struct.unpack_from("!Id", buf)
                if not 100 < size < 4_000_000:
                    raise RuntimeError("ROS 카메라 영상 형식을 확인하세요.")
                if len(buf) < 12 + size:
                    break
                jpeg = bytes(buf[12 : 12 + size])
                del buf[: 12 + size]
                if -0.2 < time.time() - ts < 0.45 and jpeg.startswith(b"\xff\xd8"):
                    yield jpeg, ts
