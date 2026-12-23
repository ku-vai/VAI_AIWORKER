"""A fresh, capability-limited Python process per local programming policy trial."""

from __future__ import annotations

import hashlib
import json
import os
import selectors
import shutil
import subprocess
import time
from pathlib import Path

from ...runtime.study_io import stringify

MAX_PACKET = 10 * 1024 * 1024
WORKER = Path(__file__).with_name("cell.py")
AMP_BRIDGE = WORKER.parents[1] / "amp1" / "connection.py"

# Identify the local message loop, worker and broker independently of the policy.
# Never attribute the currently installed version to a saved run.
KERNEL_SHA256 = hashlib.sha256(
    b"\0".join(p.read_bytes() for p in (Path(__file__), WORKER, WORKER.with_name("sdk.py")))
).hexdigest()


def kernel_info(*, amp=False):
    info = {"sha256": KERNEL_SHA256, "sensor_requests_per_cell": None}
    if amp:
        info.update(sdk_bridge_sha256=hashlib.sha256(AMP_BRIDGE.read_bytes()).hexdigest(), python="3.11")
    return info


def command(amp_sdk=None):
    binary = shutil.which("bwrap")
    python = Path("/usr/bin/python3").resolve()
    executable = "/python"
    if amp_sdk is not None:
        from ..checkouts import CACHE, SETUP

        env = CACHE / "amp-env"
        python = (env / "bin/python").resolve()
        packages = env / "lib/python3.11/site-packages"
        executable = "/amp/bin/python"
        if not python.is_file() or not (packages / "PIL").is_dir():
            raise RuntimeError(f"AMP1 Python 3.11 환경이 필요합니다. {SETUP} --amp1-perception")
    if not binary or not python.is_file():
        raise RuntimeError("정책 Python을 실행하려면 Linux bubblewrap과 시스템 Python 3이 필요합니다.")
    # No host home, project, writable bind, network, GPU, command device, or inherited credentials.
    args = [
        binary,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--ro-bind",
        str(python),
        executable,
        "--ro-bind",
        str(WORKER),
        "/cell.py",
    ]
    from ...benchmarks.tabletop.setup import ROOT

    version = subprocess.check_output(
        [str(python), "-I", "-c", "import sys;print('%s%s'%sys.version_info[:2])"], text=True, timeout=5
    ).strip()
    package = ROOT / ("kernel-py" + version)
    if amp_sdk is None and (package / "shapely").is_dir():
        args += ["--ro-bind", str(package), "/geometry"]
    for path in ("/usr/lib", "/lib", "/lib64", "/etc/alternatives", "/etc/ld.so.cache"):
        if Path(path).exists():
            args += ["--ro-bind", path, path]
    if amp_sdk is not None:
        # Overlay the host's site-packages with only the dependencies from
        # Apple's lock file. Older system Pillow lacks the SDK's drawing API.
        stdlib = Path(subprocess.check_output(
            [str(python), "-I", "-S", "-c", "import sysconfig; print(sysconfig.get_path('stdlib'))"],
            text=True, timeout=5,
        ).strip())
        if version != "311" or not (stdlib / "site-packages").is_dir():
            raise RuntimeError("AMP1의 격리 환경에 Python 3.11 표준 라이브러리가 필요합니다.")
        args += ["--ro-bind", str(stdlib), "/amp/lib/python3.11",
                 "--ro-bind", str(packages), "/amp/lib/python3.11/site-packages"]
        for lib in stdlib.parent.glob("libpython3.11.so*"):
            args += ["--ro-bind", str(lib), f"/amp/lib/{lib.name}"]
        # Only the public Python client enters the namespace. No host storage,
        # robot credentials, transport socket or simulator modules are mounted.
        args += ["--ro-bind", str(amp_sdk), "/sdk/robolab_harness",
                 "--ro-bind", str(amp_sdk.parents[2] / "kernel/child.py"), "/sdk/amp_child.py",
                 "--ro-bind", str(AMP_BRIDGE), "/sdk/connection.py"]
    return [
        *args,
        "--tmpfs" if amp_sdk is not None else "--dir",
        "/work",
        "--chdir",
        "/work",
        "--remount-ro",
        "/",
        executable,
        "-I",
        "-B",
        "-u",
        "/cell.py",
    ]


class Kernel:
    """The broker validates all requests, including those that bypass the SDK inside a cell."""

    def __init__(self, check, *, amp_sdk=None):
        self.check = check
        self.amp_sdk = amp_sdk
        self.process = None
        self.buf = bytearray()

    def __enter__(self):
        self.check()
        self.process = subprocess.Popen(
            command(self.amp_sdk),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            bufsize=0,
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "LANG": "C.UTF-8", "HOME": "/work"},
        )
        self.io = selectors.DefaultSelector()
        self.source = self.process.stdout.fileno()
        self.target = self.process.stdin.fileno()
        os.set_blocking(self.source, False)
        os.set_blocking(self.target, False)
        try:
            self.deadline = time.monotonic() + 12
            if self.read() != {"op": "ready"}:
                raise RuntimeError("Python 커널 준비에 실패했습니다.")
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.process is None:
            return
        self.io.close()
        self.process.stdin.close()
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.process = None

    def _ready(self, fd, event):
        self.io.register(fd, event)
        try:
            while True:
                self.check()
                if time.monotonic() > self.deadline:
                    raise TimeoutError("격리된 정책 Python 실행 시간 초과")
                if self.io.select(timeout=0.08):
                    return
        finally:
            self.io.unregister(fd)

    def read(self):
        while b"\n" not in self.buf:
            self._ready(self.source, selectors.EVENT_READ)
            data = os.read(self.source, 65536)
            if not data:
                raise RuntimeError(
                    "격리 커널이 종료되었습니다. bubblewrap, libseccomp2, python3-numpy, python3-pil을 확인하세요."
                )
            self.buf += data
            if len(self.buf) > MAX_PACKET:
                raise ValueError("정책 Python 응답 크기 초과")
        line, _, self.buf = self.buf.partition(b"\n")
        packet = json.loads(line)
        if not isinstance(packet, dict):
            raise TypeError("정책 커널 응답 형식 오류")
        return packet

    def send(self, data):
        msg = memoryview((stringify(data) + "\n").encode())
        if len(msg) > MAX_PACKET:
            raise ValueError("정책 Python 입력 크기 초과")
        while msg:
            self._ready(self.target, selectors.EVENT_WRITE)
            msg = msg[os.write(self.target, msg) :]

    def run(self, code, dispatch, *, timeout=600, tabletop=False, helpers=False, helper_depth=5):
        if not isinstance(code, str) or not 0 < len(code) <= 100_000:
            raise ValueError("Python code must be a nonempty string within 100000 characters.")
        if type(timeout) not in (float, int) or not 0 < timeout <= 600:
            raise ValueError("timeout_s must be positive and at most 600.")
        self.deadline = time.monotonic() + timeout
        self.send({"code": code, "tabletop": tabletop, "helpers": helpers, "helper_depth": helper_depth})
        # Run until the cell replies. Reads and writes poll cancellation and the cell deadline.
        # Sensor lookups do not consume a step or a separate request budget.
        while True:
            event = self.read()
            op = event.get("op")
            if op == "done":
                text, failed = event.get("text"), event.get("failed")
                if not isinstance(text, str) or type(failed) is not bool:
                    raise ValueError("정책 커널 종료 응답 형식 오류")
                if self.amp_sdk:
                    from amp.agents.tools import python_result
                    from amp.kernel.output import KernelResult

                    stderr, error = event.get("stderr", ""), event.get("error")
                    if not isinstance(stderr, str) or error is not None and not isinstance(error, str):
                        raise ValueError("AMP1 Python 응답 형식 오류")
                    result = KernelResult(text, stderr, error)
                    blocks, failed = python_result(result, timeout, Path("/work"))
                    return blocks[0]["text"], failed
                return text[:40_000], failed
            if set(event) != {"op", "args"} or not isinstance(op, str) or not isinstance(event["args"], list):
                raise ValueError("정책 커널 호출 형식 오류")
            self.check()
            try:
                result = dispatch(op, event["args"])
            except InvalidCall as exc:
                self.send({"error": str(exc)[:1000]})
            else:
                self.send({"value": result})


class InvalidCall(ValueError):
    """An invalid tool argument that the model may correct. Device faults always abort."""
