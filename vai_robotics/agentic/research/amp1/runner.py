"""One pinned ml-amp evaluation, with Apple's sandbox, harness and RoboLab scorer."""
from __future__ import annotations

from contextlib import suppress
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time

import psutil

from .. import checkouts
from ..bridge import bridge
from .native import BENCHMARK_REVISIONS
from .transcript import Transcript


def harness(preset):
    return preset.apple_harness


def spec(preset):
    return dict(
        id=preset.id, label=preset.label, **preset.sensors(),
        policy="amp1", effort=preset.effort, source=preset.spec()["source"],
        control_hz=15, local=True, action="python", python=True,
        task_revision=BENCHMARK_REVISIONS["robolab"],
        description="Apple의 Python 커널과 로봇 SDK를 사용합니다. " + preset.describe(),
    )


def prepare(record):
    study = record["amp1"]
    study.update(provider="Codex App Server" if record["planner"] == "Codex" else "OpenAI Chat",
                 reference_model="opus-5.5", prompt="amp1", num_runs=1, paper_replication=False,
                 custom_instruction=record["instruction"] != record["task_instruction"],
                 custom_seed=record["seed"] != 0)
    record.update(task_revision=BENCHMARK_REVISIONS["robolab"], controller="amp1_sdk")
    record["robolab"].update(control="amp1_sdk")


def _ports():
    with socket.socket() as gateway, socket.socket() as sim:
        for sock in (gateway, sim):
            sock.bind(("127.0.0.1", 0))
        return str(gateway.getsockname()[1]), str(sim.getsockname()[1])


def _environment(root, temp, server):
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL", "USER") if k in os.environ}
    env.update(TMPDIR=str(temp), OPENAI_BASE_URL=server.base_url, OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(root / "src"))
    return env


def _install_kit(work, server, record, share, robolab):
    container, python = checkouts.simulator()
    config = dict(port=server.server_port, camera_path=server.camera_path, share=str(share),
                  robolab=str(robolab), container=container, sim_python=python,
                  seed=record["seed"], custom_instruction=record["instruction"] if
                  record["amp1"]["custom_instruction"] else None, container_root=checkouts.MOUNT,
                  sim_root=f"{checkouts.MOUNT}/{checkouts.mounted('robolab-amp')}",
                  amp_root=f"{checkouts.MOUNT}/{checkouts.mounted('ml-amp')}")
    (work / "kit.json").write_text(json.dumps(config))
    script = work / "kit.py"
    shutil.copyfile(Path(__file__).with_name("kit.py"), script)
    script.chmod(0o700)
    return script


def _stop(proc, work, share):
    # AMP starts the gateway, robot server and sandbox in separate process groups.
    # Retain their creation times before stopping the launcher to avoid killing
    # unrelated processes when the parent exits and PIDs get reused.
    children = []
    with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
        children = psutil.Process(proc.pid).children(recursive=True)
    proc.terminate()
    try:
        checkouts.stop_kit(work, share)
    finally:
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                children.extend(psutil.Process(proc.pid).children(recursive=True))
            proc.kill()
            proc.wait()
        for child in set(children):
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                child.terminate()
        _, alive = psutil.wait_procs(set(children), timeout=1.5)
        for child in alive:
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                child.kill()
        if alive:
            psutil.wait_procs(alive, timeout=1)


def _report_accepted(output):
    """Look for AMP's terminal event, since submit_report can also be refused."""
    for path in output.glob("*/agentic/episodes/*/trace/agent.jsonl"):
        try:
            with path.open("rb") as stream:
                stream.seek(max(0, stream.seek(0, 2) - 8192))
                for line in reversed(stream.readlines()):
                    if b'"agent.run.end"' in line:
                        event = json.loads(line)
                        return event.get("kind") == "agent.run.end" and event.get("data", {}).get("end_reason") == "report"
        except (OSError, ValueError):
            # The final line may be incomplete or the episode directory being renamed.
            continue
    return False


def _failure_message(code, log):
    # ml-amp uses argparse for GPU selection errors too. Extract only the
    # diagnostic values, never expose the raw evaluator log or its environment.
    if code == 2:
        with log.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - 8192))
            tail = stream.read().decode(errors="replace")
        busy = re.search(r"--gpus (\d+): refused, .*?: ([\d.]+) GiB already in use \(>= ([\d.]+) GiB\)", tail)
        if busy:
            gpu, used, limit = busy.groups()
            return (f"GPU {gpu} 메모리를 {used} GiB 사용 중이어서 AMP를 시작하지 못했습니다. "
                    f"다른 작업이 끝나고 사용량이 {limit} GiB 미만이 되면 다시 실행하세요.")
        if "--gpus 0: no such GPU" in tail or "no NVIDIA GPU found" in tail:
            return "AMP가 GPU 0을 찾지 못했습니다. nvidia-smi에서 GPU 목록을 확인하세요."
        if "nvidia-smi not found" in tail or "nvidia-smi exited" in tail or "nvidia-smi: " in tail:
            return "AMP가 GPU 상태를 읽지 못했습니다. nvidia-smi 실행 여부와 NVIDIA 드라이버를 확인하세요."
    return (f"AMP 실행 실패 (종료 코드 {code}). "
            f"연구 환경과 GPU 상태를 확인하세요. {checkouts.SETUP} --check")


def _run_process(cmd, env, root, work, share, server, check):
    log_path = work / "eval.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            while proc.poll() is None:
                check()
                if server.error:
                    raise server.error
                trace = server.transcript
                if trace.codex and trace.reporting and _report_accepted(work / "agentic"):
                    trace.report_accepted()
                time.sleep(.15)
        except BaseException as exc:
            try:
                _stop(proc, work, share)
            except (OSError, psutil.Error, subprocess.SubprocessError) as cleanup:
                exc.add_note(f"AMP 종료 처리 오류 · {cleanup}")
            raise
        if proc.returncode:
            checkouts.stop_kit(work, share)
    if server.error:
        raise server.error
    if proc.returncode:
        raise RuntimeError(_failure_message(proc.returncode, log_path))


def _score(output, record):
    files = list((output / "robolab/merged").glob("*/episode_results.jsonl"))
    if len(files) != 1:
        raise ValueError("RoboLab 평가 기록이 없습니다.")
    # RoboLab can emit NaN metrics for a stationary arm. Never serialize those into UI data.
    result = json.loads(files[0].read_text(), parse_constant=lambda _: None)
    if (result.get("task_name") != record["task"] or type(result.get("success")) is not bool
            or result.get("instruction") != record["instruction"]):
        raise ValueError("RoboLab 평가 기록이 선택한 과제와 일치하지 않습니다.")
    record.update(benchmark_success=result["success"])
    episode = record["robolab"]
    episode.update(success=result["success"], end_reason="evaluator", evaluation=result)
    reports = list(output.glob("*/agentic/status.json"))
    if len(reports) == 1:
        status = record["amp1"]["status"] = json.loads(reports[0].read_text())
        if status.get("statuses") != {"ok": 1} or status.get("scored") != 1:
            raise RuntimeError("AMP 실행기가 에피소드 오류를 보고했습니다. amp1.status를 확인하세요.")


def rollout(folder, record, planner, preset, rec, check, publish_turn, update):
    check()
    root, robolab = checkouts.checkout("ml-amp"), checkouts.checkout("robolab-amp")
    python = checkouts.CACHE / "amp-env/bin/python"
    share = checkouts.shared_root()
    if (not python.is_file() or not (share / "work").is_dir()
            or any(not (share / checkouts.mounted(k)).is_dir() for k in ("ml-amp", "robolab-amp"))):
        raise RuntimeError(f"AMP 실행 환경을 설치하세요. {checkouts.SETUP}")
    with (tempfile.TemporaryDirectory(dir=share / "work", prefix="amp-") as tmp,
          Transcript(folder, record, planner, rec, check, publish_turn, update) as transcript,
          bridge(transcript) as server):
        work = Path(tmp)
        kit = _install_kit(work, server, record, share, robolab)
        env = _environment(root, work, server)
        # The sandbox check also runs inside ml-amp. Fail before allocating Isaac on unsupported hosts.
        probe = "from amp.kernel import sandbox; sandbox.require_ok(sandbox.self_test())"
        if subprocess.run([str(python), "-c", probe], cwd=root, env=env, timeout=60, capture_output=True).returncode:
            raise RuntimeError("Apple AMP Python 샌드박스 자체 검사가 실패했습니다. bwrap 설정을 확인하세요.")
        check()
        gateway, sim = _ports()
        output = work / "agentic"
        model = planner.model if re.fullmatch(r"[a-zA-Z0-9_.-]+", planner.model) else "agentic"
        cmd = [str(python), "-m", "amp.cli", "eval", "robolab", "--harness", record["amp1"]["harness"],
               "--prompt", "amp1", "--model", "openai-chat:" + model, "--reasoning", "on",
               "--task-set", "benchmark", "--task", record["task"], "--instruction-type", record["variant"],
               "--num-runs", "1", "--gpus", "0", "--slots-per-gpu", "1", "--output", str(output),
               "--robolab-root", str(robolab), "--robolab-python", str(kit),
               "--max-restarts", "0", "--gateway-port", gateway, "--server-base-port", sim]
        try:
            _run_process(cmd, env, root, work, share, server, check)
        finally:
            if transcript.last_image is not None:
                (folder / "final.jpg").write_bytes(transcript.last_image)
        check()
        _score(output, record)
        update(benchmark_success=record["benchmark_success"])
