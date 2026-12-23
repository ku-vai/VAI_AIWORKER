"""Generate or explicitly run Apple AMP1 jobs in a separate upstream ml-amp checkout."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import shlex
import subprocess

from ...benchmarks import capgym, robodojo
from ...benchmarks.robolab import SUITES
from .presets import PRESETS as IMAGE_PRESETS, REPORT
from .policy import REVISION

REPOSITORY = f"https://github.com/apple-aiml-research/ml-amp/tree/{REVISION}"
BENCHMARK_REVISIONS = {
    "robolab": "9db0aaf09d9fe5d4f37b168320788258c7012463",
    "capgym": "53e9966d7a8e2fa7494676772bccc35280f5c0ed",
    "robodojo": "09bd5f5e762b949f5858ece31347ce62057b3a5e",
}
RUNS = 10
RGB = IMAGE_PRESETS["amp1-rgb"].apple_harness
SENSORS = tuple(p.apple_harness for p in IMAGE_PRESETS.values())


@dataclass(frozen=True)
class Preset:
    id: str
    label: str
    description: str
    benchmark: str = "robolab"
    model: str = "opus-5.5"
    effort: str = "high"
    harness: str = "amp1_basic"
    instruction: str = "default"
    corpus: str | None = None
    episodes: int | None = None  # Fixed total only for benchmarks without a task selector.
    text_only: bool = False

    @property
    def variants(self):
        return len(self.harness.split(","))


# Reproducing-the-paper figures 2, 4 (zero shot), 5A–D. Names and overlay order
# are significant in AMP. All task choices for RoboLab use the pinned v0.3.1 task set.
PRESETS = {p.id: p for p in (
    Preset("amp1-basic", "AMP1 Basic · Opus 5.5", "카메라 3대의 RGB-D, 보정 정보와 장면 인식 도구를 사용합니다."),
    Preset("amp1-gemini", "AMP1 Basic · Gemini 4 Argon", "기본 환경에서 Gemini 4 Argon을 사용합니다.",
           model="gemini-4-argon"),
    Preset("amp1-low", "AMP1 Basic · 추론 강도 낮음", "Opus 5.5의 추론 강도를 low로 바꿉니다.", effort="low"),
    Preset("amp1-vague", "AMP1 · 모호한 지시", "각 과제의 모호한 지시문을 사용합니다.", instruction="vague"),
    Preset("amp1-specific", "AMP1 · 구체적인 지시", "각 과제의 구체적인 지시문을 사용합니다.", instruction="specific"),
    Preset("amp1-assistive", "AMP1 · Basic과 Assistive 비교", "기본 도구와 동작 보조 도구를 같은 과제에서 비교합니다.",
           harness="amp1_basic,amp1_assistive"),
    Preset("amp1-rgbd", "AMP1 · RGB-D와 보정 정보", "장면 모델과 분할 등 인식 도구를 제외합니다.",
           harness=SENSORS[1]),
    Preset("amp1-calibrated", "AMP1 · RGB와 보정 정보", "깊이 영상 없이 카메라 보정 정보를 제공합니다.",
           harness=SENSORS[2]),
    Preset("amp1-rgb", "AMP1 · RGB만", "깊이 영상, 보정 정보와 인식 도구를 제외합니다.", harness=RGB),
    Preset("amp1-text", "AMP1 · 텍스트만", "별도 Opus 5.5 호출로 카메라 영상을 텍스트로 설명합니다.",
           harness=RGB, text_only=True),
    Preset("amp1-sensors", "AMP1 · 전체 카메라 4조건", "카메라 3대로 깊이, 보정 정보, 인식 도구의 효과를 비교합니다.",
           harness=",".join(SENSORS)),
    Preset("amp1-scene", "AMP1 · 고정 카메라 4조건", "좌우 고정 카메라만 사용해 센서 입력 4조건을 비교합니다.",
           harness="amp1_basic_scenecam,amp1_basic_noperc_scenecam,amp1_basic_scenecam_rgb_only," + RGB + "_scenecam"),
    Preset("amp1-wrist", "AMP1 · 손목 카메라 4조건", "손목 카메라만 사용해 센서 입력 4조건을 비교합니다.",
           harness="amp1_basic_wrist,amp1_basic_noperc_wrist,amp1_basic_wrist_rgb_only," + RGB + "_wrist"),
    Preset("amp1-libero", "CaP-Gym · LIBERO-PRO", "60개 과제를 각각 50회 평가합니다.",
           benchmark="capgym", corpus="libero-pro", episodes=capgym.EPISODES["libero-pro"]),
    Preset("amp1-robosuite", "CaP-Gym · robosuite", "단팔과 양팔 7개 과제를 각각 100회 평가합니다.",
           benchmark="capgym", corpus="robosuite", episodes=capgym.EPISODES["robosuite"]),
    Preset("amp1-behavior", "CaP-Gym · BEHAVIOR-1K", "이동 조작 2개 과제를 각각 25회 평가합니다.",
           benchmark="capgym", corpus="behavior-1k", episodes=capgym.EPISODES["behavior-1k"]),
    Preset("amp1-robodojo", "RoboDojo · Zero-shot", "사전 연습 없이 42개 양팔 과제를 시드 2로 평가합니다.",
           benchmark="robodojo", corpus=robodojo.CORPUS, episodes=robodojo.EPISODES,
           harness="amp1_basic_rgb_only_nocal_rdrecipe_rdnotes"),
)}


def catalog():
    return dict(report=REPORT, repository=REPOSITORY, revision=REVISION,
                benchmark_revisions=BENCHMARK_REVISIONS, runs=RUNS, tasks=sorted(SUITES["full120"]),
                presets=[dict(asdict(p), variants=p.variants) for p in PRESETS.values()])


def command(name, task, *, runs=None):
    """Return argv shared by CLI and browser. Only registered presets/tasks can become path components."""
    p = PRESETS.get(name) if isinstance(name, str) else None
    if p is None or not isinstance(task, str):
        raise ValueError("등록된 Apple AMP1 프리셋과 과제를 선택하세요.")
    args = ["uv", "run", "--frozen", "amp", "eval", p.benchmark, "--harness", p.harness,
            "--prompt", "amp1", "--model", p.model, "--reasoning", p.effort]
    if p.text_only:
        args += ["--vision", "vdm_strict", "--vdm-model", p.model]
    output = f"runs/agentic/{p.id}"
    if p.benchmark == "robolab":
        if task not in SUITES and task not in SUITES["full120"]:
            raise ValueError("RoboLab의 개별 과제, ablation30 또는 full120을 선택하세요.")
        count = RUNS if runs is None else runs
        if type(count) is not int or count < 1:
            raise ValueError("과제당 실행 횟수는 양의 정수여야 합니다.")
        args += ["--task-set", "benchmark", "--instruction-type", p.instruction, "--num-runs", str(count)]
        if task != "full120":
            args += ["--task", ",".join(SUITES.get(task, [task]))]
        output += f"-{task}-n{count}"
    else:
        if task != "default" or runs is not None:
            raise ValueError("이 벤치마크는 기본 과제와 반복 횟수가 정해져 있습니다.")
        args += ["--corpus", p.corpus]
        if p.benchmark == "robodojo":
            args += ["--episodes", str(robodojo.PER_TASK)]
    return args + ["--gpus", "auto", "--output", output]


def script(name, task, *, runs=None):
    args = command(name, task, runs=runs)
    p = PRESETS[name]
    return "\n".join([
        "#!/usr/bin/env bash", "set -euo pipefail",
        f"# {REPORT}", f"# ml-amp {REVISION}", f"# {p.benchmark} {BENCHMARK_REVISIONS[p.benchmark]}",
        f"# Run from the ml-amp root after setup. See {REPOSITORY}/docs/quickstart.md",
        "# Executing this file runs model-generated code in the AMP sandbox and can incur API charges.",
        shlex.join(args), "",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="amp1-basic")
    parser.add_argument("--task", help="RoboLab task class (default BananaInBowlTask), ablation30 or full120")
    parser.add_argument("--runs", type=int, help="Override the 10 episodes per RoboLab task")
    parser.add_argument("--run", type=Path, metavar="ML_AMP_ROOT",
                        help="Start the job with upstream ml-amp. May incur model charges.")
    args = parser.parse_args()
    task = args.task
    if task is None:
        task = "BananaInBowlTask" if PRESETS[args.preset].benchmark == "robolab" else "default"
    try:
        if args.run is None:
            print(script(args.preset, task, runs=args.runs), end="")
            return
        cmd = command(args.preset, task, runs=args.runs)
    except ValueError as exc:
        parser.error(str(exc))
    root = args.run.resolve()
    if not all((root / path).is_file() for path in ("src/amp/cli.py", "pyproject.toml", "uv.lock")):
        parser.error(f"Expected the ml-amp checkout in {root}. See {REPOSITORY}")
    try:
        subprocess.run(cmd, cwd=root, check=True)
    except FileNotFoundError:
        parser.error("Install uv in PATH to run the upstream AMP1 launcher.")


if __name__ == "__main__":
    main()
