"""Export or run the official DROID experiments. Exporting never starts a model."""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess

from ...benchmarks.robolab import SUITES
from .presets import HEIGHT, HZ, PRESETS, REPORT, REPOSITORY, REVISION, SEEDS, WIDTH

def catalog():
    return dict(report=REPORT, repository=REPOSITORY, presets=[p.spec() for p in PRESETS.values()],
                tasks=sorted(SUITES["full120"]), seeds=SEEDS)


def policy_args(p, *, model=None, uri="ws://localhost:8000", demo=None):
    """Arguments of NVlabs/RoboLab at REVISION. Do not inherit differing release defaults."""
    if p.policy == "direct":
        mode = "bspline_jointpos" if p.action == "bspline_jointpos" else "action_chunk_" + p.action
        args = ["--embodiment", "droid", "--model", model or p.model, "--reasoning-effort", p.effort,
                "--max-completion-tokens", "8192", "--image-max-side", str(WIDTH),
                "--prompt-family", p.geometry, "--output-mode", mode,
                "--min-action-horizon", str(p.horizon[0]), "--action-horizon", str(p.horizon[1]),
                "--history-offsets", *map(str, p.offsets)]
        if p.action == "bspline_jointpos":
            args += ["--bspline-degree", "3", "--bspline-control-points", "6", "--bspline-min-steps", "6"]
        return args
    args = ["--model", model or f"{p.model}-{p.effort}", "--allow-model-requests"]
    if p.policy == "orchestrated":
        return args + ["--policy-uri", uri, "--student-action-horizon", "15", "--max-decisions", "0"]
    args += ["--embodiment", "droid", "--control-hz", str(HZ), "--image-size", str(WIDTH),
             "--action-space", p.action, "--max-target-steps", "5", "--prompt-family", p.geometry,
             "--history-length", "1", "--persistent-history" if p.persistent else "--no-persistent-history",
             "--motion-feedback" if p.feedback else "--no-motion-feedback",
             "--explicit-planning" if p.planning == "explicit" else "--no-explicit-planning",
             "--optional-tools" if p.tools else "--no-optional-tools"]
    if p.planning == "discourage":
        args.append("--no-decomposition-scaffolding")
    if not p.persistent:
        args += ["--history-text", p.text, "--history-images", "full" if p.visual == "full" else "none",
                 "--history-offsets", *map(str, p.offsets)]
    if p.instruction == "video":
        args += ["--demonstration-manifest", demo or "demo/manifest.json"]
    return args


def commands(name, task, seeds=SEEDS, **kwargs):
    if name not in PRESETS or task not in SUITES and task not in SUITES["full120"]:
        raise ValueError("등록된 Astranomy 프리셋과 RoboLab 과제를 선택하세요.")
    p = PRESETS[name]
    if p.instruction == "video" and task in SUITES:
        raise ValueError("시범 영상은 과제 하나와 해당 과제의 manifest.json이 필요합니다.")
    runner = "direct_api" if p.policy == "direct" else p.policy
    flags = policy_args(p, **kwargs)
    for task_name in SUITES.get(task, [task]):
        for seed in seeds:
            yield [f"policies/ai_native/{runner}/run.py", "--headless", "--task", task_name,
                   "--num-envs", "1", "--num-runs", "1", "--seed", str(seed),
                   "--instruction-type", "vague" if p.instruction == "vague" else "default",
                   "--video-mode", "sensor", "--output-folder-name",
                   f"astranomy/{p.id}/{task_name}/seed-{seed}", *flags]


def python_args(cmd):
    if cmd[0] != "policies/ai_native/orchestrated/run.py":
        return cmd
    # The pinned release hardcodes 640 in this class. Only change the Astra
    # thumbnails in this process. The Cosmos student keeps its native input.
    code = ("from policies.ai_native.orchestrated.cosmos3_rollout import Cosmos3RolloutTools; "
            f"Cosmos3RolloutTools.image_size = {WIDTH}; "
            "from policies.ai_native.orchestrated.run import main; main()")
    return ["-c", code, *cmd[1:]]


def script(name, task, seeds=SEEDS, **kwargs):
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", f"# {REPORT}", f"# NVlabs/RoboLab {REVISION}",
             f"# {name} | {task} | DROID | {WIDTH}x{HEIGHT} x 3 | {HZ} Hz",
             "# Run from the RoboLab checkout with its environment active. Model use is billed."]
    lines.extend('"${PYTHON:-python}" ' + shlex.join(python_args(cmd))
                 for cmd in commands(name, task, seeds, **kwargs))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="direct")
    parser.add_argument("--task", default="YogurtInBowlTask", help="Task class name, ablation30 or full120")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--model", help="Provider model identifier override")
    parser.add_argument("--uri", default="ws://localhost:8000", help="Cosmos policy WebSocket endpoint")
    parser.add_argument("--demo", help="Agentic demonstration manifest path in RoboLab")
    parser.add_argument("--run", type=Path, metavar="ROBOLAB_ROOT", help="Actually start the selected jobs (paid)")
    parser.add_argument("--python", default=".venv/bin/python", help="Python executable relative to RoboLab root")
    args = parser.parse_args()
    options = dict(model=args.model, uri=args.uri, demo=args.demo)
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use distinct nonnegative seeds.")
    try:
        if not args.run:
            print(script(args.preset, args.task, args.seeds, **options), end="")
            return
        root = args.run.resolve()
        for cmd in commands(args.preset, args.task, args.seeds, **options):
            if not (root / cmd[0]).is_file():
                parser.error(f"Missing {cmd[0]} in {root}. See {REPOSITORY}")
            subprocess.run([args.python, *python_args(cmd)], cwd=root, check=True)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
