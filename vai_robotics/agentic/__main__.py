"""python -m vai_robotics.agentic [--robot-ip 192.168.6.2]"""
import argparse
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import sys

from vai_robotics.agentic.runtime.planners import ChatCompletions, Codex, DEFAULT_MODEL, codex_models
from vai_robotics.agentic.runtime.model_inputs import INPUT_OPTIONS
from vai_robotics.agentic.research.catalog import PRESETS


def main():
    parser = argparse.ArgumentParser(description="Agentic · FFW-SG2, Tabletop and RoboLab research dashboard")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--output", type=Path, default=Path("logs/ai_worker"))
    parser.add_argument("--robot-ip", type=IPv4Address, help="Enable supervised REAL sessions in the web UI")
    parser.add_argument("--sg2-table", type=Path, help="Require this local SG2 table height file for REAL sessions")
    parser.add_argument("--camera", choices=("head", "wrist_left", "wrist_right"), default="head")
    parser.add_argument("--api-base", help="Optional multimodal Chat Completions base URL, including /v1")
    parser.add_argument("--api-model", action="append", default=[], help="Expose a model as api/<id>")
    parser.add_argument("--instruction", help="Run a SIM experiment, then exit")
    parser.add_argument("--scene", choices=("arm", "shirt", "robolab", "tabletop"), help="Initial SIM scene (web: shirt, CLI: arm)")
    parser.add_argument("--task", action="append",
                        help="RoboLab or Tabletop task. Repeat with --run-task for a batch.")
    parser.add_argument("--seed", type=int, default=0, help="Benchmark initial scene seed")
    parser.add_argument("--seed-count", type=int, default=1, help="Number of paired Tabletop seeds (1 to 50)")
    parser.add_argument("--variant", choices=("default", "vague", "specific"), default="default",
                        help="RoboLab instruction variant")
    parser.add_argument("--run-task", action="store_true", help="Run the selected task instruction and exit")
    parser.add_argument("--plan", type=Path, help="Validate a saved Tabletop plan. Add --run-task to execute in SIM.")
    parser.add_argument("--condition", action="append", type=json.loads,
                        help='JSON experiment condition. Repeat to compare, e.g. {"preset":"saycan","settings":{"fusion":"language"}}')
    parser.add_argument("--preset", choices=["manual", *PRESETS], action="append",
                        help="Policy for SG2 shirt, Tabletop or RoboLab. Repeat to compare policies on each task.")
    parser.add_argument("--inputs", nargs="*", choices=list(INPUT_OPTIONS["shirt"]),
                        help="Model inputs for this session (default: image joints). Pass no values for text only.")
    parser.add_argument("--model", action="append", help="SIM batch model ID, repeat to compare")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--agentic-turns", type=int,
                        help="Per-trial Agentic call limit (shirt 120, RoboLab 240). Other policies are unaffected.")
    parser.add_argument("--persistent", action="store_true",
                        help="Keep the Codex thread for manual SIM control. Named policies select history automatically.")
    args = parser.parse_args()
    if args.sg2_table is not None and args.robot_ip is None:
        parser.error("--sg2-table requires --robot-ip")
    if args.api_model and not args.api_base:
        parser.error("--api-model requires --api-base")
    planners = {model: Codex(model) for model in codex_models()}
    for model in args.api_model:
        planners["api/" + model] = ChatCompletions(model, args.api_base)
    if args.plan:
        from .benchmarks.tabletop import plan
        if (args.robot_ip or args.instruction is not None or args.scene or args.preset or args.task
                or args.condition or args.inputs is not None or args.model or args.seed or args.seed_count!=1
                or args.variant!="default" or args.agentic_turns or args.repeats!=1 or args.persistent):
            parser.error("--plan cannot be combined with a robot connection or other experiment settings")
        try:
            if args.plan.stat().st_size>500000:
                raise ValueError("The plan is larger than 500 kB")
            recipe=plan.validate(json.loads(args.plan.read_text()), planners)
        except (OSError,ValueError) as exc:
            parser.error(str(exc))
        print(f"Tabletop · {recipe['total']} trial(s) · {', '.join(recipe['models'])}")
        if not args.run_task:
            print("Validated only. Add --run-task to execute in simulation.")
            return 0
        args.scene,args.task,args.seed="tabletop",recipe["tasks"],recipe["seed"]
        args.model,args.repeats,args.condition=recipe["models"],recipe["repeats"],recipe["variants"]
        args.agentic_turns,args.seed_count=recipe["agentic_turns"],recipe["seed_count"]
    if args.seed_count!=1 and (args.scene!="tabletop" or not (args.run_task or args.instruction)):
        parser.error("--seed-count requires a Tabletop SIM experiment")
    if args.task and args.scene is None:
        args.scene = "robolab"
    if args.scene == "tabletop" and not args.task:
        args.task = ["pick-place"]
    if args.condition and (args.preset or not (args.run_task or args.instruction)):
        parser.error("--condition requires --instruction or --run-task and cannot be used with --preset")
    if args.scene == "robolab" and not args.task:
        parser.error("--scene robolab requires --task")
    if args.scene not in ("robolab","tabletop") and (args.task or args.seed or args.variant != "default" or args.run_task):
        parser.error("Benchmark options require --scene robolab or --scene tabletop")
    if args.run_task and args.instruction is not None:
        parser.error("Choose --run-task for the original instruction or --instruction for a custom one")
    if args.task and len(args.task) > 1 and not args.run_task:
        parser.error("Multiple --task values require --run-task to use each task's own instruction")
    if args.task and len(set(args.task)) != len(args.task):
        parser.error("Specify each --task only once")
    if args.preset and args.scene == "arm":
        parser.error("--preset requires the shirt, tabletop or robolab scene")
    if args.preset and args.inputs is not None and args.scene != "robolab" and not (
        args.scene in (None,"shirt") and all(p.startswith("amp1") for p in args.preset)
        and all(k in INPUT_OPTIONS["real"] for k in args.inputs)
    ):
        parser.error("SG2 presets select their own inputs")
    if args.task and args.inputs is not None and any(k not in INPUT_OPTIONS["robolab"] for k in args.inputs):
        parser.error("RoboLab supports --inputs image joints")
    if args.preset and len(args.preset) != len(set(args.preset)):
        parser.error("Specify each --preset only once")
    if args.preset and len(args.preset) > 1 and not (args.instruction or args.run_task):
        parser.error("Multiple --preset values require --instruction or --run-task")
    args.scene = args.scene or ("shirt" if args.preset or args.condition or args.instruction is None else "arm")
    if args.instruction is not None and not args.instruction.strip():
        parser.error("--instruction must contain a task")
    if not (args.instruction or args.run_task) and (
            args.model or args.repeats != 1 or args.persistent or args.agentic_turns is not None):
        parser.error("--model, --repeats, --persistent and --agentic-turns require --instruction or --run-task")
    if (args.instruction or args.run_task) and args.robot_ip:
        parser.error("REAL requires the dashboard's foreground operator connection")
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl" if Path("/dev/nvidia0").exists() else "osmesa")
    from vai_robotics.agentic.runtime.experiments import Experiments
    for model in args.model or []:
        if not model.startswith("api/"):
            planners.setdefault(model, Codex(model))

    lab = Experiments(args.output, planners, robot_ip=str(args.robot_ip) if args.robot_ip else None,
                      camera=args.camera, sg2_table=args.sg2_table)
    try:
        if args.task:
            default = args.preset[0] if args.preset and not (args.instruction or args.run_task) else None
            lab.new_session("sim", args.scene, args.inputs, preset=default, task=args.task[0],
                            seed=args.seed, variant=args.variant)
        elif args.preset and not args.instruction:
            lab.new_session("sim", args.scene, args.inputs, preset=args.preset[0])
        elif args.scene != "arm" or args.inputs is not None:
            lab.new_session("sim", args.scene, args.inputs)
        if args.run_task:
            args.instruction = recipe["instruction"] if args.plan else lab.task_info["task_instruction"]
        if args.instruction:
            extra = {"tasks": args.task} if args.task else {}
            if args.agentic_turns is not None:
                extra["agentic_turns"] = args.agentic_turns
            if args.condition:
                extra["variants"] = args.condition
            if args.seed_count!=1:
                extra["seed_count"]=args.seed_count
            group = lab.start(lab.session, args.instruction, args.model or [DEFAULT_MODEL],
                              args.repeats, compare=True, presets=args.preset,
                              persistent=args.persistent, **extra)
            lab.future.result()
            if lab.error:
                raise RuntimeError(lab.error)
            records = [r for r in lab.gallery() if r["group"] == group]
            for r in reversed(records):
                print(r.get("task") or r["scene"], r["preset"] or "manual", r["model"], r["status"],
                      f'benchmark={r["benchmark_success"]}' if r.get("task") else "", f'{r["motion_s"]:.2f}s',
                      lab.root / r["id"], r["error"], r["video_error"])
            return int(any(r["status"] != "completed" or r["video_status"] != "ready" for r in records))
        from aiohttp import web
        from vai_robotics.agentic.dashboard.server import make_app
        web.run_app(make_app(lab), host="127.0.0.1", port=args.port)
    finally:
        lab.close()


if __name__ == "__main__":
    sys.exit(main())
