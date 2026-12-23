"""Run pi05_droid with MuJoCo or preview it from read-only UR5e feedback."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path

import numpy as np

from .. import DROID_HZ, HORIZON
from ..policy import connect_policy
from .hardware import feedback
from .recording import RunRecorder
from .rig import SIM_RIG
from .runner import ShadowRobot, SimRobot, pose_values, run_policy, run_tasks
from .window import open_window


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="pi05_droid.ur5e", description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    convert = commands.add_parser("convert", help="convert a local UR5e LeRobot v3 dataset for pi05_droid_finetune")
    convert.add_argument("--source", type=Path, required=True, help="UR5e recording directory with meta/info.json")
    convert.add_argument("--output", type=Path, required=True, help="new local LeRobot v2.1 dataset directory")
    convert.add_argument("--front", default="front", help="front camera name in the recording")
    convert.add_argument("--wrist", default="wrist", help="wrist camera name in the recording")
    sim = commands.add_parser("sim", help="run inference in UR5e MuJoCo")
    windows = sim.add_mutually_exclusive_group()
    windows.add_argument("--viewer", action="store_true", help="open MuJoCo and replay the trajectory after inference")
    windows.add_argument("--interactive", action="store_true",
                         help="open a window to type tasks and run them repeatedly with the model kept loaded")
    check = commands.add_parser("check", help="read only UR5e and RG2 feedback and both cameras")
    shadow = commands.add_parser("shadow", help="preview real observations in MuJoCo without motion commands")
    for runner in (sim, shadow):
        runner.add_argument("--prompt", default="Move the gripper above the red block.")
        runner.add_argument("--port", type=int, help="reuse a localhost OpenPI server instead of loading locally")
        runner.add_argument("--chunks", type=int, help="predictions per run, default 1 or 38 (20 s) with --interactive")
        runner.add_argument("--horizon", type=int, default=8, help="steps to simulate per 15-step prediction")
        runner.add_argument("--output", type=Path, help="new directory for JSONL and simulated MP4 preview")
    yaw_help = "rotation from Panda to UR base axes, which has to match the cameras"
    sim.add_argument("--yaw-deg", type=float, default=SIM_RIG.yaw_deg, help=f"{yaw_help}, default %(default)g")
    for runner in (shadow, convert):  # The cameras of a real robot are not known here.
        runner.add_argument("--yaw-deg", type=float, required=True, help=f"{yaw_help}, see the README")
    for reader in (check, shadow):
        reader.add_argument("--robot-ip", required=True)
        reader.add_argument("--gripper-ip", required=True)
        reader.add_argument("--front", help="front ZMQ endpoint, paired with --wrist")
        reader.add_argument("--wrist", help="wrist ZMQ endpoint, paired with --front")
        reader.add_argument("--front-serial", help="USB RealSense serial, default D435i")
        reader.add_argument("--wrist-serial", help="USB RealSense serial, default D405")
    args = parser.parse_args(argv)
    if getattr(args, "port", None) is not None and not 1 <= args.port <= 65535:
        parser.error("Specify a valid TCP port.")
    if args.mode in ("sim", "shadow"):
        if args.chunks is None:
            args.chunks = 38 if getattr(args, "interactive", False) else 1
        if args.chunks < 1 or not 1 <= args.horizon <= HORIZON:
            parser.error("Expected positive chunks and a horizon of 1–15.")
        if not args.prompt.strip():
            parser.error("Specify a nonempty prompt.")
    if args.mode in ("sim", "shadow", "convert"):
        if not np.isfinite(args.yaw_deg):
            parser.error("Specify a finite yaw.")
        if args.output and args.output.exists():
            parser.error(f"Choose a new output directory. {args.output} already exists.")
    return args


def _convert(args):
    from .dataset import export_dataset

    episodes, frames = export_dataset(args.source, args.output, yaw_deg=args.yaw_deg,
                                      front=args.front, wrist=args.wrist)
    print(f"Saved {episodes} episodes and {frames} DROID frames at {DROID_HZ} Hz to {args.output}")


def _feedback(args):
    return feedback(args.robot_ip, args.gripper_ip, front=args.front, wrist=args.wrist,
                    front_serial=args.front_serial, wrist_serial=args.wrist_serial)


def _check(args):
    with _feedback(args) as read:
        obs = read()
    print("Receive only | UR5e q (rad)", obs.joints, "| TCP", pose_values(obs.pose))
    print("RG2 (mm)", obs.width_mm, "| RGB", {k: v.shape for k, v in obs.images.items()})


def _run_policy(args):
    options = dict(yaw_deg=args.yaw_deg, chunks=args.chunks, horizon=args.horizon)
    with ExitStack() as resources:
        window = None
        if args.mode == "sim" and (args.viewer or args.interactive):
            window = resources.enter_context(open_window(args.prompt, interactive=args.interactive))
        os.environ.setdefault("MUJOCO_GL", "osmesa")  # before MuJoCo is imported
        from .simulation import Simulation

        if args.port is None:
            from ..serve import load_policy

            infer = load_policy().infer
        else:
            infer = resources.enter_context(connect_policy(args.port))
        if args.mode == "sim":
            robot = SimRobot(resources.enter_context(Simulation()))
        else:
            sim = resources.enter_context(Simulation(objects=False))
            robot = ShadowRobot(sim, resources.enter_context(_feedback(args)))
        if window and window.interactive:
            run_tasks(robot, infer, window, output=args.output, **options)
            return
        if window:
            window.start()
        recorder = resources.enter_context(RunRecorder(args.output)) if args.output else None
        run_policy(robot, infer, args.prompt, recorder=recorder, window=window, **options)


def run(args):
    {"convert": _convert, "check": _check}.get(args.mode, _run_policy)(args)


def main(argv=None):
    try:
        run(parse_args(argv))
    except ConnectionRefusedError as exc:
        raise SystemExit(f"Connection refused. Check the address of the inference server. {exc}")
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
