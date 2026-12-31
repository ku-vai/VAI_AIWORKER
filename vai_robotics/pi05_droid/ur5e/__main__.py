"""Run pi05_droid in MuJoCo, preview it from UR5e feedback, or move the real robot."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import os
import secrets
from pathlib import Path

from vai_robotics.ur5e.phone_page import PORT, address_towards

from .. import DROID_HZ, HORIZON
from ..models import JOINT_POSITION, PUBLIC, Model, find_model
from ..policy import connect_policy
from .experiment import Experiment
from .hardware import connect, feedback
from .kinematics import Control
from .recording import RunRecorder
from .rig import YAW_DEG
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
    convert.add_argument("--fingertip-offset-mm", type=float,
                         help="TCP to fingertips, default from experiment.toml. Use 0 for simulated demonstrations")
    convert.add_argument("--start-joints-deg", type=float, nargs=6, metavar="J",
                         help="pose in which every episode begins, default from experiment.toml")
    convert.add_argument("--skip-episodes", type=int, nargs="+", default=[], metavar="N", help="leave out bad takes")
    sim = commands.add_parser("sim", help="run inference in UR5e MuJoCo")
    windows = sim.add_mutually_exclusive_group()
    windows.add_argument("--viewer", action="store_true", help="open MuJoCo and replay the trajectory after inference")
    windows.add_argument("--interactive", action="store_true",
                         help="open a window to type tasks and run them repeatedly with the model kept loaded")
    check = commands.add_parser("check", help="read only UR5e and RG2 feedback and both cameras")
    shadow = commands.add_parser("shadow", help="preview real observations in MuJoCo without motion commands")
    real = commands.add_parser("real", help="move the real robot from a window with START, STOP and RESET")
    real.add_argument("--record-dir", type=Path, default=Path("logs/ur5e"),
                      help="every run is saved to a new directory in here, default %(default)s")
    real.add_argument("--phone", action="store_true", help="also serve a page for phones. Everyone in the robot's "
                                                           "network can watch, the QR code in the window allows control")
    real.add_argument("--phone-port", type=int, default=PORT, help="default %(default)s")
    for runner in (sim, shadow, real):
        runner.add_argument("--prompt", default="Move the gripper above the red block.")
        runner.add_argument("--model", help="pi05_droid_jointpos or a model in checkpoints/pi05_droid, default pi05_droid")
        runner.add_argument("--port", type=int, help="reuse a localhost OpenPI server instead of loading locally")
        runner.add_argument("--seed", type=int, help="seed of the policy's action noise, default a new one per start")
    for runner in (sim, shadow):
        runner.add_argument("--chunks", type=int, help="predictions per run, default 1, or 75 (600 steps, 40 s) with --interactive")
        runner.add_argument("--horizon", type=int, default=8, help="steps to simulate per 15-step prediction")
        runner.add_argument("--output", type=Path, help="new directory for JSONL and simulated MP4 preview")
    for reader in (check, shadow, real):
        reader.add_argument("--robot-ip", required=True)
        reader.add_argument("--gripper-ip", required=True)
        reader.add_argument("--front", help="front ZMQ endpoint, paired with --wrist")
        reader.add_argument("--wrist", help="wrist ZMQ endpoint, paired with --front")
        reader.add_argument("--front-serial", help="USB RealSense serial, default D435i")
        reader.add_argument("--wrist-serial", help="USB RealSense serial, default D405")
    args = parser.parse_args(argv)
    if any(not 1 <= port <= 65535 for name in ("port", "phone_port") if (port := getattr(args, name, None)) is not None):
        parser.error("Specify a valid TCP port.")
    if args.mode in ("sim", "shadow"):
        if args.chunks is None:
            args.chunks = 75 if getattr(args, "interactive", False) else 1
        if args.chunks < 1 or not 1 <= args.horizon <= HORIZON:
            parser.error("Expected positive chunks and a horizon of 1–15.")
    if args.mode in ("sim", "shadow", "real"):
        if args.seed is not None and (args.port is not None or not 0 <= args.seed < 2 ** 32):
            parser.error("Expected a seed from 0 to 4294967295, without --port. A server keeps its own noise.")
        if args.model is not None and args.port is not None:
            parser.error("Choose the model of a server with serve --model, not here.")
        if args.seed is None and args.port is None:
            args.seed = secrets.randbits(32)
        if not args.prompt.strip():
            parser.error("Specify a nonempty prompt.")
    if args.mode in ("sim", "shadow", "real", "convert"):
        if getattr(args, "output", None) and args.output.exists():
            parser.error(f"Choose a new output directory. {args.output} already exists.")
    return args


def _convert(args):
    from .dataset import export_dataset

    experiment = Experiment.load()
    offset = experiment.fingertip_offset_mm if args.fingertip_offset_mm is None else args.fingertip_offset_mm
    episodes, frames = export_dataset(args.source, args.output, yaw_deg=YAW_DEG, fingertip_offset_mm=offset,
                                      start_joints_deg=args.start_joints_deg or experiment.initial_joints_deg,
                                      min_z_mm=experiment.min_z_mm, min_z_closed_mm=experiment.min_z_closed_mm,
                                      front=args.front, wrist=args.wrist, skip=args.skip_episodes)
    print(f"Saved {episodes} episodes and {frames} DROID frames at {DROID_HZ} Hz to {args.output}")


def _cameras(args, experiment):
    return dict(front=args.front, wrist=args.wrist, front_serial=args.front_serial, wrist_serial=args.wrist_serial,
                wrist_exposure_ms=experiment.wrist_exposure_ms)


def _check(args):
    with feedback(args.robot_ip, args.gripper_ip, **_cameras(args, Experiment.load())) as read:
        obs = read()
    print("Receive only | UR5e q (rad)", obs.joints, "| TCP", pose_values(obs.pose))
    print("RG2 (mm)", obs.width_mm, "| RGB", {k: v.shape for k, v in obs.images.items()})


def _find_policy(args, resources, **robot):
    """Return the model and a function that loads it, after checking that it was made for this robot setup."""
    if args.port is not None:
        infer = resources.enter_context(connect_policy(args.port, (PUBLIC, JOINT_POSITION)))
        model = Model(Path(infer.model.get("path", "")), infer.model)
    else:
        model = find_model(args.model or PUBLIC)
    model.check_robot(yaw_deg=YAW_DEG, **robot)
    print("Model", model.name)
    if args.port is not None:
        return model, lambda: infer

    def load():
        from ..serve import load_policy

        print("Noise seed", args.seed)
        return load_policy(args.seed, model).infer

    return model, load


def _run_real(args):
    os.environ.setdefault("MUJOCO_GL", "osmesa")  # before MuJoCo is imported
    from vai_robotics.ur5e.initial_pose import InitialPoseReturn
    from vai_robotics.ur5e.rg2_visual import OPEN_WIDTH_MM

    from .phone import RunPage, SharedWindow
    from .real_session import Limits, RealSession
    from .recording import RealRecorder

    experiment = Experiment.load()
    limits = Limits(experiment.min_z_closed_mm / 1000, experiment.reach_mm / 1000, experiment.min_z_mm / 1000,
                    experiment.min_x_mm / 1000)
    with ExitStack() as resources:
        model, load = _find_policy(args, resources, fingertip_offset_mm=experiment.fingertip_offset_mm)
        arm, gripper, cameras = resources.enter_context(connect(
            args.robot_ip, args.gripper_ip, force_n=experiment.gripper_force_n, open_width_mm=OPEN_WIDTH_MM,
            max_lead=(experiment.stop_lag_mm / 1000, experiment.stop_lag_rad), await_cameras=False,
            **_cameras(args, experiment)))
        page = None
        if args.phone:
            page = resources.enter_context(RunPage(model.name, address_towards(args.robot_ip), args.phone_port,
                                                   args.prompt))
            print(f"Phone: {page.control_url}")
        window = resources.enter_context(open_window(
            args.prompt, interactive=True, model_name=model.name, module="real_window_app",
            phone=page.control_url if page else ""))
        if page:
            window = SharedWindow(window, page)
        control = Control.of(model.info)
        settings = {"yaw_deg": YAW_DEG, "control": asdict(control), "seed": args.seed,
                    "model": model.record()} | experiment.record()
        print("Settings", settings | {"model": model.name})
        recorder = resources.enter_context(RealRecorder(args.record_dir.resolve(), settings))
        session = resources.enter_context(RealSession(
            arm, gripper, cameras, window, yaw_deg=YAW_DEG, chunks=experiment.predictions,
            horizon=experiment.steps_per_prediction, limits=limits,
            fingertip_offset_m=experiment.fingertip_offset_mm / 1000, use_gripper=experiment.use_gripper,
            reset_deg=experiment.initial_joints_deg, recorder=recorder, control=control,
            pose_file=InitialPoseReturn.settings_path(args.robot_ip)))
        print(f"Connected. TCP {session.tool_length_mm:.0f} mm from the flange, fingertips "
              f"{experiment.fingertip_offset_mm:g} mm further, reset pose at (mm) "
              f"{(1000 * session.reset_pose[0]).round()}. The robot moves only after START or RESET.")
        session.serve(load())


def _run_policy(args):
    options = dict(yaw_deg=YAW_DEG, chunks=args.chunks, horizon=args.horizon)
    with ExitStack() as resources:
        os.environ.setdefault("MUJOCO_GL", "osmesa")  # before MuJoCo is imported
        from .simulation import Simulation

        experiment = Experiment.load() if args.mode == "shadow" else None
        # The simulation always moves the tool about the flange.
        robot = {"fingertip_offset_mm": experiment.fingertip_offset_mm} if experiment else {}
        model, load = _find_policy(args, resources, **robot)
        options["control"] = Control.of(model.info)
        window = None
        if args.mode == "sim" and (args.viewer or args.interactive):
            window = resources.enter_context(
                open_window(args.prompt, interactive=args.interactive, model_name=model.name))
        infer = load()
        if args.mode == "sim":
            robot = SimRobot(resources.enter_context(Simulation()))
        else:
            options["fingertip_offset_m"] = experiment.fingertip_offset_mm / 1000
            sim = resources.enter_context(Simulation(objects=False))
            read = resources.enter_context(feedback(args.robot_ip, args.gripper_ip, **_cameras(args, experiment)))
            robot = ShadowRobot(sim, read)
        if window and window.interactive:
            run_tasks(robot, infer, window, output=args.output, **options)
            return
        if window:
            window.start()
        recorder = resources.enter_context(RunRecorder(args.output)) if args.output else None
        run_policy(robot, infer, args.prompt, recorder=recorder, window=window, **options)


def run(args):
    {"convert": _convert, "check": _check, "real": _run_real}.get(args.mode, _run_policy)(args)


def main(argv=None):
    try:
        run(parse_args(argv))
    except ConnectionRefusedError as exc:
        raise SystemExit(f"Connection refused. Check the address of the inference server. {exc}")
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
