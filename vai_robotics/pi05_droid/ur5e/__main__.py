"""Run pi05_droid with MuJoCo or preview it from read-only UR5e feedback."""

import argparse
import base64
from contextlib import ExitStack
from io import BytesIO
import json
import os
from pathlib import Path
import time

import numpy as np

from .. import DROID_HZ, HORIZON
from ..policy import connect_policy
from .hardware import feedback
from .kinematics import DEFAULT_YAW_DEG, SIM_YAW_DEG
from .policy import DroidPolicy, Observation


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
    for runner, yaw in ((sim, SIM_YAW_DEG), (shadow, DEFAULT_YAW_DEG), (convert, DEFAULT_YAW_DEG)):
        runner.add_argument("--yaw-deg", type=float, default=yaw,
                            help="rotation from Panda to UR base axes, default %(default)g")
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


def _pose_values(pose):
    return np.r_[pose[0], pose[1].as_rotvec()].tolist()


def _observation_png(inputs):
    """Pack the two policy inputs losslessly, before any of their actions run."""
    from PIL import Image

    pair = np.hstack((inputs["observation/exterior_image_1_left"], inputs["observation/wrist_image_left"]))
    buffer = BytesIO()
    Image.fromarray(pair).save(buffer, format="PNG")
    return buffer.getvalue()


class Preview:
    """Write only simulation images. Source camera frames stay in memory."""

    def __init__(self, resources, path):
        import av

        path.mkdir(parents=True, exist_ok=False)
        self.log = resources.enter_context((path / "trajectory.jsonl").open("w", encoding="utf-8"))
        self.video = resources.enter_context(av.open(str(path / "simulation.mp4"), "w"))
        self.stream = self.video.add_stream("libx264", rate=DROID_HZ)
        self.stream.width, self.stream.height = 640, 240
        self.stream.pix_fmt = "yuv420p"
        resources.callback(self._encode, None)

    def _encode(self, frame):
        for packet in self.stream.encode(frame):
            self.video.mux(packet)

    def frame(self, sim):
        import av

        images = sim.images()
        self._encode(av.VideoFrame.from_ndarray(np.hstack((images["front"], images["wrist"])), format="rgb24"))


def _run_policy(args, prompt, infer, read, sim=None, *, display=None, output=None):
    """Observe, predict and simulate up to args.chunks times. Return False if a window stopped the run."""
    obs = read()
    policy = DroidPolicy(infer, obs.pose, prompt, yaw_deg=args.yaw_deg, horizon=args.horizon)
    with ExitStack() as resources:
        preview = Preview(resources, output) if output else None
        for index in range(args.chunks):
            if index:
                obs = read()
            start = time.monotonic()
            prediction = policy.predict(obs)
            elapsed = (time.monotonic() - start) * 1000
            panel = None
            image_path = None
            if args.mode == "sim" and (display or preview):
                png = _observation_png(prediction.inputs)
                if preview:
                    image_path = f"observations/{index + 1:06d}.png"
                    (output / "observations").mkdir(exist_ok=True)
                    (output / image_path).write_bytes(png)
                if display:
                    panel = dict(index=index + 1, total=args.chunks, horizon=args.horizon,
                                 prompt=prediction.inputs["prompt"], joints=prediction.panda_q.tolist(),
                                 closure=prediction.gripper_position, images=base64.b64encode(png).decode("ascii"))
            with ExitStack() as chunk:
                if args.mode == "shadow":
                    from .simulation import Simulation

                    # Each prediction starts from the measured configuration. No simulated
                    # state is allowed to become a future hardware observation.
                    sim = chunk.enter_context(Simulation(joints=obs.joints, width_mm=obs.width_mm))
                history = []
                measured = obs.pose if args.mode == "shadow" else None
                for q in prediction.replay(sim, measured_tcp=measured):
                    history.append(q.tolist())
                    if display and not display(sim.qpos(), observation=panel):
                        if preview is None or args.interactive:
                            print("Stopped from the MuJoCo window.")
                            return False
                        print("MuJoCo window closed. Completing the requested recording.")
                        display = None
                    panel = None  # The remaining actions use this same observation.
                    if preview:
                        preview.frame(sim)
                delta = 1000 * (prediction.targets[-1][0] - obs.pose[0])
                lift = f" | block {round(sim.block_lift_mm()):+d} mm" if args.mode == "sim" else ""
                print(f"{args.mode} {index+1}/{args.chunks} | pi05_droid {prediction.actions.shape} "
                      f"{elapsed:.0f} ms | target Δxyz (mm) {delta.round(1)} | sim RG2 {sim.width_mm():.1f} mm{lift}")
                if preview:
                    record = dict(mode=args.mode, prompt=prediction.inputs["prompt"], yaw_deg=args.yaw_deg, hz=DROID_HZ,
                                  elapsed_ms=elapsed, ur_q_rad=obs.joints.tolist(), width_mm=obs.width_mm,
                                  gripper_position=prediction.gripper_position,
                                  tcp=_pose_values(obs.pose), panda_q_rad=prediction.panda_q.tolist(),
                                  actions=prediction.actions.tolist(), tcp_targets=list(map(_pose_values, prediction.targets)),
                                  rg2_targets_mm=prediction.trajectory.width_mm.tolist(),
                                  simulated_q_rad=history, simulated_width_mm=sim.width_mm())
                    if image_path:
                        record["observation_image"] = image_path
                    if args.mode == "sim":
                        record["block_lift_mm"] = sim.block_lift_mm()
                    print(json.dumps(record, allow_nan=False), file=preview.log, flush=True)
    return True


def _run_tasks(args, infer, read, sim, window):
    """Run each task entered in the window from the same start position, with the model kept loaded."""
    for number, task in enumerate(window.tasks(), 1):
        print(f"Run {number}: {task}")
        sim.reset()
        output = args.output / f"run-{number:03d}" if args.output else None
        try:
            finished = _run_policy(args, task, infer, read, sim, display=window.show, output=output)
        except ValueError as exc:
            window.finish(f"Stopped. {exc}")  # Such as a pose the virtual Panda cannot reach.
        else:
            window.finish(f"Finished. Block height {round(sim.block_lift_mm()):+d} mm." if finished else "Stopped.")


def run(args):
    if args.mode == "convert":
        from .dataset import export_dataset
        episodes, frames = export_dataset(args.source, args.output, yaw_deg=args.yaw_deg,
                                          front=args.front, wrist=args.wrist)
        print(f"Saved {episodes} episodes and {frames} DROID frames at {DROID_HZ} Hz to {args.output}")
        return

    with ExitStack() as resources:
        display = window = None
        if args.mode == "sim" and args.viewer:
            from .viewer import open_viewer

            display = resources.enter_context(open_viewer())
        elif args.mode == "sim" and args.interactive:
            from .task_window import open_task_window

            window = resources.enter_context(open_task_window(args.prompt))
        if args.mode != "check":
            os.environ.setdefault("MUJOCO_GL", "osmesa")
            from .simulation import Simulation

            if args.port is None:
                from ..serve import load_policy

                infer = load_policy().infer
            else:
                infer = resources.enter_context(connect_policy(args.port))
        sim = None
        if args.mode == "sim":
            sim = resources.enter_context(Simulation())

            def read():
                return Observation(sim.pose(), sim.joints(), sim.width_mm(), sim.images())
        else:
            read = resources.enter_context(feedback(
                args.robot_ip, args.gripper_ip, front=args.front, wrist=args.wrist,
                front_serial=args.front_serial, wrist_serial=args.wrist_serial,
            ))
        if args.mode == "check":
            obs = read()
            print("Receive only | UR5e q (rad)", obs.joints, "| TCP", _pose_values(obs.pose))
            print("RG2 (mm)", obs.width_mm, "| RGB", {k: v.shape for k, v in obs.images.items()})
        elif window:
            _run_tasks(args, infer, read, sim, window)
        else:
            _run_policy(args, args.prompt, infer, read, sim, display=display, output=args.output)


def main(argv=None):
    try:
        run(parse_args(argv))
    except ConnectionRefusedError as exc:
        raise SystemExit(f"Connection refused. Check the address of the inference server. {exc}")
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
