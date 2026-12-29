"""Teleoperate the UR5e in EEF or joint space with a Quest 3 or SpaceMouse."""

import argparse
from contextlib import ExitStack
import os
import sys
import time

from .controllers import COMMAND_MODES, CONTROL_LAWS, HZ, TeleopController
from .inputs.quest import QuestInput
from .rg2 import DEFAULT_GRIP_FORCE_N
from .teleop_events import teleop_event_log
from .teleop_session import TeleopSession, clutch_text, operator_state


def run_teleop(device, backend, *, sim=False, dry_run=False, panel=None, gripper=None,
               gripper_force_n=DEFAULT_GRIP_FORCE_N, command_mode="eef-delta", control_law="position",
               recording=None, dashboard=None, scene_image=None, return_requests=None):
    run_mode = "DRY RUN" if dry_run else ("SIM RUN" if sim else "REAL RUN")
    with teleop_event_log() as record:
        started = (f"Session started · {run_mode} · backend={'sim' if sim else 'real'} · "
                   f"input={type(device).__name__} · {command_mode} · {control_law}")
        if isinstance(device, QuestInput):
            started += f" · {device.hand} · Quest profile {device.mapper.intent_profile_id or 'identity'}"
        record(started)
        print(started, flush=True)
        try:
            session = TeleopSession(device, backend, simulation=sim, dry_run=dry_run, panel=panel, gripper=gripper,
                                    gripper_force_n=gripper_force_n, command_mode=command_mode, control_law=control_law,
                                    monotonic=time.monotonic, recording=recording, event_sink=record, dashboard=dashboard,
                                    return_requests=return_requests)
            reason = _run_control_loop(session, backend, sim, panel, gripper, scene_image)
        except BaseException as error:
            reason = type(error).__name__
            if str(error):
                reason += f" · {error}"
            raise
        finally:
            ended = f"Session ended · {reason}"
            record(ended)
            print(ended, flush=True)


def _run_control_loop(session, backend, sim, panel, gripper, scene_image=None):
    print("Release the device clutch, then hold it to move. Ctrl+C exits.", flush=True)
    with ExitStack() as cleanup:
        view = backend if sim else None
        if not sim and panel is not None:
            from .real_viewer import RealViewer

            shown_in_panel = {} if scene_image is None else {"image": scene_image}
            view = cleanup.enter_context(
                RealViewer(report_display_joints=session.dashboard is not None, **shown_in_panel))
            # Release the RTDE writer before waiting for the GUI to close.
            cleanup.callback(backend.set_motion_enabled, False)
        else:
            cleanup.callback(backend.hold)
        if gripper is not None:
            cleanup.callback(gripper.update, None)
        while view is None or view.is_running():
            started = time.monotonic()
            if not session.step(view, started):
                return "panel closed or disconnected"
            time.sleep(max(0.0, started + 1 / HZ - time.monotonic()))
        return "viewer closed or disconnected"


def _argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("sim", "real"), required=True)
    parser.add_argument("--input", choices=("quest", "spacemouse"), required=True)
    parser.add_argument("--command-mode", choices=COMMAND_MODES, default="eef-delta")
    parser.add_argument("--control-law", choices=CONTROL_LAWS, default="position")
    parser.add_argument("--quest-host", help="operator PC LAN address reachable from the Quest")
    parser.add_argument("--quest-port", type=int, default=8443)
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--calibrate-quest", action="store_true",
                             help="collect an AI Worker operator profile before starting teleoperation")
    calibration.add_argument("--quest-profile", metavar="JSON", help="start with a saved AI Worker operator profile")
    parser.add_argument("--hand", choices=("left", "right"), default="right")
    parser.add_argument("--button", type=int, default=1, help="SpaceMouse clutch button index (default 1)")
    parser.add_argument("--robot-ip", help="UR controller address for the real backend")
    parser.add_argument("--gripper-ip", help="OnRobot Compute Box address for RG2 feedback and control")
    parser.add_argument("--gripper-force-n", type=float, default=DEFAULT_GRIP_FORCE_N,
                        help="RG2 grip force for preview and real commands, in newtons (3–40, default 40)")
    initial_mode = parser.add_mutually_exclusive_group()
    initial_mode.add_argument("--enable-motion", action="store_true", help="send real robot motion commands")
    initial_mode.add_argument("--dry-run", action="store_true", help="start with the virtual arm preview")
    parser.add_argument("--headless", action="store_true", help="run simulation without a viewer")
    parser.add_argument("--no-panel", action="store_true", help="run without the desktop settings panel")
    parser.add_argument("--web-dashboard", action="store_true", help="serve the live MuJoCo scene and telemetry on localhost")
    parser.add_argument("--record-dir", help="base directory for local LeRobot datasets (default: datasets/ur5e)")
    parser.add_argument("--record-task", help="episode task description (default: UR5e teleoperation)")
    parser.add_argument("--record-max-seconds", type=int, help="auto-save after this duration at 50 Hz (default: 120)")
    parser.add_argument("--initial-joints-deg", nargs=6, type=float, metavar="DEG",
                        help="fixed return pose in J1–J6 order, in degrees")
    parser.add_argument("--record-camera", action="append", default=[], metavar="NAME=tcp://HOST:PORT",
                        help="AI Worker ZMQ RGB stream to record; repeat for multiple cameras")
    parser.add_argument("--for-pi05", action="store_true",
                        help="record with the USB cameras, start pose and gripper settings of pi05_droid/experiment.toml")
    return parser


def _parse_args(argv):
    parser = _argument_parser()
    args = parser.parse_args(argv)
    if args.control_law == "admittance" and args.command_mode != "eef-absolute":
        parser.error("TCP Admittance requires --command-mode eef-absolute")
    if args.backend == "real" and not args.robot_ip:
        parser.error("--backend real requires --robot-ip")
    if args.gripper_ip and args.backend != "real":
        parser.error("--gripper-ip applies only to --backend real")
    if not 3 <= args.gripper_force_n <= 40:
        parser.error("--gripper-force-n must be between 3 and 40 N")
    if args.input == "quest" and not args.quest_host:
        parser.error("--input quest requires --quest-host")
    if (args.calibrate_quest or args.quest_profile is not None) and args.input != "quest":
        parser.error("Quest calibration requires --input quest")
    if args.calibrate_quest and args.quest_host in ("0.0.0.0", "::", "[::]"):
        parser.error("--quest-host must be the operator PC's LAN address")
    if args.backend == "sim" and args.enable_motion:
        parser.error("--enable-motion applies only to --backend real")
    if args.backend == "real" and args.headless:
        parser.error("--headless applies only to --backend sim")
    if args.button < 0 or not 1 <= args.quest_port <= 65535:
        parser.error("Invalid button index or Quest port")

    has_display = sys.platform != "linux" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if args.calibrate_quest and not has_display:
        parser.error("Quest calibration capture requires a desktop display")
    args.show_panel = has_display and not args.no_panel and not args.headless
    if args.command_mode.endswith("-absolute") and args.control_law != "admittance" and not args.show_panel:
        parser.error("Absolute teleoperation requires the target panel. "
                     "Use TeleopController.update(values=...) for headless targets.")
    recording_options = (args.record_dir, args.record_task, args.record_max_seconds, args.initial_joints_deg)
    if (any(value is not None for value in recording_options) or args.record_camera) and not args.show_panel:
        parser.error("Recording controls require the desktop panel")
    if args.record_max_seconds is not None and args.record_max_seconds < 1:
        parser.error("--record-max-seconds must be positive")
    if args.record_task is not None and not args.record_task.strip():
        parser.error("--record-task must contain a task description")
    args.open_width_mm = args.wrist_exposure_ms = None
    if args.for_pi05:
        _match_policy(parser, args)
    from .recording_camera import parse_camera_endpoints

    try:
        args.camera_endpoints = parse_camera_endpoints(args.record_camera)
    except ValueError as error:
        parser.error(str(error))
    return args


def _match_policy(parser, args):
    """Demonstrate under the conditions in which the policy will run, so that the two cannot drift apart."""
    if args.backend != "real" or not args.gripper_ip or not args.show_panel:
        parser.error("--for-pi05 requires --backend real, --gripper-ip and the desktop panel")
    if args.record_camera or args.initial_joints_deg:
        parser.error("--for-pi05 chooses the cameras and the start pose. Change them in experiment.toml")
    if not args.record_task and args.input != "quest":
        parser.error("--for-pi05 requires --record-task. Only the window for the Quest can choose the task")
    from vai_robotics.pi05_droid.ur5e.experiment import Experiment
    from .rg2_visual import OPEN_WIDTH_MM

    experiment = Experiment.load()
    args.initial_joints_deg = experiment.initial_joints_deg
    args.gripper_force_n = experiment.gripper_force_n
    args.wrist_exposure_ms = experiment.wrist_exposure_ms
    args.open_width_mm = OPEN_WIDTH_MM  # The policy opens the gripper completely.


def _dashboard_images(args, stack):
    """Return the images of the recording dashboard, or None for the settings panel with a separate 3D window.

    The SpaceMouse needs that window, because its joint rings are dragged there.
    """
    if not args.for_pi05 or args.input != "quest":
        return None
    from .realsense import IMAGE_SHAPE
    from .shared_image import shared_images

    return stack.enter_context(shared_images({"front": IMAGE_SHAPE, "wrist": IMAGE_SHAPE, "scene": (720, 960, 3)}))


def _recording_cameras(args, stack, images=None):
    from .recording_camera import LocalRecordingCameras, RecordingCameras

    if not args.for_pi05:
        return stack.enter_context(RecordingCameras(args.camera_endpoints))
    from .realsense import RealSenseCameras
    from .window_requests import WindowRequests

    return stack.enter_context(LocalRecordingCameras(
        RealSenseCameras(wrist_exposure_ms=args.wrist_exposure_ms),
        images=images and {name: images[name] for name in ("front", "wrist")},
        requests=images and WindowRequests.for_cameras(images["front"].path.parent)))


def _make_panel(args, dry_run, profile=None, images=None):
    from .inputs.quest import DEFAULT_REVERSE_XY
    from .teleop_panel import TeleopPanel

    device_name = f"Quest 3 · {args.hand}" if args.input == "quest" else f"SpaceMouse · 버튼 {args.button}"
    return TeleopPanel(
        simulation=args.backend == "sim", device_name=device_name, dry_run=dry_run,
        quest_reverse_xy=DEFAULT_REVERSE_XY if args.input == "quest" else None,
        quest_profile=profile,
        robot_ip=args.robot_ip, command_mode=args.command_mode, control_law=args.control_law,
        joint_rings=args.input == "spacemouse", open_width_mm=args.open_width_mm,
        images=images,
    )


def _make_input(args, profile=None):
    from .inputs import SpaceMouseInput

    if args.input == "quest":
        return QuestInput(host=args.quest_host, port=args.quest_port, hand=args.hand, profile=profile)
    # The panel can switch to TCP hold or joint rings even without a HID device.
    panel_input = args.show_panel and not args.enable_motion
    return SpaceMouseInput(button=args.button, wait_for_device=args.show_panel, allow_mouse_only=panel_input)


def _make_backend(args):
    if args.backend == "sim":
        from .sim_teleop import SimBackend

        return SimBackend(hz=HZ, headless=args.headless)

    from .real import RealUR5e

    print("Real robot motion ENABLED" if args.enable_motion else "Real robot, receive-only dry run", flush=True)
    return RealUR5e(
        args.robot_ip, enable_motion=args.enable_motion, frequency=HZ,
        joint_impedance=args.command_mode.startswith("joint-") and args.control_law == "impedance",
    )


def main(argv=None):
    args = _parse_args(argv)
    simulation = args.backend == "sim"
    dry_run = args.dry_run or (not simulation and not args.enable_motion)

    profile = None
    if args.input == "quest":
        from .quest_calibration import capture_profile, read_profile

        path = capture_profile(args.quest_host, args.quest_port) if args.calibrate_quest else args.quest_profile
        profile = read_profile(path, real=not simulation)
        print(f"Quest 작업자 보정 · {profile['path'] or '미적용'} · ID {profile['profile_id'] or 'identity'}", flush=True)

    if args.show_panel and not simulation:
        from .recording import load_lerobot

        try:
            load_lerobot()
        except RuntimeError:
            if args.for_pi05:
                raise

    with ExitStack() as stack:
        dashboard = None
        if args.web_dashboard:
            from .web_dashboard import DASHBOARD_URL_PREFIX, Dashboard, serve_dashboard

            device_name = f"Quest 3 · {args.hand}" if args.input == "quest" else "SpaceMouse"
            dashboard = Dashboard(simulation=simulation, device_name=device_name)
            url = stack.enter_context(serve_dashboard(dashboard))
            print(DASHBOARD_URL_PREFIX + url, flush=True)
        images = _dashboard_images(args, stack)
        panel = _make_panel(args, dry_run, profile, images) if args.show_panel else None
        recording = None
        if panel is not None:
            from .demonstrations import DemonstrationRecording
            from .initial_pose import InitialPoseReturn

            stack.callback(panel.close)
            cameras = _recording_cameras(args, stack, images)
            recording = DemonstrationRecording(args.record_dir or "datasets/ur5e", simulation=simulation,
                                               task=args.record_task or ("" if args.for_pi05 else "UR5e teleoperation"),
                                               folder_per_task=args.for_pi05, cameras=cameras,
                                               max_seconds=args.record_max_seconds or 120,
                                               initial_joints_deg=args.initial_joints_deg,
                                               required_start_deg=args.initial_joints_deg if args.for_pi05 else None,
                                               initial_pose_file=InitialPoseReturn.settings_path(
                                                   None if simulation else args.robot_ip))
            stack.callback(recording.close)
        device = _make_input(args, profile)
        backend = _make_backend(args)
        stack.enter_context(device)
        gripper = None
        if args.gripper_ip:
            from .rg2 import DEFAULT_OPEN_WIDTH_MM, RG2

            gripper = stack.enter_context(RG2(args.gripper_ip, force_n=args.gripper_force_n,
                                              open_width_mm=args.open_width_mm or DEFAULT_OPEN_WIDTH_MM))
        stack.enter_context(backend)
        return_requests = None
        if images is not None:
            from .window_requests import WindowRequests

            return_requests = WindowRequests.for_return(images["front"].path.parent)
        try:
            run_teleop(device, backend, sim=simulation, dry_run=dry_run, panel=panel, gripper=gripper,
                       gripper_force_n=args.gripper_force_n, command_mode=args.command_mode,
                       control_law=args.control_law, recording=recording, dashboard=dashboard,
                       scene_image=images and images["scene"], return_requests=return_requests)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
