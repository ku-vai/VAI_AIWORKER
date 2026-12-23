"""Evaluate pi05_droid on RoboLab tasks. Run this with the Python of a RoboLab installation.

RoboLab provides the scenes, instructions and success checks. The UR5e uses the MuJoCo
simulation's cameras and gripper. The Franka runs RoboLab's default setup for reference.
"""

import argparse
from pathlib import Path
import traceback

import cv2  # noqa: F401 - RoboLab requires OpenCV before Isaac Lab.
from isaaclab.app import AppLauncher
from robolab.eval.runner import add_common_eval_args, run_evaluation


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("ur5e", "franka"), default="ur5e")
    parser.add_argument("--urdf", type=Path, help="robot written by export_urdf, required for the UR5e")
    parser.add_argument("--port", type=int, default=8805, help="port of the pi05_droid server on this machine")
    parser.add_argument("--horizon", type=int, default=8, help="actions executed after each inference")
    add_common_eval_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs != 1:
        parser.error("Only one environment is supported.")
    if args.robot == "ur5e" and (args.urdf is None or not args.urdf.is_file()):
        parser.error("Specify the exported UR5e with --urdf.")
    args.enable_cameras = True
    return args


def register_tasks(args):
    """Register tasks like RoboLab's auto_register_droid_envs, with the selected robot and cameras."""
    from robolab.constants import TASK_DIR
    from robolab.core.environments.factory import auto_discover_and_create_cfgs
    from robolab.core.observations.observation_utils import generate_image_obs_from_cameras, generate_obs_cfg
    from robolab.robots import droid
    from robolab.variations.backgrounds import HomeOfficeBackgroundCfg
    from robolab.variations.camera import EgocentricMirroredCameraCfg, OverShoulderLeftCameraCfg
    from robolab.variations.lighting import SphereLightCfg

    if args.robot == "ur5e":
        from . import ur5e_robot

        robot, actions = ur5e_robot.robot_cfg(args.urdf.resolve()), ur5e_robot.ActionsCfg()
        proprioception, contact = ur5e_robot.ProprioceptionCfg(), ur5e_robot.CONTACT_GRIPPER
        front, wrist = ur5e_robot.FrontCameraCfg, ur5e_robot.WristCameraCfg
    else:
        robot, actions = droid.DroidCfg, droid.DroidJointPositionActionCfg()
        proprioception, contact = droid.ProprioceptionObservationCfg(), droid.contact_gripper
        front, wrist = OverShoulderLeftCameraCfg, droid.WristCameraCfg

    observations = generate_obs_cfg({
        "image_obs": generate_image_obs_from_cameras([front, wrist])(),
        "proprio_obs": proprioception,
        "viewport_cam": generate_image_obs_from_cameras([EgocentricMirroredCameraCfg])(),
    })
    auto_discover_and_create_cfgs(
        task_dir=TASK_DIR, task_subdirs=args.task_dirs, tasks=args.task, pattern="*.py", env_prefix="", env_postfix="",
        observations_cfg=observations(), actions_cfg=actions, robot_cfg=robot,
        camera_cfg=[front, EgocentricMirroredCameraCfg], lighting_cfg=SphereLightCfg,
        background_cfg=HomeOfficeBackgroundCfg, contact_gripper=contact,
        dt=1 / 120, render_interval=8, decimation=8, seed=1,
    )


def evaluate(args):
    import robolab.constants

    from ..policy import connect_policy
    from ..ur5e.rig import SIM_RIG
    from .clients import FrankaClient, UR5eClient
    from .kinematics import ArmKinematics

    robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = args.enable_subtask
    register_tasks(args)
    with connect_policy(args.port) as infer:
        def make_client(_):
            if args.robot == "franka":
                return FrankaClient(infer, args.horizon)
            arm = ArmKinematics(args.urdf, tcp_z_m=SIM_RIG.tcp_z_m)
            return UR5eClient(infer, args.horizon, arm, yaw_deg=SIM_RIG.yaw_deg)

        run_evaluation(args, policy=f"pi05_droid_{args.robot}", client_factory=make_client)


def main():
    args = parse_args()
    app = AppLauncher(args).app
    try:
        evaluate(args)
    except Exception:
        traceback.print_exc()  # Closing Isaac Sim ends the process before Python reports the error.
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
