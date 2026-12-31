"""Run the commands with fake policies and prevent physical writes."""

import base64
from contextlib import contextmanager, redirect_stderr
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from vai_robotics.pi05_droid.ur5e import __main__ as cli
from vai_robotics.pi05_droid.ur5e import hardware, runner
from vai_robotics.pi05_droid.ur5e.panel import draw_observation
from vai_robotics.pi05_droid.ur5e.rig import SIM_RIG

from .samples import actions, sample


class RunnerTest(unittest.TestCase):
    def test_local_simulation_has_no_socket_or_physical_inputs(self):
        with patch("vai_robotics.pi05_droid.serve.load_policy") as load, \
                patch.object(cli, "connect_policy") as connect, patch.object(cli, "feedback") as feedback, \
                patch("vai_robotics.pi05_droid.ur5e.simulation.Simulation") as simulation:
            sample_obs = sample()
            sim = simulation.return_value.__enter__.return_value
            sim.pose.return_value = sample_obs.pose
            sim.joints.return_value = sample_obs.joints
            sim.width_mm.return_value = sample_obs.width_mm
            sim.images.return_value = sample_obs.images
            sim.block_lift_mm.return_value = 0.
            load.return_value.infer.return_value = actions()
            cli.run(cli.parse_args(["sim", "--chunks", "2", "--horizon", "4"]))
            self.assertEqual(sim.step.call_count, 8)
            self.assertEqual(load.return_value.infer.call_count, 2)
            load.assert_called_once()
            feedback.assert_not_called()
            connect.assert_not_called()

    def test_explicit_hardware_options(self):
        for options in (["sim", "--robot-ip", "robot"], ["check"], ["shadow", "--robot-ip", "robot"],
                        ["shadow", "--robot-ip", "robot", "--gripper-ip", "gripper", "--viewer"],
                        ["sim", "--viewer", "--interactive"], ["sim", "--chunks", "0"], ["sim", "--horizon", "16"],
                        ["sim", "--seed", "-1"], ["sim", "--seed", "1", "--port", "8805"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                cli.parse_args(options)

    def test_every_start_has_its_own_seed_unless_one_is_given(self):
        self.assertNotEqual(cli.parse_args(["sim"]).seed, cli.parse_args(["sim"]).seed)
        self.assertEqual(cli.parse_args(["sim", "--seed", "7"]).seed, 7)
        self.assertIsNone(cli.parse_args(["sim", "--port", "8805"]).seed)

    def test_yaw_is_fixed(self):
        self.assertEqual(SIM_RIG.yaw_deg, 180.)
        for options in (["sim"], ["shadow", "--robot-ip", "robot", "--gripper-ip", "gripper"],
                        ["convert", "--source", "in", "--output", "new"]):
            cli.parse_args(options)
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                cli.parse_args([*options, "--yaw-deg", "270"])

    def test_viewer_receives_simulated_state_and_stops_when_closed(self):
        self.assertFalse(cli.parse_args(["sim"]).viewer)
        with patch.object(cli, "open_window") as opened, \
                patch("vai_robotics.pi05_droid.serve.load_policy") as load, \
                patch("vai_robotics.pi05_droid.ur5e.simulation.Simulation") as simulation, \
                patch.object(cli, "feedback") as feedback:
            obs = sample()
            sim = simulation.return_value.__enter__.return_value
            sim.pose.return_value = obs.pose
            sim.joints.return_value = obs.joints
            sim.width_mm.return_value = obs.width_mm
            sim.images.return_value = obs.images
            sim.qpos.return_value = np.arange(19.)
            sim.block_lift_mm.return_value = 0.
            load.return_value.infer.return_value = actions()
            window = opened.return_value.__enter__.return_value
            window.interactive = False
            window.show.side_effect = [True, False]
            cli.run(cli.parse_args(["sim", "--viewer", "--chunks", "2"]))
            feedback.assert_not_called()
            self.assertEqual(sim.step.call_count, 2)
            window.start.assert_called_once()
            self.assertEqual(window.show.call_count, 2)
            np.testing.assert_array_equal(window.show.call_args.args[0], np.arange(19.))
            panel = window.show.call_args_list[0].kwargs["observation"]
            self.assertIsNone(window.show.call_args_list[1].kwargs["observation"])
            self.assertEqual((panel["index"], panel["total"], panel["horizon"]), (1, 2, 8))
            request = load.return_value.infer.call_args.args[0]
            self.assertEqual(panel["prompt"], request["prompt"])
            np.testing.assert_array_equal(panel["joints"], request["observation/joint_position"])
            self.assertEqual(panel["closure"], request["observation/gripper_position"][0])
            pair = np.asarray(Image.open(BytesIO(base64.b64decode(panel["images"]))))
            np.testing.assert_array_equal(pair[:, :224], request["observation/exterior_image_1_left"])
            np.testing.assert_array_equal(pair[:, 224:], request["observation/wrist_image_left"])
            rendered = draw_observation(panel, 1280, 720)
            self.assertEqual(rendered.shape[2], 3)
            self.assertLess(rendered.shape[0], 720)
            opened.return_value.__exit__.assert_called_once()

    def test_interactive_runs_restart_the_scene_with_one_loaded_model(self):
        self.assertEqual(cli.parse_args(["sim"]).chunks, 1)
        self.assertEqual(cli.parse_args(["sim", "--interactive"]).chunks, 75)
        with TemporaryDirectory() as directory, \
                patch.object(cli, "open_window") as opened, \
                patch("vai_robotics.pi05_droid.serve.load_policy") as load, \
                patch("vai_robotics.pi05_droid.ur5e.simulation.Simulation") as simulation, \
                patch.object(cli, "feedback") as feedback:
            obs = sample()
            sim = simulation.return_value.__enter__.return_value
            sim.pose.return_value, sim.joints.return_value = obs.pose, obs.joints
            sim.width_mm.return_value, sim.images.return_value = obs.width_mm, obs.images
            sim.block_lift_mm.return_value = 12.
            sim.images.side_effect = lambda: dict.fromkeys(("front", "wrist"), np.zeros((240, 320, 3), np.uint8))
            infer = load.return_value.infer
            infer.return_value = actions()
            window = opened.return_value.__enter__.return_value
            window.tasks.return_value = iter(["reach", "grasp", "grasp"])
            # The user stops the second run at its third step.
            window.show.side_effect = [True] * 8 + [True, True, False] + [True] * 8
            out = Path(directory) / "session"
            cli.run(cli.parse_args(["sim", "--interactive", "--chunks", "1", "--output", str(out)]))
            load.assert_called_once()
            simulation.assert_called_once()
            feedback.assert_not_called()
            self.assertEqual(sim.reset.call_count, 3)
            self.assertEqual([c.args[0]["prompt"] for c in infer.call_args_list], ["reach", "grasp", "grasp"])
            notes = [c.args[0] for c in window.finish.call_args_list]
            self.assertEqual(notes, ["Finished. Block height +12 mm.", "Stopped.", "Finished. Block height +12 mm."])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["run-001", "run-002", "run-003"])
            lines = [len((run / "trajectory.jsonl").read_text().splitlines()) for run in sorted(out.iterdir())]
            self.assertEqual(lines, [1, 0, 1])

    def test_interactive_keeps_running_after_an_unreachable_pose(self):
        window, robot = Mock(), Mock()
        window.tasks.return_value = iter(["far", "near"])
        robot.sim.block_lift_mm.return_value = 0.
        with patch.object(runner, "run_policy", side_effect=[ValueError("Virtual Panda IK"), True]):
            runner.run_tasks(robot, None, window)
        notes = [c.args[0] for c in window.finish.call_args_list]
        self.assertEqual(notes, ["Stopped. Virtual Panda IK", "Finished. Block height +0 mm."])

    def test_shadow_replans_from_hardware_and_never_calls_motion(self):
        obs = sample()
        with patch.object(hardware, "RealUR5e") as robot, patch.object(hardware, "RG2") as gripper, \
                patch.object(hardware, "RealSenseCameras") as cameras, patch.object(cli, "connect_policy") as server:
            arm = robot.return_value.__enter__.return_value
            arm.next_pose_and_joints.return_value = obs.pose, obs.joints
            grip = gripper.return_value.__enter__.return_value
            grip.width_mm = obs.width_mm
            cameras.return_value.__enter__.return_value.snapshot.return_value = obs.images
            infer = server.return_value.__enter__.return_value
            infer.return_value, infer.model = actions(), {"name": "pi05_droid"}
            options = ["--robot-ip", "robot", "--gripper-ip", "gripper"]
            cli.run(cli.parse_args(["check", *options]))
            server.assert_not_called()
            cli.run(cli.parse_args(["shadow", *options, "--chunks", "2", "--port", "8805"]))
            self.assertEqual(infer.call_count, 2)
            for call in robot.call_args_list:
                self.assertEqual(call.kwargs, {"enable_motion": False})
            self.assertEqual({c[0] for c in arm.method_calls}, {"pose", "next_pose_and_joints"})
            grip.update.assert_not_called()
            q = [c.args[0]["observation/joint_position"] for c in infer.call_args_list]
            np.testing.assert_array_equal(*q)
            self.assertEqual(arm.next_pose_and_joints.call_count, 3)

    @unittest.skipUnless(os.getenv("MUJOCO_GL") == "osmesa", "Run with MUJOCO_GL=osmesa")
    def test_simulation_reobserves_and_exports_without_hardware(self):
        import cv2
        infer = Mock(return_value=actions(), model={"name": "pi05_droid"})

        @contextmanager
        def server(port, policies):
            yield infer

        with TemporaryDirectory() as directory, patch.object(cli, "connect_policy", server), \
                patch.object(cli, "feedback") as feedback:
            out = Path(directory) / "run"
            cli.run(cli.parse_args(["sim", "--chunks", "2", "--horizon", "3", "--port", "8805", "--output", str(out)]))
            feedback.assert_not_called()
            rows = [json.loads(s) for s in (out / "trajectory.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(rows[0]["actions"]), 15)
            self.assertEqual(len(rows[0]["tcp_targets"]), 3)
            for row, call in zip(rows, infer.call_args_list, strict=True):
                request = call.args[0]
                pair = np.asarray(Image.open(out / row["observation_image"]))
                np.testing.assert_array_equal(pair[:, :224], request["observation/exterior_image_1_left"])
                np.testing.assert_array_equal(pair[:, 224:], request["observation/wrist_image_left"])
                self.assertEqual(row["gripper_position"], request["observation/gripper_position"][0])
            np.testing.assert_allclose(rows[0]["simulated_q_rad"][-1], rows[1]["ur_q_rad"])
            self.assertFalse(np.allclose(rows[0]["panda_q_rad"], rows[1]["panda_q_rad"]))
            video = cv2.VideoCapture(str(out / "simulation.mp4"))
            try:
                self.assertEqual(video.get(cv2.CAP_PROP_FRAME_COUNT), 6)
                self.assertEqual(video.read()[1].shape, (240, 640, 3))
            finally:
                video.release()

    def test_closing_the_viewer_completes_a_requested_recording(self):
        obs = sample()
        robot, window, recorder = Mock(mode="sim", shows_images=True), Mock(interactive=False), Mock()
        robot.read.return_value = obs
        robot.execute.side_effect = lambda prediction, obs: iter(np.zeros((8, 6)))
        robot.sim.width_mm.return_value, robot.result.return_value = 55., {"block_lift_mm": 0.}
        window.show.side_effect = [True, False]
        self.assertTrue(runner.run_policy(robot, lambda request: actions(), "reach", yaw_deg=180., chunks=2, horizon=8,
                                          recorder=recorder, window=window))
        self.assertEqual(window.show.call_count, 2)
        self.assertEqual((recorder.frame.call_count, recorder.prediction.call_count), (16, 2))
