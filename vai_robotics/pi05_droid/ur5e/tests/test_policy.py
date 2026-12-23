"""Check the full OpenPI observation boundary and prevent physical writes."""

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
from openpi_client import msgpack_numpy
from PIL import Image
from scipy.spatial.transform import Rotation

from vai_robotics.pi05_droid.policy import connect_policy
from vai_robotics.pi05_droid.ur5e import __main__ as cli
from vai_robotics.pi05_droid.ur5e import hardware
from vai_robotics.pi05_droid.ur5e.kinematics import DEFAULT_YAW_DEG, SIM_YAW_DEG
from vai_robotics.pi05_droid.ur5e.policy import DroidPolicy, Observation


def sample(width=55.):
    pose = np.array([-.13, .49, .48]), Rotation.from_euler("x", np.pi)
    images = {"front": np.full((20, 40, 3), [240, 30, 20], dtype=np.uint8),
              "wrist": np.full((40, 20, 3), [0, 12, 199], dtype=np.uint8)}
    return Observation(pose, np.array([-1.5, -1.5, 1.5, -1.5, -1.5, 0.]), width, images)


def actions():
    chunk = np.zeros((15, 8), np.float32)
    chunk[:, 0] = .05
    chunk[0, 7], chunk[1, 7] = .5, .51
    return {"actions": chunk}


class PolicyTest(unittest.TestCase):
    def test_rgb_padding_and_state(self):
        obs = sample()
        infer = Mock(return_value=actions())
        prediction = DroidPolicy(infer, obs.pose, "  reach  ").predict(obs)
        request = infer.call_args.args[0]
        self.assertEqual(set(request), {"prompt", "observation/joint_position", "observation/gripper_position",
                                        "observation/exterior_image_1_left", "observation/wrist_image_left"})
        self.assertEqual(request["prompt"], "reach")
        self.assertEqual(request["observation/joint_position"].shape, (7,))
        self.assertEqual(request["observation/joint_position"].dtype, np.float32)
        np.testing.assert_allclose(request["observation/gripper_position"], [.5])
        for key, expected in [("exterior_image_1_left", [240, 30, 20]), ("wrist_image_left", [0, 12, 199])]:
            image = request["observation/" + key]
            self.assertEqual(image.shape, (224, 224, 3))
            self.assertEqual(image.dtype, np.uint8)
            np.testing.assert_array_equal(image[112, 112], expected)
            np.testing.assert_array_equal(image[0, 0], 0)
        self.assertEqual(len(prediction.targets), 8)
        self.assertEqual(prediction.actions.shape, (15, 8))
        for width, fraction in [(0, 1), (110, 0), (111, 0)]:
            DroidPolicy(infer, obs.pose, "reach").predict(sample(width))
            np.testing.assert_allclose(infer.call_args.args[0]["observation/gripper_position"], [fraction])

    def test_invalid_observation_or_response(self):
        obs = sample()
        infer = Mock()
        policy = DroidPolicy(infer, obs.pose, "reach")
        for value in (None, -1, 121, np.nan):
            with self.assertRaises(ValueError):
                policy.predict(sample(value))
        invalid = sample()
        invalid.images["wrist"] = np.zeros((2, 3))
        with self.assertRaises(ValueError):
            policy.predict(invalid)
        infer.assert_not_called()
        for output in (None, np.zeros((10, 8)), np.zeros((15, 7)), np.full((15, 8), np.nan)):
            infer.return_value = {"actions": output}
            with self.assertRaises(ValueError):
                policy.predict(obs)

    def test_wire_protocol(self):
        with patch("vai_robotics.pi05_droid.policy.connect") as connect:
            sock = connect.return_value.__enter__.return_value
            sock.recv.side_effect = [msgpack_numpy.packb({"policy": "pi05_droid", "hz": 15}),
                                     msgpack_numpy.packb(actions()), "invalid observation"]
            with connect_policy(8805) as infer:
                obs = sample()
                policy = DroidPolicy(infer, obs.pose, "reach")
                result = policy.predict(obs)
                np.testing.assert_array_equal(result.actions, actions()["actions"])
                request = msgpack_numpy.unpackb(sock.send.call_args.args[0])
                self.assertEqual(request["observation/wrist_image_left"].shape, (224, 224, 3))
                with self.assertRaisesRegex(RuntimeError, "invalid observation"):
                    policy.predict(obs)
            connect.return_value.__exit__.assert_called_once()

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
                        ["sim", "--viewer", "--interactive"], ["sim", "--chunks", "0"], ["sim", "--horizon", "16"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                cli.parse_args(options)

    def test_only_the_simulation_defaults_to_the_yaw_of_its_cameras(self):
        hardware = ["--robot-ip", "robot", "--gripper-ip", "gripper"]
        self.assertEqual(cli.parse_args(["sim"]).yaw_deg, SIM_YAW_DEG)
        self.assertEqual(cli.parse_args(["shadow", *hardware]).yaw_deg, DEFAULT_YAW_DEG)
        self.assertEqual(cli.parse_args(["convert", "--source", "in", "--output", "new"]).yaw_deg, DEFAULT_YAW_DEG)

    def test_viewer_receives_simulated_state_and_stops_when_closed(self):
        self.assertFalse(cli.parse_args(["sim"]).viewer)
        with patch("vai_robotics.pi05_droid.ur5e.viewer.open_viewer") as window, \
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
            display = window.return_value.__enter__.return_value
            display.side_effect = [True, False]
            cli.run(cli.parse_args(["sim", "--viewer", "--chunks", "2"]))
            feedback.assert_not_called()
            self.assertEqual(sim.step.call_count, 2)
            self.assertEqual(display.call_count, 2)
            np.testing.assert_array_equal(display.call_args.args[0], np.arange(19.))
            panel = display.call_args_list[0].kwargs["observation"]
            self.assertIsNone(display.call_args_list[1].kwargs["observation"])
            self.assertEqual((panel["index"], panel["total"], panel["horizon"]), (1, 2, 8))
            request = load.return_value.infer.call_args.args[0]
            self.assertEqual(panel["prompt"], request["prompt"])
            np.testing.assert_array_equal(panel["joints"], request["observation/joint_position"])
            self.assertEqual(panel["closure"], request["observation/gripper_position"][0])
            pair = np.asarray(Image.open(BytesIO(base64.b64decode(panel["images"]))))
            np.testing.assert_array_equal(pair[:, :224], request["observation/exterior_image_1_left"])
            np.testing.assert_array_equal(pair[:, 224:], request["observation/wrist_image_left"])
            from vai_robotics.pi05_droid.ur5e.viewer import observation_panel
            rendered = observation_panel(panel, 1280, 720)
            self.assertEqual(rendered.shape[2], 3)
            self.assertLess(rendered.shape[0], 720)
            window.return_value.__exit__.assert_called_once()

    def test_interactive_runs_restart_the_scene_with_one_loaded_model(self):
        self.assertEqual(cli.parse_args(["sim"]).chunks, 1)
        self.assertEqual(cli.parse_args(["sim", "--interactive"]).chunks, 38)
        with TemporaryDirectory() as directory, \
                patch("vai_robotics.pi05_droid.ur5e.task_window.open_task_window") as opened, \
                patch("vai_robotics.pi05_droid.serve.load_policy") as load, \
                patch("vai_robotics.pi05_droid.ur5e.simulation.Simulation") as simulation, \
                patch.object(cli, "Preview"), patch.object(cli, "_observation_png", return_value=b""), \
                patch.object(cli, "feedback") as feedback:
            obs = sample()
            sim = simulation.return_value.__enter__.return_value
            sim.pose.return_value, sim.joints.return_value = obs.pose, obs.joints
            sim.width_mm.return_value, sim.images.return_value = obs.width_mm, obs.images
            sim.block_lift_mm.return_value = 12.
            infer = load.return_value.infer
            infer.return_value = actions()
            window = opened.return_value.__enter__.return_value
            window.tasks.return_value = iter(["reach", "grasp", "grasp"])
            # The user stops the second run at its third step.
            window.show.side_effect = [True] * 8 + [True, True, False] + [True] * 8
            out = Path(directory) / "session"
            cli.Preview.side_effect = lambda resources, path: path.mkdir(parents=True) or Mock(log=StringIO())
            cli.run(cli.parse_args(["sim", "--interactive", "--chunks", "1", "--output", str(out)]))
            load.assert_called_once()
            simulation.assert_called_once()
            feedback.assert_not_called()
            self.assertEqual(sim.reset.call_count, 3)
            self.assertEqual([c.args[0]["prompt"] for c in infer.call_args_list], ["reach", "grasp", "grasp"])
            notes = [c.args[0] for c in window.finish.call_args_list]
            self.assertEqual(notes, ["Finished. Block height +12 mm.", "Stopped.", "Finished. Block height +12 mm."])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["run-001", "run-002", "run-003"])

    def test_interactive_keeps_running_after_an_unreachable_pose(self):
        window, sim = Mock(), Mock()
        window.tasks.return_value = iter(["far", "near"])
        sim.block_lift_mm.return_value = 0.
        with patch.object(cli, "_run_policy", side_effect=[ValueError("Virtual Panda IK"), True]):
            cli._run_tasks(cli.parse_args(["sim", "--interactive"]), None, None, sim, window)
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
            infer.return_value = actions()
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

    def test_preview_preserves_tool_offset_and_gripper_threshold(self):
        obs = sample()
        sim = Mock()
        sim.pose.return_value = (obs.pose[0] + [.10, 0, 0], Rotation.identity())
        sim.joints.return_value = obs.joints
        result = DroidPolicy(lambda req: actions(), obs.pose, "reach", horizon=2).predict(obs)
        self.assertEqual(len(list(result.replay(sim, measured_tcp=obs.pose))), 2)
        first, second = sim.step.call_args_list
        self.assertFalse(first.kwargs["closed"])
        self.assertTrue(second.kwargs["closed"])
        xyz, rot = first.args[0]
        np.testing.assert_allclose(xyz, result.targets[0][0] + rot.apply([.1, 0, 0]))
        self.assertAlmostEqual(rot.magnitude(), .01, places=7)

    @unittest.skipUnless(os.getenv("MUJOCO_GL") == "osmesa", "Run with MUJOCO_GL=osmesa")
    def test_simulation_reobserves_and_exports_without_hardware(self):
        import cv2
        infer = Mock(return_value=actions())

        @contextmanager
        def server(port):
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
