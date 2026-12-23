"""Check the full OpenPI observation boundary."""

from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from openpi_client import msgpack_numpy
from scipy.spatial.transform import Rotation

from vai_robotics.pi05_droid.policy import connect_policy
from vai_robotics.pi05_droid.ur5e.kinematics import FRANKA_RESPONSE
from vai_robotics.pi05_droid.ur5e.policy import DroidPolicy

from .samples import actions, sample


class PolicyTest(unittest.TestCase):
    def test_rgb_padding_and_state(self):
        obs = sample()
        infer = Mock(return_value=actions())
        prediction = DroidPolicy(infer, obs.pose, "  reach  ", yaw_deg=90.).predict(obs)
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
            DroidPolicy(infer, obs.pose, "reach", yaw_deg=90.).predict(sample(width))
            np.testing.assert_allclose(infer.call_args.args[0]["observation/gripper_position"], [fraction])

    def test_tilt_turns_about_the_fingertips(self):
        xyz, rotation = np.array([-.5, -.15, .25]), Rotation.from_euler("x", 180, degrees=True)
        obs = replace(sample(), pose=(xyz, rotation))
        chunk = np.zeros((15, 8), np.float32)
        chunk[:, 5] = .5  # one wrist joint, which tilts the hand
        paths = {}
        for offset in (0., .085):
            policy = DroidPolicy(lambda request: {"actions": chunk}, obs.pose, "tilt", yaw_deg=90.,
                                 fingertip_offset_m=offset)
            paths[offset] = policy.predict(obs).targets
        for (tcp, turn), (tip, tip_turn) in zip(paths[.085], paths[0.], strict=True):
            np.testing.assert_allclose((turn * tip_turn.inv()).magnitude(), 0, atol=1e-4)
            # The fingertips now follow the path that the TCP followed before.
            np.testing.assert_allclose(tcp + turn.apply([0, 0, .085]) - rotation.apply([0, 0, .085]), tip, atol=1e-5)
        self.assertGreater((paths[.085][-1][1] * rotation.inv()).magnitude(), .1)
        self.assertGreater(np.linalg.norm(paths[.085][-1][0] - paths[0.][-1][0]), .005)

    def test_chunks_continue_the_motion_of_a_compliant_franka(self):
        obs = sample()
        chunk = np.zeros((15, 8), np.float32)
        chunk[:, 6] = .1  # turns the hand in place by .02 rad per step if every target is reached
        policy = DroidPolicy(lambda request: {"actions": chunk}, obs.pose, "turn", yaw_deg=90.)
        turns, pose = [], obs.pose
        for _ in range(4):
            targets = policy.predict(replace(obs, pose=pose)).targets
            turns += [(b[1] * a[1].inv()).magnitude() for a, b in zip([pose, *targets], targets)]
            pose = targets[-1]
        pull, momentum = FRANKA_RESPONSE
        expected = .02 * pull * (1 - momentum ** np.arange(1, 33)) / (1 - momentum)
        np.testing.assert_allclose(turns, expected, atol=2e-5)  # also across the ends of the chunks

    def test_invalid_observation_or_response(self):
        obs = sample()
        infer = Mock()
        policy = DroidPolicy(infer, obs.pose, "reach", yaw_deg=90.)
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
                policy = DroidPolicy(infer, obs.pose, "reach", yaw_deg=90.)
                result = policy.predict(obs)
                np.testing.assert_array_equal(result.actions, actions()["actions"])
                request = msgpack_numpy.unpackb(sock.send.call_args.args[0])
                self.assertEqual(request["observation/wrist_image_left"].shape, (224, 224, 3))
                with self.assertRaisesRegex(RuntimeError, "invalid observation"):
                    policy.predict(obs)
            connect.return_value.__exit__.assert_called_once()

    def test_preview_preserves_tool_offset_and_gripper_threshold(self):
        obs = sample()
        sim = Mock()
        sim.pose.return_value = (obs.pose[0] + [.10, 0, 0], Rotation.identity())
        sim.joints.return_value = obs.joints
        result = DroidPolicy(lambda req: actions(), obs.pose, "reach", yaw_deg=90., horizon=2).predict(obs)
        self.assertEqual(len(list(result.replay(sim, measured_tcp=obs.pose))), 2)
        first, second = sim.step.call_args_list
        self.assertFalse(first.kwargs["closed"])
        self.assertTrue(second.kwargs["closed"])
        xyz, rot = first.args[0]
        np.testing.assert_allclose(xyz, result.targets[0][0] + rot.apply([.1, 0, 0]))
        self.assertAlmostEqual(rot.magnitude(), .01 * FRANKA_RESPONSE[0], places=7)
