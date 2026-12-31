"""Check models that output joint targets, such as pi05_droid_jointpos."""

from dataclasses import asdict
import unittest
from unittest.mock import Mock, patch

import numpy as np
from openpi_client import msgpack_numpy
from scipy.spatial.transform import Rotation

from vai_robotics.pi05_droid.finetune.merge import merged_control
from vai_robotics.pi05_droid.models import JOINT_POSITION, Model, find_model
from vai_robotics.pi05_droid.policy import connect_policy
from vai_robotics.pi05_droid.ur5e.kinematics import FRANKA_RESPONSE, PANDA_RESET, Control
from vai_robotics.pi05_droid.ur5e.policy import DroidPolicy

from .samples import sample

PUBLIC = Control.of(find_model(JOINT_POSITION).info)
TRAINED = Control.of({"control": dict(find_model(JOINT_POSITION).info["control"], response=[1., 0.])})


class JointPositionTest(unittest.TestCase):
    def predict(self, targets, control, obs=None, **options):
        obs = obs or sample()
        policy = DroidPolicy(Mock(return_value={"actions": targets}), sample().pose, "reach", yaw_deg=180.,
                             fingertip_offset_m=.08, control=control, **options)
        return policy, policy.predict(obs)

    def chunk(self, steps):
        """Return targets that turn the first axis by `steps` radians from the reset pose."""
        targets = np.tile(np.r_[PANDA_RESET, 0.], (15, 1)).astype(np.float32)
        targets[:, 0] += steps
        return targets

    def turned(self, prediction):
        """Return how far each target turned about the vertical axis."""
        return np.array([(rotation * sample().pose[1].inv()).as_rotvec()[2] for _, rotation in prediction.targets])

    def test_public_model_moves_like_the_franka_and_ours_reaches_each_target(self):
        targets = self.chunk(np.arange(1, 16) * .02)
        _, prediction = self.predict(targets, TRAINED)
        np.testing.assert_allclose(self.turned(prediction), np.arange(1, 9) * .02, atol=1e-5)
        _, prediction = self.predict(targets, PUBLIC)
        q = step = 0.
        for target, turned in zip(np.arange(1, 9) * .02, self.turned(prediction), strict=True):
            step = FRANKA_RESPONSE[0] * (target - q) + FRANKA_RESPONSE[1] * step
            q += step
            self.assertAlmostEqual(turned, q, places=5)

    def test_unmoving_targets_keep_the_tool_in_place(self):
        _, prediction = self.predict(self.chunk(0.), TRAINED)
        # The virtual arm works 70 mm higher than its reset pose, so that pose is below the robot's start.
        np.testing.assert_allclose(prediction.targets[-1][0], sample().pose[0] - [0., 0., .07], atol=1e-5)
        still = np.tile(np.r_[prediction.panda_q, 0.], (15, 1))
        _, prediction = self.predict(still, TRAINED)
        np.testing.assert_allclose(prediction.targets[-1][0], sample().pose[0], atol=1e-5)

    def test_distant_targets_are_cut_and_reported(self):
        _, prediction = self.predict(self.chunk(.5), TRAINED)
        self.assertAlmostEqual(self.turned(prediction)[0], .2, places=5)
        self.assertGreater(np.abs(prediction.trajectory.commands[0]).max(), 2.4)
        _, prediction = self.predict(self.chunk(.05), TRAINED)
        self.assertLess(np.abs(prediction.trajectory.commands).max(), 1.)

    def test_joints_after_a_pause_are_near_those_of_the_whole_path(self):
        xyz, rotation = sample().pose
        path = [(xyz + [.1 * t, -.12 * t, -.1 * t], Rotation.from_rotvec([.3 * t, .2 * t, .4 * t]) * rotation)
                for t in np.linspace(0, 1, 9)]
        joints = []
        for poses in (path, path[::8]):
            policy, _ = self.predict(self.chunk(0.), TRAINED)
            for pose in poses:
                state = policy.to_panda.state(pose, 55.)
            joints.append(state)
        np.testing.assert_allclose(*joints, atol=.01)

    def test_merged_model_follows_as_chosen(self):
        base, trained = find_model(JOINT_POSITION), Model(None, {"control": asdict(TRAINED)})
        self.assertEqual(Control.of({"control": merged_control(base, trained, "trained")}), TRAINED)
        self.assertEqual(Control.of({"control": merged_control(base, trained, "base")}), PUBLIC)
        velocity = find_model("pi05_droid")
        self.assertIsNone(merged_control(velocity, Model(None, {}), "base"))
        with self.assertRaisesRegex(ValueError, "do not match"):
            merged_control(velocity, trained, "base")

    def test_a_client_for_velocities_refuses_a_server_of_positions(self):
        metadata = msgpack_numpy.packb({"policy": JOINT_POSITION, "hz": 15})
        with patch("vai_robotics.pi05_droid.policy.connect") as connect:
            connect.return_value.__enter__.return_value.recv.return_value = metadata
            with self.assertRaisesRegex(ValueError, "Incompatible"), connect_policy(8805):
                pass
            with connect_policy(8805, (JOINT_POSITION,)) as infer:
                self.assertEqual(infer.model, {"name": "pi05_droid"})


if __name__ == "__main__":
    unittest.main()
