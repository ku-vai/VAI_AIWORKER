"""Virtual Panda geometry, scale and joint limits of the converters."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.pi05_droid import DROID_HZ
from vai_robotics.pi05_droid.ur5e.kinematics import _forward
from vai_robotics.pi05_droid.ur5e.panda_to_ur5e import PandaToUR5e
from vai_robotics.pi05_droid.ur5e.ur5e_to_panda import UR5eToPanda


class ConversionLimitsTest(unittest.TestCase):
    def setUp(self):
        self.start = np.array([.43, -.05, .3]), Rotation.from_euler("xyz", [.7, -.5, 1.1])
        self.to_panda = UR5eToPanda(self.start, yaw_deg=90)
        self.to_ur5e = PandaToUR5e(self.start, yaw_deg=90)

    def preview(self, pose, actions):
        return self.to_ur5e.convert(self.to_panda.joint_position(pose), actions, measured_tcp=pose).tcp

    def assertPose(self, actual, expected, tolerance=1e-10):
        np.testing.assert_allclose(actual[0], expected[0], rtol=0, atol=tolerance)
        self.assertLess((actual[1] * expected[1].inv()).magnitude(), tolerance)

    def test_reference_pose_and_virtual_panda_geometry(self):
        q = self.to_panda.joint_position(self.start)
        np.testing.assert_allclose(q, np.deg2rad([0, -36, 0, -144, 0, 108, 0]))
        self.assertPose(_forward(q), ([.359703367, 0, .38654129],
                                      Rotation.from_euler("XZ", [180, -45], degrees=True)), 1e-8)

    def test_first_joint_rotates_about_base_with_yaw_and_droid_scale(self):
        action = np.zeros((1, 8))
        action[0, 0] = .05
        turn = Rotation.from_rotvec([0., 0., .01])  # .05 * .2 radians per tick
        arm = np.array([0., .359703367, 0.])  # +Panda X maps to +UR Y
        expected = self.start[0] + turn.apply(arm) - arm, turn * self.start[1]
        self.assertPose(self.preview(self.start, action)[0], expected)

    def test_seventh_panda_axis_is_used_and_gripper_does_not_move_tcp(self):
        actions = np.zeros((2, 8))
        actions[0, 6] = .1
        actions[1, 7] = 1.
        first, second = self.preview(self.start, actions)
        turn = Rotation.from_rotvec([0., 0., -.02])
        self.assertPose(first, (self.start[0], turn * self.start[1]))
        self.assertPose(second, first)

    def test_ik_roundtrip_and_repeated_previews_reanchor_to_feedback(self):
        measured = self.start[0] + [.04, .05, -.01], Rotation.from_rotvec([.1, -.2, .06]) * self.start[1]
        q = self.to_panda.joint_position(measured)
        zero_xyz, zero_rot = _forward(self.to_panda.joint_position(self.start))
        xyz, rot = _forward(q)
        yaw = Rotation.from_euler("z", 90., degrees=True)
        recovered = (self.start[0] + yaw.apply(xyz - zero_xyz),
                     yaw * rot * zero_rot.inv() * yaw.inv() * self.start[1])
        self.assertPose(recovered, measured, 1e-5)
        self.preview(self.start, np.ones((15, 8)))
        self.assertPose(self.preview(measured, np.zeros((1, 8)))[0], measured)
        np.testing.assert_allclose(self.to_panda.joint_position(measured), q)

    def test_the_whole_commanded_motion_is_kept(self):
        actions = np.random.default_rng(7).uniform(-1, 1, size=(15, 8))
        actions[-1, :7] = 0.
        preview = self.preview(self.start, actions)
        self.assertEqual(len(preview), len(actions))
        q = self.to_panda.joint_position(self.start) + .2 * actions[:, :7].sum(axis=0)
        self.assertPose(preview[-1], self.to_ur5e.pose(q), 1e-6)
        self.assertPose(preview[-1], preview[-2])
        self.assertGreater(np.linalg.norm(preview[0][0] - self.start[0]) * 15, .1)  # faster than teleoperation

    def test_fast_joints_are_clipped_one_by_one_as_in_openpi(self):
        fast, clipped = np.zeros((2, 1, 8))
        fast[0, :2], clipped[0, :2] = (2., .5), (1., .5)
        self.assertPose(self.preview(self.start, fast)[0], self.preview(self.start, clipped)[0])

    def test_joint_limits_stop_rotation(self):
        actions = np.zeros((80, 8))
        actions[:, 6] = 1.
        last = self.preview(self.start, actions)[-1]
        self.assertPose(last, (self.start[0], Rotation.from_rotvec([0, 0, -2.8973]) * self.start[1]))

    def test_reject_unreachable_and_invalid_data(self):
        with self.assertRaisesRegex(ValueError, "cannot reach"):
            self.to_panda.joint_position(([3., 3., 3.], Rotation.identity()))
        with self.assertRaises(ValueError):
            self.to_panda.joint_position(([0., 0., np.nan], Rotation.identity()))
        with self.assertRaises(ValueError):
            UR5eToPanda(self.start, yaw_deg=np.inf)
        with self.assertRaises(TypeError):
            UR5eToPanda(self.start)  # the yaw has to be chosen
        for actions in [np.zeros(8), np.zeros((0, 8)), np.zeros((3, 7)), np.full((1, 8), np.nan)]:
            with self.assertRaises(ValueError):
                self.preview(self.start, actions)
