"""Numerical checks for the two public conversion directions, independent of robot I/O."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.pi05_droid import DROID_HZ
from vai_robotics.pi05_droid.ur5e.kinematics import _along_tool
from vai_robotics.pi05_droid.ur5e.kinematics import FRANKA_RESPONSE, PANDA_RESET, RAD_PER_ACTION
from vai_robotics.pi05_droid.ur5e.panda_to_ur5e import PandaToUR5e
from vai_robotics.pi05_droid.ur5e.policy import DroidPolicy, Observation
from vai_robotics.pi05_droid.ur5e.ur5e_to_panda import UR5eToPanda, convert_recording


def tcp(t):
    # Rotate in the UR base frame, starting from a nontrivial tool orientation.
    xyz = np.array([.28 + .025*t, .31 - .01*t, .42 + .012*t])
    return xyz, Rotation.from_rotvec([.08*t, -.12*t, .06*t]) * Rotation.from_euler("xyz", [1.2, -.4, .6])


def recording():
    times = np.arange(51, dtype=np.float32) / 50
    poses = np.array([np.r_[tcp(t)[0], tcp(t)[1].as_quat(scalar_first=True)] for t in times])
    poses[1::2, 3:] *= -1  # Equivalent quaternion signs must not generate a wrist jump.
    state = np.zeros((len(times), 7))
    state[:, -1] = 110. - 55. * times
    commands = np.column_stack([poses, np.where(times < .2, 75., 0.)])
    return times[:, None], poses, state, commands


class ConverterTest(unittest.TestCase):
    def test_joints_follow_a_smooth_recorded_motion_without_jumps(self):
        """The search for the redundant joint needs many iterations here. Stopped early, J3 jumped by 0.5 rad."""
        start, *path = [(np.array(p[:3]), Rotation.from_quat(p[3:], scalar_first=True)) for p in [
            [-0.48903, -0.15493, 0.25030, 0.01916, 0.69058, 0.72295, 0.00873],
            [-0.70354, 0.09026, 0.07587, 0.02397, 0.61096, 0.78732, -0.07923],
            [-0.70138, 0.09141, 0.08024, 0.02342, 0.61375, 0.78523, -0.07859],
            [-0.69859, 0.09225, 0.08636, 0.02269, 0.61691, 0.78281, -0.07819],
            [-0.69631, 0.09229, 0.09121, 0.02167, 0.61939, 0.78097, -0.07721],
            [-0.69397, 0.09212, 0.09648, 0.02041, 0.62099, 0.77965, -0.07818],
            [-0.69089, 0.09102, 0.10456, 0.01777, 0.62197, 0.77860, -0.08136],
            [-0.68906, 0.08968, 0.10966, 0.01556, 0.62293, 0.77783, -0.08185]]]
        converter = UR5eToPanda(_along_tool(start, .08), yaw_deg=180.)
        joints = [converter.joint_position(_along_tool(pose, .08)) for pose in path]
        self.assertLess(np.abs(np.diff(joints, axis=0)).max(), .04)

    def test_absolute_and_one_step_round_trip(self):
        for yaw in (-40., 0., 90.):
            encoder = UR5eToPanda(tcp(0), yaw_deg=yaw)
            decoder = PandaToUR5e(tcp(0), yaw_deg=yaw)
            current, target = tcp(.5), tcp(.5 + 1 / DROID_HZ)
            state = encoder.state(current, 55.)
            action = encoder.action(current, target, 22.)
            self.assertEqual((state.shape, action.shape), ((8,), (8,)))
            self.assertEqual((state.dtype, action.dtype), (np.float32, np.float32))
            self.assertAlmostEqual(state[7], .5)
            self.assertAlmostEqual(action[7], .8)
            self.assertPoseClose(decoder.pose(state[:7]), current)
            targets = decoder.convert(state[:7], action[None], measured_tcp=current)
            self.assertPoseClose(targets.tcp[0], target)
            self.assertAlmostEqual(targets.width_mm[0], 22., places=5)
            self.assertTrue(targets.closed[0])

    def assertPoseClose(self, actual, expected):
        self.assertLess(np.linalg.norm(actual[0] - expected[0]), 2e-6)
        self.assertLess((actual[1] * expected[1].inv()).magnitude(), 2e-6)

    def test_aligned_50_to_15_hz_and_chunk_reconstruction(self):
        elapsed, poses, state, commands = recording()
        batch = convert_recording(elapsed, poses, state, commands, yaw_deg=29.)
        self.assertEqual(batch.joint_position.shape, (15, 7))
        self.assertEqual(batch.gripper_position.shape, (15, 1))
        self.assertEqual(batch.actions.shape, (15, 8))
        np.testing.assert_allclose(batch.timestamps, np.arange(15) / 15)
        np.testing.assert_array_equal(batch.source_indices, np.arange(15) * 50 // 15)
        np.testing.assert_allclose(batch.gripper_position[:, 0], .5 * batch.timestamps, atol=1e-6)
        np.testing.assert_allclose(batch.actions[:3, 7], 1 - 75 / 110)
        np.testing.assert_allclose(batch.actions[3:, 7], 1)
        np.testing.assert_allclose(batch.joint_position[0], PANDA_RESET, atol=1e-6)
        np.testing.assert_allclose(batch.actions[:-1, :7] * RAD_PER_ACTION,
                                   np.diff(batch.joint_position, axis=0), atol=3e-7)
        decoder = PandaToUR5e(tcp(0), yaw_deg=29.)
        targets = decoder.convert(batch.joint_position[0], batch.actions)
        for i, target in enumerate(targets.tcp, start=1):
            self.assertPoseClose(target, tcp(i / 15))
        # Joint control and Cartesian control share measured TCP observations.
        joint_commands = np.column_stack([np.ones((len(poses), 6)), commands[:, -1]])
        joint_batch = convert_recording(elapsed, poses, state, joint_commands, yaw_deg=29.)
        np.testing.assert_array_equal(joint_batch.actions, batch.actions)

    def test_policy_replays_the_demonstration_from_its_training_actions(self):
        elapsed, poses, state, commands = recording()
        batch = convert_recording(elapsed, poses, state, commands, yaw_deg=180., fingertip_offset_m=.08,
                                  response=FRANKA_RESPONSE)
        self.assertFalse(batch.clipped.any())
        chunks = iter([batch.actions])

        def infer(_):
            actions = np.zeros((15, 8), np.float32)
            chunk = next(chunks)
            actions[:len(chunk)] = chunk
            return {"actions": actions}

        images = dict.fromkeys(("front", "wrist"), np.zeros((4, 4, 3), np.uint8))
        policy = DroidPolicy(infer, tcp(0), "move", yaw_deg=180., horizon=len(batch.actions), fingertip_offset_m=.08)
        prediction = policy.predict(Observation(tcp(0), np.zeros(6), 110., images))
        for i, target in enumerate(prediction.targets, start=1):
            self.assertPoseClose(target, tcp(i / 15))

    def test_nonuniform_recording_uses_real_time_and_drops_incomplete_step(self):
        elapsed, poses, state, commands = recording()
        keep = [0, 1, 3, 4, 5, 7, 9]
        batch = convert_recording(elapsed[keep, 0], poses[keep], state[keep], commands[keep], yaw_deg=90.)
        np.testing.assert_array_equal(batch.source_indices, [0, 2])
        self.assertEqual(batch.actions.shape, (2, 8))
        np.testing.assert_allclose(batch.gripper_position[:, 0], [0., 1/30], atol=1e-7)
        expected = UR5eToPanda(tcp(0), yaw_deg=90.).joint_position(tcp(1/15))
        np.testing.assert_allclose(batch.joint_position[1], expected, atol=2e-7)

    def test_reject_invalid_data_and_discontinuities(self):
        elapsed, poses, state, commands = recording()
        for bad in (elapsed[::-1], np.zeros_like(elapsed), elapsed * np.nan, elapsed * .05):
            with self.assertRaises(ValueError):
                convert_recording(bad, poses, state, commands, yaw_deg=90.)
        interrupted = elapsed.copy()
        interrupted[20:] += .3
        with self.assertRaisesRegex(ValueError, "Recording gap"):
            convert_recording(interrupted, poses, state, commands, yaw_deg=90.)
        with self.assertRaisesRegex(ValueError, "RG2"):
            convert_recording(elapsed, poses, state[:, :-1], commands, yaw_deg=90.)
        with self.assertRaisesRegex(ValueError, "RG2"):
            convert_recording(elapsed, poses, state, commands[:, :-2], yaw_deg=90.)
        poses[0, 3:] = 0.
        with self.assertRaises(ValueError):
            convert_recording(elapsed, poses, state, commands, yaw_deg=90.)
        encoder = UR5eToPanda(tcp(0), yaw_deg=90.)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            encoder.action(tcp(0), (tcp(0)[0], Rotation.from_rotvec([0., 0., .6]) * tcp(0)[1]), 10.)
        with self.assertRaisesRegex(ValueError, "aperture"):
            encoder.state(tcp(0), None)

    def test_openpi_clipping_and_binary_threshold(self):
        actions = np.zeros((4, 8))
        actions[0, :2] = [2., .5]
        actions[:, 7] = [-1., .5, .6, 1.2]
        decoder = PandaToUR5e(tcp(0), yaw_deg=90.)
        targets = decoder.convert(PANDA_RESET, actions)
        np.testing.assert_allclose(targets.width_mm, [110., 55., 44., 0.])
        np.testing.assert_array_equal(targets.closed, [False, False, True, True])
        actions[0, 0] = 1.
        self.assertPoseClose(targets.tcp[0], decoder.convert(PANDA_RESET, actions).tcp[0])
        for invalid in (np.zeros(6), np.zeros(7), PANDA_RESET * np.nan):
            with self.assertRaises(ValueError):
                decoder.convert(invalid, actions)
