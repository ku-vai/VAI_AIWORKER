import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.inputs import QuestInput, SpaceMouseInput


def quest_frame(seq, now, grip, x=0.0, angle=0.0, origin=0, tracked=True, trigger=0):
    quaternion = Rotation.from_rotvec([0, angle, 0]).as_quat().tolist()
    hand = dict(grip=grip, trigger=trigger, position_m=[x, 0, 0], quaternion_xyzw=quaternion,
                valid=tracked, emulated=False)
    return dict(version=1, session_id="headset", seq=seq, origin_id=origin,
                received_at=now, sample_time_ms=now * 1000, visibility="visible",
                head=dict(quaternion_xyzw=[0, 0, 0, 1]), hands={"left": {"valid": False}, "right": hand})


class QuestInputTests(unittest.TestCase):
    def setUp(self):
        self.device = QuestInput("localhost")
        self.device.receiver = Mock()

    def sample(self, frame, now=None):
        self.device.receiver.latest.return_value = frame
        with patch("time.monotonic", return_value=now or frame["received_at"]):
            return self.device.read()

    def test_one_hand_and_repeated_frame(self):
        self.assertIsNone(self.sample(quest_frame(0, 1, 1)))
        self.assertFalse(self.sample(quest_frame(1, 1.01, 0)).enabled)
        first = self.sample(quest_frame(2, 1.02, 1))
        self.assertTrue(first.enabled)
        np.testing.assert_array_equal(first.translation, 0)
        frame = quest_frame(3, 1.03, 1, x=0.02, angle=0.12)
        moved = self.sample(frame)
        np.testing.assert_allclose(moved.translation, [0, -0.02, 0], atol=1e-12)
        np.testing.assert_allclose(moved.rotation, [0, 0, 0.12], atol=1e-12)
        duplicate = self.sample(frame, now=1.04)
        self.assertTrue(duplicate.enabled)
        np.testing.assert_allclose(duplicate.translation, 0, atol=1e-12)
        np.testing.assert_allclose(duplicate.rotation, 0, atol=1e-12)
        self.assertIsNone(self.sample(frame, now=1.25))
        self.assertIsNone(self.sample(quest_frame(4, 1.26, 1, x=0.5)))
        self.assertFalse(self.sample(quest_frame(5, 1.27, 0, x=0.5)).enabled)
        regripped = self.sample(quest_frame(6, 1.28, 1, x=0.5))
        np.testing.assert_array_equal(regripped.translation, 0)

    def test_installation_direction_rotates_both_vectors_and_reanchors_on_change(self):
        def hand_motion(seq, now):
            frame = quest_frame(seq, now, 1)
            frame["hands"]["right"].update(
                position_m=[0.01, 0.02, -0.03],
                quaternion_xyzw=Rotation.from_rotvec([0.1, 0.2, -0.3]).as_quat().tolist(),
            )
            return self.sample(frame)

        self.sample(quest_frame(0, 1.00, 0))
        self.sample(quest_frame(1, 1.01, 1))
        reversed_sample = hand_motion(2, 1.02)
        np.testing.assert_allclose(reversed_sample.translation, [0.03, -0.01, 0.02], atol=1e-12)
        np.testing.assert_allclose(reversed_sample.rotation, [0.3, -0.1, 0.2], atol=1e-12)

        with patch("time.monotonic", return_value=1.03):
            self.device.set_reverse_xy(False)
        self.assertIsNone(self.sample(quest_frame(3, 1.025, 0), now=1.031))
        self.assertIsNone(hand_motion(4, 1.04))  # Grip held across the change.
        self.assertFalse(self.sample(quest_frame(5, 1.05, 0)).enabled)
        start = self.sample(quest_frame(6, 1.06, 1))
        np.testing.assert_array_equal(start.translation, 0)
        np.testing.assert_array_equal(start.rotation, 0)
        original_sample = hand_motion(7, 1.07)
        np.testing.assert_allclose(original_sample.translation, [-0.03, 0.01, 0.02], atol=1e-12)
        np.testing.assert_allclose(original_sample.rotation, [-0.3, 0.1, 0.2], atol=1e-12)

    def test_ai_worker_profile_unmixes_selected_hand_before_installation_rotation(self):
        from vai_robotics.ur5e.quest_calibration import PROJECT_DIR, read_profile

        profile = read_profile(PROJECT_DIR / "calibration/diagnostics/v1.json", real=True)
        for hand in ("left", "right"):
            with self.subTest(hand=hand):
                self.device = QuestInput("localhost", hand=hand, profile=profile)
                self.device.receiver = Mock()

                def packet(seq, grip, position):
                    frame = quest_frame(seq, 1 + seq * .02, grip, angle=.1 if seq == 2 else 0)
                    selected = dict(frame["hands"]["right"], position_m=list(position))
                    frame["hands"] = {hand: selected}
                    return self.sample(frame)

                packet(0, 0, [0, 0, 0])
                packet(1, 1, [0, 0, 0])
                intended = np.array([.025, -.01, .012])
                measured = np.linalg.solve(profile["matrices"][hand], intended)
                moved = packet(2, 1, self.device.mapper.R_BQ.T @ measured)
                np.testing.assert_allclose(moved.translation, [-.025, .01, .012], atol=1e-12)
                np.testing.assert_allclose(moved.rotation, [0, 0, .1], atol=1e-12)

    def test_reference_reset_loss_and_long_receive_gap_require_release(self):
        self.sample(quest_frame(0, 1, 0))
        self.sample(quest_frame(1, 1.01, 1))
        self.assertIsNone(self.sample(quest_frame(2, 1.21, 1)))
        self.assertFalse(self.sample(quest_frame(3, 1.22, 0)).enabled)
        self.assertTrue(self.sample(quest_frame(4, 1.23, 1)).enabled)
        self.assertIsNone(self.sample(quest_frame(5, 1.24, 1, origin=1)))
        self.assertIsNone(self.sample(quest_frame(6, 1.25, 1, origin=1)))
        self.assertFalse(self.sample(quest_frame(7, 1.26, 0, origin=1)).enabled)
        self.assertIsNone(self.sample(quest_frame(8, 1.27, 1, origin=1, tracked=False)))
        self.assertIsNone(self.sample(quest_frame(9, 1.28, 1, origin=1)))

    def test_recording_buttons_require_new_tracked_edges_on_each_controller(self):
        def press(seq, *, a=False, x=False, y=False, left=True, origin=0):
            frame = quest_frame(seq, 5 + seq * .02, 0, origin=origin)
            frame["hands"]["left"] = dict(frame["hands"]["right"], valid=left)
            frame["buttons"] = {"right": {"a": a}, "left": {"x": x, "y": y}}
            self.sample(frame)
            return self.device.recording_action

        self.assertIsNone(press(0, a=True))
        self.assertIsNone(press(1))
        self.assertEqual(press(2, a=True), "home")
        self.assertIsNone(press(2, x=True))
        self.assertEqual(press(3, x=True), "toggle")
        self.assertIsNone(press(4, x=True))
        self.assertIsNone(press(5, y=True, left=False))
        self.assertIsNone(press(6, y=True))
        self.assertIsNone(press(7))
        self.assertEqual(press(8, y=True), "discard")
        self.assertIsNone(press(9, a=True, origin=1))
        self.assertIsNone(press(10, a=True, origin=1))

    def test_trigger_edges_are_independent_of_arm_grip_and_use_only_the_selected_hand(self):
        for hand in ("right", "left"):
            with self.subTest(hand=hand):
                self.device = QuestInput("localhost", hand=hand)
                self.device.receiver = Mock()
                other = "left" if hand == "right" else "right"
                for i, (grip, trigger, level, command) in enumerate([
                    (0, 1, None, None), (0, 0, False, None), (0, .5, False, None),
                    (0, .8, True, True), (1, .5, True, None), (0, 1, True, None),
                    (0, .2, False, False), (0, 0, False, None),
                ]):
                    f = quest_frame(i, 1 + i / 50, grip, trigger=trigger)
                    data = f["hands"]["right"]
                    f["hands"] = {hand: data, other: dict(data, trigger=1-trigger)}
                    sample = self.sample(f)
                    self.assertIs(sample.enabled, bool(grip))
                    self.assertIs(sample.gripper_chord, level)
                    self.assertIs(sample.gripper_command, command)
                    self.assertIs(sample.buttons_released, not grip and level is False)
                    # Re-reading a sequence must use the validated cached trigger.
                    data["trigger"] = 1-trigger
                    duplicate = self.sample(f)
                    self.assertIsNone(duplicate.gripper_command)
                    self.assertIs(duplicate.gripper_chord, level)

    def test_trigger_needs_another_release_after_tracking_loss_and_receive_gap(self):
        self.sample(quest_frame(0, 1.00, 0))
        self.assertTrue(self.sample(quest_frame(1, 1.02, 0, trigger=1)).gripper_command)
        self.assertIsNone(self.sample(quest_frame(2, 1.04, 0, tracked=False)))
        self.assertIsNone(self.device.gripper_chord)
        self.assertIsNone(self.sample(quest_frame(3, 1.06, 0, trigger=1)).gripper_chord)
        self.assertIsNone(self.sample(quest_frame(4, 1.08, 0)).gripper_command)
        self.assertIsNone(self.sample(quest_frame(5, 1.40, 0, trigger=1)).gripper_chord)
        self.assertIsNone(self.sample(quest_frame(6, 1.42, 0)).gripper_command)
        self.assertTrue(self.sample(quest_frame(7, 1.44, 0, trigger=1)).gripper_command)


def hid_report(t, button=0, x=0, y=0, pitch=0, button_event=True, motion_event=True, left=0):
    return SimpleNamespace(t=t, buttons=[left, button], button_event=button_event,
                           motion_event=motion_event, x=x, y=y, z=0, roll=0, pitch=pitch, yaw=0)


class SpaceMouseTests(unittest.TestCase):
    def setUp(self):
        self.hid = Mock()
        self.driver = Mock()
        self.driver.get_connected_devices.return_value = ["SpaceMouse Compact"]
        self.driver.open.return_value = self.hid
        self.enterContext(patch("vai_robotics.ur5e.inputs.spacemouse._load_spacemouse",
                                return_value=(self.driver, ConnectionError)))
        self.device = self.enterContext(SpaceMouseInput())

    def sample(self, report, now, earlier=()):
        queue = list(earlier) + [report]

        def read():
            if queue:
                item = queue.pop(0)
                callbacks = self.driver.open.call_args.kwargs
                if item.t != self.device.report_time:
                    if item.motion_event:
                        callbacks["dof_callback"](item)
                    if item.button_event:
                        callbacks["button_callback"](item, item.buttons)
                return item
            return report

        self.hid.read.side_effect = read
        with patch("time.perf_counter", return_value=now):
            return self.device.read()

    def test_velocity_to_position_and_rotation_at_different_rates(self):
        self.assertFalse(self.sample(hid_report(1), 1).enabled)
        for dt in (0.01, 0.02):
            now = self.device.last_tick + dt
            motion = self.sample(hid_report(now, button=1, x=1, y=0.5, pitch=0.5), now)
            np.testing.assert_allclose(motion.translation / dt, [-0.04, 0.08, 0])
            np.testing.assert_allclose(motion.rotation / dt, [-0.25, 0, 0])

    def test_cached_active_report_expires_and_release_is_processed_immediately(self):
        self.assertIsNone(self.sample(hid_report(1, button=1), 1))
        self.assertFalse(self.sample(hid_report(1.01), 1.01).enabled)
        held = hid_report(1.02, button=1, x=1)
        self.assertTrue(self.sample(held, 1.02).enabled)
        self.assertIsNone(self.device.arm_input_reason)
        self.assertIsNone(self.sample(held, 1.18))
        self.assertEqual(self.device.arm_input_reason, "SpaceMouse poll gap 160 ms (limit 150 ms)")
        self.assertIsNone(self.sample(hid_report(1.19, button=1), 1.19))
        released = self.sample(hid_report(1.20), 1.20, earlier=[hid_report(1.195, button=1)])
        self.assertFalse(released.enabled)
        self.assertEqual(self.device.arm_input_reason, "SpaceMouse HID reported button 1 released")
        self.assertTrue(self.sample(hid_report(1.21, button=1), 1.21).enabled)
        self.assertIsNone(self.device.arm_input_reason)

    def test_button_one_stays_pressed_at_rest_and_resumes_on_axis_input(self):
        self.assertEqual(self.device.button, 1)
        self.assertIsNone(self.device.clutch_pressed)
        self.assertIsNone(self.sample(hid_report(1, button_event=False), 1))
        self.assertIsNone(self.device.clutch_pressed)
        self.assertFalse(self.sample(hid_report(1.01, left=1), 1.01).enabled)
        self.assertIs(self.device.clutch_pressed, False)
        self.assertEqual(self.device.arm_input_reason, "SpaceMouse HID reported button 1 up")
        pressed = hid_report(1.02, button=1, motion_event=False)
        for now in np.arange(1.02, 2.0, 0.02):
            idle = self.sample(pressed, now)
            self.assertTrue(idle.enabled)
            self.assertIsNone(self.device.arm_input_reason)
            np.testing.assert_array_equal(idle.translation, 0)
        self.assertIs(self.device.clutch_pressed, True)
        motion = self.sample(hid_report(2.01, button=1, x=0.5, button_event=False), 2.01)
        self.assertTrue(motion.enabled)
        self.assertGreater(motion.translation[1], 0)
        self.assertFalse(self.sample(hid_report(2.02, left=1), 2.02).enabled)
        self.assertIs(self.device.clutch_pressed, False)

    def test_button_reports_never_refresh_a_stale_nonzero_axis(self):
        self.sample(hid_report(1), 1)
        self.assertTrue(self.sample(hid_report(1.02, button=1, x=1), 1.02).enabled)
        for now in (1.04, 1.08, 1.13):
            self.assertTrue(self.sample(hid_report(now, button=1, x=1, motion_event=False), now).enabled)
        self.assertIsNone(self.sample(hid_report(1.2, button=1, x=1, motion_event=False), 1.2))
        self.assertIs(self.device.clutch_pressed, True)
        self.assertEqual(self.device.arm_input_reason, "SpaceMouse nonzero motion report is 180 ms old (limit 150 ms)")

    def test_both_buttons_close_while_carrying_and_either_release_opens_once(self):
        for index, (left, right) in enumerate(((0, 1), (1, 0))):
            with self.subTest(left=left, right=right):
                now = 1 + index
                rest = self.sample(hid_report(now), now)
                self.assertTrue(rest.buttons_released)
                self.assertIsNone(rest.gripper_command)
                right_only = self.sample(hid_report(now + .01, button=1), now + .01)
                self.assertTrue(right_only.enabled)
                self.assertFalse(right_only.buttons_released)
                self.assertFalse(right_only.gripper_chord)
                self.assertIsNone(right_only.gripper_command)
                held = hid_report(now + .02, left=1, button=1, x=.8)
                grasp = self.sample(held, now + .02)
                self.assertIs(grasp.gripper_command, True)
                self.assertTrue(grasp.gripper_chord)
                self.assertTrue(grasp.enabled)
                self.assertGreater(grasp.translation[1], 0)
                self.assertIsNone(self.sample(held, now + .03).gripper_command)
                release = hid_report(now + .04, left=left, button=right)
                opened = self.sample(release, now + .04)
                self.assertIs(opened.gripper_command, False)
                self.assertFalse(opened.gripper_chord)
                self.assertFalse(opened.buttons_released)
                self.assertEqual(opened.enabled, bool(right))
                self.assertIsNone(self.sample(release, now + .05).gripper_command)

    def test_gripper_coalesces_fast_edges_and_never_replays_a_missed_close(self):
        self.sample(hid_report(1), 1)
        tapped = self.sample(hid_report(1.02), 1.02,
                             earlier=[hid_report(1.01, left=1, button=1)])
        self.assertIsNone(tapped.gripper_command)
        self.assertFalse(tapped.gripper_chord)
        late = hid_report(2, left=1, button=1)
        self.assertIsNone(self.sample(late, 2))
        self.assertIsNone(self.sample(late, 2.01))
        self.assertIsNone(self.sample(hid_report(2.02), 2.02).gripper_command)
        self.assertIs(self.sample(hid_report(2.03, left=1, button=1), 2.03).gripper_command, True)

    def test_disconnect_while_closed_waits_for_a_new_chord_without_opening(self):
        self.device.wait_for_device = True
        self.sample(hid_report(1), 1)
        self.assertIs(self.sample(hid_report(1.02, left=1, button=1), 1.02).gripper_command, True)
        self.hid.read.side_effect = ConnectionError("unplugged")
        self.assertIsNone(self.device.read())
        self.assertIsNone(self.device.gripper_chord)
        with patch("time.monotonic", return_value=self.device.retry_at):
            self.assertIsNone(self.device.read())
        self.assertIsNone(self.sample(hid_report(2, left=1, button=1), 2))
        self.assertIsNone(self.device.gripper_chord)
        released = self.sample(hid_report(2.01), 2.01)
        self.assertTrue(released.buttons_released)
        self.assertIsNone(released.gripper_command)
        self.assertIs(self.sample(hid_report(2.02, left=1, button=1), 2.02).gripper_command, True)

    def test_gripper_button_state_remains_known_with_stale_axes_and_resets_on_overrun(self):
        self.sample(hid_report(1), 1)
        held = hid_report(1.01, left=1, button=1, x=.5)
        self.sample(held, 1.01)
        self.assertIsNone(self.sample(held, 1.2))
        self.assertTrue(self.device.gripper_chord)
        opened = self.sample(hid_report(1.21, button=1, x=.5, motion_event=False), 1.21)
        self.assertIs(opened.gripper_command, False)
        self.assertIs(self.device.gripper_chord, False)

        burst = [hid_report(1.22 + i / 10000, left=1, button=1) for i in range(64)]
        self.assertIsNone(self.sample(burst[-1], 1.23, earlier=burst[:-1]))
        self.assertIsNone(self.device.gripper_chord)
        self.assertIn("64-report drain limit", self.device.arm_input_reason)

    def test_synthetic_initial_button_state_and_release_between_ticks(self):
        self.assertIsNone(self.sample(hid_report(-1, button_event=False), 1))
        self.assertIsNone(self.sample(hid_report(1.01, x=0.9, button_event=False), 1.01))
        self.assertIsNone(self.sample(hid_report(1.02, button=1), 1.02))
        self.assertFalse(self.sample(hid_report(1.03), 1.03).enabled)
        self.assertTrue(self.sample(hid_report(1.04, button=1), 1.04).enabled)
        pressed = hid_report(1.06, button=1)
        observed = self.sample(pressed, 1.06, earlier=[hid_report(1.05)])
        self.assertFalse(observed.enabled)
        self.assertTrue(self.device.clutch_pressed)
        self.assertEqual(self.device.arm_input_reason, "SpaceMouse HID reported button 1 released (already pressed again)")
        self.assertTrue(self.sample(pressed, 1.07).enabled)

    def test_usb_wait_throttles_retries_and_unplug_requires_fresh_release(self):
        self.driver.reset_mock()
        self.driver.get_connected_devices.return_value = []
        clock = self.enterContext(patch("time.monotonic", return_value=0.0))
        self.device = self.enterContext(SpaceMouseInput(wait_for_device=True))
        self.assertIn("대기", self.device.status)
        for _ in range(5):
            self.assertIsNone(self.device.read())
        self.driver.get_connected_devices.assert_called_once()
        self.driver.get_connected_devices.return_value = ["SpaceMouse Compact"]
        clock.return_value = 1.1
        self.assertIsNone(self.device.read())
        self.assertFalse(self.device.status)
        self.assertFalse(self.sample(hid_report(2), 2).enabled)
        self.assertTrue(self.sample(hid_report(2.01, button=1), 2.01).enabled)
        self.hid.read.side_effect = ConnectionError("device removed")
        self.assertIsNone(self.device.read())
        self.hid.close.assert_called_once()
        self.assertIsNone(self.device.clutch_pressed)
        self.assertIn("HID read failed (device removed)", self.device.arm_input_reason)
        self.assertIn("대기", self.device.status)
        clock.return_value = 2.2
        self.assertIsNone(self.device.read())
        self.assertIsNone(self.sample(hid_report(3, button=1), 3))
        self.assertFalse(self.sample(hid_report(3.01), 3.01).enabled)
        self.assertTrue(self.sample(hid_report(3.02, button=1), 3.02).enabled)

    def test_missing_device_fails_fast_without_panel_and_permissions_fail_with_panel(self):
        self.driver.get_connected_devices.return_value = []
        with self.assertRaisesRegex(RuntimeError, "No connected SpaceMouse"):
            with SpaceMouseInput():
                self.fail("started without a device")
        self.driver.get_connected_devices.return_value = ["SpaceMouse Compact"]
        self.driver.open.side_effect = PermissionError("access denied")
        with self.assertRaisesRegex(RuntimeError, "access denied"):
            with SpaceMouseInput(wait_for_device=True):
                self.fail("silently waiting for a connected but inaccessible device")
