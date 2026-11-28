import unittest
from collections import deque
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.inputs import SpaceMouseInput
from vai_robotics.ur5e.real import RobotControlStopped, StaleRobotFeedback
from vai_robotics.ur5e.teleop_session import TeleopSession
from vai_robotics.ur5e.tests.test_inputs import hid_report


class TransitionDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.now = 1.0
        self.events = []
        self.pending_reports = deque()
        self.cached_report = hid_report(-1, button_event=False, motion_event=False)
        driver = Mock()
        driver.get_connected_devices.return_value = ["test SpaceMouse"]
        self.enterContext(patch("vai_robotics.ur5e.inputs.spacemouse._load_spacemouse",
                                return_value=(driver, ConnectionError)))
        self.enterContext(patch("vai_robotics.ur5e.inputs.spacemouse.time.perf_counter",
                                side_effect=lambda: self.now))
        self.device = self.enterContext(SpaceMouseInput(wait_for_device=True))
        self.callbacks = driver.open.call_args.kwargs
        self.hid = driver.open.return_value
        self.hid.read.side_effect = self._read_hid

        self.pose = np.zeros(3), Rotation.identity()
        self.backend = Mock()
        self.backend.pose.return_value = self.pose
        self.backend.joints.return_value = np.zeros(6)
        self.backend.payload.return_value = self.backend.tcp_speed_feedback.return_value = None
        self.panel = Mock(is_open=True, scale=1.0, open_width_mm=75.0)
        for request in ("take_target", "take_tcp_hold", "take_control_law",
                        "take_command_mode", "take_impedance_gains"):
            getattr(self.panel, request).return_value = None
        self.session = TeleopSession(
            self.device, self.backend, simulation=False, dry_run=False, panel=self.panel,
            gripper=None, gripper_force_n=40, command_mode="eef-delta", control_law="position",
            monotonic=lambda: self.now, event_sink=self.events.append,
        )

    def _read_hid(self):
        if self.pending_reports:
            report = self.pending_reports.popleft()
            if isinstance(report, Exception):
                raise report
            if report.button_event:
                self.callbacks["button_callback"](report, report.buttons)
            if report.motion_event:
                self.callbacks["dof_callback"](report)
            self.cached_report = report
        return self.cached_report

    def tick(self, now, *reports, dry_run=None):
        self.now = now
        self.pending_reports.extend(reports)
        self.panel.poll.return_value = dry_run
        self.assertTrue(self.session.step(None, now))
        return self.panel.refresh.call_args.kwargs

    def arm(self):
        self.tick(1.00, hid_report(1.00))
        self.tick(1.02, hid_report(1.02, button=1, x=1))
        self.assertTrue(self.session.controller.active)
        self.assertEqual(len(self.matching_events("Clutch active")), 1)

    def matching_events(self, prefix):
        return [event for event in self.events if event.startswith(prefix)]

    def only_hold(self, reason, *event_details):
        holds = self.matching_events("Holding")
        self.assertEqual(len(holds), 1, self.events)
        self.assertIn(reason, self.panel.refresh.call_args.kwargs["last_hold"])
        for fragment in (reason, *event_details):
            self.assertIn(fragment, holds[0])
        return holds[0]

    def test_queued_button_release_then_press_shows_both_the_edge_and_final_level(self):
        self.arm()
        self.tick(1.04, hid_report(1.035), hid_report(1.04, button=1))
        self.only_hold("HID reported button 1 released", "already pressed again", "last HID button 1=pressed")
        self.tick(1.06)
        self.assertTrue(self.session.controller.active)
        self.assertEqual(len(self.matching_events("Clutch active")), 2)
        self.tick(1.08, hid_report(1.08))
        self.tick(1.10)
        holds = self.matching_events("Holding")
        self.assertEqual(len(holds), 2)
        self.assertIn("last HID button 1=released", holds[-1])

    def test_stale_nonzero_axis_with_held_button_waits_for_release_and_records_only_once(self):
        self.arm()
        for now in (1.08, 1.14, 1.20, 1.22):
            status = self.tick(now)
        self.assertEqual(status["operator_state"], "release-clutch")
        self.only_hold("nonzero motion report", "180 ms", "150 ms", "last HID button 1=pressed")
        self.tick(1.24, hid_report(1.24))
        self.tick(1.26, hid_report(1.26, button=1))
        self.assertTrue(self.session.controller.active)

    def test_healthy_hid_stream_can_be_disarmed_by_controller_tick_interval(self):
        self.arm()
        self.tick(1.15, hid_report(1.15, button=1))
        self.tick(1.17)
        self.only_hold("Control loop interval", "130.0 ms", "120 ms", "last HID button 1=pressed",
                       "panel=release-clutch")

    def test_release_prompt_before_arming_does_not_imply_a_running_gesture_was_stopped(self):
        self.tick(1., hid_report(1., button=1))
        self.tick(1.02)
        prompts = self.matching_events("Clutch release required")
        self.assertEqual(len(prompts), 1)
        self.assertIn("waiting for a fresh button 1 release", prompts[0])
        self.assertFalse(self.matching_events("Holding"))

    def test_lost_hid_connection_reports_unknown_last_button(self):
        self.arm()
        self.tick(1.04, ConnectionError("unplugged"))
        self.only_hold("HID read failed", "unplugged", "last HID button 1=unknown")

    def test_writer_failure_survives_nested_stale_feedback_and_recovery(self):
        self.arm()
        self.backend.command.side_effect = RobotControlStopped("writer rejected target")
        self.backend.pose.side_effect = [self.pose, StaleRobotFeedback("feedback is stale")]
        status = self.tick(1.04)
        self.assertTrue(status["dry_run"])
        self.assertEqual(status["operator_state"], "waiting-feedback")
        self.only_hold("writer rejected target", "feedback is stale", "REAL RUN", "last HID button 1=pressed")
        self.backend.pose.side_effect = None
        self.tick(1.06)
        self.tick(1.08)
        self.only_hold("writer rejected target", "REAL RUN")
        self.assertEqual(len(self.matching_events("RTDE feedback restored")), 1)
        self.assertFalse(self.matching_events("Control fault"))
        self.backend.set_motion_enabled.assert_called_once_with(False)

    def test_rejection_before_first_confirmed_gesture_is_a_control_fault(self):
        self.tick(1.00, hid_report(1.00))
        self.backend.command.side_effect = RobotControlStopped("first command rejected")
        self.tick(1.02, hid_report(1.02, button=1))
        self.tick(1.04)
        faults = self.matching_events("Control fault")
        self.assertEqual(len(faults), 1, self.events)
        self.assertIn("first command rejected", faults[0])
        self.assertIn("REAL RUN", faults[0])
        self.assertFalse(self.matching_events("Holding"))

    def test_manual_return_to_dry_run_skips_hid_read_and_reports_requested_switch(self):
        self.arm()
        self.device.arm_input_reason = "obsolete reason from an earlier HID read"
        read_count = self.hid.read.call_count
        status = self.tick(1.04, dry_run=True)
        self.assertTrue(status["dry_run"])
        self.assertEqual(self.hid.read.call_count, read_count)
        hold = self.only_hold("run mode", "REAL RUN", "DRY RUN", "device not polled this tick")
        self.assertNotIn("obsolete", hold)
        self.tick(1.06)
        self.assertFalse(self.session.controller.active)
