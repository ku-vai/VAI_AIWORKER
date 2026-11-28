"""Session-level tests of the panel-owned TCP equilibrium, without a robot or input device."""

import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.real import StaleRobotFeedback
from vai_robotics.ur5e.teleop_session import TeleopSession
from vai_robotics.ur5e.teleop_types import InputSample


class PanelTCPHoldTests(unittest.TestCase):
    def open_session(self, *, simulation=False, dry_run=True):
        self.now = 1.
        self.xyz = np.array([.3, -.2, .45])
        self.backend = Mock()
        self.backend.pose.side_effect = lambda: (self.xyz.copy(), Rotation.identity())
        self.backend.payload.return_value = None
        self.backend.joints.return_value = np.zeros(6)
        self.backend.tcp_speed_feedback.return_value = None
        self.panel = Mock(is_open=True, open_width_mm=75., scale=1.)
        self.device = Mock(spec=["read"])
        self.gripper = None if simulation else Mock(open_width_mm=75., width_mm=50., status="RG2")
        self.view = Mock()
        self.session = TeleopSession(
            self.device, self.backend, simulation=simulation, dry_run=dry_run,
            panel=self.panel, gripper=self.gripper, gripper_force_n=40.,
            command_mode="eef-absolute", control_law="impedance", monotonic=lambda: self.now,
        )
        return self.session.controller

    def tick(self, *, sample=None, hold=None, dry=None, target=None, mode=None, law=None, gains=None, dt=.02):
        self.now += dt
        self.panel.poll.return_value = dry
        self.panel.take_command_mode.return_value = mode
        self.panel.take_control_law.return_value = law
        self.panel.take_impedance_gains.return_value = gains
        self.panel.take_target.return_value = target
        self.panel.take_tcp_hold.return_value = hold
        self.device.read.return_value = sample
        return self.session.step(self.view, self.now)

    def test_panel_alone_holds_sim_equilibrium_and_accepts_a_new_target(self):
        arm = self.open_session(simulation=True, dry_run=False)
        start = self.xyz.copy()
        self.tick(hold=True)
        np.testing.assert_array_equal(arm.goal[0], start)
        np.testing.assert_array_equal(self.backend.command_cartesian_impedance.call_args.args[0], start)
        self.xyz[0] += .030
        self.tick()
        np.testing.assert_array_equal(arm.target[0], start)
        self.xyz[0] -= .025
        self.tick()
        np.testing.assert_array_equal(arm.target[0], start)
        np.testing.assert_array_equal(arm.goal[0], start)
        requested = self.xyz + [.002, 0, 0]
        self.tick(target=np.r_[requested, [0., 0., 0.]])
        np.testing.assert_array_equal(arm.goal[0], requested)
        self.tick(hold=False)
        self.assertFalse(arm.active)
        self.assertFalse(self.panel.refresh.call_args.kwargs["tcp_hold"])
        count = self.backend.command_cartesian_impedance.call_count
        self.tick()
        self.assertEqual(self.backend.command_cartesian_impedance.call_count, count)
        self.tick(hold=True)
        self.tick()
        np.testing.assert_array_equal(arm.goal[0], self.xyz)

    def test_dry_hold_stays_in_viewer_and_never_actuates_real_arm_or_gripper(self):
        arm = self.open_session()
        idle = InputSample.stationary()
        self.tick(sample=idle)
        self.tick(sample=idle, hold=True)
        self.assertTrue(self.panel.refresh.call_args.kwargs["tcp_hold"])
        self.assertTrue(arm.active)
        np.testing.assert_array_equal(self.view.update.call_args.kwargs["target"][0], self.xyz)
        self.tick(sample=idle, target=np.r_[self.xyz + [.002, 0, 0], np.zeros(3)])
        self.tick(sample=idle, hold=False)
        self.assertFalse(arm.active)
        self.assertTrue(all(call.args == (None,) for call in self.gripper.update.call_args_list))
        self.backend.set_motion_enabled.assert_not_called()
        self.backend.command_cartesian_impedance.assert_not_called()

    def test_real_run_ignores_hold_and_still_requires_a_fresh_physical_gesture(self):
        arm = self.open_session()
        idle, held = InputSample.stationary(), InputSample.stationary(enabled=True)
        self.tick(sample=idle)
        self.tick(sample=idle, hold=True)
        self.tick(sample=idle, dry=False, hold=True)
        self.assertFalse(arm.dry_run)
        self.assertFalse(self.session.tcp_hold)
        self.tick(sample=held)
        self.tick(sample=idle, hold=True)
        self.tick(sample=idle)
        self.backend.command_cartesian_impedance.assert_not_called()
        self.tick(sample=held)
        self.backend.command_cartesian_impedance.assert_called_once()

    def test_hold_clears_on_fault_input_takeover_configuration_and_close(self):
        idle = InputSample.stationary()
        for event in ("missing-input", "physical-clutch", "delayed", "mode", "gains", "close", "stale-feedback"):
            with self.subTest(event=event):
                arm = self.open_session()
                self.tick(sample=idle)
                self.tick(sample=idle, hold=True)
                self.assertTrue(arm.active)
                if event == "missing-input":
                    self.tick()
                elif event == "physical-clutch":
                    self.tick(sample=InputSample.stationary(enabled=True))
                elif event == "delayed":
                    self.tick(sample=idle, dt=.2)
                elif event == "mode":
                    self.tick(sample=idle, mode="eef-delta")
                elif event == "gains":
                    self.tick(sample=idle, gains={"space": "eef", "gains": {}})
                elif event == "close":
                    self.panel.is_open = False
                    self.assertFalse(self.tick())
                elif event == "stale-feedback":
                    self.backend.pose.side_effect = StaleRobotFeedback("stale")
                    self.tick(sample=idle)
                    self.backend.pose.side_effect = lambda: (self.xyz.copy(), Rotation.identity())
                    self.tick(sample=idle, hold=True)  # Late click at first fresh frame.
                self.assertFalse(self.session.tcp_hold)
                self.assertFalse(arm.active)
                self.tick(sample=idle)
                self.assertFalse(arm.active)

    def test_arming_cannot_take_over_physical_gesture_or_cross_config_event(self):
        arm = self.open_session()
        idle, held = InputSample.stationary(), InputSample.stationary(enabled=True)
        self.tick(sample=idle)
        self.tick(sample=held)
        self.assertTrue(arm.active)
        self.tick(sample=held, hold=True)
        self.assertFalse(arm.active)
        self.assertIn("Panel TCP Hold request", self.panel.refresh.call_args.kwargs["last_hold"])
        self.tick(sample=idle)
        self.tick(sample=idle, target=np.zeros(6), hold=True)
        self.assertFalse(arm.active)
        self.tick(sample=idle, hold=True, law="position")
        self.tick(sample=idle, hold=True)
        self.assertFalse(arm.active)
