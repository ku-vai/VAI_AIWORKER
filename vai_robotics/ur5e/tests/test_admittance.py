"""TCP Admittance through the session, RTDE and MuJoCo entry points."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from vai_robotics.ur5e.admittance import AdmittanceMotion, AdmittanceSettings, MAX_ACCEL
from vai_robotics.ur5e.controllers import TeleopController
from vai_robotics.ur5e.real import RealUR5e, TargetValidationExpired
from vai_robotics.ur5e.sim_teleop import SimBackend
from vai_robotics.ur5e.teleop_types import InputSample


class AdmittanceTests(unittest.TestCase):
    def test_deadband_mass_and_parameter_validation(self):
        zero = np.zeros(3)
        def speed(mass, force):
            motion = AdmittanceMotion()
            return motion.advance(np.array([force, 0, 0]), zero, AdmittanceSettings(mass=mass), 0.02)[0]
        self.assertEqual(speed(10, 2), 0)
        self.assertAlmostEqual(speed(10, 5), 2 / 30 * (1 - np.exp(-30 * .02 / 10)))
        self.assertGreater(speed(10, 5), speed(20, 5))
        settings = AdmittanceSettings().as_dict()
        for bad in (False, 0, float("nan"), 35):
            with self.assertRaises(ValueError):
                AdmittanceSettings.from_dict({**settings, "mass": bad})

    def test_clutched_equilibrium_and_translation_return_in_both_sim_paths(self):
        sim = self.enterContext(SimBackend(headless=True))
        for dry in (False, True):
            with self.subTest(dry=dry):
                arm = TeleopController(sim, dry_run=dry, command_mode="eef-absolute", control_law="admittance")
                released = InputSample.stationary()
                held = InputSample.stationary(enabled=True)
                arm.update(released, 0.)
                arm.update(held, .02)
                origin, orientation = arm.target
                kwargs = dict(dry_run=True, target=arm.target, preview_admittance=True) if dry else {}
                sim.tick(**kwargs)
                data = sim._shadow if dry else sim.sim.data
                pose = sim.preview_pose if dry else sim.pose
                body = sim.sim.model.body("wrist_3_link").id
                data.xfrc_applied[body, 0] = 5.
                for i in range(25):
                    arm.update(held, .04 + .02 * i)
                    sim.tick(**kwargs)
                self.assertGreater(pose()[0][0] - origin[0], .005)
                np.testing.assert_array_equal(arm.target[0], origin)
                self.assertLess((pose()[1] * orientation.inv()).magnitude(), .0001)
                data.xfrc_applied[body, 0] = 0.
                for _ in range(250):
                    sim.tick(**kwargs)
                self.assertLess(np.linalg.norm(pose()[0] - origin), .0001)
                arm.update(released, .54)
                self.assertFalse(arm.active)
                sim.tick(dry_run=dry)
                self.assertFalse(sim.active)

    def test_panel_settings_and_fixed_anchor(self):
        from vai_robotics.ur5e.panel.window import PanelWindow
        panel = PanelWindow(simulation=True, device_name="SpaceMouse", dry_run=True, open_width_mm=75,
                            command_mode="eef-absolute", control_law="admittance")
        self.addCleanup(panel.window.close)
        self.assertFalse(panel.admittance_editor.toggle.isHidden())
        self.assertTrue(panel.apply_target.isHidden())
        panel.admittance_editor.fields["mass"].setValue(12.)
        panel.admittance_editor.apply.click()
        request = panel.take_impedance_gains()
        self.assertEqual(request["space"], "admittance")
        self.assertEqual(request["gains"]["mass"], 12.)
        panel.impedance_gains_result(space="admittance", gains=request["gains"])
        self.assertFalse(panel.admittance_editor.apply.isEnabled())
        with self.assertRaises(ValueError):
            TeleopController(None, command_mode="joint-delta", control_law="admittance")


class AdmittanceRTDETests(unittest.TestCase):
    def setUp(self):
        self.robot = RealUR5e("mock")
        self.rx = self.robot._receive = MagicMock()
        self.tx = self.robot._control = MagicMock()
        self.rx.getRobotMode.return_value = 7
        self.rx.getSafetyMode.return_value = 1
        self.rx.getTimestamp.return_value = 10.
        self.rx.getActualTCPPose.return_value = [0.3, 0.1, 0.4, 0., 0., 0.]
        self.rx.getActualQ.return_value = [-1., -1.3, 1.4, -1.5, -1., 0.]
        self.rx.getActualTCPForce.return_value = [0.] * 6
        self.rx.getActualTCPSpeed.return_value = [0.] * 6
        self.anchor = np.array([0.3, 0.1, 0.4])
        self.clock = self.enterContext(patch("vai_robotics.ur5e.real.time.monotonic", return_value=1.))

    def send(self):
        self.robot.command_admittance(self.anchor, None)

    def test_force_velocity_return_and_stop(self):
        self.send()
        self.rx.getTimestamp.return_value += .02
        self.rx.getActualTCPForce.return_value = [5., 0., 0., 0., 0., 0.]
        self.send()
        v, a, duration = self.tx.speedL.call_args.args
        self.assertGreater(v[0], 0)
        self.assertEqual(v[1:], [0.] * 5)
        self.assertEqual((a, duration), (MAX_ACCEL, .02))
        self.send()
        self.assertEqual(self.tx.speedL.call_count, 2)  # no reintegration of a repeated packet
        self.rx.getActualTCPPose.return_value[0] += .02
        self.rx.getActualTCPForce.return_value = [0.] * 6
        for _ in range(3):
            self.rx.getTimestamp.return_value += .02
            self.send()
        self.assertLess(self.tx.speedL.call_args.args[0][0], 0.)
        self.robot.hold()
        self.tx.speedStop.assert_called_once_with(MAX_ACCEL)
        self.assertIsNone(self.robot.admittance_observation)
        self.tx.forceMode.assert_not_called()

    def test_late_validation_stops_previous_command(self):
        self.send()
        self.rx.getTimestamp.return_value += .02
        self.rx.getActualTCPForce.return_value[0] = 5.
        def delayed(pose):
            self.clock.return_value += .08
            return True
        self.tx.isPoseWithinSafetyLimits.side_effect = delayed
        with self.assertRaisesRegex(TargetValidationExpired, "expired"):
            self.send()
        self.assertEqual(self.tx.speedL.call_count, 1)
        self.tx.speedStop.assert_called_once()

    def test_release_required_for_stale_overloaded_or_singular_feedback(self):
        for reason in ("stale", "overload", "singularity"):
            with self.subTest(reason=reason):
                self.rx.getActualQ.return_value[4] = -1.
                self.rx.getActualTCPForce.return_value[0] = 0.
                self.rx.getTimestamp.return_value += .02
                self.send()
                self.rx.getTimestamp.return_value += .09 if reason == "stale" else .02
                if reason == "overload":
                    self.rx.getActualTCPForce.return_value[0] = 30.
                if reason == "singularity":
                    self.rx.getActualQ.return_value[4] = 0.
                with self.assertRaises(TargetValidationExpired):
                    self.send()
                self.assertIsNone(self.robot._active_mode)

    def test_receive_only_never_opens_a_writer(self):
        self.robot._control = None
        self.send()
        self.tx.speedL.assert_not_called()
        self.assertIsNone(self.robot.admittance_observation)
