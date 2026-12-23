"""Check the poses published to the browser without a display, GPU or physical robot."""

import json
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.real import StaleRobotFeedback
from vai_robotics.ur5e.sim_teleop import SimBackend
from vai_robotics.ur5e.teleop_session import TeleopSession
from vai_robotics.ur5e.teleop_types import InputSample
from vai_robotics.ur5e.web_dashboard import Dashboard, STALE_SECONDS, TelemetryPanel


class WebDashboardTest(unittest.TestCase):
    def session(self, backend, simulation, panel=None):
        device = Mock(spec=["read"])
        device.read.return_value = InputSample.stationary(enabled=False)
        self.dashboard = Dashboard(simulation=simulation, device_name="test")
        return TeleopSession(device, backend, simulation=simulation, dry_run=True, panel=panel, gripper=None,
                             gripper_force_n=40., command_mode="eef-delta", control_law="position",
                             monotonic=lambda: 1., dashboard=self.dashboard)

    def test_simulation_publishes_actual_model_and_panel_units(self):
        with SimBackend(headless=True) as sim:
            session = self.session(sim, True)
            self.assertTrue(session.step(sim, 1.))
            state, (q, width, _) = self.dashboard.snapshot()
            np.testing.assert_allclose(q, sim.display_joints())
            np.testing.assert_allclose(state["frame"]["measured_joints"], np.rad2deg(sim.joints()))
            np.testing.assert_allclose(state["frame"]["measured"][0], sim.pose()[0] * 1000)
            self.assertEqual(state["frame"]["gripper_width"], width)

    def test_real_dry_run_displays_shadow_and_clears_on_stale_feedback(self):
        backend = Mock()
        backend.pose.return_value = np.zeros(3), Rotation.identity()
        backend.joints.return_value = np.arange(6) / 10
        backend.payload.return_value = None
        panel = Mock(is_open=True, scale=1., open_width_mm=75., rg2_mount=(0.,) * 6)
        for method in ("poll", "take_command_mode", "take_control_law", "take_target", "take_impedance_gains",
                       "take_tcp_hold"):
            getattr(panel, method).return_value = None
        view = Mock()
        view.display_joints.return_value = [0.2] * 6
        view.speed_comparison.return_value = None
        session = self.session(backend, False, panel)
        self.assertTrue(session.step(view, 1.))
        state, pose = self.dashboard.snapshot()
        self.assertEqual(pose[0], view.display_joints.return_value)
        np.testing.assert_allclose(state["frame"]["measured_joints"], np.rad2deg(backend.joints.return_value))
        view.display_joints.return_value = [0.3] * 6
        session.step(view, 1.02)
        second, pose = self.dashboard.snapshot()
        self.assertEqual(pose[0], view.display_joints.return_value)
        self.assertEqual(state["segment"], second["segment"])
        backend.pose.side_effect = StaleRobotFeedback("stale")
        self.assertTrue(session.step(view, 1.04))
        state, pose = self.dashboard.snapshot()
        self.assertIsNone(pose)
        self.assertEqual(state["frame"]["operator_state"], "waiting-feedback")
        backend.command.assert_not_called()

    def test_interpolation_restarts_across_missing_feedback_and_mode_changes(self):
        dashboard = Dashboard(simulation=False, device_name="test")
        pose = ([0.] * 6, 75., None)
        dashboard.publish(dict(dry_run=True), pose)
        before, _ = dashboard.snapshot()
        dashboard.publish(dict(dry_run=True), None)
        dashboard.publish(dict(dry_run=True), pose)
        recovered, _ = dashboard.snapshot()
        dashboard.publish(dict(dry_run=False), pose)
        live, _ = dashboard.snapshot()
        self.assertNotEqual(before["segment"], recovered["segment"])
        self.assertNotEqual(recovered["segment"], live["segment"])

    def test_unavailable_optional_joint_read_preserves_tcp_telemetry(self):
        backend = Mock()
        backend.pose.return_value = np.array([.3, .1, .2]), Rotation.identity()
        backend.joints.side_effect = RuntimeError("joint feedback unavailable")
        session = self.session(backend, False)
        self.assertTrue(session.step(None, 1.))
        state, pose = self.dashboard.snapshot()
        self.assertIsNone(pose)
        self.assertIsNone(state["frame"]["measured_joints"])
        self.assertEqual(state["frame"]["measured"][0], [300., 100., 200.])

    @unittest.skipUnless(find_spec("mjviser"), "install the dashboard dependencies to test the scene")
    def test_scene_sends_one_replaceable_joint_sample_and_updates_mount_separately(self):
        from vai_robotics.ur5e.web_scene import TeleopScene

        server = Mock()
        server.scene.add_frame.side_effect = lambda *args, **kwargs: Mock(**kwargs)
        view = TeleopScene(server, stale_seconds=STALE_SECONDS)
        send = server._websock_server.queue_message
        self.assertEqual(send.call_count, 1)
        self.assertIn("requestAnimationFrame", send.call_args.args[0].source)
        server.scene.add_mesh_trimesh.reset_mock()
        q = [-1., -1.5, .6, 0., 1., 2.]
        pose = (q, 75., (5., 10., 15., 0., 0., 90.))
        view.update(pose, 1.02, 3)
        np.testing.assert_allclose(view.mount.position, [.005, .01, .015])
        np.testing.assert_allclose(view.mount.wxyz, np.sqrt(.5) * np.array([1, 0, 0, 1]))
        packet = send.call_args.args[0]
        source = packet.as_serializable_dict()["source"]
        self.assertEqual(json.loads(source.removeprefix("window.ur5eMotion.receive(").removesuffix(")")),
                         [1020., 3, *q, 75.])
        self.assertTrue(view.bodies.visible)
        send.reset_mock()
        view.update(pose, 1.04, 3)
        send.assert_not_called()
        view.update(pose, 1.52, 3)
        send.assert_called_once()
        view.update(None, 1.54, 3)
        self.assertFalse(view.bodies.visible)
        clear = send.call_args.args[0]
        self.assertEqual(clear.redundancy_key(), packet.redundancy_key())
        self.assertEqual(clear.source, "window.ur5eMotion.receive(null)")
        server.scene.add_mesh_trimesh.assert_not_called()

    def test_panel_clears_last_sample_when_live_session_expires(self):
        gui = Mock()
        gui.add_folder.side_effect = lambda *args, **kwargs: nullcontext()
        gui.add_tab_group.return_value.add_tab.side_effect = lambda *args: nullcontext()
        gui.add_html.side_effect = lambda *args: Mock()
        panel = TelemetryPanel(gui, "Quest")
        frame = dict(dry_run=False, measured_joints=[22.3] * 6, recording={"state": "recording", "task": "<A>"})
        state = dict(time=1., frame=frame, age=.1, simulation=False)
        panel.update(state, True)
        self.assertIn("REAL RUN", panel.status.content)
        self.assertIn("22.3", panel.joints.content)
        self.assertIn("&lt;A&gt;", panel.recording.content)
        panel.update(dict(state, age=2.), False)
        self.assertIn("피드백 지연", panel.status.content)
        self.assertNotIn("22.3", panel.joints.content)
        self.assertFalse(panel.history)
