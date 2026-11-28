import os
import select
import subprocess
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e import real_viewer


class RealViewerTests(unittest.TestCase):
    def setUp(self):
        read_fd, write_fd = os.pipe()
        self.read_fd = read_fd
        self.addCleanup(os.close, read_fd)
        writer = os.fdopen(write_fd, "wb", buffering=0)
        self.process = Mock(stdin=writer)
        self.process.poll.return_value = None
        with patch.object(subprocess, "Popen", return_value=self.process):
            self.viewer = real_viewer.RealViewer().__enter__()
        self.addCleanup(self.viewer.close)
        self.q = np.arange(6, dtype=float) / 10
        self.tcp = np.array([0.2, 0.3, 0.4]), Rotation.from_euler("x", 30, degrees=True)
        self.target = np.array([0.7, 0, 0]), Rotation.from_euler("y", 45, degrees=True)

    def send(self, dry_run, target, width=None):
        self.viewer.update(q=self.q, measured_tcp=self.tcp, dry_run=dry_run, target=target,
                           gripper_width_mm=width)

    def test_admittance_replays_tool_force_with_the_selected_gains(self):
        from vai_robotics.ur5e.admittance import AdmittanceSettings
        from vai_robotics.ur5e.payload import ToolPayload
        from vai_robotics.ur5e.sim_teleop import SimBackend

        sim = self.enterContext(SimBackend(headless=True))
        q, pose = sim.joints(), sim.pose()
        settings = AdmittanceSettings(mass=10.).as_dict()
        phases, dry_speeds = [], []

        def batches(fd):
            for tick in range(16):
                force = (5., 0., 0.) if tick else (0.,) * 3
                self.viewer.update(q=q, measured_tcp=pose, dry_run=False, target=None, comparison_target=pose,
                                   feedback_timestamp=3 + tick * .02, actual_tcp_speed=(0.,) * 6,
                                   payload=ToolPayload(1., (0., 0., .05)), admittance_settings=settings,
                                   replay_force=force)
                raw = os.read(fd, real_viewer._FRAME.size)
                yield [real_viewer._Snapshot.decode(real_viewer._FRAME.unpack(raw))]

        def report(grip, stamp, result):
            phases.append(result["phase"])
            if result["phase"] == "live":
                dry_speeds.append(result["dry_mm_s"])

        with patch.object(real_viewer, "_frame_batches", batches):
            real_viewer._display(sim, self.read_fd, lambda: None, report)
        self.assertEqual(phases[0], "waiting")
        self.assertEqual(phases[-1], "live")
        self.assertGreater(max(dry_speeds), 5)
        self.assertEqual(sim.get_impedance_gains("admittance"), settings)

    def test_rg2_mount_setting_reaches_frames_in_both_modes_and_resets(self):
        expected = (-3.5, 7.5, 24., 90., -30., 45.)
        self.assertLessEqual(real_viewer._FRAME.size, 512)
        self.viewer.set_rg2_mount(expected)
        for dry_run in (True, False):
            with self.subTest(dry_run=dry_run):
                self.viewer._next_frame = 0.
                self.send(dry_run, None)
                frame = next(real_viewer._snapshots(self.read_fd))
                self.assertEqual(frame.rg2_mount, expected)
                view = Mock()
                with patch.object(real_viewer, "_frame_batches", return_value=[[frame]]):
                    real_viewer._display(view, self.read_fd, lambda: None)
                view.set_rg2_mount.assert_called_once_with(expected)
                np.testing.assert_array_equal(frame.q, self.q)
        self.viewer.set_rg2_mount(real_viewer.DEFAULT_VISUAL_MOUNT)
        self.viewer._next_frame = 0.
        self.send(True, None)
        self.assertEqual(next(real_viewer._snapshots(self.read_fd)).rg2_mount, (0.,) * 6)

    def test_draws_latest_measured_joints_and_tcp_in_real_and_reseeds_skipped_grips(self):
        # Run the production consumer against a real pipe. Simulate a renderer that
        # falls behind over multiple mode/clutch changes before servicing its window.
        observed = []
        view = Mock()
        view.is_running.side_effect = lambda: len(observed) < 3

        def draw(**frame):
            observed.append(frame)
            if len(observed) == 1:
                self.send(True, None)
                self.send(True, self.target)
            if len(observed) == 2:
                self.send(False, self.target, 50.6)

        view.tick.side_effect = draw
        now = time.monotonic()
        with patch.object(real_viewer.time, "monotonic", side_effect=lambda: next(times)):
            times = (now + i * 0.021 for i in range(100))
            self.send(True, self.target)
            real_viewer._display(view, self.read_fd, lambda: None)
        first, regrip, live = observed
        for frame in (first, regrip):
            self.assertTrue(frame["dry_run"])
            self.assertTrue(frame["reset_preview"])
            np.testing.assert_array_equal(frame["target"][0], self.target[0])
            np.testing.assert_allclose(frame["target"][1].as_matrix(), self.target[1].as_matrix())
        self.assertFalse(live["dry_run"])
        self.assertAlmostEqual(live["gripper_width_mm"], 50.6)
        self.assertIsNone(first["gripper_width_mm"])
        self.assertIsNone(live["target"])
        np.testing.assert_array_equal(live["measured_q"], self.q)
        np.testing.assert_array_equal(live["measured_tcp"][0], self.tcp[0])
        np.testing.assert_allclose(live["measured_tcp"][1].as_matrix(), self.tcp[1].as_matrix())

    def test_full_pipe_drops_frame_and_renderer_exits_on_parent_eof(self):
        fd = self.process.stdin.fileno()
        self.assertFalse(os.get_blocking(fd))
        with self.assertRaises(BlockingIOError):
            while True:
                os.write(fd, b"\x00" * real_viewer._FRAME.size)
        self.send(False, None)
        self.viewer.close()
        self.assertFalse(list(real_viewer._snapshots(self.read_fd)))
        self.assertFalse(self.viewer.is_running())

    def test_joint_preview_crosses_pipe_without_changing_measured_q(self):
        preview = self.q + 0.2
        self.viewer.update(q=self.q, measured_tcp=self.tcp, dry_run=True, target=None, joint_target=preview)
        view = Mock()
        view.is_running.side_effect = [True, False]
        real_viewer._display(view, self.read_fd, lambda: None)
        frame = view.tick.call_args.kwargs
        self.assertIsNone(frame["target"])
        np.testing.assert_array_equal(frame["joint_target"], preview)
        np.testing.assert_array_equal(frame["measured_q"], self.q)

    def test_impedance_frames_keep_gains_and_elapsed_time_after_drops(self):
        view = Mock()
        frames = []
        view.is_running.side_effect = lambda: len(frames) < 6
        gains = {"stiffness": [360.] * 3 + [8.] * 3, "damping": [30.] * 3 + [1.5] * 3}
        joint_gains = {"stiffness": [20.] * 6, "damping": [3.] * 6}
        with patch.object(real_viewer.time, "monotonic", return_value=10.) as clock:
            def send(at, *, dry=True, joint=False, delta=True):
                clock.return_value = at
                self.viewer.update(q=self.q, measured_tcp=self.tcp, dry_run=dry,
                                   target=None if joint else self.target, joint_target=self.q if joint else None,
                                   preview_delta=delta, preview_gains=joint_gains if joint else gains)

            def draw(**frame):
                frames.append(frame)
                if len(frames) == 1:
                    send(10.03)  # Skipped by the renderer, as happens when rendering is slow.
                    send(10.08, delta=False)
                elif len(frames) == 2:
                    send(11.)
                elif len(frames) == 3:
                    send(11.05, joint=True)
                elif len(frames) == 4:
                    send(11.1, joint=True, dry=False)
                elif len(frames) == 5:
                    joint_gains["damping"][2] = 4.5
                    send(11.15, joint=True)

            view.tick.side_effect = draw
            send(10.)
            real_viewer._display(view, self.read_fd, lambda: None)

        first, coalesced, after_pause, joint, live, reapplied = frames
        self.assertTrue(first["preview_impedance"] and first["preview_delta"])
        self.assertFalse(coalesced["preview_delta"] or coalesced["reset_preview"])
        self.assertAlmostEqual(coalesced["preview_dt"], 0.08)
        self.assertAlmostEqual(after_pause["preview_dt"], 1 / real_viewer._HZ)
        self.assertTrue(joint["reset_preview"] and reapplied["reset_preview"])
        self.assertAlmostEqual(joint["preview_dt"], 1 / real_viewer._HZ)
        np.testing.assert_array_equal(joint["joint_target"], self.q)
        self.assertFalse(live["preview_impedance"] or live["preview_delta"])
        gains_applied = [call.args for call in view.set_impedance_gains.call_args_list]
        self.assertEqual([space for space, _ in gains_applied], ["eef", "joint", "joint"])
        np.testing.assert_array_equal(gains_applied[0][1]["stiffness"], gains["stiffness"])
        self.assertEqual(gains_applied[1][1]["damping"][2], 3.)
        self.assertEqual(gains_applied[2][1]["damping"][2], 4.5)

    def test_updates_are_rate_limited(self):
        with patch.object(real_viewer.time, "monotonic", return_value=10.0):
            for _ in range(4):
                self.send(False, None)
        self.assertEqual(len(os.read(self.read_fd, real_viewer._FRAME.size * 4)), real_viewer._FRAME.size)
        self.assertFalse(select.select([self.read_fd], [], [], 0)[0])
