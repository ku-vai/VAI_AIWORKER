import time
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.demonstrations import DemonstrationRecording
from vai_robotics.ur5e.impedance import ImpedanceSettings
from vai_robotics.ur5e.inputs.quest import QuestInput
from vai_robotics.ur5e.sim_teleop import SimBackend
from vai_robotics.ur5e.teleop_session import TeleopSession
from vai_robotics.ur5e.teleop_types import InputSample
from vai_robotics.ur5e.window_requests import WindowRequests


class RecordingSessionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.panel = Mock(is_open=True, scale=1.0, open_width_mm=75.0)
        self.panel.take_impedance_gains.return_value = None
        self.panel.take_target.return_value = None
        self.device = Mock(spec=["read"])
        self.released = InputSample.stationary()
        self.held = replace(self.released, enabled=True, buttons_released=False)
        self.elapsed = 0.0

    def open_session(self, backend, *, simulation, dry_run=False, gripper=None, choose="Lift block", **settings):
        recording = DemonstrationRecording(self.root, simulation=simulation, task=choose,
                                          initial_pose_file=self.root / "pose.json", **settings)
        self.addCleanup(recording.close)
        self.session = TeleopSession(
            self.device, backend, simulation=simulation, dry_run=dry_run, gripper=gripper,
            panel=self.panel, gripper_force_n=40, command_mode="joint-delta",
            control_law="position", monotonic=lambda: self.elapsed, recording=recording,
        )

    def tick(self, sample=None, *, record=None, mode=None, law=None, dry_run=None, task=None):
        self.panel.poll.return_value = dry_run
        self.panel.take_record_request.return_value = record
        self.panel.take_task.return_value = task
        self.panel.take_command_mode.return_value = mode
        self.panel.take_control_law.return_value = law
        self.device.read.return_value = self.released if sample is None else sample
        self.elapsed += 0.02
        self.assertTrue(self.session.step(None, self.elapsed))
        return self.panel.refresh.call_args.kwargs["recording"]

    def wait_for(self, state):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            status = self.tick()
            if status["state"] == state:
                return status
            self.assertNotEqual(status["state"], "error", status["message"])
            time.sleep(0.02)
        self.fail(f"Recorder did not reach {state}: {status}")

    def load_dataset(self, root):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.enterContext(patch("datasets.config.HF_DATASETS_CACHE", self.root / "cache"))
        return LeRobotDataset("local/ur5e", root=Path(root), video_backend="pyav")

    @unittest.skipUnless(find_spec("lerobot"), "requires optional LeRobot recorder")
    def test_each_task_has_its_own_dataset_that_later_sessions_continue(self):
        toy, pepper = "Put the toy in the pot.", "Put the pepper in the pot."

        def record():
            self.tick(record="start")
            self.wait_for("recording")
            for _ in range(5):
                self.tick()
            self.tick(record="save")
            self.wait_for("idle")
            for _ in range(500):  # The arm returns to its start pose first.
                status = self.tick()
                if status["can_start"]:
                    return status
            self.fail(status)

        def counts(status):
            return {entry["task"]: entry["episodes"] for entry in status["tasks"]}

        with SimBackend(headless=True) as backend:
            self.open_session(backend, simulation=True, folder_per_task=True, choose="")
            status = self.tick(record="start")
            self.assertEqual((status["state"], status["can_start"], status["tasks"]), ("error", False, []))
            self.assertIn("먼저", status["message"])
            self.assertEqual(counts(self.tick(task=f" {toy} ")), {toy: 0})
            self.assertEqual(counts(record()), {toy: 1})
            self.tick(record="start")
            self.wait_for("recording")
            status = self.tick(task=pepper)
            self.assertEqual(status["task"], toy)
            self.assertTrue(status["task_error"])
            self.tick(record="discard")
            self.wait_for("idle")
            self.tick(task=pepper)
            record()
            self.assertEqual(counts(record()), {toy: 1, pepper: 2})
            status = self.tick(task="put the TOY in the pot")
            self.assertIn(toy, status["task_error"])
            self.assertEqual(status["task"], pepper)
            self.session.recording.close()

            self.open_session(backend, simulation=True, folder_per_task=True, choose=toy)
            self.assertEqual(counts(self.tick()), {toy: 1, pepper: 2})
            status = record()
        self.assertEqual(counts(status), {toy: 2, pepper: 2})
        dataset = self.load_dataset(status["root"])
        self.assertEqual((dataset.meta.total_episodes, list(dataset.meta.tasks.index)), (2, [toy]))

    def test_policy_demonstration_starts_only_at_the_start_pose(self):
        backend = Mock()
        backend.pose.return_value = np.array([0.4, 0.0, 0.3]), Rotation.identity()
        gripper = Mock(open_width_mm=75.0, width_mm=60.0, status="Connected")
        start = [0., -90., 90., -90., -90., 0.]
        with patch("vai_robotics.ur5e.recording.EpisodeRecorder.start", return_value=True) as begin:
            for offset, begins in ((3., False), (1., True)):
                backend.joints.return_value = np.deg2rad(start) + np.deg2rad([0, 0, 0, offset, 0, 0])
                self.open_session(backend, simulation=False, gripper=gripper, initial_joints_deg=start,
                                  required_start_deg=start)
                status = self.tick(record="start")
                self.assertEqual(begin.called, begins)
                self.assertEqual("J4 3.0°" in status["message"], not begins)
                self.assertTrue(status["can_home"])

    def test_hardware_dry_run_rejects_record_and_keeps_writes_disabled(self):
        backend = Mock()
        backend.pose.return_value = np.array([0.4, 0.0, 0.3]), Rotation.identity()
        backend.joints.return_value = np.arange(6) / 10
        gripper = Mock(open_width_mm=75.0, width_mm=60.0, status="Connected")
        self.open_session(backend, simulation=False, dry_run=True, gripper=gripper)
        status = self.tick(record="start")
        self.assertFalse(status["can_start"])
        self.assertIn("REAL RUN", status["message"])
        self.panel.recording_result.assert_called_once()
        self.tick(self.held)
        self.tick(replace(self.held, translation=np.array([0.004, 0, 0]), gripper_chord=True))
        backend.command_joints.assert_not_called()
        backend.set_motion_enabled.assert_not_called()
        self.assertTrue(all(call.args == (None,) for call in gripper.update.call_args_list))
        self.assertFalse(list(self.root.rglob("*.parquet")))

    @unittest.skipUnless(find_spec("lerobot"), "Install the recording dependencies for the LeRobot round trip")
    def test_saved_simulation_replays_measurement_and_dispatched_joint_target(self):
        backend = self.enterContext(SimBackend(headless=True))
        self.open_session(backend, simulation=True)
        self.tick(record="start")
        self.wait_for("recording")
        self.tick(self.held)
        before_joints = backend.joints()
        before_xyz, before_rotation = backend.pose()
        move = replace(self.held, translation=np.array([0.002, 0, 0]),
                       gripper_command=True, gripper_chord=True)
        status = self.tick(move)
        frame_index = status["frames"] - 1
        target = self.session.controller.joint_target.copy()
        self.assertGreater(target[0] - before_joints[0], 1e-4)
        self.assertGreater(np.linalg.norm(before_joints - backend.joints()), 1e-5)
        self.tick(record="save")
        saved = self.wait_for("idle")
        self.assertEqual(saved["episodes"], 1)
        self.assertEqual(Path(saved["root"]), self.root / "sim" / "joint-delta-position")

        dataset = self.load_dataset(saved["root"])
        frame = dataset[frame_index]
        self.assertEqual(frame["task"], "Lift block")
        self.assertEqual(int(frame["episode_index"]), 0)
        self.assertTrue(bool(frame["control.active"]))
        self.assertAlmostEqual(float(frame["control.elapsed_s"]), frame_index * .02, places=5)
        np.testing.assert_allclose(frame["observation.state"][:6], before_joints, atol=1e-6)
        self.assertAlmostEqual(float(frame["observation.state"][-1]), self.panel.open_width_mm)
        np.testing.assert_allclose(frame["observation.eef_pose"][:3], before_xyz, atol=1e-6)
        quaternion = np.asarray(frame["observation.eef_pose"][3:])
        self.assertAlmostEqual(abs(np.dot(quaternion, before_rotation.as_quat(scalar_first=True))), 1.0, places=6)
        np.testing.assert_allclose(frame["action"][:6], target, atol=1e-6)
        self.assertEqual(float(frame["action"][-1]), 0.0)
        self.assertEqual(saved["return_phase"], "waiting")
        for _ in range(100):
            status = self.tick()
            if status["return_phase"] == "idle":
                break
        self.assertIn("복귀 완료", status["return_message"])
        self.assertEqual(len(dataset), saved["frames"])
        np.testing.assert_allclose(backend.joints(), self.session.home.target, atol=np.deg2rad(1))

    def test_panel_capture_persists_measured_pose_and_restores_this_sessions_start(self):
        backend = self.enterContext(SimBackend(headless=True))
        self.open_session(backend, simulation=True, dry_run=True)
        initial = self.tick()
        q = backend.joints()
        q[0] += .12
        backend.sim.data.qpos[:] = q
        fixed = self.tick(record="capture_home")
        self.assertEqual(fixed["pose_source"], "captured")
        np.testing.assert_allclose(fixed["return_joints_deg"], np.rad2deg(q))
        restarted = DemonstrationRecording(self.root, simulation=True, initial_pose_file=self.root / "pose.json")
        self.addCleanup(restarted.close)
        restarted.home.capture_session(np.zeros(6))
        np.testing.assert_allclose(restarted.home.target, q)
        restored = self.tick(record="session_home")
        self.assertEqual(restored["pose_source"], "session")
        np.testing.assert_allclose(restored["return_joints_deg"], initial["return_joints_deg"])
        self.assertFalse((self.root / "pose.json").exists())

    @unittest.skipUnless(find_spec("lerobot"), "Quest recording publishes a local LeRobot episode")
    def test_quest_x_saves_before_moving_to_configured_pose(self):
        backend = self.enterContext(SimBackend(headless=True))
        goal = [-78., -90, 90, -90, -90, 0]
        self.open_session(backend, simulation=True, initial_joints_deg=goal)
        device = self.session.device = QuestInput("localhost")
        device.receiver = Mock()
        x_down = False
        seq = 0

        def latest():
            nonlocal seq
            seq += 1
            now = time.monotonic()
            hand = dict(valid=True, emulated=False, grip=0., trigger=0.,
                        position_m=[0., 0., 0.], quaternion_xyzw=[0., 0., 0., 1.])
            return dict(version=1, session_id="test", origin_id=0, seq=seq, received_at=now,
                        sample_time_ms=now * 1000, visibility="visible", head=hand,
                        hands={"left": hand, "right": hand},
                        buttons={"left": {"x": x_down, "y": False}, "right": {"a": False}})

        device.receiver.latest.side_effect = latest
        self.assertEqual(self.tick()["pose_source"], "configured")
        x_down = True
        self.tick()
        x_down = False
        self.wait_for("recording")
        self.tick()
        x_down = True
        saving = self.tick()
        x_down = False
        saved = self.wait_for("idle")
        self.assertEqual(saved["return_phase"], "waiting")
        self.assertGreater(abs(np.rad2deg(backend.joints()[0]) - goal[0]), 10.)
        for _ in range(160):
            status = self.tick()
            if status["return_phase"] == "idle":
                break
        self.assertIn("복귀 완료", status["return_message"])
        np.testing.assert_allclose(np.rad2deg(backend.joints()), goal, atol=1.)
        dataset = self.load_dataset(saved["root"])
        self.assertEqual(len(dataset), saving["frames"])
        np.testing.assert_allclose(np.rad2deg(dataset[-1]["observation.state"][0]), -90., atol=.2)

    def test_dry_return_and_cancel_use_only_preview_even_with_a_connected_robot(self):
        backend = Mock()
        backend.pose.return_value = np.array([0.4, 0.0, 0.3]), Rotation.identity()
        backend.joints.return_value = np.deg2rad([-90., -90, 90, -90, -90, 0])
        self.open_session(backend, simulation=False, dry_run=True,
                          initial_joints_deg=[-82, -90, 90, -90, -90, 0])
        self.assertEqual(self.tick(record="home")["return_phase"], "checking")
        for _ in range(20):
            self.tick()
        self.assertIsNotNone(self.session.home.preview_q)
        self.assertFalse(self.session.controller.active)
        status = self.tick(record="cancel_home")
        self.assertEqual(status["return_phase"], "idle")
        self.assertIsNone(self.session.home.preview_q)
        backend.check_return_waypoint.assert_not_called()
        backend.command_joints.assert_not_called()
        backend.set_motion_enabled.assert_not_called()

    def test_real_return_opens_the_gripper_before_the_arm_moves(self):
        start = np.deg2rad([-90., -90, 90, -90, -90, 0])
        for opens, grip in ((True, False), (False, False), (True, True)):
            with self.subTest(opens=opens, grip=grip):
                backend = Mock()
                backend.pose.return_value = np.array([0.4, 0.0, 0.3]), Rotation.identity()
                backend.joints.return_value = start
                gripper = Mock(open_width_mm=75., width_mm=20., status="RG2")
                gripper.recording_widths.return_value = 20., 0.
                self.open_session(backend, simulation=False, gripper=gripper, initial_joints_deg=[-82, -90, 90, -90, -90, 0])
                self.tick()
                gripper.drive.assert_not_called()
                self.assertEqual(self.tick(record="home")["return_phase"], "opening")
                for _ in range(50):
                    self.assertEqual(self.tick()["return_phase"], "opening")
                backend.command_joints.assert_not_called()
                gripper.drive.assert_called_with(False)
                if grip:  # The operator takes over again.
                    self.assertEqual(self.tick(self.held)["return_phase"], "idle")
                    gripper.drive.reset_mock()
                    self.tick()
                    gripper.drive.assert_not_called()
                    continue
                gripper.width_mm = 74. if opens else 20.  # A gripper that cannot open does not hold up the arm for long.
                for _ in range(20 if opens else 80):
                    status = self.tick()
                self.assertEqual(status["return_phase"], "returning")
                backend.command_joints.assert_called()

    def test_another_window_can_ask_for_the_return_only_in_real_run(self):
        backend = Mock()
        backend.pose.return_value = np.array([0.4, 0.0, 0.3]), Rotation.identity()
        backend.joints.return_value = np.deg2rad([-90., -90, 90, -90, -90, 0])
        for dry_run in (True, False):
            with self.subTest(dry_run=dry_run):
                backend.command_joints.reset_mock()
                gripper = Mock(open_width_mm=75., width_mm=75., status="RG2")
                gripper.recording_widths.return_value = 75., 75.
                self.open_session(backend, simulation=False, dry_run=dry_run, gripper=gripper,
                                  initial_joints_deg=[-82, -90, 90, -90, -90, 0])
                self.session._return_requests = requests = WindowRequests.for_return(self.root)
                self.tick()
                self.assertEqual((requests.state()["dry_run"], requests.state()["phase"]), (dry_run, "idle"))
                requests.ask("home")
                with patch("vai_robotics.ur5e.window_requests.time.monotonic", return_value=time.monotonic() + 5):
                    self.assertEqual(self.tick()["return_phase"], "idle")  # An old click is forgotten.
                requests.ask("home")
                for _ in range(20):
                    self.tick()
                self.assertEqual(requests.state()["phase"], "returning")
                self.assertEqual(backend.command_joints.called, not dry_run)
                requests.ask("cancel_home")
                self.assertEqual(self.tick()["return_phase"], "idle")
                self.assertEqual(requests.state()["phase"], "idle")

    def test_return_asked_without_a_quest_waits_for_nothing(self):
        backend = self.enterContext(SimBackend(headless=True))
        self.open_session(backend, simulation=True, initial_joints_deg=[-82, -90, 90, -90, -90, 0])
        device = self.session.device = QuestInput("localhost")
        device.receiver = Mock()
        device.receiver.latest.return_value = None
        self.tick()
        self.tick(record="home")
        for _ in range(20):
            status = self.tick()
        self.assertEqual(status["return_phase"], "returning", status["return_message"])

    def test_grip_or_tracking_loss_cancels_an_active_return(self):
        backend = self.enterContext(SimBackend(headless=True))
        self.open_session(backend, simulation=True, initial_joints_deg=[-65, -90, 90, -90, -90, 0])
        for reason in ("grip", "tracking"):
            self.assertEqual(self.tick(record="home")["return_phase"], "checking")
            for _ in range(20):
                status = self.tick()
            self.assertEqual(status["return_phase"], "returning")
            if reason == "tracking":
                self.device.read.side_effect = lambda: None
            status = self.tick(self.held)
            self.device.read.side_effect = None
            self.assertEqual(status["return_phase"], "idle")
            self.assertFalse(backend.active)
            self.tick()

    @unittest.skipUnless(find_spec("lerobot"), "Initial pose auto-return follows a committed LeRobot episode")
    def test_duration_save_waits_for_publish_and_cancel_prevents_late_return(self):
        from threading import Event
        from vai_robotics.ur5e import recording

        backend = self.enterContext(SimBackend(headless=True))
        self.open_session(backend, simulation=True, max_seconds=.04)
        publish = recording._publish
        entered, proceed = Event(), Event()

        def slow_publish(*args):
            entered.set()
            if not proceed.wait(8):
                raise RuntimeError("timed out waiting to publish")
            publish(*args)

        self.enterContext(patch.object(recording, "_publish", side_effect=slow_publish))
        self.addCleanup(proceed.set)
        self.tick(record="start")
        self.wait_for("recording")
        saving = self.wait_for("saving")
        self.assertTrue(entered.wait(3))
        self.assertEqual(saving["return_phase"], "saving")
        self.assertEqual(self.tick(record="cancel_home")["return_phase"], "idle")
        proceed.set()
        saved = self.wait_for("idle")
        self.assertEqual(saved["episodes"], 1)
        self.assertEqual(saved["return_phase"], "idle")
        self.assertTrue(self.tick()["can_start"])

    @unittest.skipUnless(find_spec("lerobot"), "Exercise the recording writer up to publication")
    def test_failed_save_never_dispatches_a_return(self):
        backend = self.enterContext(SimBackend(headless=True))
        self.open_session(backend, simulation=True, initial_joints_deg=[-78, -90, 90, -90, -90, 0])
        self.enterContext(patch("vai_robotics.ur5e.recording._publish", side_effect=OSError("disk full")))
        self.tick(record="start")
        self.wait_for("recording")
        self.tick()
        self.tick(record="save")
        failed = self.wait_for("error")
        self.assertIn("disk full", failed["message"])
        self.assertEqual(failed["return_phase"], "idle")
        with patch.object(backend, "command_joints", wraps=backend.command_joints) as send:
            for _ in range(20):
                self.tick()
            send.assert_not_called()

    @unittest.skipUnless(find_spec("lerobot"), "Install the recording dependencies for the LeRobot round trip")
    def test_real_tcp_impedance_records_feedback_and_equilibrium_until_return_to_preview(self):
        backend = Mock()
        xyz = np.array([0.38, -0.15, 0.32])
        orientation = Rotation.from_rotvec([0.1, -0.35, 0.42])
        joints = np.linspace(-1, 1, 6)
        backend.pose.return_value = xyz, orientation
        backend.joints.return_value = joints
        backend.get_impedance_gains.side_effect = ImpedanceSettings().snapshot
        self.open_session(backend, simulation=False)
        self.tick(mode="eef-absolute")
        self.tick(law="impedance")
        self.tick(record="start")
        self.wait_for("recording")
        self.tick(self.held)
        advanced_joints = joints + 0.002
        backend.command_cartesian_impedance.side_effect = lambda *args: setattr(
            backend.joints, "return_value", advanced_joints
        )
        self.panel.take_target.return_value = np.r_[xyz + [0, 0.01, 0], orientation.as_rotvec()].tolist()
        status = self.tick(self.held)
        self.panel.take_target.return_value = None
        goal_xyz, goal_orientation = backend.command_cartesian_impedance.call_args.args
        self.assertGreater(goal_xyz[1], xyz[1])
        self.tick(dry_run=True)
        self.wait_for("idle")
        saved_root = self.root / "real" / "eef-absolute-impedance"
        self.assertEqual(Path(status["root"]), saved_root)
        dataset = self.load_dataset(saved_root)
        self.assertEqual(len(dataset), status["frames"])
        frame = dataset[status["frames"] - 1]
        np.testing.assert_allclose(frame["observation.state"], joints, atol=1e-6)
        np.testing.assert_allclose(frame["observation.eef_pose"][:3], xyz, atol=1e-6)
        np.testing.assert_allclose(frame["action"][:3], goal_xyz, atol=1e-6)
        self.assertEqual(len(frame["action"]), 7)
        target_quat = np.asarray(frame["action"][3:])
        self.assertAlmostEqual(abs(np.dot(target_quat, goal_orientation.as_quat(scalar_first=True))), 1.0, places=6)
        gains = backend.get_impedance_gains("eef")
        for key in ("stiffness", "damping"):
            np.testing.assert_allclose(frame[f"control.{key}"], gains[key])

    @unittest.skipUnless(find_spec("lerobot"), "Install the recording dependencies for the LeRobot round trip")
    def test_camera_failure_discards_only_the_current_take_and_allows_retry(self):
        backend = self.enterContext(SimBackend(headless=True))
        self.open_session(backend, simulation=True)
        cameras = self.session.recording.cameras = Mock()
        cameras.snapshot.return_value = {"wrist": np.zeros((32, 32, 3), dtype=np.uint8)}
        self.tick(record="start")
        self.wait_for("recording")
        self.tick(self.held)
        cameras.snapshot.side_effect = RuntimeError("Camera wrist: stale frame")
        failed = self.tick(self.held)
        self.assertEqual(failed["state"], "error")
        self.assertIn("stale frame", failed["message"])
        self.assertEqual(failed["return_phase"], "idle")
        self.assertTrue(self.session.controller.active)
        root = Path(failed["root"])
        self.assertFalse(root.exists())
        deadline = time.monotonic() + 5
        while not self.tick()["can_start"]:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        cameras.snapshot.side_effect = None
        self.tick(record="start")
        self.wait_for("recording")
        self.tick(self.held)
        self.tick(record="save")
        self.wait_for("idle")
        dataset = self.load_dataset(root)
        self.assertEqual(dataset.meta.total_episodes, 1)
        self.assertEqual(tuple(dataset[0]["observation.images.wrist"].shape), (3, 32, 32))

    @unittest.skipUnless(find_spec("lerobot"), "Install the recording dependencies for the LeRobot round trip")
    def test_accepted_mode_change_finishes_episode_without_crossing_boundary(self):
        self.open_session(self.enterContext(SimBackend(headless=True)), simulation=True)
        self.tick(record="start")
        self.wait_for("recording")
        self.tick(self.held)
        refused = self.tick(self.held, mode="eef-delta")
        self.assertEqual(refused["state"], "recording")
        self.assertEqual(self.session.controller.command_mode, "joint-delta")
        before = self.tick()
        self.assertGreater(before["frames"], 0)
        self.tick(mode="eef-delta")
        self.assertEqual(self.session.controller.command_mode, "eef-delta")
        self.session.recording.close()  # Wait for the previous mode's pending save.
        dataset = self.load_dataset(before["root"])
        self.assertEqual(len(dataset), before["frames"])
        self.assertEqual(dataset.meta.total_episodes, 1)
        self.assertEqual(len(dataset[0]["action"]), 7)
