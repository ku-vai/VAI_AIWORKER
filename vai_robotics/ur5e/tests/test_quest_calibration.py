import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e import teleop
from vai_robotics.ur5e.inputs.quest import QuestInput
from vai_robotics.ur5e.quest_calibration import PROJECT_DIR, read_profile
from vai_robotics.ur5e.teleop_panel import _PanelWindow
from vai_robotics.ur5e.teleop_session import TeleopSession, _PanelRequests
from vai_robotics.ur5e.teleop_types import InputSample


PROFILE = PROJECT_DIR / "calibration/diagnostics/v1.json"


class QuestCalibrationTest(unittest.TestCase):
    def test_capture_result_reaches_mapper_before_real_devices_open(self):
        backend = self.enterContext(patch.object(teleop, "_make_backend"))
        self.enterContext(patch.object(QuestInput, "__enter__"))
        self.enterContext(patch.object(QuestInput, "__exit__"))
        run = self.enterContext(patch.object(teleop, "run_teleop"))
        capture = self.enterContext(patch("vai_robotics.ur5e.quest_calibration.capture_profile"))
        self.enterContext(patch.dict(os.environ, DISPLAY=":99"))

        def finish(host, port):
            backend.assert_not_called()
            self.assertEqual((host, port), ("localhost", 9443))
            return PROFILE

        capture.side_effect = finish
        args = ["--backend", "real", "--input", "quest", "--robot-ip", "test",
                "--quest-host", "localhost", "--quest-port", "9443", "--no-panel", "--calibrate-quest"]
        teleop.main(args)
        device = run.call_args.args[0]
        self.assertTrue(run.call_args.kwargs["dry_run"])
        self.assertEqual(device.mapper.intent_profile_id, read_profile(PROFILE, real=True)["profile_id"])
        backend.reset_mock()
        capture.side_effect = ValueError("incomplete_capture")
        with self.assertRaisesRegex(ValueError, "incomplete_capture"):
            teleop.main(args)
        backend.assert_not_called()

    def test_picker_validates_paths_and_displays_only_acknowledged_selection(self):
        self.enterContext(patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        root = Path(self.enterContext(TemporaryDirectory()))
        folder = root / "calibration/profiles"
        folder.mkdir(parents=True)
        selected = folder / "operator.json"
        selected.write_bytes(PROFILE.read_bytes())
        self.enterContext(patch("vai_robotics.ur5e.panel.quest_profile.PROJECT_DIR", root))
        window = _PanelWindow(simulation=False, dry_run=True, device_name="Quest", open_width_mm=75,
                              quest_reverse_xy=True)
        self.addCleanup(window.close)
        picker = window.profile_picker
        window.refresh(dry_run=True, clutch="", measured=None, target=None, can_change_profile=True)
        picker.select(picker.combo.findData(str(selected)))
        request = window.take_operator_events()["quest_profile"]
        self.assertEqual(request, read_profile(selected, real=True))
        self.assertFalse(picker.combo.isEnabled())
        window.quest_profile_result(message="")
        self.assertIn(request["profile_id"], picker.status.text())
        picker.select(picker.combo.findData(None))
        window.take_operator_events()
        window.quest_profile_result(message="녹화 중")
        self.assertEqual(picker.combo.currentData(), str(selected))
        invalid = folder / "incomplete.json"
        invalid.write_text(json.dumps({"type": "quest_intent_profile", "version": 2, "origin": "quest"}))
        picker.reload.click()
        picker.select(picker.combo.findData(str(invalid)))
        self.assertNotIn("quest_profile", window.take_operator_events())
        self.assertIn("profile_fit_incomplete", picker.status.toolTip())
        self.assertEqual(picker.combo.currentData(), str(selected))

    def test_session_changes_only_between_gestures_recordings_and_returns(self):
        panel = Mock(is_open=True, scale=1., open_width_mm=75., quest_reverse_xy=True)
        for method in ("poll", "take_command_mode", "take_control_law", "take_impedance_gains",
                       "take_target", "take_tcp_hold"):
            getattr(panel, method).return_value = None
        backend = Mock()
        backend.pose.return_value = np.zeros(3), Rotation.identity()
        backend.joints.return_value = np.zeros(6)
        device = QuestInput("localhost")
        device.read = Mock(return_value=None)
        session = TeleopSession(device, backend, simulation=False, dry_run=True, panel=panel, gripper=None,
                                gripper_force_n=40, command_mode="eef-delta", control_law="position",
                                monotonic=lambda: 1.)
        profile = read_profile(PROFILE, real=True)
        panel.take_quest_profile.return_value = profile
        session.step(None, 1.)
        self.assertEqual(device.mapper.intent_profile_id, profile["profile_id"])
        panel.quest_profile_result.assert_called_with("")
        self.assertGreater(device._release_after, 0)
        backend.command.assert_not_called()
        panel.take_quest_profile.return_value = read_profile(None, real=True)
        session.controller.dry_run = False
        # A live session requires a tracked release. Recording and return phases also lock the selection.
        for sample, state, phase in ((None, "idle", "idle"), (InputSample.stationary(enabled=True), "idle", "idle"),
                                     (InputSample.stationary(), "recording", "idle"),
                                     (InputSample.stationary(), "idle", "returning")):
            device.read.return_value = sample
            session.record_state = state
            session.home = Mock(phase=phase)
            session._apply_profile(_PanelRequests(), None, device.read())
            self.assertTrue(panel.quest_profile_result.call_args.args[0])
            self.assertEqual(device.mapper.intent_profile_id, profile["profile_id"])
        session.home = None
        session.step(None, 1.02)
        panel.quest_profile_result.assert_called_with("")
        self.assertIsNone(device.mapper.intent_profile_id)
