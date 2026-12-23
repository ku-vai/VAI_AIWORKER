"""Offline SG2 surface regressions. Never create a hardware connection."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from ..research.catalog import ARM_PRESETS
from ..robots.sg2 import execution, inspection, manual
from ..robots.sg2.robot import ARMS, GRIPS, SG2, wrist_bounds_mm
from ..robots.sg2.shutdown.route import FoldRoute
from ..robots.sg2.surface import SurfaceCheck, TableHeight
from ..runtime.experiments import Experiments

IP = "192.0.2.1"
TABLE = {
    "robot_ip": IP,
    "frame": "sg2_control",
    "base_z_mm": 10,
    "top_mm": 929.56,
    "clearance_mm": 10,
}
# Rounded left-arm readings for two different contact geometries. The remaining
# joints use a neutral fixture to isolate the link being checked.
FINGERS = [-0.144961, 0.095394, -0.079312, -1.324425, 0.061815, 0.444531, 0.004365]
HOUSING = [0.090637, 0.102621, -0.070647, -1.127368, 0.061719, -0.537469, 0.041454]


class SurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch(
            "ri_motion_v5_package.mujoco_sim.parser.get_monitor_size", return_value=(1920, 1080)
        ):
            cls.robot = SG2()
        cls.robot.render = Mock(return_value=b"sim")
        cls.addClassCleanup(cls.robot.close)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "sg2-table.json"
        self.file.write_text(json.dumps(TABLE))
        self.table = TableHeight.read(self.file, IP)
        self.surface = SurfaceCheck(self.robot.env.model, self.table)
        self.robot.surface = None
        self.addCleanup(setattr, self.robot, "surface", None)
        publisher = self.enterContext(patch("package.robot_client.SG2RobotCommandPublisher"))
        self.addCleanup(publisher.assert_not_called)

    def pose(self, arm, hand="left"):
        q = self.robot.home.copy()
        q[ARMS[hand]] = arm if hand == "left" else np.array(arm) * [1, -1, -1, 1, -1, 1, -1]
        q[GRIPS[hand]] = 0.044485 if arm is FINGERS else 0.047553
        return q

    def test_extra_limit_checks_both_sides_fingers_and_housing(self):
        original = wrist_bounds_mm()
        for hand in ("left", "right"):
            for arm, part in ((FINGERS, "gripper_"), (HOUSING, f"arm_{hand[0]}_link7")):
                with self.subTest(hand=hand, part=part):
                    q = self.pose(arm, hand)
                    self.robot.surface = None
                    self.robot.check_safety_box(q)
                    self.robot.surface = self.surface
                    with self.assertRaisesRegex(ValueError, part + ".*939.56"):
                        self.robot.check_safety_box(q)
        self.assertEqual(wrist_bounds_mm(), original)
        self.robot.check_safety_box(self.robot.home)
        self.assertEqual(self.table.limit_mm, 939.56)
        self.assertGreater(self.surface.fk.describe(self.pose(HOUSING))["left"]["low_mm"][2], 950)

    def test_finger_dips_below_limit_between_two_clear_endpoints(self):
        self.robot.surface = self.surface
        start = self.pose(FINGERS)
        start[ARMS["left"][0]] -= 0.0505
        start[GRIPS["left"]] = 0.7
        end = start.copy()
        end[GRIPS["left"]] = 1.1
        # Only the opening changes. Neither the wrist nor its Safety Box moves.
        self.robot.check_safety_box(start)
        self.robot.check_safety_box(end)
        with self.assertRaisesRegex(ValueError, "gripper_l_l2"):
            self.robot.check(start, end)

    def test_bringup_and_policy_share_the_fingertip_limit(self):
        # Right fingertip at 939.52 mm after the policy stopped.
        q = np.array(
            [
                0,
                0.6887574,
                0.0061359,
                0.6005655,
                0.0147166,
                -0.1180446,
                -2.6516656,
                0.4457892,
                1.4370164,
                0.546301,
                0.0474695,
                -0.2436273,
                -0.0395,
                -1.9814118,
                -0.4966862,
                1.3227229,
                -0.257471,
                0.6028544,
                1.0998642,
            ]
        )
        self.robot.surface = self.surface
        with self.assertRaisesRegex(ValueError, "gripper_r_l2.*939.52.*939.56"):
            self.robot.check_safety_box(q)
        self.file.write_text(json.dumps(TABLE | {"fingertip_clearance_mm": 0}))
        self.robot.surface = SurfaceCheck(self.robot.env.model, TableHeight.read(self.file, IP))
        self.robot.check_safety_box(q)
        feedback = {"q": q, "state": {"source_stamp_ns": 1}, "owner_session_id": None}
        preview = inspection.bringup_preview(self.robot, feedback)
        self.assertEqual(preview["route"], "bringup")
        self.assertFalse(preview["fold"]["error"], preview["fold"]["error"])
        for hand in ("left", "right"):
            with self.assertRaisesRegex(ValueError, "gripper_.*929.56"):
                self.robot.check_safety_box(self.pose(FINGERS, hand))
            with self.assertRaisesRegex(ValueError, "link7.*939.56"):
                self.robot.check_safety_box(self.pose(HOUSING, hand))

    def test_reject_before_bringup_or_transmission_and_never_block_stop(self):
        self.robot.surface = self.surface
        q = self.pose(FINGERS)
        device = execution.RealRobot(self.robot, IP, "head", Mock())
        with (
            patch.object(device, "observe", return_value=(q, b"")),
            patch.object(device, "_execute") as execute,
        ):
            with self.assertRaisesRegex(ValueError, "작업대"):
                device.bringup(Mock(), Mock())
            execute.assert_not_called()
        client = execution.SafetyBoxClient(self.robot, receiver=Mock())
        with patch.object(execution.robot_client.SG2JointCommandClient, "_send") as send:
            with self.assertRaisesRegex(ValueError, "실측"):
                client._send("arm", self.robot.home, {"q": q}, 0)
            with self.assertRaisesRegex(ValueError, "전송 명령"):
                client._send("command", q, {"q": self.robot.home}, 0)
            send.assert_not_called()
            client._send("stop", q, {"q": q}, 0)
            send.assert_called_once()

    def test_every_real_policy_in_the_same_session_refuses_contact_before_planning(self):
        planner = Mock()
        lab = Experiments(
            self.root, {"offline": planner}, robot_ip=IP, robot_factory=lambda: self.robot
        )
        self.addCleanup(lab.close)
        session = lab.new_session("real", inputs=["image", "joints"])
        q = self.pose(HOUSING)
        with (
            patch("vai_robotics.agentic.runtime.experiments.RealRobot") as hardware,
            patch("vai_robotics.agentic.runtime.experiments.Recording") as recording,
        ):
            device = hardware.return_value
            device.observe.return_value = (q, b"test")
            device.q = q
            recording.return_value.freeze.return_value = {"motion_s": 0}
            recording.return_value.elapsed.return_value = 0
            for policy in ("manual", *ARM_PRESETS):
                with self.subTest(policy=policy):
                    group = lab.start(
                        session, "offline", ["offline"], preset=policy, operator_token="test"
                    )
                    lab.control(group, "pulse", "test")
                    lab.future.result(timeout=5)
                    result = lab.gallery()[0]
                    self.assertEqual(result["group"], group)
                    self.assertEqual(result["session"], session)
                    self.assertEqual(result["sg2_table"], self.table.describe())
                    self.assertEqual(result["status"], "failed")
                    self.assertIn("arm_l_link7", result["error"])
                    device.execute.assert_not_called()
                    planner.assert_not_called()

    def test_real_only_and_original_fold_checks(self):
        lab = Experiments(self.root, {}, robot_ip=IP, robot_factory=lambda: self.robot)
        self.addCleanup(lab.close)
        pose = self.pose(FINGERS)
        for preset in ("amp1", "direct", "agentic"):
            lab.new_session("real", preset=preset)
            self.assertEqual(lab.snapshot()["sg2_table"], self.table.describe())
            with self.assertRaisesRegex(ValueError, "작업대"):
                self.robot.check(pose, pose)
        self.assertEqual(
            len(FoldRoute(self.robot, manual.bringup_target(self.robot.home), Mock()).segments), 4
        )
        with self.assertRaisesRegex(ValueError, "Safety Box"):
            self.robot.check_safety_box(manual.shutdown_target(self.robot.home))
        lab.new_session("sim")
        self.assertIsNone(lab.snapshot()["sg2_table"])
        self.robot.check_safety_box(pose)

    def test_invalid_settings_never_fall_back_to_unprotected_real(self):
        for change in (
            {"robot_ip": "192.0.2.9"},
            {"frame": "base_link"},
            {"top_mm": 0},
            {"top_mm": float("nan")},
            {"clearance_mm": False},
            {"clearance_mm": 0},
            {"clearance_mm": "10"},
            {"fingertip_clearance_mm": -1},
            {"fingertip_clearance_mm": False},
            {"fingertip_clearance_mm": float("nan")},
        ):
            self.file.write_text(json.dumps(TABLE | change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                TableHeight.read(self.file, IP)
        with self.assertRaisesRegex(ValueError, "좌표"):
            SurfaceCheck(self.robot.env.model, TableHeight(929.56, 10, 0))
        self.file.unlink()
        with self.assertRaises(ValueError):
            Experiments(self.root, {}, robot_ip=IP, sg2_table=self.file)
