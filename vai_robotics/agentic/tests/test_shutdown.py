"""Read-only model checks and negative tests for the operator-only shutdown path."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from ..robots.sg2 import execution, inspection, manual
from ..robots.sg2.robot import SG2
from ..robots.sg2.shutdown.clearance import Clearance, table_clearance
from ..robots.sg2.shutdown.route import FoldRoute, _check_wrist


class Shutdown(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("ri_motion_v5_package.mujoco_sim.parser.get_monitor_size", return_value=(1920, 1080)):
            cls.robot = SG2()
        cls.addClassCleanup(cls.robot.close)
        cls.q = manual.bringup_target(cls.robot.home)
        cls.steps = [q for _, q in manual.shutdown_checkpoints(cls.q)]

    def route(self):
        return FoldRoute(self.robot, self.q, lambda: None)

    def test_reference_matches_both_worker_shutdown_yaml_arms(self):
        for i, (a, b, c, d, e, f, g) in enumerate(
            [
                (0.3, 0, 0, -1.8, 0, 0, 0),
                (0.3, 0, 1.5, -1.8, 0, 0, 0),
                (0.3, 0, 1.5, -0.45, 0.2, 0, 0),
                (0.2, 0, 0, 0, 0, 0.2, 0),
            ]
        ):
            np.testing.assert_array_equal(
                self.steps[i][3:], [a, b, c, d, e, f, g, a, b, -c, d, e, f, g, 0, 0]
            )
        self.assertFalse(FoldRoute(self.robot, self.steps[-1], lambda: None).segments)

    def test_preview_does_not_mutate_the_robot_or_accept_owner_as_clearance(self):
        before = self.robot.env.data.qpos.copy()
        result = inspection.shutdown_preview(
            self.robot,
            {"q": self.q.copy(), "state": {"source_stamp_ns": 123}, "owner_session_id": "other"},
        )
        self.assertTrue(result["controlled"])
        self.assertNotIn("other", str(result))
        self.assertFalse(result["fold"]["error"])
        self.assertEqual(len(result["fold"]["segments"]), 4)
        self.assertGreater(result["steps"][1]["left"]["wrist_mm"][1], 687)
        self.assertAlmostEqual(result["steps"][3]["left"]["wrist_mm"][2], 744.4, delta=0.1)
        np.testing.assert_array_equal(before, self.robot.env.data.qpos)

    def test_safety_exceptions_only_in_the_original_segments(self):
        for i in [1, 2, 3, 4]:
            with self.assertRaisesRegex(ValueError, "손목 X"):
                _check_wrist(i, "left", [-0.31, 0.25, 1.1])
            with self.assertRaisesRegex(ValueError, "손목 Z"):
                _check_wrist(i, "right", [0.30, -0.25, 0.80])
        for i in [1, 4]:
            with self.assertRaisesRegex(ValueError, "손목 Y"):
                _check_wrist(i, "right", [-0.16, -0.69, 1.1])
        with self.assertRaisesRegex(ValueError, "Reset 1/4"):
            FoldRoute(self.robot, self.steps[1], lambda: None)
        with self.assertRaisesRegex(ValueError, "Reset 1/4"):
            FoldRoute(self.robot, self.steps[2], lambda: None)
        with self.assertRaisesRegex(ValueError, "Reset"):
            execution.SafetyBoxClient(self.robot, fold=Mock(), receiver=Mock())
        with self.assertRaisesRegex(ValueError, "Reset"):
            execution.SafetyBoxClient(self.robot, manual=manual.SHUTDOWN_POSE, receiver=Mock())

    def test_only_folded_bringup_retraces_shutdown_before_returning_in_bounds(self):
        start = self.steps[-1].copy()
        start[5] += 0.003
        feedback = dict(q=start, state={"source_stamp_ns": 1}, owner_session_id=None)
        result = inspection.bringup_preview(self.robot, feedback)
        self.assertEqual(result["route"], "unfold")
        self.assertEqual(len(result["fold"]["segments"]), 4, result["fold"]["error"])
        np.testing.assert_allclose([p["q"] for p in result["steps"]], [*self.steps[-2::-1], self.q])
        with self.assertRaisesRegex(ValueError, "최종 자세"):
            execution.UnfoldRoute(self.robot, self.steps[2], lambda: None)
        with self.assertRaisesRegex(ValueError, "손목 Z"):
            self.robot.check_safety_box(start)

    def test_hand_and_elbow_are_protected_above_and_at_the_side_of_the_desk(self):
        p = np.array([[0.4, -0.5, 0.94], [0.4, 0.5, 0.955], [0.065, 0, 0.7], [0.385, 0.79, 1.3]])
        np.testing.assert_allclose(table_clearance(p, p), [0, 0.005, 0.01, 0], atol=1e-12)
        # Wrist still in the original box. An arm box approaches the table.
        near = self.q.copy()
        near[0] = -0.06
        self.robot.check_safety_box(near)
        device = execution.RealRobot(self.robot, "192.0.2.1", "head", Mock())
        with (
            patch.object(device, "observe", return_value=(near, b"")),
            patch.object(execution, "SafetyBoxClient") as publisher,
        ):
            with self.assertRaisesRegex(ValueError, "책상 보호 구역"):
                device.reset_pose(lambda: None, Mock())
            publisher.assert_not_called()

    def test_reject_overlapping_swept_arms_and_invalid_distance(self):
        guard = Clearance(self.robot)
        low, high, _ = guard.sample(self.q)
        guard.arm_separation(low, high)
        left = guard.arms["left"][0]
        right = guard.arms["right"][0]
        low[left], high[left] = low[right], high[right]
        with self.assertRaisesRegex(ValueError, "양팔의 이동"):
            guard.arm_separation(low, high)
        with (
            patch("mujoco.mj_geomDistance", return_value=float("nan")),
            self.assertRaisesRegex(ValueError, "충돌"),
        ):
            guard.sample(self.q)

    def test_skips_off_path_motion_and_wrong_end_are_rejected(self):
        route = self.route()
        with self.assertRaisesRegex(ValueError, "순서"):
            route.begin(1, self.steps[1])
        with self.assertRaisesRegex(ValueError, "체크포인트"):
            route.begin(0, self.steps[3])
        route.begin(0, self.steps[0])
        route.verify(self.q, self.q)
        with self.assertRaisesRegex(ValueError, "이전 단계"):
            route.begin(1, self.steps[1])
        with self.assertRaisesRegex(ValueError, "완료되지"):
            route.finish(self.steps[-1])
        wrong = self.q.copy()
        wrong[5] += 0.08
        with self.assertRaisesRegex(ValueError, "이탈|벗어"):
            route.verify(self.q, wrong)
        changed = self.q.copy()
        changed[0] -= 0.002
        with self.assertRaisesRegex(ValueError, "리프트"):
            route.verify(changed, self.q)

    def test_lagging_joint_and_cancellation_abort_before_a_later_command(self):
        route = self.route()
        route.begin(0, self.steps[0])
        target = self.q + 0.1 * (self.steps[0] - self.q)
        with patch("vai_robotics.agentic.robots.sg2.shutdown.route.time") as timer:
            timer.monotonic.side_effect = [0.0, 0.1, 1.2]
            route.verify(self.q, self.q)
            route.verify(self.q, target)
            with self.assertRaisesRegex(ValueError, "따라가지"):
                route.verify(self.q, target)
        with self.assertRaises(InterruptedError):
            FoldRoute(self.robot, self.q, Mock(side_effect=[None, None, InterruptedError()]))

    def test_changed_start_runs_checks_again_before_first_stage(self):
        changed = self.q.copy()
        changed[0] -= 0.06
        with self.assertRaisesRegex(ValueError, "책상"):
            self.route().recheck_start(changed, lambda: None)

    def test_stale_measurements_do_not_reuse_last_displayed_pose(self):
        with patch.object(inspection, "SG2RobotStateReceiver") as receiver:
            feedback = receiver.return_value.__enter__.return_value
            feedback.latest.return_value = {"ready": False, "q": self.q, "reason": "stale_joint_state"}
            with self.assertRaisesRegex(ValueError, "stale_joint_state"):
                inspection.read_feedback("192.0.2.1", timeout=0)
            receiver.return_value.__exit__.assert_called_once()
