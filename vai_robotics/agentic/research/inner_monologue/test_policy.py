import unittest
from unittest.mock import Mock, patch

from ...runtime.planners import ChatCompletions
from ...tests.table_replay import PICK, episode
from . import PROFILE, policy


class EnvironmentFeedback(unittest.TestCase):
    def test_line_completion_generates_goals_then_actions(self):
        planner = ChatCompletions("example", "https://example.invalid")
        lines = [
            ' ["Blue block is on the yellow bowl."]',
            " Pick the blue block and place it on the yellow bowl.",
            " None.",
        ]
        data = [{"choices": [{"text": line}]} for line in lines]
        with episode(PROFILE, planner=planner, generation="completion", skill="poses", few_shot=False) as w:
            with patch("vai_robotics.agentic.research.interaction.completion.request", side_effect=data) as f:
                policy.run(w, PROFILE)
            prompts = [call.args[1]["prompt"] for call in f.await_args_list]
            self.assertIn("Goal state is", prompts[0])
            self.assertIn(lines[0], prompts[1])
            self.assertIn("Scene: You have completed []", prompts[2])
            self.assertEqual(len(w.s.actions), 1)
            self.assertEqual(w.s.actions[0]["place"], "yellow bowl")

    def test_detector_and_achieved_goals_are_recomputed(self):
        with episode(PROFILE, threshold_mm=40) as w:
            poses = w.poses()
            poses["yellow bowl"] = [0.0, -0.4, 0.0]
            for x, z, achieved in (
                (0.05, 0.03, False),
                (0.039, 0.01, True),
                (0.04, 0.02, False),
                (0.01, -0.01, False),
            ):
                poses["blue block"] = [x, -0.4, z]
                result = policy.feedback(w, PICK, [PICK], False, True, True)
                self.assertEqual(result["success"], achieved)
                self.assertEqual(result["achieved"], ["Blue block is on the yellow bowl."] if achieved else [])
            poses["blue block"] = [0.25, -0.75, -0.01]
            g = dict(PICK, place="bottom right corner")
            self.assertTrue(policy.feedback(w, g, [g], False, True, False)["success"])

    def test_feedback_ablation_excludes_unselected_observations(self):
        for mode in ("scene", "success", "objects", "both"):
            with (
                self.subTest(mode=mode),
                episode(
                    PROFILE,
                    dict(**PICK, goals=[PICK], done=False),
                    {"done": True},
                    feedback=mode,
                    few_shot=False,
                    place_noise_mm=0,
                    skill="poses",
                ) as w,
            ):
                w.table.manipulate.side_effect = ValueError("secret execution failure")
                policy.run(w, PROFILE)
                first, second = w.s.turns
                self.assertEqual(first["images"], [])
                self.assertNotIn("goal", first["raw"]["input"].lower().replace("sub-goals", ""))
                self.assertNotIn("secret execution failure", second["raw"]["input"])
                self.assertIn("Pick the blue block and place it", second["raw"]["input"])
                self.assertNotIn("positions", second["raw"]["input"])
                self.assertEqual("Success: no" in second["raw"]["input"], mode in ("success", "both"))
                self.assertEqual("You have completed []" in second["raw"]["input"], mode in ("scene", "both"))
                self.assertEqual("goals" in first["schema"]["properties"], mode in ("scene", "both"))
                self.assertNotIn("goals", second["schema"]["properties"])

    def test_model_proposes_unseen_goal_and_limit_is_respected(self):
        action = dict(PICK, place="top right corner")
        with episode(
            PROFILE,
            dict(**action, goals=[action], done=False),
            max_decisions=1,
            skill="poses",
            few_shot=False,
            place_noise_mm=0,
        ) as w:

            def move(start, target, step):
                w.poses()["blue block"] = target

            w.table.manipulate = Mock(side_effect=move)
            policy.run(w, PROFILE)
            self.assertEqual(w.s.record["stop_reason"], "decision_limit")
            self.assertEqual(w.s.turns[0]["feedback"]["achieved"], ["Blue block is on the top right corner."])
            w.table.manipulate.assert_called_once()
