import json
import math
import unittest
from unittest.mock import patch

from ...runtime.planners import ChatCompletions
from ...runtime.study_io import load_input
from ...tests.table_replay import episode
from . import PROFILE, policy, scoring


def echo(label, index, probability):
    return {
        "index": index,
        "logprobs": {"tokens": ["context", "\n", label], "token_logprobs": [None, -1, probability]},
    }


class RankingTests(unittest.TestCase):
    def test_language_affordance_in_log_space(self):
        params = {"fusion": "product", "affordance_weight": 1}
        labels = ["missing", "likely", "feasible", "done()"]

        def choose(**kwargs):
            return scoring.fuse(labels, [-1, -5000, -5001, -5002], [0, 0.1, 1, 0.2], {**params, **kwargs})

        winner, rows = choose()
        self.assertEqual(winner, 2)
        self.assertEqual(rows[2]["score"], 1)
        self.assertEqual(rows[0]["score"], 0)
        self.assertAlmostEqual(rows[1]["score"], 0.1 * math.e)
        self.assertEqual(choose(fusion="language")[0], 0)
        self.assertEqual(choose(fusion="affordance")[0], 2)
        self.assertIsNone(scoring.fuse(["a"], [0], [0], params)[0])
        self.assertIsNone(scoring.fuse(["a"], [-math.inf], [1], params)[0])

    def test_echo_scoring_reorders_and_rejects_missing_or_wrong_tokens(self):
        yes, no = echo("a", 0, -1.0), echo("b", 1, -0.6)
        self.assertEqual(scoring.continuation_scores([no, yes], ["a", "b"]), [-1.0, -0.6])
        for choices in ([yes], [yes, yes], [yes, echo("z", 1, -0.1)], [yes, echo("b", 1, float("nan"))]):
            with self.assertRaises(ValueError):
                scoring.continuation_scores(choices, ["a", "b"])

    def test_reference_completion_request_and_raw_log(self):
        planner = ChatCompletions(PROFILE.reference_model, "https://example.invalid")
        with episode(PROFILE, planner=planner, scoring="logprobs") as world:
            labels = ["a", "done()"]
            with patch(
                "vai_robotics.agentic.research.interaction.completion.request",
                return_value={"choices": [echo("a", 0, -1), echo("done()", 1, -2)]},
            ) as f:
                self.assertEqual(scoring.score(world.s, "test\n", labels), [-1, -2])
            payload = {
                "model": planner.model,
                "prompt": ["test\na", "test\ndone()"],
                "echo": True,
                "temperature": 0,
                "logprobs": 1,
                "max_tokens": 0,
            }
            f.assert_awaited_once_with(planner, payload)
            turn = load_input(world.s.folder, 1, world.s.turns[0])
            self.assertEqual(json.loads(turn["raw"]["input"]), payload)

    def test_demo_options_and_plan_before_execution(self):
        with episode(PROFILE, task="saycan-demo", skill="poses") as w:
            candidates = policy.table_options(w)
            self.assertEqual(len(candidates), 52)
            labels = [r["label"] for r in candidates] + ["done()"]

            def replies(prompt, frames, stop, *, schema):
                w.table.manipulate.assert_not_called()
                self.assertNotIn("objects =", prompt)
                self.assertIsNone(frames)
                self.assertEqual(schema["properties"]["scores"]["minItems"], 53)
                next_label = (
                    "robot.pick_and_place(blue block, top left corner)" if len(w.s.turns) == 1 else "done()"
                )
                return {"scores": [float(item == next_label) for item in labels]}

            w.s.planner.side_effect = replies
            with patch.object(policy.prompts, "read", return_value={"gpt3_context": "objects = [test]"}):
                policy.run(w, PROFILE)
            self.assertEqual(len(w.s.turns), 2)
            w.table.manipulate.assert_called_once()
            self.assertEqual(w.s.turns[-1]["decision"]["selected"], "done()")
            self.assertEqual(w.s.turns[-1]["decision"]["candidates"][-1]["affordance"], 0.2)

    def test_invalid_scores_do_not_execute(self):
        with episode(PROFILE, {"scores": [0.0]}) as w, self.assertRaises(ValueError):
            scoring.score(w.s, "test", ["a", "b"])
        w.table.manipulate.assert_not_called()
