import shutil
import unittest
from unittest.mock import patch

from ...runtime.planners import ChatCompletions
from ...tests.table_replay import episode
from . import PROFILE, policy


@unittest.skipUnless(shutil.which("bwrap"), "Linux bubblewrap is needed for programming policies")
class CodeGeneration(unittest.TestCase):
    def test_nested_missing_helpers_call_real_workspace_api(self):
        programs = [
            "put_first_on_second(first_block(), 'yellow bowl')",
            "def first_block():\n    return find_by_color('blue')",
            "def find_by_color(color):\n    return next(n for n in get_obj_names() if n.startswith(color))",
        ]
        with episode(PROFILE, *[{"code": s} for s in programs], few_shot=False) as w:
            policy.run(w, PROFILE)
            self.assertEqual(
                [t["context"]["role"] for t in w.s.turns], ["cap.tabletop_ui", "cap.fgen", "cap.fgen"]
            )
            self.assertEqual(w.s.actions, [{"kind": "pick_place", "pick": "blue block", "place": "yellow bowl"}])
            self.assertEqual(
                [e["name"] for e in w.s.turns[-1]["tool_calls"][-1]["events"]],
                ["get_obj_names", "put_first_on_second"],
            )
            w.table.manipulate.assert_called_once()

    def test_subprogram_return_value_and_array_marshalling(self):
        program = "put_first_on_second('blue block', parse_position('center'))"
        sub = "ret_val=denormalize_xy([0.5,0.5])"
        with episode(PROFILE, {"code": program}, {"code": sub}, few_shot=False) as w:
            policy.run(w, PROFILE)
            self.assertEqual(w.s.turns[1]["context"]["role"], "cap.parse_position")
            self.assertEqual(w.s.actions[0]["place"], [0.0, -0.5])

    def test_disable_helpers_or_reject_non_definition(self):
        for hierarchical, code in ((False, ""), (True, "put_first_on_second('blue block','yellow bowl')")):
            with (
                self.subTest(hierarchical=hierarchical),
                episode(
                    PROFILE, {"code": "fn()"}, {"code": code}, hierarchical=hierarchical, few_shot=False
                ) as w,
            ):
                with self.assertRaisesRegex(ValueError, "정책 프로그램 실행 실패"):
                    policy.run(w, PROFILE)
                w.table.manipulate.assert_not_called()
                self.assertEqual(len(w.s.turns), 2 if hierarchical else 1)

    def test_opt_in_repair_records_previous_attempt(self):
        with episode(PROFILE, {"code": "a=1/0"}, {"code": "say('done')"}, repairs=1, few_shot=False) as w:
            policy.run(w, PROFILE)
            self.assertIn("ZeroDivisionError", w.s.turns[1]["raw"]["input"])
            self.assertIn("rejected", w.s.turns[0])
            self.assertFalse(w.s.turns[1]["tool_calls"][0]["failed"])

    def test_no_repo_or_host_credentials_and_no_writable_workspace(self):
        code = """import os
assert 'SECRET_SENTINEL' not in os.environ
assert not os.path.exists('/home')
assert not os.path.exists('/proc')
assert not os.path.exists('/dev')
assert os.statvfs('.').f_flag & os.ST_RDONLY
print('isolated')
"""
        with (
            patch.dict("os.environ", SECRET_SENTINEL="only-on-host"),
            episode(PROFILE, {"code": code}, few_shot=False) as w,
        ):
            policy.run(w, PROFILE)
            self.assertIn("isolated", w.s.turns[0]["tool_calls"][0]["result"])

    def test_literal_completion_controls(self):
        planner = ChatCompletions(PROFILE.reference_model, "https://example.invalid")
        with episode(PROFILE, planner=planner, generation="completion", few_shot=False) as w:
            with patch(
                "vai_robotics.agentic.research.interaction.completion.request",
                return_value={"choices": [{"text": "say('ok')"}]},
            ) as f:
                policy.run(w, PROFILE)
            f.assert_awaited_once()
            payload = f.await_args.args[1]
            self.assertEqual(payload["max_tokens"], 512)
            self.assertEqual(payload["temperature"], 0)
            self.assertEqual(payload["stop"], ["#", "objects = ["])
            self.assertNotIn("JSON schema", payload["prompt"])
            self.assertEqual(w.s.turns[0]["plan"]["message"], "ok")
