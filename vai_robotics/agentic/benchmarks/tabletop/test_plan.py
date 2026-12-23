"""A saved comparison is configuration data only. No model calls during validation."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

from ...runtime.planners import ChatCompletions
from ...tests.test_research_profiles import schedule
from . import catalog, plan


class Plans(unittest.TestCase):
    def setUp(self):
        self.planners = {"mock": object(), "api": ChatCompletions("text-davinci-002", "https://test.invalid")}
        self.template = {
            "format": plan.FORMAT,
            "seed": 0,
            "seed_count": 2,
            "repeats": 2,
            "tasks": ["pick-place", "stack"],
            "models": list(self.planners),
            "variants": [
                {"preset": "saycan"},
                {"preset": "inner-monologue", "settings": {"feedback": "objects"}},
                {"preset": "code-as-policies"},
            ],
        }

    def test_bundled_experiments_match_their_recorded_settings(self):
        plans = Path(__file__).parent / "plans"
        for name, total in (
            ("saycan-skill-pair", 2),
            ("five-conditions", 5),
            ("inner-monologue-table1", 1200),
        ):
            with self.subTest(name=name):
                data = json.loads((plans / f"{name}.json").read_text())
                self.assertEqual(data, plan.validate(data, {"gpt-6.3-astra": object()}))
                self.assertEqual(data["total"], total)
                rows = data["resolved"]
                if total == 2:
                    base, changed = (row["parameters"] for row in rows)
                    self.assertEqual(base["skill"], "transporter")
                    self.assertEqual(changed, dict(base, skill="poses"))
                if total == 1200:
                    self.assertEqual(data["seed_count"], 50)
                    self.assertEqual(
                        data["tasks"], [t["task"] for t in catalog.catalog() if t["inner_monologue"]]
                    )
                    self.assertEqual(
                        {r["parameters"]["feedback"] for r in rows}, {"objects", "success", "scene"}
                    )

    def test_reopen_frozen_results_preserves_order_limits_and_model_scoring(self):
        recipe = plan.validate(self.template, self.planners)
        self.assertEqual(recipe["total"], 48)
        self.assertEqual(recipe["resolved"][0]["scoring"], {"api": "logprobs", "mock": "rank"})
        self.assertEqual(recipe["resolved"][0]["parameters"]["motion"], "saycan")
        self.assertEqual(recipe["resolved"][2]["parameters"]["motion"], "cap")
        self.assertEqual(recipe, plan.validate(json.loads(json.dumps(recipe)), self.planners))
        options = {k: v for k, v in self.template.items() if k not in ("format", "seed")}
        records = [
            dict(row, mode="sim", scene="tabletop") for row in schedule(planners=self.planners, **options)
        ]
        self.assertEqual(recipe, plan.from_trials(records[::-1], self.planners))
        with self.assertRaises(ValueError):
            plan.from_trials(records[1:], self.planners)

    def test_reject_version_endpoint_task_and_budget_drift(self):
        saved = plan.validate(self.template, self.planners)
        for change in (
            {"mode": "real"},
            {"real_execution": "continuous"},
            {"robot_ip": "127.0.0.1"},
            {"tasks": ["UnknownTask"]},
            {"variants": []},
            {"models": ["missing"]},
            {"total": 1},
            {"seed": -1},
            {"variants": {1: True}},
            {"format": None},
            {"task_revision": catalog.REVISION + "-new"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan.validate({**saved, **change}, self.planners)
        edited = deepcopy(saved)
        edited["resolved"][0]["limits"]["turns"] += 1
        with self.assertRaises(ValueError):
            plan.validate(edited, self.planners)
        self.assertEqual(saved, plan.validate(saved, self.planners))

    def test_custom_instruction_roundtrips_with_baseline_and_agent_budget(self):
        saved = plan.validate(
            dict(
                self.template,
                instruction="a new instruction",
                variants=[{"preset": "agentic"}, {"preset": "amp1-rgb"}],
                agentic_turns=17,
            ),
            self.planners,
        )
        self.assertEqual(saved["instruction"], "a new instruction")
        self.assertEqual(saved["resolved"][0]["limits"]["turns"], 17)
        self.assertEqual(saved, plan.validate(saved, self.planners))
