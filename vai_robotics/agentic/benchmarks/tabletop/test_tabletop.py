"""Physics-free unit tests and an optional local UR5e integration test."""

import math
import unittest
from itertools import combinations
from unittest.mock import patch

from ...research.catalog import SAYCAN
from ...research.interaction.kernel import InvalidCall
from ...tests.table_replay import PICK, episode
from . import catalog, setup
from .physics import Table


class Tasks(unittest.TestCase):
    def test_demo_initializations_and_rng(self):
        names = list(catalog.layout("cap-demo", 18)["positions"])
        self.assertEqual(
            names, ["cyan block", "gray block", "blue block", "orange bowl", "yellow bowl", "brown bowl"]
        )
        self.assertEqual(
            catalog.selection("cap-demo", 18)["task_instruction"], "put the blue block on the yellow bowl"
        )
        say = catalog.layout("saycan-demo", 2)
        self.assertEqual(
            list(say["positions"]), ["red block", "yellow block", "green block", "blue block", "red bowl"]
        )
        self.assertAlmostEqual(say["positions"]["red block"][0], -0.02560204)
        self.assertAlmostEqual(say["positions"]["red bowl"][1], -0.49999666)
        self.assertEqual(say, catalog.layout("saycan-demo", 2))
        for task in catalog.TASKS:
            for seed in range(50):
                data = catalog.layout(task, seed)
                self.assertIn(data["goal"]["block"], data["positions"])
                self.assertIn(data["goal"]["bowl"], data["positions"])
                for a, b in combinations(data["positions"].values(), 2):
                    self.assertGreater(math.dist(a, b), 0.15)

    def test_task_success_requires_correct_object_relationship(self):
        positions = {
            "red bowl": [-0.15, -0.35, 0.0],
            "blue bowl": [0.15, -0.35, 0.0],
            "blue block": [0.15, -0.35, 0.02],
            "red block": [-0.15, -0.35, 0.02],
        }
        goal = {"block": "red block", "bowl": "red bowl", "location": "top right corner"}

        def evaluate(task):
            return catalog.score(task, goal, positions)

        for t in ("pick-place", "matching", "cap-demo"):
            self.assertTrue(evaluate(t))
        self.assertFalse(evaluate("mismatched"))
        self.assertFalse(evaluate("all-in"))
        positions["blue block"], positions["red block"] = positions["red block"], positions["blue block"]
        self.assertTrue(evaluate("mismatched"))
        positions.update({"blue block": [0.25, -0.25, 0.02], "red block": [0.25, -0.25, 0.06]})
        self.assertTrue(evaluate("all-at"))
        self.assertTrue(evaluate("stack-at"))
        self.assertTrue(evaluate("stack"))
        self.assertFalse(evaluate("corners"))
        positions["blue block"] = [-0.25, -0.75, 0.02]
        self.assertTrue(evaluate("corners"))
        self.assertFalse(evaluate("stack-at"))
        self.assertFalse(evaluate("stack"))

    def test_invalid_input_cannot_partially_execute(self):
        with episode(SAYCAN, skill="poses") as w:
            for invalid in (
                dict(PICK, pick="missing"),
                dict(PICK, place="blue block"),
                dict(PICK, extra=1),
                dict(PICK, place=[100, -0.5]),
                dict(PICK, place=[float("nan"), -0.5]),
            ):
                with self.assertRaises(InvalidCall):
                    w.act([PICK, invalid], True, {})
            self.assertFalse(w.act([PICK], False, {})["executed"])
            w.table.manipulate.assert_not_called()
            self.assertEqual(w.s.actions, [])

    def test_visual_skill_receives_no_pose_targets(self):
        start = [0.123, -0.55, 0.02]
        end = [0.012, -0.39, 0.01]
        turn = {"plan": {"actions": []}}
        with (
            episode(SAYCAN) as w,
            patch(
                "vai_robotics.agentic.benchmarks.tabletop.transporter.skill", return_value=(start, end)
            ) as model,
        ):
            self.assertIsNone(w.resolve(PICK, w.poses()))
            self.assertTrue(w.act([PICK], True, turn)["executed"])
            model.assert_called_once_with(w.table, w.s, PICK, 0, turn)
            w.table.manipulate.assert_called_once_with(start, end, 0)

    def test_invalid_task_seed_and_archive_fail_closed(self):
        for task, seed in (("missing", 1), ("pick-place", True), ("pick-place", -1), ("cap-demo", 2**31)):
            with self.assertRaises(ValueError):
                catalog.selection(task, seed)
        from .prompts import verify

        with self.assertRaises(ValueError):
            verify(b"bad", "0000000")

    @unittest.skipUnless(setup.check_assets(), "Install Tabletop assets for the physics check")
    def test_two_instances_reset_to_same_state_then_move_one_by_contact(self):
        first = Table("cap-demo", 18)
        self.addCleanup(first.close)
        other = Table("cap-demo", 18)
        self.addCleanup(other.close)
        original = first.positions()
        self.assertEqual(original, other.positions())
        self.assertEqual(first.render(), other.render())
        self.assertFalse(catalog.satisfied("blue block", "yellow bowl", original))
        first.motion = "cap"
        first.manipulate(original["blue block"], original["yellow bowl"], 0)
        self.assertTrue(catalog.satisfied("blue block", "yellow bowl", first.positions()))
        self.assertEqual(original, other.positions())
        self.assertGreater(first.ticks, 240)
        other.motion = "saycan"
        other.manipulate(original["blue block"], original["yellow bowl"], 0)
        self.assertTrue(catalog.satisfied("blue block", "yellow bowl", other.positions()))
        self.assertNotEqual(first.ticks, other.ticks)
