"""Offline checks for reference conditions, parameter changes and paired seeds."""

import unittest
from collections import Counter
from itertools import groupby

from ..benchmarks.tabletop import catalog
from ..research.catalog import CAP, MONOLOGUE, PROFILES, SAYCAN, local_preset
from ..research.profiles import freeze
from ..runtime import matrix
from ..runtime.planners import ChatCompletions


def schedule(**kwargs):
    args = {
        "mode": "sim",
        "scene": "tabletop",
        "inputs": ["objects"],
        "default": SAYCAN,
        "planners": {"mock": object()},
        "models": ["mock"],
        "repeats": 1,
        "compare": True,
        "preset": None,
        "presets": None,
        "persistent": False,
    }
    args.update(kwargs)
    case = catalog.selection("pick-place", kwargs.get("start_seed", 0))
    args.pop("start_seed", None)
    cases = matrix.task_cases(
        case, args.pop("instruction", case["task_instruction"]), args.pop("tasks", None), args["compare"]
    )
    return [data for _, data in matrix.jobs("test", cases, **args)]


class ProfileTests(unittest.TestCase):
    def test_runnable_policy_sets_and_sources(self):
        for p in PROFILES.values():
            for mode, scene in (("sim", "shirt"), ("sim", "robolab"), ("sim", "tabletop"), ("real", "arm")):
                self.assertIs(local_preset(p.id, mode, scene), p)
                c = freeze(p, scene, "chosen")
                self.assertFalse(c["paper_replication"])
                self.assertEqual(c["parameters"], c["baseline"])
                self.assertTrue(c["differences"])
                self.assertEqual(bool(c["source_revision"]), scene == "tabletop")
                self.assertEqual(c["model"], "chosen")
        self.assertTrue(local_preset("amp1", "sim", "tabletop").perception)
        with self.assertRaises(ValueError):
            local_preset("direct-dense", "sim", "tabletop")

    def test_canonical_ids_and_immutable_reference(self):
        ref = freeze(SAYCAN, "tabletop", "a")
        other = freeze(SAYCAN, "tabletop", "b", {"rgb_noise": 3.0, "done_prior": 0.2})
        self.assertEqual(ref["id"], other["id"])
        self.assertEqual(other["changes"], {})
        v = {"fusion": "language", "done_prior": 0.9, "affordance_weight": 0.1, "suffix": "one"}
        a = freeze(SAYCAN, "tabletop", "a", v)
        v["suffix"] = "two"
        self.assertEqual(a["changes"], {"fusion": "language", "suffix": "one"})
        self.assertEqual(a["id"], freeze(SAYCAN, "tabletop", "b", {"suffix": "one", "fusion": "language"})["id"])
        self.assertNotEqual(a["id"], ref["id"])
        ref["baseline"]["fusion"] = "language"
        self.assertEqual(freeze(SAYCAN, "tabletop", "a")["baseline"]["fusion"], "product")
        for policy, settings in (
            (MONOLOGUE, {"feedback": "objects", "threshold_mm": 20}),
            (SAYCAN, {"skill": "poses", "heatmap_noise": 5}),
            (CAP, {"hierarchical": False, "helper_depth": 3}),
        ):
            self.assertEqual(len(freeze(policy, "tabletop", "a", settings)["changes"]), 1)

    def test_bad_overrides_and_duplicates_are_rejected_before_scheduling(self):
        for settings in (
            [],
            {"not_an_option": True},
            {"describe_objects": 0},
            {"max_decisions": 1.5},
            {"max_decisions": False},
            {"affordance_weight": float("nan")},
            {"done_prior": 0.123},
            {"done_prior": 1.1},
            {"scoring": []},
            {"suffix": "z" * 2001},
            {"plan_first": 1},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                schedule(compare=False, settings=settings)
        for request in (
            {"variants": [{"preset": "saycan"}, {"preset": "saycan", "settings": {"rgb_noise": 3}}]},
            {"variants": [{"preset": "saycan", "inputs": ["image"]}]},
            {"variants": [{"preset": "saycan"}], "presets": ["direct"]},
            {"variants": [{"preset": "manual"}]},
            {"variants": []},
            {"settings": {}},
            {"presets": ["saycan", "saycan"]},
            {"compare": False, "preset": "direct", "settings": {"feedback": "both"}},
            {"compare": False, "settings": {"scoring": "logprobs"}},
            {"compare": False, "preset": "code-as-policies", "settings": {"generation": "completion"}},
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                schedule(**request)

    def test_effective_scoring_is_explicit_and_preserved_for_each_model(self):
        api = ChatCompletions("text-davinci-002", "https://example.invalid")
        rows = schedule(planners={"mock": object(), "api": api}, models=["mock", "api"], presets=["saycan"])
        self.assertEqual([r["configuration"]["scoring"] for r in rows], ["rank", "logprobs"])
        self.assertIsNot(rows[0]["configuration"], rows[1]["configuration"])
        self.assertEqual(rows[0]["configuration"]["id"], rows[1]["configuration"]["id"])


class PairedTrials(unittest.TestCase):
    def test_all_inner_monologue_language_conditions(self):
        tasks = [r["task"] for r in catalog.catalog() if r["inner_monologue"]]
        conditions = [
            {"preset": "inner-monologue", "settings": {"feedback": f}} for f in ("objects", "success", "scene")
        ]
        rows = schedule(tasks=tasks, seed_count=50, variants=conditions)
        self.assertEqual(len(rows), 1200)
        self.assertEqual({r["total"] for r in rows}, {1200})
        self.assertEqual(Counter(r["task"] for r in rows), {t: 150 for t in tasks})
        counts = 0
        for (task, seed), items in groupby(rows, lambda r: (r["task"], r["seed"])):
            group = list(items)
            self.assertEqual(
                {r["instruction"] for r in group}, {catalog.selection(task, seed)["task_instruction"]}
            )
            self.assertEqual(len({r["configuration"]["id"] for r in group}), 3)
            counts += 1
        self.assertEqual(counts, 400)
        with self.assertRaises(ValueError):
            schedule(tasks=tasks, seed_count=50, variants=conditions, repeats=2)

    def test_same_seed_for_models_repeats_and_custom_instruction(self):
        custom = catalog.selection("pick-place", 3)["task_instruction"]
        rows = schedule(
            variants=[{"preset": "saycan"}, {"preset": "inner-monologue"}],
            models=["a", "b"],
            planners={"a": None, "b": None},
            repeats=2,
            start_seed=2,
            seed_count=3,
            instruction=custom,
            tasks=["pick-place", "stack"],
        )
        self.assertEqual(len(rows), 48)
        self.assertEqual(Counter(r["seed"] for r in rows), {2: 16, 3: 16, 4: 16})
        self.assertEqual({r["seed_start"] for r in rows}, {2})
        self.assertEqual({r["instruction"] for r in rows if r["task"] == "pick-place"}, {custom})
        self.assertTrue(all(r["task_default"] == (r["task"] == "stack") for r in rows))
        self.assertEqual([r["number"] for r in rows], list(range(1, 49)))

    def test_bad_seeds_and_environments(self):
        for request in (
            {"seed_count": 0},
            {"seed_count": 51},
            {"seed_count": True},
            {"seed_count": 2.5},
            {"compare": False, "seed_count": 2},
            {"seed_count": 2, "scene": "shirt"},
            {"seed_count": 2, "start_seed": 2**31 - 1},
            {"tasks": ["pick-place", "pick-place"]},
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                schedule(**request)
