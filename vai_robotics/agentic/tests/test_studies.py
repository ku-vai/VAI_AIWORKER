"""Offline study-selection and cross-policy scheduling checks."""
import csv
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

from vai_robotics.agentic import __main__
from vai_robotics.agentic.research import catalog as studies
from vai_robotics.agentic.runtime.experiments import Experiments
from vai_robotics.agentic.runtime.planners import Cancelled, Codex


from .amp_replay import cell, done, image, report


def assess(prompt, jpeg, stop, *, schema):
    if isinstance(schema,list):
        return done() if prompt["messages"][-1]["role"] == "user" else report()
    return dict(message="done", assessment="partial", actions=[])


class Studies(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        robot = Mock(home=np.zeros(19))
        robot.render.return_value = b"home"
        self.lab = Experiments(directory.name, {"A": assess, "B": assess},
                               robot_ip="192.0.2.1", robot_factory=lambda: robot)
        self.addCleanup(self.lab.close)
        self.devices = []
        simulation = patch("vai_robotics.agentic.simulations.shirt.simulation.ShirtSimulation", side_effect=self.simulator)
        simulation.start()
        self.addCleanup(simulation.stop)

    def shirt(self):
        self.lab.new_session("sim", "shirt")
        self.devices.clear()

    def simulator(self, robot, fps=25, *, sg2=False, table_height=.86):
        # Exercise the real scheduling, policy, validation and persistence paths.
        # Skip only the expensive renderer, physics and MP4 encoding.
        q = robot.home.copy()
        device = Mock(q=q, frames=[(0, q, None)])
        device.preview.return_value = b"shirt"
        device.observe.return_value = (q, b"frame")
        device.recording.return_value.elapsed.return_value = 0.0
        device.recording.return_value.freeze.return_value = dict(fps=fps)
        device.arms.measure.return_value = {}
        device.view.policy_views.return_value = ([b"l", b"r", b"w"], {}, {})
        device.shirt.table=table_height
        device.view.capture_views.return_value = (
            {"head": image(1,384,216), "wrist_left": image(2)},
            {"head": dict(position_mm=[400,0,1600], forward=[0,0,-1], up=[0,1,0])},
            {"head": np.full((216,384),.7)},
        )
        robot.outside_arms.side_effect=lambda q, xyz, padding: np.ones(len(xyz),bool)
        robot.path.side_effect=lambda q, actions, initial, check: [(0, q+.01)]
        device.path.return_value = [object()]*3
        device.shirt.metrics.return_value = {}
        device.execute.return_value = [dict(fingertips={})]
        self.devices.append(device)
        return device

    def test_catalog_exposes_only_local_sim_presets(self):
        data = json.loads(json.dumps(studies.catalog()))
        self.assertEqual({s["id"] for s in data["studies"]}, {"apple", "baseline", "astranomy", *studies.PROFILES})
        presets = {p["id"]: p for p in data["presets"]}
        self.assertEqual(len(data["presets"]), len(presets))
        self.assertTrue(all(p["local"] and p["description"] for p in presets.values()))
        self.assertTrue(all(p["control_hz"] == 15 for p in presets.values() if p["policy"] != "amp1"))
        real = {p["id"]:p for p in data["arm_presets"]}
        for key in studies.amp1.PRESETS:
            self.assertEqual(presets[key],real[key])
        self.assertEqual({p for p in presets if presets[p]["study"] == "baseline"}, {"direct", "agentic"})
        self.assertEqual({p for p in presets if presets[p]["study"] == "apple"}, {"amp1", "amp1-rgb", "amp1-rgbd", "amp1-calibrated"})
        self.assertNotIn("orchestrated", presets)
        self.assertNotIn("direct-joint", presets)
        self.assertTrue(presets["agentic"]["persistent"])
        self.assertEqual(presets["agentic"]["api_history_mode"], "explicit_replay")
        self.assertEqual({key for key, value in presets.items() if value["history_mode"] == "explicit_replay"}, {
            "agentic-text", "agentic-visual", "agentic-recent", "agentic-recent-images", *studies.PROFILES,
        })
        droid = {p["id"]: p for p in data["droid_presets"]}
        self.assertEqual(droid.keys(), presets.keys())
        self.assertEqual(presets["agentic"]["limits"]["turns"], 120)
        self.assertEqual(droid["agentic"]["limits"]["turns"], 240)
        self.assertEqual(droid["amp1"]["tools"], ["python", "view_image", "finish_episode", "submit_report"])
        self.assertEqual(droid["amp1"]["limits"]["turns"], 600)
        for name in studies.amp1.PRESETS:
            self.assertEqual(droid[name]["history_mode"], "codex_thread")
            self.assertEqual(droid[name]["api_history_mode"], "tool_transcript")
            self.assertEqual(presets[name]["history_mode"], "codex_thread")
            self.assertEqual(presets[name]["api_history_mode"], "tool_transcript")

    def test_policy_does_not_switch_the_selected_environment(self):
        before = self.lab.snapshot()
        with self.assertRaises(ValueError):
            self.lab.start(self.lab.session, "task", ["A"], compare=True, presets=["direct"])
        self.assertEqual(self.lab.snapshot(), before)

    def test_agentic_budget_is_per_trial_and_allows_motion_on_the_last_call(self):
        self.lab.new_session("sim", "shirt", preset="agentic")
        device = self.devices[-1]
        tips = {"left": [380, 290, 100, 0], "right": [380, -290, 100, 0]}
        device.view.policy_views.return_value = ([b"l", b"r", b"w"], {},
                                                 {k: dict(tip_mm=p[:3]) for k, p in tips.items()})
        device.execute.return_value = [dict(fingertips=tips)]
        planner = self.lab.planners["A"] = Mock(return_value=dict(
            message="act", assessment="acting", actions=[dict(tips, hold_steps=1)]))
        self.lab.start(self.lab.session, "test", ["A"], agentic_turns=17)
        self.lab.future.result(10)
        r, = self.lab.gallery()
        self.assertEqual((r["error"], self.lab.error), ("", ""))
        self.assertEqual(r["limits"], dict(steps=17, turns=17))
        self.assertEqual((planner.call_count, device.execute.call_count), (17, 17))
        self.assertNotIn("Final assessment", r["turns"][-1]["raw"]["input"])
        self.assertEqual(r["stop_reason"], "turn_limit")
        row, = csv.DictReader(io.StringIO(self.lab.csv()))
        self.assertEqual((row["turn_count"], row["turn_limit"], row["stop_reason"]), ("17", "17", "turn_limit"))

    def test_invalid_agentic_targets_consume_budget_without_reserving_an_assessment(self):
        self.lab.new_session("sim", "shirt", preset="agentic")
        planner = self.lab.planners["A"] = Mock(return_value=dict(message="bad", assessment="acting", actions=[]))
        self.lab.start(self.lab.session, "test", ["A"], agentic_turns=4)
        self.lab.future.result(10)
        record, = self.lab.gallery()
        self.assertEqual(planner.call_count, 4)
        self.assertTrue(all(t.get("rejected") for t in record["turns"]))
        self.assertEqual((record["status"], record["stop_reason"]), ("no_action", "turn_limit"))
        self.devices[-1].execute.assert_not_called()

    def test_droid_tasks_and_models_use_independent_runner_settings(self):
        from vai_robotics.agentic.benchmarks.robolab import catalog, client
        from vai_robotics.agentic.research.amp1.native import BENCHMARK_REVISIONS
        from vai_robotics.agentic.research.astranomy.presets import REVISION

        self.lab.planners["C"] = Codex("offline")
        tasks = ["BananaInBowlTask", "FruitsOnPlate3Task"]
        data = dict(available=True, revision="manual",
                    tasks=[dict(id=t, instruction={"default": f"do {t}"}) for t in tasks])

        def rollout(folder, record, planner, controller, rec, *args):
            self.assertEqual(record["preset"], controller.id)
            self.assertNotIn("prompt", record)
            self.assertNotIn("schema", record)
            rec.frames = 1
            rec.freeze.return_value = {"motion_s": .2}

        with patch.object(catalog, "catalog", return_value=data), patch.object(client, "Recording"), \
                patch.object(studies.droid_amp1, "rollout", side_effect=rollout) as apple, \
                patch.object(studies.droid_astranomy, "rollout", side_effect=rollout) as nvidia:
            self.lab.new_session("sim", "robolab", task=tasks[0], seed=13)
            self.lab.start(self.lab.session, "my wording", ["C", "A"], compare=True, tasks=tasks,
                           presets=["agentic", "direct", "amp1-rgb"], agentic_turns=371)
            self.lab.future.result(15)
        self.assertEqual(self.lab.error, "")
        self.assertEqual((apple.call_count, nvidia.call_count), (4, 8))
        self.assertEqual(self.lab.snapshot()["task"], tasks[0])
        self.assertEqual(len(self.lab.gallery()), 12)
        for r in self.lab.gallery():
            self.assertEqual(r["status"], "completed", r["error"])
            self.assertEqual(r["seed"], 13)
            self.assertEqual(r["instruction"], "my wording" if r["task"] == tasks[0] else f"do {tasks[1]}")
            self.assertEqual(r["limits"]["turns"], {"agentic":371, "direct":40, "amp1-rgb":600}[r["preset"]])
            self.assertEqual(r["task_revision"], BENCHMARK_REVISIONS["robolab"] if r["preset"] == "amp1-rgb" else REVISION)
            self.assertEqual(r["persistent"], r["model"] == "C" and r["preset"] in ("agentic", "amp1-rgb"))
            if r["preset"] == "amp1-rgb":
                self.assertEqual(r["amp1"]["history_mode"], "codex_thread" if r["persistent"] else "tool_transcript")

    def test_budget_and_history_are_independent_for_each_policy(self):
        self.shirt()
        self.lab.planners["C"] = Codex("offline")
        for limit in (True, "100", 0, -2, 1.5, 1001):
            with self.assertRaises(ValueError):
                self.lab.start(self.lab.session, "test", ["A"], preset="agentic", agentic_turns=limit)
        with self.assertRaises(ValueError):
            self.lab.start(self.lab.session, "test", ["A"], preset="direct", agentic_turns=61)
        def respond(adapter, text, images, stop, schema, **kwargs):
            return json.dumps(assess(text, images, stop, schema=schema))
        server = Mock(thread="trial")
        server.query.return_value = done()
        server.reply.return_value = report()
        with patch.object(Codex,"generate",respond), patch("vai_robotics.agentic.runtime.codex_tools.isolated_server") as get:
            get.return_value.__enter__.return_value = server
            self.lab.start(self.lab.session, "test", ["C", "A"], compare=True,
                           presets=["agentic", "agentic-text", "direct", "amp1"], agentic_turns=61)
            self.lab.future.result(10)
        self.assertEqual(self.lab.error, "")
        self.assertEqual(len(self.lab.gallery()), 8)
        for r in self.lab.gallery():
            self.assertEqual(r["persistent"], r["model"] == "C" and r["preset"] in ("agentic","amp1"))
            self.assertEqual(r["status"],"no_action",r["error"])
            self.assertEqual(r["limits"]["turns"], 61 if r["preset"].startswith("agentic") else (120 if r["preset"]=="amp1" else 12))
        self.lab.new_session("real")
        with self.assertRaises(ValueError):
            self.lab.start(self.lab.session, "test", ["A"], agentic_turns=61)

    def test_persistent_codex_is_scoped_to_one_trial(self):
        self.shirt()
        self.lab.planners["C"] = Codex("offline")
        sessions = []

        def respond(adapter, text, images, stop, schema, **kwargs):
            if not sessions or sessions[-1] is not adapter:
                sessions.append(adapter)
                # Reject a malformed action to exercise recovery without a new thread.
                return json.dumps(dict(message="bad", actions=[], assessment="acting"))
            return json.dumps(dict(message="done", actions=[], assessment="partial"))

        with patch.object(Codex, "generate", respond):
            self.lab.start(self.lab.session, "task", ["C"], 2, True, ["agentic"])
            self.lab.future.result(5)
        self.assertEqual(self.lab.error, "")
        self.assertEqual(len(sessions), 2)
        for record in self.lab.gallery():
            self.assertTrue(record["persistent"])
            self.assertEqual(record["astranomy"]["history_mode"], "codex_thread")
            first, retry = record["turns"]
            self.assertEqual(first["context"]["instruction"], "task")
            self.assertEqual(retry["context"]["last_rejection"], first["rejected"])
            self.assertNotIn("instruction", retry["context"])
            self.assertNotIn("prior_replies", retry["context"])
            self.assertEqual(len(retry["images"]), 3)
            self.assertEqual(retry["context"]["image_steps"], [0])
        self.assertTrue(all(session is not self.lab.planners["C"] for session in sessions))

    def test_thread_guards_validate_matrix_before_scheduling(self):
        self.shirt()
        self.lab.planners["C"] = Codex("offline")
        for models, names, enabled in ((["C"], ["agentic", "agentic-text"], True),
                                       (["C", "A"], ["agentic"], True), (["C"], ["direct"], "true")):
            with self.assertRaises(ValueError):
                self.lab.start(self.lab.session, "task", models, compare=True, presets=names, persistent=enabled)
        self.lab.new_session("real")
        with self.assertRaises(ValueError):
            self.lab.start(self.lab.session, "task", ["C"], persistent=True)
        self.assertFalse(self.lab.busy)
        self.assertFalse(self.devices)

    def test_matrix_is_validated_in_full_before_first_session_reset(self):
        self.shirt()
        before = self.lab.snapshot()
        for presets, repeats in (([], 1), (["amp1", "amp1"], 1), (["direct", "agentic-tools"], 1),
                                 ("direct", 1), (["amp1", None], 1), ([{}], 1), (["direct", "amp1"], 8)):
            with self.subTest(presets=presets), self.assertRaises(ValueError):
                self.lab.start(self.lab.session, "test", ["A", "B"], repeats, True, presets)
        with self.assertRaises(ValueError):
            self.lab.start(self.lab.session, "test", ["A"], presets=["amp1"])
        with self.assertRaises(ValueError):
            self.lab.new_session("sim", "shirt", ["held"], "amp1-rgb")
        self.assertEqual(self.lab.snapshot(), before)
        self.assertEqual(self.devices, [])
        self.lab.new_session("real")
        with self.assertRaises(ValueError):
            self.lab.start(self.lab.session, "test", ["A"], compare=True, presets=["direct", "amp1"])
        with self.assertRaises(ValueError):
            self.lab.new_session("real", preset="amp1-invalid")
        self.assertFalse(self.lab.busy)
        self.assertEqual(self.lab.mode, "real")

    def test_repeat_setup_model_order_and_fresh_sessions(self):
        self.shirt()
        setups = ["direct", "amp1", "agentic-text"]
        group = self.lab.start(self.lab.session, "  지시  ", ["A", "B"], repeats=2, compare=True, presets=setups)
        self.lab.future.result(10)
        self.assertFalse(self.lab.error, self.lab.error)
        records = sorted(self.lab.gallery(), key=lambda r: r["number"])
        self.assertEqual([(r["repeat"], r["preset"], r["model"]) for r in records],
                         [(repeat, p, m) for repeat in (1, 2) for p in setups for m in ("A", "B")])
        self.assertEqual(len({r["session"] for r in records}), 12)
        self.assertEqual(len(self.devices), 12)
        for i, r in enumerate(records, 1):
            self.assertEqual((r["group"], r["number"], r["total"]), (group, i, 12))
            self.assertEqual((r["scene"], r["fps"], r["instruction"]), ("shirt", 15, "지시"))
            self.assertEqual(r["status"], "no_action", r["error"])
            self.assertEqual(r["start_q"], records[0]["start_q"])
            self.assertEqual(r["turns"][0]["control_step"], 0)
            if r["preset"] == "amp1":
                self.assertEqual(r["turns"][0]["context"]["roles"], ["system","user"])
                self.assertEqual(r["turns"][0]["images"],[])
                self.assertEqual(r["amp1"]["model"], r["model"])
                self.assertNotIn("astranomy", r)
            else:
                self.assertEqual(r["astranomy"]["model"], r["model"])
                self.assertNotIn("prior_replies", r["turns"][0]["context"])
        summary = self.lab.summaries()
        self.assertEqual({r["study"] for r in summary}, {"baseline", "apple", "astranomy"})
        self.assertEqual(self.lab.snapshot()["live"]["number"], 12)
        self.assertEqual(self.lab.snapshot()["preset"], "agentic-text")
        rows = list(csv.DictReader(io.StringIO(self.lab.csv())))
        self.assertEqual({row["preset"] for row in rows}, set(setups))
        self.assertTrue(all(row["total"] == "12" for row in rows))

    def test_amp_tools_consume_calls_and_only_execute_moves(self):
        self.lab.new_session("sim", "shirt", preset="amp1-rgb")
        point = {"kind":"grip","hand":"left","values":[50]}
        planner = self.lab.planners["A"] = Mock(side_effect=[
            cell("show(ep.rgb('wrist_left')); show(ep.rgb('head'))"),
            cell(f"steps={[point]!r}; print(ep.preview(steps))"),
            cell("print(ep.execute(steps))"),done(),report()])
        device = self.devices[0]
        device.recording.return_value.freeze.return_value = dict(fps=15, motion_s=.2)
        self.lab.start(self.lab.session, "test", ["A"])
        self.lab.future.result(5)
        r, = self.lab.gallery()
        self.assertEqual(r["status"], "completed", r["error"])
        self.assertEqual(r["assessment"], "unsure")
        self.assertEqual([t["image_views"] for t in r["turns"]],[[],["wrist_left","head"],[],[],[]])
        self.assertEqual([t["control_step"] for t in r["turns"]], [0,0,0,1,1])
        self.assertEqual([t["plan"]["actions"] for t in r["turns"]],[[],[],[point],[],[]])
        self.assertEqual(planner.call_args_list[1].args[0]["messages"][-1]["role"],"tool")
        self.assertEqual(self.lab.robot.path.call_count, 2)
        device.execute.assert_called_once()
        self.assertEqual(self.lab.snapshot()["study"], "apple")

    def test_cancelling_stops_the_entire_matrix(self):
        self.shirt()
        entered = threading.Event()

        def planner(prompt, jpeg, stop, **kwargs):
            entered.set()
            stop.wait(5)
            raise Cancelled()

        self.lab.planners["A"] = planner
        group = self.lab.start(self.lab.session, "test", ["A", "B"], repeats=2, compare=True,
                               presets=["amp1-rgb", "agentic"])
        self.assertTrue(entered.wait(5))
        self.assertEqual(self.lab.snapshot()["live"]["total"], 8)
        self.assertEqual(self.lab.snapshot()["live"]["preset"], "amp1-rgb")
        with self.assertRaises(ValueError):
            self.lab.new_session("sim", "shirt", preset="direct")
        self.lab.control(group, "stop")
        self.lab.future.result(5)
        self.assertEqual([r["status"] for r in self.lab.gallery()], ["stopped"])
        self.assertEqual(len(self.devices), 1)

    def test_cli_repeated_presets(self):
        argv = ["agentic", "--preset", "direct", "--preset", "amp1", "--model", "A", "--model", "B",
                "--instruction", "test", "--repeats", "2"]
        with patch.object(sys, "argv", argv), patch.object(__main__, "codex_models", return_value=[]), \
                patch("vai_robotics.agentic.runtime.experiments.Experiments") as factory:
            lab = factory.return_value
            lab.error, lab.session, lab.gallery.return_value = "", "session", []
            self.assertEqual(__main__.main(), 0)
            lab.start.assert_called_once_with("session", "test", ["A", "B"], 2, compare=True,
                                              presets=["direct", "amp1"], persistent=False)
            lab.close.assert_called_once()
