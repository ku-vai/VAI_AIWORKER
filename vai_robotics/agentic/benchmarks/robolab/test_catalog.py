"""Catalog and session boundary tests. No Docker, GPU or model needed."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from . import catalog
from .read_tasks import read_tasks
from ...dashboard.server import make_app
from ...runtime.experiments import Experiments

TASK = "BananaInBowlTask"
ITEM = dict(id=TASK, instruction=dict(default="banana", specific="yellow banana"), tags=["semantics"])


class Catalog(unittest.TestCase):
    def test_only_registered_literal_tasks_are_exposed(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "examples.py").write_text("""
raise RuntimeError("catalog extraction must not execute scripts")
class BananaInBowlTask:
    instruction: dict = {"default":"banana","specific":"yellow banana","custom":"extra"}
    attributes = ["semantics"]
class ExtraTask:
    instruction = {"default":"extra"}
class NoDefault:
    instruction = {"vague":"not a supported task"}
""")
        items = read_tasks(root)
        self.assertNotIn("NoDefault", items)
        source = dict(tasks=items, assets=True, revision="test")
        with patch.object(subprocess, "run", return_value=Mock(returncode=0, stdout=json.dumps(source))):
            self.assertEqual(catalog.catalog()["tasks"], [ITEM])
            self.assertEqual(catalog.selection(TASK, 42, "specific"), dict(
                task=TASK, seed=42, variant="specific", task_instruction="yellow banana", task_revision="test"))
            with self.assertRaises(ValueError):
                catalog.selection(TASK, 0, "vague")

    def test_validation_precedes_docker(self):
        with patch.object(subprocess, "run") as run:
            for task, seed, variant in ((TASK, True, "default"), (TASK, 2**31, "default"),
                                        (TASK, -1, "default"), (TASK, 0, "anything"), ("--all", 0, "default")):
                with self.assertRaises(ValueError):
                    catalog.selection(task, seed, variant)
            run.assert_not_called()

    def test_unavailable_environment_is_nonfatal(self):
        with patch.object(subprocess, "run", side_effect=FileNotFoundError()):
            result = catalog.catalog()
            self.assertFalse(result["available"])
            self.assertTrue(result["reason"])
            self.assertFalse(result["tasks"])


class Sessions(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.lab = Experiments(root, {"test": Mock()}, robot_ip="192.0.2.1",
                               robot_factory=lambda: Mock(home=np.zeros(19)))
        self.addCleanup(self.lab.close)
        self.client = await self.enterAsyncContext(TestClient(TestServer(make_app(self.lab))))
        self.catalog = self.enterContext(patch.object(catalog, "catalog", return_value={
            "available": True, "tasks": [ITEM], "reason": "", "revision": "test"}))

    async def test_selection_and_switch_back(self):
        response = await self.client.get("/api/robolab")
        self.assertEqual((await response.json())["tasks"], [ITEM])
        headers = {"X-Agentic": "1"}
        session = dict(mode="sim", scene="robolab", task=TASK, seed=8, variant="specific", inputs=["image"])
        for bad in [dict(mode="real"), dict(scene="arm"), dict(inputs=["metrics"]), dict(preset="agentic-tools")]:
            response = await self.client.post("/api/session", json=session | bad, headers=headers)
            self.assertEqual(response.status, 400)
        response = await self.client.post("/api/session", json=session, headers=headers)
        state = await response.json()
        self.assertEqual(response.status, 200, state)
        self.assertEqual(state["task_instruction"], "yellow banana")
        self.assertEqual(state["inputs"], ["image"])
        self.assertIsNone(state["wrist_bounds_mm"])
        self.assertFalse(state["has_frame"])
        self.assertIsNone(self.lab.joint_stream.latest().q)
        self.assertEqual(self.catalog.call_count, 2)
        for extra in [dict(presets=["amp1","not-registered"], compare=True), dict(persistent=True)]:
            data = dict(session=state["session"], models=["test"], instruction="test") | extra
            self.assertEqual((await self.client.post("/api/run", json=data, headers=headers)).status, 400)
        self.lab.new_session("sim")
        self.assertNotIn("task", self.lab.snapshot())
        self.assertIsNotNone(self.lab.joint_stream.latest().q)
        self.assertFalse(self.lab.busy)

    async def test_turn_distinguishes_current_attachments_from_earlier_thread(self):
        trial = "f"*32
        folder = self.lab.root / trial
        folder.mkdir()
        (folder / "policy-1-wrist.jpg").write_bytes(b"new")
        first = dict(images=["policy-0-left.jpg","policy-0-right.jpg"], raw=dict(thread_id="test", input="earlier"))
        second = dict(images=["policy-1-wrist.jpg"], raw=dict(input="now"))
        self.lab.records[trial] = dict(id=trial, turns=[first, second], persistent=True, inputs=["image"])
        detail = await (await self.client.get(f"/api/trials/{trial}/turns/2")).json()
        self.assertEqual(detail["thread"], dict(id="test", earlier_turns=1, earlier_images=2))
        self.assertEqual(detail["turn"], second)
