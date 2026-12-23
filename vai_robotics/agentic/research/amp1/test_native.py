"""Offline tests of the native Apple AMP1 runner. No model, GPU or ml-amp install needed."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch

from vai_robotics.agentic.research.amp1 import native as apple


def value(args, key):
    return args[args.index(key) + 1]


class AppleExport(unittest.TestCase):
    def test_catalog_and_all_script_argv(self):
        catalog = json.loads(json.dumps(apple.catalog()))
        self.assertEqual(len(catalog["tasks"]), 120)
        self.assertEqual(len(catalog["presets"]), len(apple.PRESETS))
        self.assertEqual(catalog["runs"], 10)
        destinations = set()
        for p in catalog["presets"]:
            self.assertEqual(p["variants"], len(p["harness"].split(",")))
            robolab = p["benchmark"] == "robolab"
            tasks = ("BananaInBowlTask", "ablation30", "full120") if robolab else ("default",)
            for task in tasks:
                with self.subTest(preset=p["id"], task=task):
                    script = apple.script(p["id"], task)
                    self.assertIn(catalog["revision"], script)
                    self.assertIn(catalog["benchmark_revisions"][p["benchmark"]], script)
                    args = shlex.split(script.splitlines()[-1])
                    self.assertEqual(args, apple.command(p["id"], task))
                    self.assertEqual(args[:6], ["uv", "run", "--frozen", "amp", "eval", p["benchmark"]])
                    self.assertEqual(value(args, "--model"), p["model"])
                    self.assertEqual(value(args, "--reasoning"), p["effort"])
                    self.assertEqual(value(args, "--prompt"), "amp1")
                    self.assertEqual(value(args, "--harness"), p["harness"])
                    self.assertNotIn(value(args, "--output"), destinations)
                    destinations.add(value(args, "--output"))
                    if robolab:
                        self.assertEqual(value(args, "--num-runs"), "10")
                        self.assertEqual(value(args, "--instruction-type"), p["instruction"])
                        self.assertEqual(value(args, "--task-set"), "benchmark")
                        self.assertNotIn("--seed", args)
                        if task == "full120":
                            self.assertNotIn("--task", args)
                        elif task == "ablation30":
                            self.assertEqual(len(set(value(args, "--task").split(","))), 30)
                        else:
                            self.assertEqual(value(args, "--task"), task)
                    else:
                        self.assertEqual(value(args, "--corpus"), p["corpus"])
                        self.assertNotIn("--num-runs", args)
                        self.assertNotIn("--task", args)
                        self.assertGreater(p["episodes"], 0)

    def test_paper_variants(self):
        task = "YogurtInBowlTask"
        basic = apple.command("amp1-basic", task)
        self.assertEqual(value(basic, "--model"), "opus-5.5")
        self.assertEqual(value(basic, "--reasoning"), "high")
        self.assertEqual(value(basic, "--harness"), "amp1_basic")
        self.assertEqual(value(apple.command("amp1-gemini", task), "--model"), "gemini-4-argon")
        self.assertEqual(value(apple.command("amp1-assistive", task), "--harness"),
                         "amp1_basic,amp1_assistive")
        self.assertEqual(value(apple.command("amp1-sensors", task), "--harness").count(","), 3)
        self.assertNotIn("--vision", apple.command("amp1-rgb", task))
        text = apple.command("amp1-text", task)
        self.assertEqual(value(text, "--vision"), "vdm_strict")
        self.assertEqual(value(text, "--vdm-model"), value(text, "--model"))
        dojo = apple.command("amp1-robodojo", "default")
        self.assertEqual(value(dojo, "--episodes"), "50")
        self.assertEqual(value(dojo, "--corpus"), "robodojo-seed2")

    def test_unregistered_inputs_and_incompatible_options(self):
        for name, task, runs in [
            ("unknown", "full120", None), ("amp1-basic", "default", None),
            ("amp1-basic", "../other", None), ("amp1-basic", "full120; echo bad", None),
            ("amp1-basic", "full120", False), ("amp1-basic", "full120", 0),
            ("amp1-robodojo", "default", 1), ("amp1-robosuite", "BananaInBowlTask", None),
        ]:
            with self.subTest(name=name, task=task, runs=runs), self.assertRaises(ValueError):
                apple.script(name, task, runs=runs)

    def test_cli_does_not_launch_by_default(self):
        with patch.object(apple.subprocess, "run") as run, redirect_stdout(io.StringIO()) as out:
            with patch("sys.argv", ["apple", "--runs", "1"]):
                apple.main()
            result = apple.command("amp1-basic", "BananaInBowlTask", runs=1)
            self.assertEqual(shlex.split(out.getvalue().splitlines()[-1]), result)
            self.assertNotEqual(value(result, "--output"),
                                value(apple.command("amp1-basic", "BananaInBowlTask"), "--output"))
            run.assert_not_called()

    def test_explicit_run_requires_separate_checkout(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(apple.subprocess, "run") as run:
            with patch("sys.argv", ["apple", "--preset", "amp1-libero", "--run", temp]):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    apple.main()
                run.assert_not_called()
                root = Path(temp).resolve()
                (root / "src/amp").mkdir(parents=True)
                for name in ("src/amp/cli.py", "pyproject.toml", "uv.lock"):
                    (root/name).touch()
                apple.main()
                run.assert_called_once_with(apple.command("amp1-libero", "default"), cwd=root, check=True)


class AppleDownload(unittest.IsolatedAsyncioTestCase):
    async def test_catalog_and_script_download_leave_session_untouched(self):
        from aiohttp.test_utils import TestClient, TestServer

        from vai_robotics.agentic.dashboard.server import make_app

        # No live session or experiment runner is needed for these read-only endpoints.
        async with TestClient(TestServer(make_app(None))) as client:
            response = await client.get("/api/apple")
            self.assertEqual(await response.json(), apple.catalog())
            for preset, task in (("amp1-basic", "YogurtInBowlTask"), ("amp1-libero", "default")):
                response = await client.get(f"/api/apple/{preset}/{task}")
                self.assertEqual(response.status, 200)
                self.assertIn("attachment", response.headers["Content-Disposition"])
                self.assertEqual(await response.text(), apple.script(preset, task))
            for path in ("amp1-basic/unknown", "amp1-libero/full120", "direct/ablation30"):
                self.assertEqual((await client.get("/api/apple/" + path)).status, 400)
