"""Policy and export checks that need neither RoboLab nor a model account."""
import json
from pathlib import Path
import shlex
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from vai_robotics.agentic.research.astranomy.presets import AGENTIC, DIRECT, PRESETS, SEEDS, local_preset
from vai_robotics.agentic.runtime.planners import Codex
from vai_robotics.agentic.simulations.shirt.control import SHIRT_SCHEMA
from vai_robotics.agentic.research.astranomy.native import SUITES, catalog, commands, policy_args, script
from vai_robotics.agentic.research.astranomy.sg2 import Policy, prompt, schema, select_history


class Export(unittest.TestCase):
    def test_registry_and_suites(self):
        data = catalog()
        self.assertEqual(len(data["presets"]), 34)
        self.assertEqual(sum(p["local"] for p in data["presets"]), 21)
        self.assertEqual(len(set(SUITES["ablation30"])), 30)
        self.assertEqual(len(set(data["tasks"])), 120)
        self.assertEqual(tuple(data["seeds"]), tuple(range(5)))
        for task, count in [("ablation30", 150), ("full120", 600)]:
            jobs = list(commands("direct", task))
            self.assertEqual(len(jobs), count)
            self.assertEqual(len({j[j.index("--output-folder-name")+1] for j in jobs}), count)
        for preset in PRESETS:
            export = script(preset, "YogurtInBowlTask")
            lines = [shlex.split(line) for line in export.splitlines() if not line.startswith("#")][1:]
            self.assertEqual([int(parts[parts.index("--seed")+1]) for parts in lines], list(SEEDS))
        for name, task in (("direct", "../x"), ("x", "full120"), ("agentic-demo", "ablation30")):
            with self.assertRaises(ValueError):
                script(name, task)

    def test_runner_overrides_release_defaults(self):
        flags = " ".join(policy_args(DIRECT))
        for option in ("--min-action-horizon 3", "--action-horizon 15", "--history-offsets 14 7 0",
                       "--max-completion-tokens 8192", "--model gpt-6-astra", "--image-max-side 384"):
            self.assertIn(option, flags)
        self.assertIn("--persistent-history", policy_args(AGENTIC))
        flags = " ".join(policy_args(PRESETS["agentic-recent"]))
        for option in ("--no-persistent-history", "--history-text sampled", "--history-offsets 30 15 0",
                       "--image-size 384", "--explicit-planning", "--motion-feedback", "--no-optional-tools"):
            self.assertIn(option, flags)
        self.assertIn("--no-decomposition-scaffolding", policy_args(PRESETS["agentic-discourage"]))
        orchestrated = script("orchestrated", "YogurtInBowlTask", [0])
        self.assertIn("Cosmos3RolloutTools.image_size = 384", orchestrated)
        self.assertIn("--student-action-horizon 15", orchestrated)

    def test_export_is_download_only(self):
        with patch("vai_robotics.agentic.research.astranomy.native.subprocess.run") as run:
            data = script("direct", "BlocksInBinTask", [3], model='my model; echo hi')
            self.assertEqual(shlex.split(data.splitlines()[-1])[1:], next(commands(
                "direct", "BlocksInBinTask", [3], model='my model; echo hi')))
            run.assert_not_called()


class SG2Policy(unittest.TestCase):
    def test_preset_scope(self):
        for preset, mode, scene in [("direct-dense", "real", "arm"), ("direct", "sim", "arm"),
                                    ("direct-joint", "sim", "shirt"), ("agentic-tools", "sim", "shirt"),
                                    ("orchestrated", "sim", "shirt"), ([], "sim", "shirt")]:
            with self.assertRaises(ValueError):
                local_preset(preset, mode, scene)
        self.assertIs(local_preset("direct", "sim", "shirt"), DIRECT)
        self.assertIs(local_preset("direct", "real", "arm"), DIRECT)
        self.assertNotIn("223 mm", prompt(PRESETS["direct-camera"]))
        self.assertNotIn("Pinhole", prompt(PRESETS["direct-gripper"]))
        self.assertNotIn("hold_steps", json.dumps(schema(DIRECT)))
        self.assertIn("hold_steps", json.dumps(schema(AGENTIC)))
        self.assertIn("seconds", json.dumps(SHIRT_SCHEMA))

    def test_control_step_history(self):
        self.assertEqual(select_history(DIRECT, [], 0), ([0], []))
        self.assertEqual(select_history(DIRECT, [], 8), ([1, 8], []))
        self.assertEqual(select_history(PRESETS["direct-dense"], [], 30), ([1, 9, 16, 23, 30], []))
        turns = [dict(control_step=t) for t in [0, 5, 12, 20, 25, 33]]
        self.assertEqual(select_history(AGENTIC, turns, 36), ([0, 5, 12, 20, 25, 33, 36], turns))
        self.assertEqual(select_history(PRESETS["agentic-text"], turns, 36), ([36], turns))
        self.assertEqual(select_history(PRESETS["agentic-visual"], turns, 36), ([0, 5, 12, 20, 25, 33, 36], []))
        self.assertEqual(select_history(PRESETS["agentic-recent"], turns, 36), ([6, 21, 36], [turns[1], turns[3]]))
        self.assertEqual(select_history(PRESETS["agentic-recent-images"], turns, 36), ([6, 21, 36], turns))

    def test_agentic_channels_and_tracking(self):
        device = Mock(frames=[(0., np.zeros(19), None)]*6)
        device.view.policy_views.return_value = ([b"l", b"r", b"w"], {}, {})
        tips = {"left": [380, 260, 100, 100], "right": [380, -260, 100, 0]}
        turn = dict(control_step=0, proposal={"message": "prior"}, plan={"actions": [tips]},
                    actual=[dict(fingertips=tips, held=["left"])], context={"hidden": 1})
        record = dict(turns=[turn], instruction="go", joint_names=[])
        with tempfile.TemporaryDirectory() as folder:
            for name in ("agentic", "agentic-visual", "agentic-text", "agentic-no-feedback"):
                p = PRESETS[name]
                ctx, images, _ = Policy(p, Path(folder)).observe(record, device, 30)
                self.assertEqual(len(images), 3 if name == "agentic-text" else 6)
                self.assertEqual("prior_replies" in ctx, name != "agentic-visual")
                self.assertEqual("tracking" in ctx, p.feedback)
                self.assertEqual([s["control_step"] for s in ctx["proprioception"]], [5])
                for key in ("joints", "hidden", "held"):
                    self.assertNotIn(key, json.dumps(ctx))

    def test_eef_frame_conversion_and_holds(self):
        rotation = [[0,-1,0],[1,0,0],[0,0,1]]
        state = {"eef": {h: dict(tip_mm=[350, 0, 60], rotation=rotation) for h in ("left", "right")}}
        row = dict(left=[5,0,0,1], right=[-5,0,0,0])
        reply = dict(message="test", assessment="acting", actions=[row]*3)
        for p, y in (("direct-relative", 5), ("direct-delta", 15)):
            plan = Policy(PRESETS[p], None).decode(reply, 3, state)
            self.assertEqual(plan["actions"][-1]["left"], [350,y,60,100])
            self.assertEqual(plan["actions"][-1]["right"], [350,-y,60,0])
            self.assertEqual(plan["actions"][0]["seconds"], 1/15)
        row = dict(left=[450,0,60,0], right=[350,0,60,0])
        self.assertEqual(Policy(DIRECT, None).decode({**reply, "actions": [row]*3}, 3, state)
                         ["actions"][-1]["left"][0], 410)
        action = {**row, "hold_steps": 5}
        self.assertEqual(Policy(AGENTIC, None).decode({**reply, "actions": [action]}, 1, state)
                         ["actions"][0]["seconds"], 5/15)
        for p, rows in [(DIRECT,[row]), (AGENTIC,[row]), (AGENTIC,[{**row,"hold_steps":True}]),
                        (AGENTIC,[{**row,"hold_steps":6}]), (DIRECT,[{**row,"left":[350,0,60,.5]}]*3)]:
            with self.assertRaises(ValueError):
                Policy(p, None).decode({**reply, "actions": rows}, 3, state)

    def test_codex_attachment_sequence(self):
        with patch("vai_robotics.agentic.runtime.planners.subprocess.Popen") as proc:
            def spawn(cmd, cwd, **kwargs):
                names = [cmd[i+1] for i, c in enumerate(cmd) if c == "--image"]
                self.assertEqual([(cwd/name).read_bytes() for name in names], [b"l", b"r", b"w"])
                self.assertIn('model_reasoning_effort="xhigh"', cmd)
                (cwd/"answer.json").write_text("{}")
                return proc.return_value
            proc.side_effect = spawn
            child = proc.return_value.__enter__.return_value
            child.communicate.return_value = (None, b"")
            child.poll.return_value = child.returncode = 0
            Codex("test")("prompt", [b"l", b"r", b"w"], threading.Event(), effort="xhigh")
