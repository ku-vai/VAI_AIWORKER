"""Offline tests. No CLI login, camera sockets, physical robot or browser required."""
import json
import os
import pickle
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, patch

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import av
import cv2
import numpy as np

from vai_robotics.agentic.robots.sg2 import execution
from vai_robotics.agentic.robots.sg2 import manual
from vai_robotics.agentic.runtime import experiments
from vai_robotics.agentic.runtime.planners import Cancelled, ChatCompletions, Codex, DEFAULT_MODEL, validate_plan
from vai_robotics.agentic.simulations.shirt.control import SHIRT_SCHEMA, validate_waypoints
from vai_robotics.agentic.runtime.model_inputs import INPUT_OPTIONS, model_prompt
from vai_robotics.agentic.runtime.recording import FPS, motion_frames
from vai_robotics.agentic.dashboard.server import make_app
from package import safety_box
from package.fixed_quest_transport import SG2RobotFeedbackCache
from package.intent_sim_bridge import IntentSimBridge
from package.vr_buttons import BRINGUP_POSE

ALL_SHIRT = list(INPUT_OPTIONS["shirt"])
ALL_ARM = list(INPUT_OPTIONS["sim"])
MOVE = dict(kind="move", hand="both", values=[0, 0, 20])
GRIP = dict(kind="grip", hand="left", values=[5])
BACK = dict(kind="restore", hand="both", values=[])


def plan(*actions, again=False):
    return dict(actions=list(actions), message="test", observe_again=again)


def waypoints(*points):
    return dict(actions=list(points), message="test", assessment="acting" if points else "satisfied")


class Inputs(unittest.TestCase):
    def test_cloth_interface_only_accepts_bounded_numeric_setpoints(self):
        a = dict(left=[387, 250, 95, 42], right=[400, -270, 130, 12], seconds=.5)
        validate_waypoints(waypoints(a), 1)
        validate_waypoints(waypoints(), 0)
        for bad in (MOVE, dict(kind="sleeves", hand="both", values=[]), dict(a, extra=0),
                    dict(a, left=[380, 220, 90]), dict(a, right=[380, -210, 10, 101]),
                    dict(a, left=[380, False, 23, 99]), dict(a, seconds=float("nan")),
                    dict(a, seconds=0), dict(a, left=[380, 210, -1, 99])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_waypoints(waypoints(bad), 1)
        with self.assertRaises(ValueError):
            validate_waypoints(waypoints(a), 0)
        with self.assertRaises(ValueError):
            validate_plan(plan(a))  # No cloth control in REAL.

    def test_only_bounded_actions(self):
        validate_plan(plan(MOVE, GRIP, BACK))
        validate_plan(plan(*[MOVE]*24), 24)
        with self.assertRaises(ValueError):
            validate_plan(plan(*[MOVE]*25), 24)
        for bad in (
            [MOVE]*13, [dict(MOVE, hand="head")], [dict(MOVE, extra=True)],
            [dict(MOVE, values=[120, 1, 0])], [dict(MOVE, kind="launch")],
            [dict(MOVE, kind="rotate", values=[31, 0, 0])],
            [dict(GRIP, values=[float("nan")])], [dict(GRIP, values=[True])],
            [dict(GRIP, values=[101])], [dict(BACK, values=[0])],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_plan(plan(*bad))

    def test_codex_structured_isolation_and_cancel(self):
        reply = " \r\n" + json.dumps(plan(GRIP)) + "\r\n"

        def process(cmd, cwd, **kwargs):
            self.assertEqual(cmd[cmd.index("--model")+1], "gpt-6.3-astra")
            self.assertEqual(cmd[cmd.index("--sandbox")+1], "read-only")
            self.assertIn("--ephemeral", cmd)
            self.assertIn("shell_tool", cmd)
            self.assertNotIn("instruction", cmd)
            self.assertEqual((cwd/"scene.jpg").read_bytes(), b"jpeg")
            (cwd/"answer.json").write_bytes(reply.encode())
            return mock
        with patch("vai_robotics.agentic.runtime.planners.subprocess.Popen") as mock:
            mock.side_effect = process
            proc = mock.__enter__.return_value
            proc.communicate.return_value = None, b""
            proc.poll.return_value = proc.returncode = 0
            stop = threading.Event()
            raw = {}
            self.assertEqual(Codex(DEFAULT_MODEL)("instruction", b"jpeg", stop, raw=raw), plan(GRIP))
            self.assertEqual(raw, {"input": proc.communicate.call_args.kwargs["input"].decode(), "output": reply})
            stop.set()
            proc.poll.return_value = None
            with self.assertRaises(Cancelled):
                Codex(DEFAULT_MODEL)("instruction", b"jpeg", stop)
            proc.kill.assert_called_once()

    def test_camera_wire_format_and_no_pickle_execution(self):
        raw = pickle.dumps(dict(cam="head", data=b"a"*100000, format="jpeg", stereo=False, stamp=1.2))
        self.assertEqual(execution.camera_jpeg(raw, "head"), (b"a"*100000, 1.2))
        with self.assertRaises(ValueError):
            execution.camera_jpeg(pickle.dumps(str), "head")

    def test_amp1_camera_receivers_keep_only_primary_video_and_turn_wrists_upright(self):
        recorder = Mock()
        views = ["head", "wrist_left", "wrist_right"]
        device = execution.RealRobot(Mock(), "192.0.2.1", "head", recorder, model_views=views)
        picture = np.zeros((48, 96, 3), dtype=np.uint8)
        picture[:, :24] = 255  # Left edge of the horizontal sensor becomes the bottom.
        jpeg = cv2.imencode(".jpg", picture)[1].tobytes()
        for stream in (device.camera, *device.wrists.values()):
            raw = pickle.dumps(dict(cam=stream.name, data=jpeg, format="jpeg", stereo=False, stamp=1.))
            with patch.object(execution.zmq.Context, "instance") as context:
                sub = context.return_value.socket.return_value.__enter__.return_value
                sub.poll.side_effect = [True, False]
                def receive():
                    stream.done.set()
                    return raw
                sub.recv.side_effect = receive
                stream._run()
            self.assertIsNone(stream.error)
            if stream.name == "head":
                self.assertEqual(stream.image(), jpeg)
            else:
                tile = cv2.imdecode(np.frombuffer(stream.image(), dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(tile.shape, (96, 48, 3))
                self.assertGreater(tile[-8:].mean(), 250)
                self.assertLess(tile[:8].mean(), 5)
        recorder.capture.assert_called_once_with(jpeg)
        device.close()

    def test_stale_wrist_blocks_commands_and_releases_receiver(self):
        device = execution.RealRobot(Mock(), "192.0.2.1", "head", Mock(), model_views=["head", "wrist_right"])
        device.q = np.zeros(19)
        device.camera.latest = (time.monotonic(), b"current")
        device.wrists["wrist_right"].latest = (time.monotonic()-2, b"stale")
        feedback = dict(ready=True, stream_id="A", bridge_id="B", owner_session_id=None, q=device.q)
        with patch.object(execution, "SafetyBoxClient") as factory:
            factory.return_value.receiver.latest.return_value = feedback
            with self.assertRaisesRegex(RuntimeError, "wrist_right"):
                device.execute([(0, device.q.copy())], 0, lambda: None, Mock())
            factory.return_value.step.assert_not_called()
            factory.return_value.close.assert_called_once()
        device.close()

    def test_chat_completions_contract(self):
        with patch("aiohttp.ClientSession") as factory:
            client = factory.return_value.__aenter__.return_value
            client.post = MagicMock()
            response = client.post.return_value.__aenter__.return_value
            response.status = 200
            reply = "  " + json.dumps(plan(MOVE), indent=2) + "\n"
            response.json = AsyncMock(return_value={"choices": [{"message": {"content": reply}}]})
            planner = ChatCompletions("vision", "http://localhost:8000/v1")
            raw = {}
            with patch.dict(os.environ, AI_WORKER_API_KEY="test-api-key"):
                actual = planner("prompt", b"jpeg", threading.Event(), raw=raw)
            self.assertEqual(actual, plan(MOVE))
            self.assertEqual(client.post.call_args.args[0], "http://localhost:8000/v1/chat/completions")
            payload = client.post.call_args.kwargs["json"]
            self.assertEqual(payload["model"], "vision")
            self.assertEqual(payload["messages"][0]["content"][1]["type"], "image_url")
            text = payload["messages"][0]["content"][0]["text"]
            self.assertIn("JSON schema", text)
            self.assertEqual(raw, {"input": text, "output": reply})
            self.assertNotIn("test-api-key", json.dumps(raw))
            self.assertNotIn("reasoning_effort", payload)
            planner("prompt", [b"l", b"r", b"w"], threading.Event(), effort="medium")
            payload = client.post.call_args.kwargs["json"]
            self.assertEqual((payload["max_completion_tokens"], payload["reasoning_effort"]), (8192, "medium"))
            self.assertEqual(len(payload["messages"][0]["content"]), 4)
        with patch("aiohttp.ClientSession") as factory:
            client = factory.return_value.__aenter__.return_value
            client.post = MagicMock()
            client.post.return_value.__aenter__.return_value = response
            planner("text only", None, threading.Event())
            parts = client.post.call_args.kwargs["json"]["messages"][0]["content"]
            self.assertEqual([p["type"] for p in parts], ["text"])

    def test_codex_omits_image_argument_and_file_when_disabled(self):
        with patch("vai_robotics.agentic.runtime.planners.subprocess.Popen") as popen:
            def launch(cmd, cwd, **kwargs):
                self.assertNotIn("--image", cmd)
                self.assertFalse((cwd/"scene.jpg").exists())
                (cwd/"answer.json").write_text(json.dumps(plan()))
                return popen.return_value
            popen.side_effect = launch
            proc = popen.return_value.__enter__.return_value
            proc.communicate.return_value = None, b""
            proc.poll.return_value = proc.returncode = 0
            self.assertEqual(Codex(DEFAULT_MODEL)("instruction", None, threading.Event()), plan())

    def test_idle_gaps_gripper_and_encoder_noise(self):
        q = np.zeros(19)
        noise = q.copy()
        noise[4] = .001
        closed = q.copy()
        closed[-1] = .01
        samples = [(0, q, 0), (.1, noise, 0), (2, q, 0), (2.1, closed, 0),
                   (8, closed, 1), (8.1, q, 1)]
        frames = motion_frames(samples, True)
        self.assertTrue(frames)
        self.assertGreaterEqual(min(frames), 2*FPS)
        self.assertNotIn(5*FPS, frames)
        self.assertIn(8*FPS, frames)
        self.assertFalse(motion_frames(samples[:2], True))


class TrialMedia(unittest.IsolatedAsyncioTestCase):
    async def test_only_recorded_observations_are_available(self):
        from aiohttp.test_utils import TestClient, TestServer

        with tempfile.TemporaryDirectory() as directory:
            trial = "b"*32
            lab = Mock(root=Path(directory), records={trial: {"turns": [{"images": ["policy-0-left.jpg"]}]}})
            folder = lab.root / trial
            folder.mkdir()
            for name in ("observation-1.jpg", "observation-2.jpg", "observation-01.jpg", "secret.jpg",
                         "policy-0-left.jpg", "policy-0-right.jpg"):
                (folder / name).write_bytes(name.encode())
            async with TestClient(TestServer(make_app(lab))) as client:
                response = await client.get(f"/media/{trial}/observation-1.jpg")
                self.assertEqual(response.status, 200)
                self.assertEqual(await response.read(), b"observation-1.jpg")
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                self.assertEqual((await client.get(f"/media/{trial}/policy-0-left.jpg")).status, 200)
                for name in ("observation-2.jpg", "observation-01.jpg", "secret.jpg", "policy-0-right.jpg"):
                    response = await client.get(f"/media/{trial}/{name}")
                    self.assertEqual(response.status, 404)
                response = await client.get("/api/astranomy/direct/YogurtInBowlTask")
                self.assertIn("attachment", response.headers["Content-Disposition"])
                self.assertIn("--history-offsets 14 7 0", await response.text())
                self.assertEqual((await client.get("/api/astranomy/direct/unknown")).status, 400)


class Trials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        # The notebook parser normally probes X11 via PyAutoGUI. CI renders offscreen.
        with patch("ri_motion_v5_package.mujoco_sim.parser.get_monitor_size", return_value=(1920, 1080)):
            cls.lab = experiments.Experiments(cls.directory.name, {}, robot_ip="192.0.2.1")

    @classmethod
    def tearDownClass(cls):
        cls.lab.close()
        cls.directory.cleanup()

    def setUp(self):
        self.lab.new_session("sim")

    def run_trial(self, planner, **kwargs):
        self.lab.planners = {"A": planner, "B": planner}
        if self.lab.mode == "real":
            kwargs["operator_token"] = "test-operator"
        group = self.lab.start(self.lab.session, "test", kwargs.pop("models", ["A"]), **kwargs)
        if self.lab.mode == "real":
            self.lab.control(group, "pulse", "test-operator")
        self.lab.future.result(60)
        self.assertFalse(self.lab.error, self.lab.error)
        return [r for r in self.lab.gallery() if r["group"] == group]

    def test_raw_io_survives_invalid_json_and_is_local_to_trial(self):
        invalid = " \r\n{ 잘못된 응답 }\n"
        with patch.object(Codex, "generate", return_value=invalid) as generate:
            r, = self.run_trial(Codex(DEFAULT_MODEL))
        self.assertEqual(r["status"], "failed")
        self.assertFalse(r["motion_s"])
        folder = self.lab.root / r["id"]
        turn = json.loads((folder / "result.json").read_text())["turns"][0]
        self.assertEqual(turn["raw"], {"input": generate.call_args.args[0], "output": invalid})
        self.assertEqual((folder / "observation-1.jpg").read_bytes(), generate.call_args.args[1])
        self.assertNotIn("plan", turn)
        self.assertNotIn("raw", self.lab.summaries()[0]["turns"][0])
        self.assertNotIn("raw", self.lab.snapshot()["live"])

    def test_default_policy_only_receives_image_and_fresh_joint_positions(self):
        lab = self.lab
        self.assertEqual(lab.snapshot()["inputs"], ["image", "joints"])
        planner = Mock(side_effect=[plan(GRIP, again=True), plan()])
        r, = self.run_trial(planner)
        self.assertEqual(r["status"], "completed", r["error"])
        for turn, call, q in zip(r["turns"], planner.call_args_list, (r["start_q"], r["end_q"]), strict=True):
            self.assertTrue(call.args[1].startswith(b"\xff\xd8"))
            self.assertEqual(turn["context"], {"instruction":"test","joints":dict(zip(r["joint_names"],q))})
            self.assertEqual(len(turn["context"]["joints"]), 19)
        self.assertNotEqual(r["start_q"], r["end_q"])
        self.assertEqual([t["count"] for t in lab.snapshot()["live"]["replies"]], [1, 0])

    def test_astranomy_replays_real_sg2_frames_and_resets_in_comparisons(self):
        lab = self.lab
        lab.new_session("real", preset="direct")
        self.assertEqual(lab.snapshot()["preset"], "direct")
        with self.assertRaises(ValueError):
            lab.new_session("sim", "shirt", ["metrics"], "direct")
        row = dict(left=[380, 290, 100, 0], right=[380, -290, 100, 0])
        replies = [json.dumps(waypoints(*([row]*15))), json.dumps(waypoints())]
        with patch("vai_robotics.agentic.simulations.shirt.view.ShirtView") as camera, \
                patch.object(Codex, "generate", side_effect=replies*2) as generate:
            camera.return_value.jpeg.return_value = lab.home
            poses = {name: {"tip_mm": [380, side*300, 100]} for name, side in (("left", 1), ("right", -1))}
            camera.return_value.policy_views.return_value = ([b"l", b"r", b"w"], {}, poses)
            lab.new_session("sim", "shirt", preset="direct")
            trials = self.run_trial(Codex(DEFAULT_MODEL), compare=True, models=["A", "B"])
        self.assertEqual(len(trials), 2)
        self.assertEqual(lab.snapshot()["preset"], "direct")
        for r in trials:
            self.assertEqual(r["status"], "completed", r["error"])
            self.assertEqual((r["preset"], r["fps"]), ("direct", 15))
            self.assertEqual(r["astranomy"]["model"], r["model"])
            self.assertEqual(r["turns"][0]["context"]["image_steps"], [0])
            turn = r["turns"][1]
            self.assertEqual(turn["context"]["image_steps"], [1, 8, 15])
            self.assertEqual(len(turn["images"]), 9)
            self.assertNotIn("cloth", turn["context"])
            self.assertNotIn("prior_replies", turn["context"])
            self.assertNotIn("seconds", r["turns"][0]["proposal"]["actions"][0])
            with np.load(lab.root/r["id"]/"trajectory.npz") as trajectory:
                for sample in turn["context"]["proprioception"]:
                    np.testing.assert_allclose(list(sample["joints"].values()),
                                               trajectory["q"][sample["control_step"]], atol=1e-6)
        self.assertEqual(generate.call_args.args[1], [b"l", b"r", b"w"]*3)
        self.assertEqual(generate.call_args.kwargs["effort"], "medium")
        self.assertIn(",direct,", lab.csv())
        lab.new_session("sim", "shirt")
        self.assertIsNone(lab.snapshot()["preset"])
        self.assertEqual(lab.shirt.shirt.fps, 25)

    def test_shirt_sensor_selection_filters_both_prompt_and_context(self):
        lab = self.lab
        with patch("vai_robotics.agentic.simulations.shirt.view.ShirtView") as camera:
            camera.return_value.jpeg.return_value = lab.home
            lab.new_session("sim", "shirt")
            with patch.object(lab.shirt, "state", side_effect=AssertionError("hidden cloth state")):
                r, = self.run_trial(Mock(return_value=waypoints()))
            self.assertEqual(r["status"], "no_action")
            self.assertEqual(set(r["turns"][0]["context"]), {"instruction", "joints"})
            for word in ("simulat", "rows_mm", "metrics", "surface vertex", "95%", "rejected_batch"):
                self.assertNotIn(word, r["turns"][0]["raw"]["input"])
            lab.new_session("sim", "shirt", ["metrics"])
            planner = Mock(return_value=waypoints())
            r, = self.run_trial(planner)
            ctx = r["turns"][0]["context"]
            self.assertEqual(set(ctx), {"instruction", "cloth"})
            self.assertEqual(set(ctx["cloth"]), {"metrics"})
            self.assertNotIn("attached", ctx["cloth"]["metrics"])
            self.assertIsNone(planner.call_args.args[1])
            self.assertFalse((lab.root / r["id"] / "observation-1.jpg").exists())
            self.assertTrue((lab.root / r["id"] / "full.mp4").exists())
            self.assertNotIn("joints", r["prompt"])
            for invalid in (["unknown"], ["held","held"], "image", [False]):
                with self.assertRaises(ValueError):
                    lab.new_session("sim", "shirt", invalid)
            self.assertEqual(lab.snapshot()["inputs"], ["metrics"])

    def test_disabled_inputs_remain_disabled_across_comparisons(self):
        self.lab.new_session("sim", inputs=[])
        planner = Mock(return_value=plan())
        runs = self.run_trial(planner, models=["A", "B"], compare=True)
        for r in runs:
            self.assertEqual(r["inputs"], [])
            self.assertEqual(r["turns"][0]["context"], {"instruction":"test"})
        self.assertTrue(all(c.args[1] is None for c in planner.call_args_list))
        self.assertEqual(self.lab.snapshot()["inputs"], [])

    def test_raw_io_includes_rejected_proposal_and_final_assessment(self):
        replies = ['{"message":"거부","actions":[{}],"assessment":"acting"}\n',
                   '{ "assessment":"blocked", "actions":[], "message":"중지" }']
        with patch("vai_robotics.agentic.simulations.shirt.view.ShirtView") as camera, \
                patch.object(Codex, "generate", side_effect=replies) as generate:
            camera.return_value.jpeg.return_value = self.lab.home
            self.lab.new_session("sim", "shirt", ALL_SHIRT)
            r, = self.run_trial(Codex(DEFAULT_MODEL))
        self.assertEqual(r["status"], "no_action", r["error"])
        self.assertIn("rejected", r["turns"][0])
        self.assertEqual(r["assessment"], "blocked")
        for turn, call, output in zip(r["turns"], generate.call_args_list, replies, strict=True):
            self.assertEqual(turn["raw"], {"input": call.args[0], "output": output})
            self.assertEqual(json.loads(call.args[0].removeprefix(model_prompt("shirt", ALL_SHIRT))), turn["context"])
        self.assertNotIn("raw", r["turns"][1]["context"]["rejected_batch"])

    def test_arm_sim_and_real_have_separate_limits(self):
        self.lab.new_session("sim", inputs=ALL_ARM)
        self.assertEqual(self.lab.snapshot()["limits"], dict(steps=24, turns=8))
        planner = Mock(side_effect=[plan(GRIP, GRIP, GRIP, again=True)]*7 + [plan(GRIP, GRIP, BACK)])
        r, = self.run_trial(planner)
        self.assertEqual(r["status"], "completed", r["error"])
        self.assertEqual(r["limits"], self.lab.snapshot()["limits"])
        self.assertEqual(planner.call_count, 8)
        self.assertEqual(r["turns"][-1]["context"]["remaining_actions"], 3)
        self.lab.new_session("real")
        self.assertEqual(self.lab.snapshot()["limits"], dict(steps=120, turns=120))

    def test_shirt_can_use_all_64_waypoints_then_assess(self):
        lab = self.lab
        with patch("vai_robotics.agentic.simulations.shirt.view.ShirtView") as camera:
            camera.return_value.jpeg.return_value = lab.home
            lab.new_session("sim", "shirt", ALL_SHIRT)
            tips = lab.shirt.state()["fingertips"]
            points = [dict(left=tips["left"][:3]+[grip], right=tips["right"], seconds=.16)
                      for grip in (20, 30)]
            planner = Mock(side_effect=[waypoints(*(points*3))]*10 + [waypoints(*(points*2)), waypoints()])
            with patch.object(experiments.Recording, "_encode"):
                r, = self.run_trial(planner)
            self.assertEqual(r["status"], "completed", r["error"])
            self.assertEqual(r["limits"], dict(steps=64, turns=12))
            self.assertEqual(r["assessment"], "satisfied")
            self.assertEqual(planner.call_count, 12)
            self.assertEqual(len(r["turns"][-1]["context"]["executed"]), 64)
            self.assertEqual(r["turns"][-1]["context"]["remaining_actions"], 0)
            self.assertEqual(r["turns"][-1]["context"]["remaining_turns"], 1)
            self.assertEqual([s["step"] for s in r["spans"]], list(range(64)))

    def test_shirt_repeated_rejections_stop_before_assessment(self):
        lab = self.lab
        with patch("vai_robotics.agentic.simulations.shirt.view.ShirtView") as camera:
            camera.return_value.jpeg.return_value = lab.home
            lab.new_session("sim", "shirt", ALL_SHIRT)
            point = dict(left=[387, 250, 95, 42], right=[400, -270, 130, 12], seconds=.5)
            planner = Mock(return_value=waypoints(*[point]*65))
            r, = self.run_trial(planner)
            self.assertEqual(r["status"], "failed")
            self.assertEqual(planner.call_count, 11)
            self.assertTrue(all("rejected" in t and not t["context"]["executed"] for t in r["turns"]))
            self.assertFalse(r["motion_s"])

    def test_shirt_last_call_is_assessment_only_even_with_unused_steps(self):
        lab = self.lab
        with patch("vai_robotics.agentic.simulations.shirt.view.ShirtView") as camera:
            camera.return_value.jpeg.return_value = lab.home
            lab.new_session("sim", "shirt", ALL_SHIRT)
            tips = lab.shirt.state()["fingertips"]
            point = dict(left=tips["left"][:3]+[20], right=tips["right"], seconds=.16)
            planner = Mock(return_value=waypoints(point))
            r, = self.run_trial(planner)
            self.assertEqual(planner.call_count, 12)
            self.assertEqual(r["status"], "failed")
            last = r["turns"][-1]
            self.assertEqual(len(last["context"]["executed"]), 11)
            self.assertEqual(last["context"]["remaining_actions"], 0)
            self.assertIn("rejected", last)
            self.assertNotIn("actual", last)

    def test_reobserve_and_encode_with_gap(self):
        self.lab.new_session("sim", inputs=ALL_ARM)
        def model(prompt, jpeg, stop):
            self.assertTrue(jpeg.startswith(b"\xff\xd8"))
            context = json.loads(prompt.removeprefix(model_prompt("arm", ALL_ARM)))
            time.sleep(.32)
            if context["executed"]:
                self.assertEqual(context["executed"], [MOVE])
                return plan(BACK)
            return plan(MOVE, again=True)
        r, = self.run_trial(model)
        self.assertEqual(r["status"], "completed", r["error"])
        self.assertEqual(len(r["turns"]), 2)
        np.testing.assert_allclose(r["start_q"], r["end_q"], atol=1e-7)
        self.assertGreater(r["full_s"]-r["motion_s"], .45)
        self.assertEqual([s["step"] for s in r["spans"]], [0, 1])
        for variant in ("full", "motion"):
            with av.open(str(self.lab.root / r["id"] / (variant+".mp4"))) as container:
                frames = list(container.decode(video=0))
                self.assertEqual(len(frames), round(r[variant+"_s"]*FPS))
                self.assertGreater(np.max(np.abs(frames[0].to_ndarray().astype(float)-
                                                   frames[len(frames)//2].to_ndarray())), 10)
        previous = self.lab.snapshot()["gallery_cursor"]
        self.assertFalse(self.lab.gallery_changes(previous)["trials"])
        self.lab.rate(r["id"], "success")
        self.assertIn("success", self.lab.csv())
        updates = self.lab.gallery_changes(previous)
        self.assertFalse(updates["reset"])
        self.assertEqual([x["id"] for x in updates["trials"]], [r["id"]])
        self.assertEqual(updates["trials"][0]["rating"], "success")
        self.assertTrue(self.lab.gallery_changes("old-server.10")["reset"])
        self.assertEqual(self.lab.gallery_changes("")["trials"], self.lab.summaries())

    def test_cloth_waypoints_use_observation_and_keep_grip_across_turns(self):
        from vai_robotics.agentic.simulations.shirt.simulation import FPS as shirt_fps, TABLE
        lab = self.lab
        with self.assertRaises(ValueError):
            lab.new_session("real", "shirt")

        def model(prompt, jpeg, stop, *, schema):
            self.assertEqual(schema, SHIRT_SCHEMA)
            state = json.loads(prompt.removeprefix(model_prompt("shirt", ALL_SHIRT)))
            left, right = (state["fingertips"][side] for side in ("left", "right"))
            if not state["executed"]:
                x, y, _ = state["cloth"]["rows_mm"][2][0]
                return waypoints(dict(left=[x, y, 9, 20], right=right, seconds=.6),
                                 dict(left=[x, y, 9, 100], right=right, seconds=.32))
            if state["cloth"]["held"]["left"]:
                return waypoints(dict(left=[left[0], left[1], 73, 100], right=right, seconds=.4),
                                 dict(left=[left[0], left[1], 73, 15], right=right, seconds=.32))
            return waypoints()

        with patch("vai_robotics.agentic.simulations.shirt.view.ShirtView") as camera:
            camera.return_value.jpeg.return_value = lab.home
            lab.new_session("sim", "shirt", ALL_SHIRT)
            r, = self.run_trial(model)
            self.assertEqual(r["status"], "completed", r["error"])
            self.assertEqual(r["assessment"], "satisfied")
            self.assertEqual(len(r["turns"]), 3)
            self.assertEqual(r["turns"][0]["actual"][-1]["held"], ["left"])
            self.assertEqual(r["turns"][1]["actual"][-1]["held"], [])
            self.assertFalse(r["cloth_metrics"]["attached"])
            self.assertEqual(r["fps"], shirt_fps)
            self.assertEqual([s["step"] for s in r["spans"]], [0, 1, 2, 3])
            for t in r["turns"][:-1]:
                for cmd, actual in zip(t["plan"]["actions"], t["actual"], strict=True):
                    for hand in ("left", "right"):
                        np.testing.assert_allclose(cmd[hand], actual["fingertips"][hand], atol=1.)
            with np.load(lab.root / r["id"] / "trajectory.npz") as traj:
                self.assertTrue(np.all(np.diff(traj["t"]) > 0))
                self.assertGreater(traj["vertices"][:, :, 2].min(), TABLE)
                self.assertGreater(traj["vertices"][:, :, 2].max(), TABLE+.04)
                self.assertTrue(np.all(traj["q"][:,10:17] == traj["q"][0,10:17]))
            lab.new_session("sim", "shirt", ALL_SHIRT)
            self.assertEqual(lab.shirt.shirt.metrics()["reduction_pct"], 0.)

    def test_cloth_rejected_batch_never_moves_or_runs_a_fallback(self):
        lab = self.lab
        with patch("vai_robotics.agentic.simulations.shirt.view.ShirtView") as camera:
            camera.return_value.jpeg.return_value = lab.home
            lab.new_session("sim", "shirt", ALL_SHIRT)
            q = lab.shirt.q.copy()
            target = dict(left=[387, 250, 95, 42], right=[400, -270, 130, 12], seconds=.5)
            planner = Mock(side_effect=[waypoints(target), dict(waypoints(), assessment="blocked")])
            with patch.object(lab.robot, "check", side_effect=ValueError("Safety Box")):
                r, = self.run_trial(planner)
            self.assertEqual(r["status"], "no_action")
            self.assertFalse(r["motion_s"])
            self.assertIn("Safety Box", r["turns"][1]["context"]["rejected_batch"]["reason"])
            self.assertFalse(r["turns"][1]["context"]["executed"])
            np.testing.assert_array_equal(lab.shirt.q, q)
            self.assertEqual(lab.shirt.shirt.data.time, 0.)

    def test_compare_reset_history_and_isolation(self):
        self.lab.new_session("sim", inputs=ALL_ARM)
        planner = Mock(return_value=plan(GRIP))
        self.run_trial(planner)
        prior = self.lab.q.copy()
        followup, = self.run_trial(planner)
        self.assertTrue(followup["turns"][0]["context"]["history"])
        np.testing.assert_array_equal(prior, followup["start_q"])
        runs = self.run_trial(planner, models=["A", "B"], compare=True, repeats=2)
        self.assertEqual(len(set(r["session"] for r in runs)), 4)
        for r in runs:
            self.assertEqual(r["status"], "completed", r["error"])
            self.assertFalse(r["turns"][0]["context"]["history"])
            np.testing.assert_array_equal(r["start_q"], self.lab.robot.home)

    def test_bad_last_step_blocks_all_execution(self):
        record, = self.run_trial(Mock(return_value=plan(MOVE, dict(GRIP, values=[-1]))))
        self.assertEqual(record["status"], "failed")
        self.assertFalse(record["motion_s"])
        np.testing.assert_array_equal(self.lab.q, self.lab.robot.home)

    def test_guard_rejection(self):
        with patch.object(self.lab.robot.guard, "check",
                          return_value=dict(accepted=False, reason="collision_clearance")):
            r, = self.run_trial(Mock(return_value=plan(MOVE)))
        self.assertIn("collision_clearance", r["error"])
        self.assertFalse(r["motion_s"])

    def test_safety_box_rejects_entire_plan_before_sim_or_real_execution(self):
        # Both steps solve with IK. The second goes below the existing 950 mm limit.
        down = dict(MOVE, values=[-70, 0, -90])
        planner = Mock(return_value=plan(down, down))
        with patch.object(experiments.Simulation, "execute") as move:
            sim, = self.run_trial(planner)
            move.assert_not_called()
        self.lab.new_session("real")
        with patch.object(experiments, "RealRobot") as hardware:
            device = hardware.return_value
            device.q = self.lab.robot.home
            device.observe.return_value = (device.q, self.lab.home)
            real, = self.run_trial(planner)
            device.execute.assert_not_called()
        for record in (sim, real):
            self.assertEqual(record["status"], "failed")
            self.assertIn("Safety Box", record["error"])
            self.assertIn("950.00 mm", record["error"])
            self.assertEqual(record["motion_s"], 0)
            np.testing.assert_array_equal(record["start_q"], record["end_q"])

    def test_box_checks_between_valid_waypoints(self):
        robot = self.lab.robot
        a = robot.home.copy()
        a[0], a[3], a[10] = -.151, -.01, -.02
        b = a.copy()
        b[3], b[4] = .05, .4
        # Endpoints 954.2 and 953.8 mm, midpoint 947.2 mm.
        robot.check_safety_box(a)
        robot.check_safety_box(b)
        self.assertTrue(robot.guard.check(a, b)["accepted"])
        with self.assertRaisesRegex(ValueError, "Safety Box.*왼쪽 손목 Z"):
            robot.check(a, b)

    def test_uses_existing_right_wrist_box_before_planning(self):
        planner = Mock(return_value=plan(GRIP))
        with patch.dict(safety_box.SAFETY_BOX["right"], y=(-.20, np.inf)):
            record, = self.run_trial(planner)
        planner.assert_not_called()
        self.assertIn("오른쪽 손목 Y", record["error"])
        self.assertEqual(record["wrist_bounds_mm"]["right"]["y"], [-200., None])

    def test_final_command_and_feedback_faults_release_without_sending_motion(self):
        # This exercises the actual client interpolation and strict gate with no sockets.
        for cause in ("전송 명령", "실측", "FK error"):
            with self.subTest(cause=cause):
                q = self.lab.robot.home.copy()
                q[0] = -.15  # Initial wrist Z is 950.6 mm.
                target = q.copy()
                target[3] += .01
                joints = execution.make_joint_groups(target)
                bridge = IntentSimBridge(q)
                bridge.send = Mock(wraps=bridge.send)
                client = execution.SafetyBoxClient(self.lab.robot, receiver=Mock(), publisher_factory=lambda: bridge)

                def tick(t):
                    return client.step(joints, enabled=True, now=t, feedback=bridge.latest(t))

                try:
                    self.assertEqual(tick(10.)["state"], "ARMING")
                    self.assertEqual(tick(10.01)["state"], "ACTIVE")  # stationary baseline
                    if cause == "실측":
                        bridge.q[3] += .002
                    if cause == "FK error":
                        with patch.object(safety_box, "wrist_safety_box_violations",
                                          side_effect=RuntimeError(cause)):
                            result = tick(10.02)
                    else:
                        result = tick(10.02)
                    self.assertEqual(result["state"], "FAULT")
                    self.assertIn(cause, result["reason"])
                    packets = [c.args[0] for c in bridge.send.call_args_list]
                    self.assertEqual([p["mode"] for p in packets], ["arm", "command", "stop"])
                    self.assertEqual(packets[1]["joints"], execution.make_joint_groups(q))
                    self.assertIsNone(bridge.gate.owner_session_id)
                finally:
                    client.close()

    def test_stopping_cancels_batch_and_blocks_overlapping_session(self):
        started = threading.Event()
        def planner(prompt, frame, stop):
            started.set()
            stop.wait(3)
            raise Cancelled()
        self.lab.planners = {"A": planner}
        group = self.lab.start(self.lab.session, "test", ["A"], repeats=3, compare=True)
        self.assertTrue(started.wait(3))
        with self.assertRaises(ValueError):
            self.lab.new_session("real")
        self.lab.control(group, "stop")
        self.lab.future.result(5)
        records = [r for r in self.lab.gallery() if r["group"] == group]
        self.assertEqual([r["status"] for r in records], ["stopped"])
        self.assertFalse(records[0]["motion_s"])

    def test_manual_bringup_checks_sg2_and_strict_gate_including_lift_and_head(self):
        session = self.lab.new_session("real", preset="amp1-rgb")
        original = self.lab.snapshot()
        for arms in (False, True):
            q = self.lab.robot.home.copy()
            q[:3] = [-.005, .64, .15]
            if arms:
                q[6] -= .04
                q[13] += .03
                q[-2:] = [.05, .03]
            bridge = IntentSimBridge(q)
            feedback = Mock()
            feedback.latest = lambda: bridge.latest(time.monotonic())
            del feedback.cache
            publisher = Mock(send=Mock(wraps=bridge.send))
            with self.subTest(arms=arms), patch.object(execution, "Camera"), \
                    patch.object(execution.RealRobot, "open"), \
                    patch("package.robot_client.SG2RobotStateReceiver") as receiver, \
                    patch("package.robot_client.SG2RobotCommandPublisher", return_value=publisher) as factory:
                receiver.return_value.start.return_value = feedback
                for expected in ("completed", "no_action"):
                    group = self.lab.bringup(session, operator_token="controller")
                    self.lab.control(group, "pulse", "controller")
                    self.lab.future.result(5)
                    state = self.lab.snapshot()
                    self.assertEqual(state["live"]["phase"], expected, state["error"])
                    for key in ("session", "inputs", "preset", "count", "encoding_count"):
                        self.assertEqual(state[key], original[key])
                    self.assertIsNone(bridge.gate.owner_session_id)
                factory.assert_called_once()
                publisher.close.assert_called_once()
                self.assertEqual(publisher.send.call_args.args[0]["mode"], "stop")
                target = np.array([BRINGUP_POSE.get(name, q[i]) for i, name in enumerate(execution.JOINT_NAMES)])
                np.testing.assert_allclose(bridge.q, target, atol=1e-7)
                self.assertAlmostEqual(bridge.q[2], .15)

    def test_reset_preserves_head_and_lift_and_does_not_change_policy_box(self):
        robot = self.lab.robot
        q = robot.home.copy()
        q[:3] = [-.004, .55, .17]
        q[-2:] = [.18, .25]
        box = json.dumps(safety_box.SAFETY_BOX)
        route = execution.FoldRoute(robot, q, lambda: None)
        self.assertEqual(len(route.segments), 4)
        for stage in route.segments:
            np.testing.assert_array_equal(stage.last[:3], q[:3])
            np.testing.assert_array_equal(stage.last[-2:], [0, 0])
            self.assertGreaterEqual(stage.desk_gap, .01)
            self.assertGreaterEqual(stage.arm_gap, .01)
        self.assertGreater(route.segments[2].summary()["wrist_y_abs_max_mm"], 690)
        self.assertLess(route.segments[3].summary()["wrist_z_min_mm"], 744)
        np.testing.assert_array_equal(route.segments[-1].last, manual.shutdown_target(q))
        self.assertFalse(np.array_equal(route.segments[-1].last, manual.bringup_target(q)))
        with self.assertRaisesRegex(ValueError, "손목 Y"):
            robot.check_safety_box(route.segments[1].last)
        with self.assertRaisesRegex(ValueError, "손목 Z"):
            robot.check_safety_box(route.segments[-1].last)
        self.assertEqual(json.dumps(safety_box.SAFETY_BOX), box)

    def test_reset_from_bringup_traverses_all_stages_with_the_strict_gate(self):
        robot = self.lab.robot
        q = robot.home.copy()
        q[:3] = [-.004, .55, .13]
        bridge = IntentSimBridge(q)

        class Clock:
            t = 1000.

            @classmethod
            def monotonic(cls):
                return cls.t

            @classmethod
            def sleep(cls, seconds):
                cls.t += seconds

        feedback = Mock()
        feedback.latest = lambda: bridge.latest(Clock.t)
        del feedback.cache
        publisher = Mock()
        publisher.send.side_effect = bridge.send
        publisher.subscription_ready.return_value = True
        device = execution.RealRobot(robot, "192.0.2.1", "head", Mock())
        device.camera = Mock()
        moves = []

        def progress(label):
            moves.append((label, bridge.q.copy()))

        with patch.object(execution, "time", Clock), patch.object(execution.robot_client, "time", Clock), \
                patch("package.robot_client.SG2RobotStateReceiver") as receiver, \
                patch("package.robot_client.SG2RobotCommandPublisher", return_value=publisher) as factory:
            receiver.return_value.start.return_value = feedback
            self.assertTrue(self.lab.pool.submit(device.reset_pose, lambda: None, progress).result(30))
            self.assertFalse(self.lab.pool.submit(device.reset_pose, lambda: None, progress).result(3))
        self.assertEqual([s for s, _ in moves], [f"{i}/4 · shutdown{i}" for i in range(1, 5)])
        planned = manual.shutdown_checkpoints(q)
        for measured, expected in zip([p for _, p in moves[1:]]+[bridge.q], [p for _, p in planned], strict=True):
            np.testing.assert_allclose(measured, expected, atol=1e-7)
        factory.assert_called_once()
        self.assertEqual(publisher.send.call_args.args[0]["mode"], "stop")
        self.assertIsNone(bridge.gate.owner_session_id)
        publisher.close.assert_called_once()

    def test_reset_releases_control_on_stale_bridge_with_fresh_joints(self):
        start = self.lab.robot.home.copy()
        bridge = IntentSimBridge(start)
        # The wire protocol requires UUIDs instead of the simulator's short labels.
        bridge.tracker.stream_id, bridge.gate.bridge_id = experiments.uid(), experiments.uid()
        receiver = Mock()
        receiver.cache = SG2RobotFeedbackCache()

        def latest():
            now = time.monotonic()
            packet = bridge.latest(now)
            # Once motion starts, deliver current joints with a delayed bridge heartbeat.
            delay = 0 if np.array_equal(bridge.q, start) else receiver.cache.timeout_s + .01
            state = packet["state"]
            state.update(bridge=packet["bridge"], bridge_age_s=delay)
            if delay:
                state["sent_at_s"] += delay
                state["source_time_s"] += delay
            receiver.cache.ingest(state, now)
            return receiver.cache.latest(now)

        receiver.latest = latest
        publisher = Mock()
        publisher.send.side_effect = bridge.send
        publisher.subscription_ready.return_value = True
        device = execution.RealRobot(self.lab.robot, "192.0.2.1", "head", Mock())
        device.camera = Mock()
        progress = Mock()
        with patch("package.robot_client.SG2RobotStateReceiver") as source, \
                patch("package.robot_client.SG2RobotCommandPublisher", return_value=publisher):
            source.return_value.start.return_value = receiver
            with self.assertRaisesRegex(RuntimeError, "stale_bridge_status"):
                self.lab.pool.submit(device.reset_pose, lambda: None, progress).result(5)
        progress.assert_called_once()
        self.assertTrue(progress.call_args.args[0].startswith("1/4"))
        modes = [call.args[0]["mode"] for call in publisher.send.call_args_list]
        self.assertEqual(modes.count("arm"), 1)
        self.assertEqual(modes[-1], "stop")
        self.assertIsNone(bridge.gate.owner_session_id)
        publisher.close.assert_called_once()

    def test_real_requires_operator_link_and_no_batch(self):
        self.lab.new_session("real")
        self.lab.planners = {"A": Mock(return_value=plan(MOVE))}
        with self.assertRaises(ValueError):
            self.lab.start(self.lab.session, "test", ["A"], compare=True, operator_token="test")
        with self.assertRaises(ValueError):
            self.lab.start(self.lab.session, "test", ["A"])
        with patch.object(experiments, "RealRobot") as cls:
            device = cls.return_value
            device.q = self.lab.robot.home
            device.observe.return_value = (device.q, self.lab.home)
            group = self.lab.start(self.lab.session, "test", ["A"], operator_token="test")
            with self.assertRaises(ValueError):
                self.lab.control(group, "pulse", "stale")
            device.execute.assert_not_called()
            self.lab.control(group, "pulse", "test")
            self.lab.future.result(5)
            device.execute.assert_called_once()
            device.close.assert_called_once()


class RealLoop(unittest.TestCase):
    def test_reset_preflights_last_stage_before_requesting_control(self):
        device = execution.RealRobot(Mock(), "192.0.2.1", "head", Mock())
        q = np.zeros(19)
        with patch.object(device, "observe", return_value=(q, b"frame")), \
                patch("vai_robotics.agentic.robots.sg2.shutdown.route.Clearance"), \
                patch.object(execution.FoldRoute, "_segment",
                             side_effect=[Mock(), Mock(), Mock(), ValueError("책상 보호 구역")]) as guard, \
                patch.object(execution, "SafetyBoxClient") as client:
            with self.assertRaisesRegex(ValueError, "Reset 4/4 .*책상 보호 구역"):
                device.reset_pose(lambda: None, Mock())
            self.assertEqual(guard.call_count, 4)
            client.assert_not_called()
        with self.assertRaises(ValueError):
            validate_plan(plan(dict(kind="reset", hand="both", values=[])))

    def test_bringup_rejects_blocked_path_before_arming_and_is_not_a_model_action(self):
        device = execution.RealRobot(Mock(), "192.0.2.1", "head", Mock())
        device.robot.check.side_effect = ValueError("Safety Box")
        with patch.object(device, "observe", return_value=(np.zeros(19), b"frame")), \
                patch.object(execution, "SafetyBoxClient") as client:
            with self.assertRaisesRegex(ValueError, "Safety Box"):
                device.bringup(lambda: None, Mock())
            client.assert_not_called()
        with self.assertRaises(ValueError):
            validate_plan(plan(dict(kind="bringup", hand="both", values=[])))

    def test_next_observation_waits_for_own_release_without_sending_a_command(self):
        device = execution.RealRobot(Mock(), "192.0.2.1", "head", Mock())
        device.camera = Mock()
        device.q = np.zeros(19)
        first = dict(ready=True, stream_id="A", bridge_id="B", owner_session_id=None, q=device.q)
        measured = device.q.copy()
        measured[-1] = .01
        move, observe = Mock(session_id="own", sequence=2), Mock()
        move.receiver.latest.return_value = first
        move.step.return_value = dict(state="ACTIVE", q_command=measured, acknowledged_seq=1,
                                      feedback=dict(first, q=measured, owner_session_id="own"))
        released = measured.copy()
        released[-1] += .001
        observe.receiver.latest.side_effect = [dict(first, owner_session_id="own"), dict(first, q=released)]
        with patch.object(execution, "SafetyBoxClient", return_value=move), \
                patch.object(execution.robot_client,"SG2RobotStateSubscriber",return_value=observe):
            device.execute([(0, measured)], 0, lambda: None, Mock())
            pose, _ = device.observe(lambda: None)
        move.close.assert_called_once()
        np.testing.assert_array_equal(pose, released)
        self.assertEqual(observe.receiver.latest.call_count, 2)
        observe.step.assert_not_called()
        observe.close.assert_called_once()
        self.assertIsNone(device._releasing)

    def test_owner_change_release_timeout_and_stop_never_allow_an_owned_observation(self):
        client = Mock()
        own = dict(ready=True, owner_session_id="own")
        client.receiver.latest.side_effect = [own, dict(own, owner_session_id="external")]
        with self.assertRaisesRegex(RuntimeError, "다른 제어기"):
            execution.ready(client, lambda: None, releasing="own")
        client.receiver.latest.side_effect = None
        client.receiver.latest.return_value = own
        with self.assertRaisesRegex(RuntimeError, "다른 제어기"):
            execution.ready(client, lambda: None)
        with patch.object(execution.time, "monotonic", side_effect=[0., 3.1]):
            with self.assertRaisesRegex(RuntimeError, "제어권 해제"):
                execution.ready(client, lambda: None, releasing="own")
        with self.assertRaises(Cancelled):
            execution.ready(client, Mock(side_effect=[None, Cancelled()]), releasing="own")
        client.step.assert_not_called()

    def test_stop_during_final_safety_check_only_allows_release(self):
        # In-process bridge, no transport. Cancel between the pose check and the send.
        q = np.zeros(19)
        q[6] = q[13] = -1.5708
        bridge = IntentSimBridge(q)
        feedback = Mock()
        feedback.latest = lambda: bridge.latest(time.monotonic())
        del feedback.cache
        device = execution.RealRobot(Mock(), "192.0.2.1", "head", Mock())
        device.q, device.camera = q, Mock()
        stop = threading.Event()
        modes = []
        original = bridge.send

        def record(packet):
            modes.append(packet["mode"])
            return original(packet)

        def safety(pose, source):
            if source == "전송 명령" and "command" in modes:
                stop.set()

        def check():
            if stop.is_set():
                raise Cancelled()

        device.robot.check_safety_box.side_effect = safety
        target = q.copy()
        target[-1] = .18
        bridge.subscription_ready = lambda ip: True
        with patch("package.robot_client.SG2RobotStateReceiver") as receiver, \
                patch("package.robot_client.SG2RobotCommandPublisher", return_value=bridge), \
                patch.object(bridge, "send", side_effect=record):
            receiver.return_value.start.return_value = feedback
            with self.assertRaises(Cancelled):
                device.execute([(0, target)], 0, check, Mock())
        self.assertEqual(modes[-2:], ["command", "stop"])
        self.assertEqual(modes.count("command"), 1)
        self.assertTrue(bridge.closed)
        self.assertIsNone(bridge.gate.owner_session_id)

    def test_strict_ack_and_release_with_in_process_robot(self):
        q = np.zeros(19)
        q[6] = q[13] = -1.5708
        bridge = IntentSimBridge(q)
        feedback = Mock()
        feedback.latest = lambda: bridge.latest(time.monotonic())
        del feedback.cache
        device = execution.RealRobot(Mock(), "192.0.2.1", "head", Mock())
        device.q = q
        device.camera = Mock()
        target = q.copy()
        target[-1] = .04
        bridge.subscription_ready = lambda ip: True
        with patch("package.robot_client.SG2RobotStateReceiver") as receiver, \
                patch("package.robot_client.SG2RobotCommandPublisher", return_value=bridge):
            receiver.return_value.start.return_value = feedback
            device.execute([(0, target)], 0, lambda: None, Mock())
        device.robot.check_safety_box.assert_called()
        self.assertTrue(bridge.closed)
        self.assertIsNone(bridge.gate.owner_session_id)
        self.assertAlmostEqual(device.q[-1], .04)

    def test_drift_prevents_arming(self):
        device = execution.RealRobot(Mock(), "192.0.2.1", "head", Mock())
        device.q = np.zeros(19)
        feedback = dict(ready=True, stream_id="A", bridge_id="B", owner_session_id=None, q=np.ones(19))
        with patch.object(execution, "SafetyBoxClient") as factory:
            factory.return_value.receiver.latest.return_value = feedback
            with self.assertRaisesRegex(RuntimeError, "시작 자세"):
                device.execute([(0, np.zeros(19))], 0, lambda: None, Mock())
            factory.return_value.step.assert_not_called()
            factory.return_value.close.assert_called_once()
