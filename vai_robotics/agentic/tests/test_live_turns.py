"""Read-only per-turn inspection before, during and after model inference."""
import asyncio
import base64
import json
import tempfile
import threading
import unittest
from unittest.mock import Mock

from aiohttp.test_utils import TestClient, TestServer
import cv2
import numpy as np

from vai_robotics.agentic.dashboard.server import make_app
from vai_robotics.agentic.runtime.experiments import Experiments
from vai_robotics.agentic.runtime.study_io import store_request
from vai_robotics.agentic.runtime.planners import ChatCompletions


class LiveTurns(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.jpeg = cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))[1].tobytes()
        robot = Mock(home=np.zeros(19))
        robot.render.return_value = self.jpeg
        robot.path.return_value = [(0, robot.home)]
        self.planner = ChatCompletions("offline", "http://localhost")
        self.planner.generate = Mock()
        self.lab = Experiments(root, {"offline": self.planner}, robot_factory=lambda: robot)
        self.addCleanup(self.lab.close)
        self.client = await self.enterAsyncContext(TestClient(TestServer(make_app(self.lab))))

    async def detail(self, trial, number=1):
        result = await self.client.get(f"/api/trials/{trial}/turns/{number}")
        self.assertEqual(result.status, 200)
        self.assertEqual(result.headers["Cache-Control"], "no-store")
        return await result.json()

    async def test_live_prompt_is_consistent_until_saved(self):
        entered = [threading.Event(), threading.Event()]
        release = [threading.Event(), threading.Event()]
        for event in release:
            self.addCleanup(event.set)
        move = dict(kind="restore", hand="both", values=[])
        replies = [dict(message="관찰", actions=[move], observe_again=True),
                   dict(message="완료", actions=[], observe_again=False)]

        def generate(text, jpeg, stop, schema):
            index = self.planner.generate.call_count - 1
            entered[index].set()
            if not release[index].wait(5):
                raise TimeoutError()
            return json.dumps(replies[index])

        self.planner.generate.side_effect = generate
        self.lab.start(self.lab.session, "관찰", ["offline"])
        self.assertTrue(await asyncio.to_thread(entered[0].wait, 3))
        state = await (await self.client.get("/api/state")).json()
        trial = state["live"]["id"]
        self.assertEqual(state["live"]["turn"], 1)
        self.assertNotIn("raw", json.dumps(state))
        self.assertNotIn("prompt", json.dumps(state))
        snapshot = self.lab.active_trial
        detail = await self.detail(trial)
        self.assertEqual(detail["turn"]["raw"], {"input": self.planner.generate.call_args.args[0]})
        self.assertIn("JSON schema", detail["turn"]["raw"]["input"])
        self.assertEqual(detail["schema"], self.planner.generate.call_args.args[3])
        self.assertEqual(detail["inputs"], ["image", "joints"])
        self.assertEqual(detail["turn"]["images"], ["observation-1.jpg"])
        response = await self.client.get(f"/media/{trial}/observation-1.jpg")
        self.assertEqual(await response.read(), self.jpeg)
        for name in ("result.json", "full.mp4", "motion.mp4", "joints.jsonl", "trajectory.npz",
                     "final.jpg", "poster.jpg", "policy-0-left.jpg", "observation-2.jpg"):
            (self.lab.root / trial / name).write_bytes(b"not published")
            self.assertEqual((await self.client.get(f"/media/{trial}/{name}")).status, 404)
        for number in ("0", "01", "2", "-1", "10000", "1.0"):
            self.assertEqual((await self.client.get(f"/api/trials/{trial}/turns/{number}")).status, 404)
        for invalid in ("x"*32, "a"*32, "a"*31, "%2E%2E%2F" + trial):
            self.assertEqual((await self.client.get(f"/api/trials/{invalid}/turns/1")).status, 404)
        release[0].set()
        self.assertTrue(await asyncio.to_thread(entered[1].wait, 3))
        self.assertNotIn("output", snapshot["turns"][0]["raw"])
        first = await self.detail(trial)
        self.assertEqual(first["turn"]["plan"], replies[0])
        self.assertEqual(first["turn"]["waypoints"][0]["q"], [0]*19)
        self.assertIn("motion_end", first["turn"])
        self.assertNotIn("turns", first)
        second = await self.detail(trial, 2)
        self.assertEqual(second["turn"]["images"], ["observation-2.jpg"])
        self.assertNotIn("output", second["turn"]["raw"])
        release[1].set()
        await asyncio.wrap_future(self.lab.future)
        self.assertIsNone(self.lab.active_trial)
        self.assertEqual(first, await self.detail(trial))
        self.assertEqual((await self.detail(trial, 2))["turn"]["plan"], replies[1])
        self.assertEqual((await self.client.get(f"/media/{trial}/result.json")).status, 200)

    async def test_disabled_images_are_never_published(self):
        self.lab.new_session("sim", inputs=[])
        self.planner.generate.return_value = json.dumps(dict(message="완료", actions=[], observe_again=False))
        self.lab.start(self.lab.session, "종료", ["offline"])
        await asyncio.wrap_future(self.lab.future)
        trial = self.lab.live["id"]
        self.assertIsNone(self.planner.generate.call_args.args[1])
        (self.lab.root / trial / "observation-1.jpg").write_bytes(self.jpeg)
        detail = await self.detail(trial)
        self.assertEqual(detail["turn"]["images"], [])
        self.assertEqual(detail["turn"]["context"], {"instruction": "종료"})
        self.assertEqual((await self.client.get(f"/media/{trial}/observation-1.jpg")).status, 404)

    async def test_policy_order_duplicates_missing_and_untrusted_files(self):
        trial = "c"*32
        folder = self.lab.root / trial
        folder.mkdir()
        names = ["policy-0-wrist.jpg", "policy-0-left.jpg", "policy-0-wrist.jpg"]
        for name in [*names, "observation-1.jpg", "observation-2.jpg", "secret.jpg"]:
            (folder / name).write_bytes(self.jpeg)
        (folder / "policy-0-right.jpg").symlink_to(folder / "secret.jpg")
        invalid = ["policy-1-left.jpg", "policy-0-right.jpg", "secret.jpg", "../secret.jpg"]
        turns = [dict(images=names + invalid, proposal={"a": 1}, actual=[2]), dict(images=[]), {}]
        record = dict(id=trial, inputs=["image"], astranomy={"policy": "direct"}, turns=turns)
        self.lab.records[trial] = record
        detail = await self.detail(trial)
        self.assertEqual(detail["astranomy"], record["astranomy"])
        self.assertEqual(detail["turn"], dict(images=names, proposal={"a": 1}, actual=[2]))
        self.assertEqual((await self.detail(trial, 2))["turn"]["images"], [])
        self.assertEqual((await self.detail(trial, 3))["turn"]["images"], [])
        self.assertEqual(turns[0]["images"], names + invalid)
        for name in [*invalid, "observation-1.jpg", "observation-2.jpg"]:
            self.assertEqual((await self.client.get(f"/media/{trial}/{name}")).status, 404)
        self.assertEqual((await self.client.get(f"/media/{trial}/{names[0]}")).status, 200)

    async def test_native_preview_keeps_order_and_separates_tool_results_from_raw_input(self):
        trial = "d"*32
        folder = self.lab.root / trial
        folder.mkdir()
        data = "data:image/jpeg;base64," + base64.b64encode(self.jpeg).decode()
        payload = dict(messages=[dict(role="system", content="research prompt")], input=[data, data])
        names, raw = store_request(folder, 1, payload)
        self.assertEqual(names[0], names[1])
        self.assertEqual(len(list(folder.glob("input-*.jpg"))), 1)
        self.lab.live = {"id": trial, "turn": 1}
        self.lab._active_trial = dict(id=trial, inputs=["image"], turns=())
        request = dict(prompt="research prompt", schema=[{"name":"python"}], limits={"turns":600})
        turn = dict(images=names, raw=raw, tool_calls=[])
        self.lab._publish_turn(turn, study_request=request)
        self.assertEqual(self.lab.live["tool_revision"], 0)
        call = dict(name="python", id="a", arguments={"code":"print(4)"})
        turn["tool_calls"].append(call)
        self.lab._publish_turn(turn)
        self.assertEqual(self.lab.live["tool_revision"], 1)
        call["result"] = "4"
        self.lab._publish_turn(turn)
        self.assertEqual(self.lab.live["tool_revision"], 2)
        detail = await self.detail(trial)
        self.assertEqual(detail["schema"], request["schema"])
        self.assertEqual(json.loads(detail["turn"]["raw"]["input"]), dict(payload, input=names))
        self.assertNotIn("input", raw)
        for view in ("chat", "images"):
            item = await (await self.client.get(f"/api/trials/{trial}/turns/1?view={view}")).json()
            self.assertEqual(item["turn"]["images"], names)
            self.assertEqual(item["turn"].get("tool_calls"), [call] if view == "chat" else None)
            self.assertNotIn("raw", item["turn"])
            self.assertNotIn("research prompt", json.dumps(item))
        self.assertEqual(await (await self.client.get(f"/media/{trial}/{names[0]}")).read(), self.jpeg)
        for name in (raw["request_file"], "input-"+"b"*64+".jpg"):
            (folder / name).touch()
            self.assertEqual((await self.client.get(f"/media/{trial}/{name}")).status, 404)
