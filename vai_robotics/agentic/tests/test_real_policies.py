"""Run physical-mode policies and cancellation entirely against in-memory devices."""
import asyncio
import json
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from ..dashboard.server import make_app, turn_images
from ..research import catalog
from ..runtime import experiments
from ..runtime.planners import Cancelled, Codex
from ..runtime.supervision import OperatorLink
from .amp_replay import call,cell,done,image,report


GRIP = dict(kind="grip", hand="left", values=[5])


def plan(*actions, again=False):
    return dict(message="test", actions=list(actions), observe_again=again)


def command(name,*actions):
    return cell(f"print(ep.{name}({list(actions)!r}))")


class OfflineLab:
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.robot = Mock(home=np.zeros(19))
        self.robot.env.model.joint.return_value.range = [-3., 3.]
        self.robot.env.data.body.return_value.xpos = np.zeros(3)
        self.robot.env.data.body.return_value.xmat = np.eye(3)
        self.robot.render.return_value = b"home"
        self.robot.path.side_effect = lambda q, a, initial, check: [(i, q + .01) for i in range(len(a))]
        self.planner = Mock()
        self.devices = patch.object(experiments, "RealRobot")
        self.hardware = self.devices.start()
        self.addCleanup(self.devices.stop)
        self.device = self.hardware.return_value
        self.device.q = np.zeros(19)
        self.device.read_pose.side_effect = lambda check: self.device.q.copy()
        self.device.image_sizes.return_value = {k: (32,24) for k in ("head", "wrist_left", "wrist_right")}
        self.device.observe.side_effect = lambda check: (self.device.q.copy(), f"frame-{self.device.observe.call_count}".encode())
        self.device.wrist_frame.side_effect = lambda name: f"{name}-{self.device.observe.call_count}".encode()
        recording = patch.object(experiments, "Recording")
        rec = recording.start().return_value
        self.addCleanup(recording.stop)
        rec.elapsed.return_value = 0.
        rec.freeze.side_effect = lambda: dict(motion_s=1. if self.device.execute.called else 0.)
        self.lab = experiments.Experiments(root.name, {"test": self.planner}, robot_ip="192.0.2.1",
                                           robot_factory=lambda: self.robot)
        self.addCleanup(self.lab.close)
        self.session = self.lab.new_session("real", "arm", ["image", "joints", "wrist_bounds_mm"])

    def run_policy(self, preset, responses, model="test", **options):
        self.device.reset_mock()
        self.planner.reset_mock()
        self.planner.side_effect = responses
        group = self.lab.start(self.session, "test", [model], preset=preset, operator_token="owner", **options)
        self.lab.control(group, "pulse", "owner")
        self.lab.future.result(5)
        self.assertFalse(self.lab.error)
        result = self.lab.gallery()[0]
        self.assertEqual((result["mode"], result["session"], result["group"]), ("real", self.session, group))
        self.assertEqual(self.lab.snapshot()["limits"], dict(steps=120, turns=120))
        self.assertEqual(self.lab.snapshot()["preset"], None if preset == "manual" else preset)
        self.assertEqual(self.lab.inputs, result["inputs"])
        self.assertEqual(result["limits"], dict(steps=options.get("real_steps", 120), turns=options.get("real_turns", 120)))
        return result


class RealPolicies(OfflineLab, unittest.TestCase):
    def test_catalog_and_job_limits(self):
        entries = {p["id"]: p for p in catalog.catalog()["arm_presets"]}
        self.assertEqual(set(entries), set(catalog.ARM_PRESETS))
        self.assertTrue({"agentic", "direct", "amp1-rgb", "amp1-calibrated", "amp1-rgbd", "amp1"}.issubset(entries))
        for p in entries.values():
            self.assertFalse(p["native"])
            self.assertNotIn("control_hz", p)
            self.assertEqual(p["limits"], dict(steps=120, turns=120))
        self.assertTrue(self.lab.snapshot()["supports_policies"])
        for options in (dict(preset="amp1-invalid"), dict(preset="direct-dense"), dict(preset="agentic-tools"),
                        dict(presets=["direct"]), dict(preset="direct", compare=True), dict(repeats=2),
                        dict(preset="agentic", agentic_turns=20), dict(preset="agentic", persistent=True)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.lab.start(self.session, "test", ["test"], operator_token="owner", **options)
        self.hardware.assert_not_called()

    def test_switch_and_reobserve_without_reset_or_approval(self):
        for key in [*catalog.ARM_PRESETS, "manual"]:
            with self.subTest(key=key):
                if key in catalog.amp1.PRESETS or key in catalog.PROFILES:
                    continue
                r = self.run_policy(key, [plan(GRIP, again=True), plan(GRIP)])
                self.assertEqual(r["status"], "completed", r["error"])
                self.assertEqual(self.device.execute.call_count, 2)
                self.assertEqual(self.lab.inputs, ["image", "joints", "wrist_bounds_mm"])
                if key == "manual":
                    self.assertNotIn("astranomy", r)
                    continue
                self.assertEqual(r["astranomy"]["inputs"], r["inputs"])
                self.assertEqual(r["controller"], "sg2_wrist")
                t = r["turns"][1]
                self.assertEqual(len(t["context"]["joints"]), 19)
                self.assertIn("wrist_bounds_mm", t["context"])
                self.assertNotIn("simulation", t["context"])
                self.assertNotIn("observation", t["context"])
                self.assertEqual("prior_replies" in t["context"], key.startswith("agentic") and key != "agentic-visual")
                self.assertEqual("tracking_error" in t["context"], key.startswith("agentic") and key != "agentic-no-feedback")
                expected = [b"frame-2"] if key in ("direct-now", "agentic-text") else [b"frame-1", b"frame-2"]
                self.assertEqual(self.planner.call_args.args[1], expected)
                self.assertEqual([(self.lab.root / r["id"] / f).read_bytes() for f in turn_images(r, 2)], expected)
        self.assertEqual(self.hardware.call_count, len(set(catalog.ARM_PRESETS) - set(catalog.PROFILES) - set(catalog.amp1.PRESETS)) + 1)

    def research_responses(self, preset):
        if preset=="code-as-policies":
            return [dict(code=f"print(ep.execute({[GRIP]!r}))")]
        if preset=="inner-monologue":
            return [dict(objects=["box"]),dict(goals=["test"],done=False,skill="test"),
                    dict(actions=[GRIP]),dict(achieved=["test"])]
        return [dict(skills=[dict(label=f"option {i}",actions=[GRIP],affordance=1.) for i in range(4)]),
                dict(scores=[1.,0.,0.,0.,0.])]

    def test_local_studies_use_the_supervised_arm_path_and_input_selection(self):
        for name in catalog.PROFILES:
            with self.subTest(name=name):
                self.robot.reset_mock()
                params={} if name=="code-as-policies" else dict(max_decisions=1)
                r=self.run_policy(name,self.research_responses(name),settings=params,wrist_cameras=["wrist_left"])
                self.assertEqual(r["status"],"completed",r["error"])
                self.assertEqual(r["configuration"]["changes"],params)
                self.assertEqual(r["camera_views"],["head","wrist_left"])
                self.assertEqual(r["mode"],"real")
                self.assertEqual(r["inputs"],["image","joints","wrist_bounds_mm"])
                self.assertEqual(r["controller"],"sg2_wrist")
                self.assertEqual(r["turns"][0]["image_views"],["head","wrist_left"])
                self.assertEqual(self.planner.call_args_list[0].args[1][1].split(b"-")[0],b"wrist_left")
                self.robot.check_safety_box.assert_called()
                self.robot.path.assert_called()
                self.device.execute.assert_called_once()

    def test_local_studies_cannot_execute_a_rejected_path(self):
        self.robot.path.side_effect=ValueError("Safety Box")
        for name in catalog.PROFILES:
            with self.subTest(name=name):
                self.robot.reset_mock()
                params={} if name=="code-as-policies" else dict(max_decisions=1)
                r=self.run_policy(name,self.research_responses(name),settings=params)
                self.robot.path.assert_called()
                self.assertIn("Safety Box",json.dumps(r["turns"]))
                self.device.execute.assert_not_called()

    def test_agentic_one_target_and_direct_bounded_batch(self):
        r = self.run_policy("agentic", [plan(GRIP, GRIP)])
        self.assertEqual(r["status"], "failed")
        self.device.execute.assert_not_called()
        r = self.run_policy("direct", [plan(GRIP, GRIP)])
        self.assertEqual(r["status"], "completed")
        self.device.execute.assert_called_once()
        r = self.run_policy("direct", [plan(*([GRIP]*13))])
        self.assertEqual(r["status"], "failed")
        self.device.execute.assert_not_called()

    def test_real_budgets_are_independent_of_batch_size_and_simulation(self):
        r = self.run_policy("amp1-rgb", [cell("print(ep.observe())") for _ in range(5)] +
                            [command("preview", GRIP), command("execute", *([GRIP] * 8)),
                             command("execute", *([GRIP] * 5)), done(), report()])
        self.assertEqual(r["status"], "completed", r["error"])
        self.assertEqual(len(r["turns"]), 10)
        self.assertEqual(self.device.execute.call_count, 2)
        r = self.run_policy("agentic", [plan(GRIP, again=True) for _ in range(13)] + [plan(GRIP)])
        self.assertEqual(self.device.execute.call_count, 14)
        self.assertEqual(r["status"], "completed", r["error"])
        r=self.run_policy("amp1-rgb",[command("execute",*([GRIP]*9)),done(),report()],real_steps=1000,real_turns=1000)
        self.assertTrue(r["turns"][0]["tool_calls"][0]["failed"])
        self.device.execute.assert_not_called()
        for preset, response in (("manual", plan(*([GRIP]*13))), ("direct", plan(*([GRIP]*13)))):
            with self.subTest(preset=preset):
                r = self.run_policy(preset, [response], real_steps=1000, real_turns=1000)
                self.assertEqual(r["status"], "failed")
                self.device.execute.assert_not_called()

    def test_amp1_non_motion_calls_and_execution_caps_are_enforced_separately(self):
        r = self.run_policy("amp1-rgb", [cell("print(ep.observe())") for _ in range(8)], real_turns=7, real_steps=1)
        self.assertEqual((len(r["turns"]), r["stop_reason"]), (7, "turn_limit"))
        self.device.execute.assert_not_called()
        r = self.run_policy("amp1-rgb", [command("preview", GRIP), cell("print(ep.observe())"), command("execute", GRIP),
                                        report()], real_turns=75, real_steps=1)
        self.assertEqual((len(r["turns"]), r["stop_reason"]), (4, "step_limit"))
        self.device.execute.assert_called_once()

    def test_invalid_or_misplaced_real_budgets_are_rejected_before_hardware(self):
        for key in ("real_steps", "real_turns"):
            for bad in (-1, 0, 1001, True, 4.5, "120"):
                with self.subTest(key=key, value=bad), self.assertRaises(ValueError):
                    self.lab.start(self.session, "test", ["test"], operator_token="op", **{key:bad})
        session = self.lab.new_session("sim")
        with self.assertRaises(ValueError):
            self.lab.start(session, "test", ["test"], real_steps=30)
        self.hardware.assert_not_called()

    def test_codex_thread_is_fresh_per_instruction_and_never_replays_filtered_inputs(self):
        self.lab.planners["codex"] = Codex("offline")
        self.session = self.lab.new_session("real", inputs=[])
        adapters = []

        def generate(adapter, text, jpeg, stop, schema, **kwargs):
            adapters.append(adapter)
            self.assertIsNone(jpeg)
            self.assertEqual(kwargs["effort"], "medium")
            return json.dumps(plan(GRIP, again=len(adapters) % 2 == 1))

        with patch.object(Codex, "generate", generate):
            for _ in range(2):
                r = self.run_policy("agentic", [], model="codex")
                self.assertTrue(r["persistent"])
                self.assertEqual(r["status"], "completed", r["error"])
                self.assertEqual(r["turns"][1]["context"], {"instruction": "test"})
                self.assertEqual(r["turns"][1]["images"], [])
        self.assertIs(adapters[0], adapters[1])
        self.assertIsNot(adapters[0], adapters[2])

    def test_amp1_preview_does_not_execute_and_tools_are_inspectable(self):
        self.device.observe.side_effect=lambda check:(self.device.q.copy(),image(4))
        self.device.wrist_frame.side_effect=lambda name:image(1 if name=="wrist_left" else 2)
        r=self.run_policy("amp1-rgb", [
            cell("for name in ep.observe()['cameras']: show(ep.rgb(name))"),
            command("preview",GRIP),command("execute",GRIP),done(),report()])
        self.assertEqual(r["status"],"completed",r["error"])
        self.assertEqual(r["history_mode"],"tool_transcript")
        self.assertEqual(self.robot.path.call_count,2)
        self.device.execute.assert_called_once()
        self.assertEqual([t["tool_calls"][0]["name"] for t in r["turns"]],
                         ["python","python","python","finish_episode","submit_report"])
        self.assertEqual(r["turns"][1]["plan"]["actions"],[])
        self.assertNotIn("motion_start",r["turns"][1])
        self.assertFalse(r["turns"][1]["tool_calls"][0]["events"][0]["result"]["executed"])
        self.assertTrue(r["turns"][2]["tool_calls"][0]["events"][0]["result"]["executed"])
        self.assertNotIn("observe_again",r["prompt"])
        self.assertTrue(r["amp1"]["python"])
        views=["head","wrist_left","wrist_right"]
        self.assertEqual(r["amp1"]["views"],views)
        self.assertEqual([t["image_views"] for t in r["turns"]],[[],views,[],[],[]])
        self.assertEqual([len(turn_images(r,i)) for i in range(1,6)],[0,3,0,0,0])
        self.assertEqual(self.device.wrist_frame.call_count,2)
        opening=self.planner.call_args_list[0].args[0]
        self.assertEqual([m["role"] for m in opening["messages"]],["system","user"])
        self.assertNotIn("image_url",json.dumps(opening))
        followup=self.planner.call_args_list[1].args[0]["messages"][-1]
        self.assertEqual(sum(v["type"]=="image_url" for v in followup["content"]),3)

    def test_amp1_selects_only_requested_wrists_and_respects_master_image_switch(self):
        self.device.wrist_frame.side_effect=lambda name:image(2)
        for selected in ([],["wrist_right"],["wrist_left"],["wrist_right","wrist_left"]):
            r=self.run_policy("amp1-rgb",[cell("for v in list(ep.observe()['cameras'])[1:]: show(ep.rgb(v))"),
                                         done(),report()],wrist_cameras=selected)
            expected=["head",*sorted(selected)]
            self.assertEqual(self.hardware.call_args.kwargs["model_views"],expected)
            self.assertEqual(r["camera_views"],expected)
            self.assertEqual(r["turns"][1]["image_views"],expected[1:])
            self.assertEqual(self.lab.summaries()[0]["camera_views"],expected)
            self.assertIn("|".join(expected),self.lab.csv())
            self.assertEqual(self.device.wrist_frame.call_count,len(selected))
        self.session=self.lab.new_session("real",inputs=["joints"])
        r=self.run_policy("amp1-rgb",[cell("show(ep.rgb('head'))"),done(),report()])
        self.assertEqual(r["amp1"]["views"],[])
        self.assertEqual(r["prompt"],self.lab.gallery()[1]["prompt"])
        self.assertTrue(r["turns"][0]["tool_calls"][0]["failed"])
        self.assertEqual(turn_images(r,1),[])
        self.assertIsNone(self.planner.call_args.args[1])
        self.device.wrist_frame.assert_not_called()
        self.assertFalse(self.hardware.call_args.kwargs["model_views"])
        with self.assertRaises(ValueError):
            self.run_policy("amp1-rgb",[],wrist_cameras=["wrist_left"])

    def test_codex_thread_starts_text_only_and_replies_to_the_requesting_tool(self):
        self.lab.planners["codex"]=Codex("offline")
        self.device.wrist_frame.side_effect=lambda name:image(2)
        request=cell("show(ep.rgb('wrist_right'))")
        server=Mock(thread="test-thread")
        server.query.return_value=request
        server.reply.side_effect=[done(),report()]
        with patch("vai_robotics.agentic.runtime.codex_tools.isolated_server") as isolated:
            isolated.return_value.__enter__.return_value=server
            r=self.run_policy("amp1-rgb",[],model="codex")
        self.assertEqual(r["status"],"no_action",r["error"])
        self.assertEqual(r["history_mode"],"codex_thread")
        server.start.assert_called_once()
        server.query.assert_called_once()
        self.assertEqual([v["type"] for v in server.query.call_args.args[2]],["text"])
        reply=server.reply.call_args_list[0]
        self.assertEqual(reply.args[0],request["tool_calls"][0]["id"])
        self.assertEqual([b["type"] for b in reply.args[1]],["text","text","image"])
        self.assertEqual([t["image_views"] for t in r["turns"]],[[],["wrist_right"],[]])
        self.assertTrue(all(t["raw"]["thread_id"]=="test-thread" for t in r["turns"]))

    def test_invalid_views_are_rejected_before_device_open(self):
        for name, selection in [("direct", ["wrist_left"]), ("amp1-rgb", ["head"]),
                                ("amp1-rgb", "wrist_left"), ("amp1-rgb", [{}]),
                                ("amp1-rgb", ["wrist_left"]*2)]:
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                self.run_policy(name, [], wrist_cameras=selection)
        self.hardware.assert_not_called()

    def test_missing_requested_camera_blocks_execution_and_unrequested_camera_is_not_read(self):
        self.device.wrist_frame.side_effect=RuntimeError("wrist_left 영상 수신 지연")
        r=self.run_policy("amp1-rgb",[done(),report()])
        self.assertEqual(r["status"],"no_action",r["error"])
        self.device.wrist_frame.assert_not_called()
        r=self.run_policy("amp1-rgb",[cell("ep.rgb('wrist_left')"),command("execute",GRIP)])
        self.assertEqual(r["status"],"failed")
        self.assertIn("wrist_left",r["error"])
        self.assertEqual(self.planner.call_count,1)
        self.device.execute.assert_not_called()
        self.device.close.assert_called_once()

    def test_amp1_invalid_or_unsafe_tools_do_not_move(self):
        for request in (call("show",actions=[GRIP]),call("finish_episode",actions=[GRIP]),command("execute"),
                        call("python"),command("execute",dict(GRIP,values=[101]))):
            r=self.run_policy("amp1-rgb",[request,done(),report()])
            self.assertTrue(r["turns"][0]["tool_calls"][0]["failed"])
            self.device.execute.assert_not_called()
        self.robot.path.side_effect=ValueError("Safety Box")
        for operation in ("preview","execute"):
            r=self.run_policy("amp1-rgb",[command(operation,GRIP),done(),report()])
            self.assertEqual(r["status"],"no_action",r["error"])
            self.assertIn("Safety Box",r["turns"][0]["tool_calls"][0]["result"])
            self.device.execute.assert_not_called()


class SupervisedWeb(OfflineLab, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = TestClient(TestServer(make_app(self.lab)))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.request = dict(session=self.session, instruction="test", models=["test"], preset="direct")

    async def post(self, path, data, status=200):
        res = await self.client.post("/api/" + path, json=data, headers={"X-Agentic": "1"})
        payload = await res.json()
        self.assertEqual(res.status, status, payload.get("error"))
        return payload

    async def start(self, *, pulse=True):
        data = await self.post("run", dict(self.request, real_execution="continuous"))
        self.token = data["operator_token"]
        self.group = data["live"]["group"]
        state = await (await self.client.get("/api/state")).json()
        self.assertNotIn(self.token, json.dumps(state))
        if pulse:
            await self.control("pulse", self.token)

    async def control(self, action, token=None, status=200):
        return await self.post("control", dict(group=self.group, action=action, token=token), status)

    async def finished(self):
        await asyncio.wait_for(asyncio.wrap_future(self.lab.future), timeout=4)
        self.assertFalse(self.lab.error)
        r = self.lab.gallery()[0]
        self.assertNotIn(self.token, json.dumps(r))
        return r

    async def test_sensor_probe_is_read_only_and_tied_to_session_and_camera_allowlist(self):
        args={"session":self.session,"preset":"amp1-rgbd"}
        with patch("vai_robotics.agentic.research.amp1.sensing.probe.probe",
                   return_value={"ok":True,"feedback":"no_feedback"}) as probe:
            for invalid in ({"session":"stale"},{"preset":"direct"},{"wrist_cameras":["head"]},
                            {"ip":"192.0.2.2"},{"real_execution":"continuous"}):
                await self.post("amp1/sensors",{**args,**invalid},400)
            probe.assert_not_called()
            data=await self.post("amp1/sensors",args)
            self.assertTrue(data["ok"])
            self.assertEqual(data["feedback"],"no_feedback")
            self.assertEqual(probe.call_args.args[1],["head"])
            await self.post("amp1/sensors",dict(args,preset="amp1-calibrated"))
            self.assertEqual(probe.call_args.args[1],["head","wrist_left","wrist_right"])
            self.assertEqual((await self.client.post("/api/amp1/sensors",json=args)).status,403)
        self.assertFalse(self.lab.busy)
        self.assertIsNone(self.lab._operator)
        self.assertEqual(self.lab.gallery(),[])

    async def test_stow_preview_cannot_supply_a_pose_or_start_motion(self):
        args = dict(session=self.session)
        with patch("vai_robotics.agentic.robots.sg2.inspection.read_feedback") as read, \
                patch("vai_robotics.agentic.robots.sg2.inspection.shutdown_preview") as preview:
            preview.return_value = {"steps": [], "fold": {"error": "blocked"}}
            for bad in (dict(session="old"), dict(args, q=[0]*19), dict(args, real_execution="shutdown_pose")):
                await self.post("sg2/pose", bad, 400)
            read.assert_not_called()
            result = await self.post("sg2/pose", args)
            self.assertEqual(result["fold"]["error"], "blocked")
            read.assert_called_once_with(self.lab.robot_ip)
            preview.assert_called_once_with(self.robot, read.return_value)
            self.hardware.assert_not_called()
            self.planner.assert_not_called()
            self.assertFalse(self.lab.busy)
            self.assertEqual(self.lab.gallery(), [])
            sim = self.lab.new_session("sim")
            await self.post("sg2/pose", dict(session=sim), 400)
            read.assert_called_once()
        self.hardware.assert_not_called()
        self.planner.assert_not_called()

    async def test_old_plan_only_request_cannot_initiate_motion(self):
        await self.post("run", self.request, 400)
        self.hardware.assert_not_called()
        self.assertFalse(self.lab.busy)

    async def start_bringup(self):
        data = await self.post("bringup", dict(session=self.session, real_execution="bringup"))
        self.token = data["operator_token"]
        self.group = data["live"]["group"]
        self.assertEqual(data["live"]["operation"], "bringup")
        self.assertNotIn(self.token, json.dumps(self.lab.snapshot()))
        return data

    async def test_bringup_requires_explicit_real_session_and_fresh_operator(self):
        request = dict(session=self.session, real_execution="bringup")
        for body in (dict(session=self.session), dict(request, session="stale"),
                     dict(request, real_execution="continuous"), dict(request, target=[1] * 19)):
            await self.post("bringup", body, 400)
        with patch.object(OperatorLink, "TIMEOUT", .3):
            await self.start_bringup()
            await self.control("pulse", "wrong-token", 400)
            await self.post("bringup", request, 400)
            await self.post("run", dict(self.request, real_execution="continuous"), 400)
            await asyncio.wait_for(asyncio.wrap_future(self.lab.future), timeout=2)
        self.assertEqual(self.lab.live["stop_reason"], "operator_link_lost")
        await self.post("bringup", dict(request, session=self.lab.new_session("sim")), 400)
        self.hardware.assert_not_called()
        self.assertFalse(self.lab.busy)

    async def test_reset_has_its_own_confirmation_and_stops_without_a_trial(self):
        request = dict(session=self.session, real_execution="shutdown_pose", fixture_confirmed=True)
        for invalid in (dict(session=self.session), dict(request, real_execution="bringup"),
                        dict(session=self.session, real_execution="reset"),
                        dict(request, fixture_confirmed=False), dict(request, fixture_confirmed=1),
                        dict(session=self.session, real_execution="shutdown_pose"),
                        dict(request, target=[0]*19), dict(request, session="stale")):
            await self.post("reset", invalid, 400)
        await self.post("bringup", request, 400)
        self.hardware.assert_not_called()
        moving = threading.Event()
        def reset(check, progress):
            progress("2/4 · shutdown2")
            moving.set()
            self.lab.stop.wait(2)
            check()
        self.device.reset_pose.side_effect = reset
        data = await self.post("reset", request)
        self.token, self.group = data["operator_token"], data["live"]["group"]
        self.assertEqual(data["live"]["operation"], "reset")
        self.assertEqual(data["live"]["pose_target"], "worker_shutdown")
        self.assertNotIn(self.token, json.dumps(self.lab.snapshot()))
        await self.control("pulse", "wrong", 400)
        self.device.reset_pose.assert_not_called()
        await self.control("pulse", self.token)
        self.assertTrue(await asyncio.to_thread(moving.wait, 1))
        self.assertEqual(self.lab.live["stage"], "2/4 · shutdown2")
        await self.post("reset", request, 400)
        await self.post("bringup", dict(session=self.session, real_execution="bringup"), 400)
        await self.control("stop")
        await asyncio.wait_for(asyncio.wrap_future(self.lab.future), timeout=2)
        self.assertEqual(self.lab.live["phase"], "stopped")
        self.assertEqual(self.lab.live["stop_reason"], "operator_stop")
        self.assertFalse(self.lab.busy)
        self.device.close.assert_called_once()
        self.device.bringup.assert_not_called()
        self.planner.assert_not_called()
        self.assertEqual(self.lab.gallery(), [])
        self.assertEqual(self.lab.session, self.session)
        await self.post("reset", dict(request, session=self.lab.new_session("sim")), 400)

    async def test_bringup_can_stop_and_does_not_create_a_policy_turn(self):
        entered = threading.Event()

        def moving(check, progress):
            progress(0)
            entered.set()
            self.lab.stop.wait(2)
            check()

        self.device.bringup.side_effect = moving
        self.lab.history.append({"instruction": "previous", "actions": [GRIP]})
        await self.start_bringup()
        await self.control("pulse", self.token)
        self.assertTrue(await asyncio.to_thread(entered.wait, 1))
        self.assertEqual(self.lab.live["phase"], "moving")
        await self.control("stop")
        await asyncio.wait_for(asyncio.wrap_future(self.lab.future), timeout=2)
        self.assertEqual(self.lab.live["stop_reason"], "operator_stop")
        self.assertEqual(self.lab.live["phase"], "stopped")
        self.assertFalse(self.lab.busy)
        self.assertIsNone(self.lab._operator)
        self.device.close.assert_called_once()
        self.planner.assert_not_called()
        self.assertEqual(self.lab.gallery(), [])
        self.assertEqual(self.lab.history, [{"instruction": "previous", "actions": [GRIP]}])
        await self.control("pulse", self.token, 400)

    async def test_bringup_failure_is_visible_and_releases_the_session(self):
        self.device.bringup.side_effect = RuntimeError("다른 제어기가 SG2를 사용 중입니다.")
        await self.start_bringup()
        await self.control("pulse", self.token)
        await asyncio.wait_for(asyncio.wrap_future(self.lab.future), timeout=2)
        self.assertEqual(self.lab.live["phase"], "failed")
        self.assertIn("다른 제어기", self.lab.error)
        self.device.close.assert_called_once()
        self.assertFalse(self.lab.busy)
        self.device.bringup.side_effect = None
        self.device.bringup.return_value = False
        await self.start_bringup()
        await self.control("pulse", self.token)
        await asyncio.wait_for(asyncio.wrap_future(self.lab.future), timeout=2)
        self.assertEqual(self.lab.live["phase"], "no_action")
        self.assertFalse(self.lab.error)

    async def test_wrist_stream_and_previews_are_scoped_to_the_selected_view_and_trial(self):
        self.request.update(preset="amp1-rgb", wrist_cameras=["wrist_right"])
        observed, reply = threading.Event(), threading.Event()

        self.device.observe.side_effect=lambda check:(self.device.q.copy(),image(1))
        self.device.wrist_frame.side_effect=lambda name:image(2)
        def planner(text,images,stop,**kwargs):
            if self.planner.call_count==1:
                return cell("show(ep.rgb('head')); show(ep.rgb('wrist_right'))")
            if self.planner.call_count==2:
                observed.set()
                reply.wait(2)
                return done()
            return report()

        self.planner.side_effect = planner
        await self.start()
        self.assertTrue(await asyncio.to_thread(observed.wait, 1))
        trial = self.lab.snapshot()["live"]["id"]
        frame = f"/api/frame?trial={trial}&camera=wrist_right"
        self.assertEqual(await (await self.client.get(frame)).read(), image(2))
        for url in (frame.replace("right", "left"), frame.replace(trial, "other"), "/api/frame?camera=wrist_right"):
            self.assertEqual((await self.client.get(url)).status, 404)
        path = f"/api/trials/{trial}/turns/2"
        opening=await (await self.client.get(f"/api/trials/{trial}/turns/1?view=chat")).json()
        self.assertEqual(opening["turn"]["images"],[])
        live = await (await self.client.get(path + "?view=chat")).json()
        self.assertEqual(live["turn"]["image_views"], ["head", "wrist_right"])
        reply.set()
        await self.finished()
        self.assertEqual((await self.client.get(frame)).status, 404)
        saved = await (await self.client.get(path)).json()
        self.assertEqual(saved["turn"]["image_views"], live["turn"]["image_views"])
        self.assertEqual(saved["turn"]["images"], live["turn"]["images"])
        (self.lab.root / trial / saved["turn"]["images"][0]).unlink()
        partial = await (await self.client.get(path + "?view=chat")).json()
        self.assertEqual(partial["turn"]["image_views"], ["wrist_right"])

    async def test_first_heartbeat_is_required_and_approval_is_not_a_control_action(self):
        with patch.object(OperatorLink, "TIMEOUT", .3):
            await self.start(pulse=False)
            await self.control("pulse", "stale", 400)
            await self.control("approve", self.token, 400)
            r = await self.finished()
        self.assertEqual(r["stop_reason"], "operator_link_lost")
        self.planner.assert_not_called()
        self.device.execute.assert_not_called()

    async def test_stop_interrupts_blocked_model_and_rejects_stale_commands(self):
        entered = threading.Event()

        def blocked(prompt, jpeg, stop, **kwargs):
            entered.set()
            stop.wait(2)
            # Even a late successful model response cannot cause motion.
            return plan(GRIP)

        self.planner.side_effect = blocked
        await self.start()
        self.assertTrue(await asyncio.to_thread(entered.wait, 1))
        await self.post("control", dict(group="stale", action="stop"), 400)
        await self.control("stop")
        await self.control("pulse", self.token, 400)
        r = await self.finished()
        self.assertEqual(r["stop_reason"], "operator_stop")
        self.device.execute.assert_not_called()
        self.device.close.assert_called_once()

    async def test_stop_during_execution_prevents_next_plan(self):
        entered = threading.Event()

        def execute(path, offset, check, progress):
            entered.set()
            self.lab.stop.wait(2)
            check()

        self.device.execute.side_effect = execute
        self.planner.side_effect = [plan(GRIP, again=True), plan(GRIP)]
        await self.start()
        self.assertTrue(await asyncio.to_thread(entered.wait, 1))
        await self.control("pulse", self.token)
        await self.control("stop")
        r = await self.finished()
        self.assertEqual(r["status"], "stopped")
        self.assertEqual(r["stop_reason"], "operator_stop")
        self.device.execute.assert_called_once()
        self.device.close.assert_called_once()
        self.planner.assert_called_once()

    async def test_no_renewal_during_reasoning_cancels_the_model(self):
        def blocked(prompt, jpeg, stop, **kwargs):
            if stop.wait(2):
                raise Cancelled()
            return plan(GRIP)

        self.planner.side_effect = blocked
        with patch.object(OperatorLink, "TIMEOUT", .2):
            await self.start()
            r = await self.finished()
        self.assertEqual(r["stop_reason"], "operator_link_lost")
        self.planner.assert_called_once()
        self.device.execute.assert_not_called()

    async def test_visible_but_unfocused_planning_waits_for_launching_page_before_motion(self):
        entered, complete = threading.Event(), threading.Event()
        def plan_once(*args, **kwargs):
            entered.set()
            complete.wait(2)
            return plan(GRIP)

        self.planner.side_effect = plan_once
        self.request.update(real_turns=351, real_steps=45)
        with patch.object(OperatorLink, "TIMEOUT", .4):
            await self.start()
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            data = dict(group=self.group, action="pulse", token=self.token, focused=False)
            for _ in range(6):
                await self.post("control", data)
                await asyncio.sleep(.08)
            self.assertFalse(self.lab.stop.is_set())
            complete.set()
            for _ in range(20):
                if self.lab.live["phase"] == "awaiting_focus":
                    break
                await asyncio.sleep(.01)
            self.assertEqual(self.lab.live["phase"], "awaiting_focus")
            await self.control("pulse", self.token)
            await self.control("resume", "wrong-token", 400)
            await self.post("control", dict(data, action="resume"), 400)
            self.device.execute.assert_not_called()
            await self.control("resume", self.token)
            r = await self.finished()
        self.assertEqual(r["limits"], dict(turns=351, steps=45))
        self.assertEqual(r["status"], "completed", r["error"])
        self.device.execute.assert_called_once()

    async def test_unfocused_pulses_during_motion_do_not_extend_the_deadline(self):
        moving = threading.Event()
        def execute(path, offset, check, progress):
            moving.set()
            self.lab.stop.wait(1)
            check()
        self.device.execute.side_effect = execute
        self.planner.return_value = plan(GRIP)
        with patch.object(OperatorLink, "TIMEOUT", .3):
            await self.start()
            self.assertTrue(await asyncio.to_thread(moving.wait, 1))
            for _ in range(3):
                await self.post("control", dict(group=self.group, action="pulse", token=self.token, focused=False))
                await asyncio.sleep(.06)
            r = await self.finished()
        self.assertEqual(r["stop_reason"], "operator_link_lost")
        self.assertIn("비활성", r["error"])
        self.device.close.assert_called_once()

    async def test_heartbeat_timeout_mid_motion_latches(self):
        self.planner.return_value = plan(GRIP, again=True)

        def execute(path, offset, check, progress):
            self.lab.stop.wait(2)
            check()

        self.device.execute.side_effect = execute
        with patch.object(OperatorLink, "TIMEOUT", .2):
            await self.start()
            r = await self.finished()
        self.assertEqual(r["stop_reason"], "operator_link_lost")
        self.device.execute.assert_called_once()
        self.planner.assert_called_once()
        self.device.close.assert_called_once()
        await self.control("pulse", self.token, 400)
