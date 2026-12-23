"""Offline tests of the observation-driven AMP1 harness on a simulated SG2."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from ...tests.amp_replay import call, cell, done, image, report
from ...simulations.shirt.control import SHIRT_SCHEMA
from ...runtime.study_io import load_input
from ..interaction.session import Session
from ..interaction.sg2 import FOCAL, SG2, project_point
from ..protocol import HEIGHT, WIDTH
from ...robots.sg2.robot import SG2 as Robot
from .policy import load

VIEWS = ("head","wrist_left","wrist_right")
from .local import Agent, schema
from .presets import PRESETS


ROW = dict(kind="grip",hand="left",values=[5])
PROBE = dict(view="head", u=WIDTH//2, v=HEIGHT//2)


class Tools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot=Robot()
        cls.addClassCleanup(cls.robot.close)

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.check=Mock()
        q=self.robot.home.copy()
        self.device=Mock(frames=[(0,q,None)])
        self.device.observe.return_value=(q,b"preview")
        self.device.path.return_value=[None]*6
        self.device.execute.return_value=[dict(fingertips=ROW,held=["left"])]
        self.device.shirt.metrics.return_value={}
        self.device.state.return_value=dict(fingertips=ROW)
        self.record=dict(instruction="test",turns=[],joint_names=[str(i) for i in range(19)],
                         limits=dict(turns=20,steps=64),mode="sim", inputs=["image","joints"], camera_views=VIEWS,
                         persistent=False,study="apple",model="mock",model_s=0.)
        self.depths={k:np.full((HEIGHT,WIDTH),.5) for k in VIEWS}
        self.cameras={k:dict(position_mm=[100,200,600],forward=[0,0,-1],up=[0,1,0]) for k in VIEWS}
        frames={k:image(i,WIDTH,HEIGHT) for i,k in enumerate(VIEWS)}
        self.device.view.capture_views.return_value=(frames,self.cameras,self.depths)

    def episode(self,*calls,preset="amp1-rgbd"):
        p=PRESETS[preset]
        self.record["amp1"]=p.spec()
        rec=Mock()
        rec.elapsed.return_value=0.
        planner=Mock(side_effect=[*calls,done(),report()])
        with Session(self.folder,self.record,planner,rec,self.check,Mock(),Mock(),Mock()) as s:
            world=SG2(s,self.device,self.robot,None,[])
            Agent(world,p).run()
        return self.record["turns"]

    def test_only_explicit_images_and_probes_are_sent(self):
        turns=self.episode(cell("w=ep.rgb('wrist_left'); print(ep.observe())"),
                           cell("show(w); show(ep.rgb('head')); print(ep.point('head',192,108))"),
                           call("view_image",path="images/0001.png"))
        self.assertEqual([t["image_views"] for t in turns],[[],[],["wrist_left","head"],["wrist_left"],[]])
        self.assertEqual(turns[2]["images"][0],turns[3]["images"][0])
        self.assertEqual(turns[4]["context"]["replayed_images"],3)
        self.assertIn("500.0",turns[1]["tool_calls"][0]["result"])
        self.assertEqual(self.device.view.capture_views.call_args.args[-1],set(VIEWS))
        raw=load_input(self.folder,1,turns[0])["raw"]["input"]
        self.assertNotIn("image_url",raw)
        obs=next(e["result"] for e in turns[0]["tool_calls"][0]["events"] if e["name"]=="ep.observe")
        self.assertNotIn("held",obs)
        self.assertNotIn("cloth",obs)
        self.device.execute.assert_not_called()
        self.device.path.assert_not_called()

    def test_observation_then_show_and_failed_cell_keep_the_correct_images(self):
        turns = self.episode(
            cell("""obs = ep.observe()
assert obs["control_dt"] > 0
print(obs["embodiment"], obs["robot"], obs["control_dt"])
for camera in obs["embodiment"]["cameras"]:
    show(ep.rgb(camera["name"]), camera["name"])"""),
            cell("show(ep.rgb('head'))\nobs['missing_test_key']"),
        )
        first = turns[0]["tool_calls"][0]
        self.assertFalse(first["failed"], first["result"])
        self.assertEqual([i["image"] for i in first["output_images"]], turns[1]["images"])
        self.assertEqual(turns[1]["image_views"], list(VIEWS))
        failed = turns[1]["tool_calls"][0]
        self.assertTrue(failed["failed"])
        self.assertIn('File "<cell 2>", line 2', failed["result"])
        self.assertNotIn("exec(compile", failed["result"])
        self.assertEqual(turns[2]["image_views"], ["head"])
        raw = json.loads(load_input(self.folder, 3, turns[2])["raw"]["input"])
        tool = raw["messages"][-1]
        self.assertEqual(tool["tool_call_id"], failed["id"])
        self.assertIn("KeyError: 'missing_test_key'", tool["content"][0]["text"])
        self.assertEqual(tool["content"][-1]["type"], "image_url")

    def test_depth_unprojection_and_background(self):
        point=project_point(PROBE,self.depths,self.cameras)
        np.testing.assert_allclose(point["xyz_mm"],[100+250/FOCAL,200-250/FOCAL,100],atol=.005)
        self.depths["head"].fill(np.nan)
        missing=project_point(PROBE,self.depths,self.cameras)
        self.assertIsNone(missing["xyz_mm"])
        self.assertIsNone(missing["depth_mm"])
        json.dumps(missing,allow_nan=False)

    def test_rgb_ablation_disables_depth_and_calibration(self):
        turns=self.episode(cell("ep.depth('head')"),cell("ep.camera('head')"),
                           cell("show(ep.rgb('head'))"),preset="amp1-rgb")
        self.assertEqual(self.record["prompt"],load(PRESETS["amp1-rgb"].apple_harness).system)
        self.assertTrue(all(t["tool_calls"][0]["failed"] for t in turns[:2]))
        self.assertEqual(turns[3]["image_views"],["head"])
        self.assertEqual(self.device.view.capture_views.call_count,1)
        self.assertEqual(self.device.view.capture_views.call_args.args[-1],set())

    def test_preview_checks_but_never_schedules_motion(self):
        turns=self.episode(cell(f"a={[ROW]!r}; print(ep.preview(a))"),cell("print(ep.execute(a))"))
        self.assertEqual(turns[0]["plan"]["actions"],[])
        self.assertIn("False",turns[0]["tool_calls"][0]["result"])
        self.assertEqual(turns[1]["plan"]["actions"],[ROW])
        self.device.path.assert_not_called()
        self.device.execute.assert_called_once()
        self.assertTrue(all(not t["images"] for t in turns))
        self.assertEqual(self.record["assessment"],"unsure")

    def test_invalid_requests_never_execute(self):
        turns=self.episode(cell("ep.rgb('../file')"),cell("ep.execute([])"),
                           cell(f"ep.execute({[dict(ROW,seconds=0)]!r})"),cell(f"ep.execute({[ROW]*9!r})"),
                           call("view_image",path="../test"),call("finish_episode",reason="x",actions=[ROW]),
                           cell("ep.point('head',True,1)"),cell("ep.point('head',1,99999)"))
        self.assertTrue(all(t["tool_calls"][0]["failed"] for t in turns[:-2]))
        self.device.path.assert_not_called()
        self.device.execute.assert_not_called()

    def test_right_only_preview_reports_the_requested_tcp(self):
        turns = self.episode(cell("""obs=ep.observe()
p=obs['robot']['end_effectors']['right']['tcp_pose']
pv=ep.preview_both({'right':[rh.waypoint(1,p)]})
assert pv['ok'] and pv['ee']=='right' and np.allclose(pv['tcp_fk'][-1][:3],p[:3])
assert pv['arms']['right']['tcp_fk']==pv['tcp_fk']
assert pv['arms']['right']['q'][-1]==pv['q'][-1][7:]"""))
        call = turns[0]["tool_calls"][0]
        self.assertFalse(call["failed"], call["result"])
        self.device.execute.assert_not_called()

    def test_preview_rejection_is_reported_without_motion(self):
        from unittest.mock import patch
        with patch.object(self.robot, "check", side_effect=ValueError("Safety Box")):
            turns=self.episode(cell(f"ep.preview({[ROW]!r})"),preset="amp1-rgb")
        self.assertIn("Safety Box",turns[0]["tool_calls"][0]["result"])
        self.device.execute.assert_not_called()
        self.device.view.capture_views.assert_not_called()

    def test_shared_apple_first_input_for_each_condition(self):
        from ..catalog import trial_fields
        for preset in PRESETS.values():
            fields = [trial_fields(preset, "offline", None, scene=k) for k in ("shirt", "arm")]
            policy = load(preset.apple_harness)
            self.assertEqual(fields[0], fields[1])
            self.assertEqual(fields[0]["prompt"], policy.system)
            self.assertEqual(fields[0]["schema"], policy.tools)
            self.assertEqual(fields[0]["amp1"]["turn1_sha256"], policy.metadata["turn1_sha256"])

    def test_schema_isolated_from_other_sessions(self):
        tools=schema()
        self.assertEqual([v["function"]["name"] for v in tools],["python","view_image","finish_episode","submit_report"])
        self.assertNotIn("tool",SHIRT_SCHEMA["properties"])
        self.assertNotIn("observing",SHIRT_SCHEMA["properties"]["assessment"]["enum"])
