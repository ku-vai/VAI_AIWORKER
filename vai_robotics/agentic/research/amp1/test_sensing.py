"""Sensor ablations and local notebook parity. No network, live devices or inference needed."""

from __future__ import annotations

import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ...robots.sg2 import sensors
from ...runtime.planners import Cancelled
from ...tests.amp_replay import cell, done, image, report
from ...tests.test_real_policies import OfflineLab
from .. import catalog, checkouts
from ..interaction.kernel import InvalidCall, Kernel
from .native import SENSORS
from .presets import PRESETS, recorded_condition
from .sensing.episode import Sensing
from .sensing.frame import Frame, fuse, pinhole, pose
from .sensing.scene import Scene, library

PINNED = (checkouts.CACHE / "ml-amp/src/amp/perception").is_dir()
IDS = ("amp1-rgb", "amp1-calibrated", "amp1-rgbd", "amp1")
HEAD = ["head"]
ALL = ["head", "wrist_left", "wrist_right"]


def block(depth=True, base=0.9):
    """A raised red rectangle over a flat, grey work surface. No object labels or coordinates supplied."""
    rgb = np.full((120, 160, 3), 128, np.uint8)
    rgb[39:68, 66:100] = (0, 0, 250)
    z = np.full((120, 160), 0.7, dtype=np.float32)
    z[39:68, 66:100] = 0.60
    return Frame(
        cv2.imencode(".png", rgb)[1].tobytes(),
        pinhole(180, 180, 80, 60),
        pose([0.4, 0, base + 0.7], [0, 0, -1], [0, 1, 0]),
        z if depth else None,
        "fixture",
    )


class Conditions(unittest.TestCase):
    def test_catalog_and_native_mapping(self):
        data = catalog.catalog()
        expected = [
            "amp1_basic_noperc_rgb_only_nocal",
            "amp1_basic_rgb_only",
            "amp1_basic_noperc",
            "amp1_basic",
        ]
        self.assertEqual(list(SENSORS), expected[::-1])
        for key in ("presets", "arm_presets", "tabletop_presets", "droid_presets"):
            items = {p["id"]: p for p in data[key] if p["study"] == "apple"}
            self.assertEqual(set(items), set(IDS))
            for n, name in enumerate(IDS):
                p = items[name]
                self.assertEqual(p["condition"], "+".join(["RGB", "C", "D", "T"][: n + 1]))
                self.assertEqual(
                    [p[k] for k in ("calibration", "depth", "perception")], [n >= 1, n >= 2, n >= 3]
                )
                self.assertEqual(p["observation_mode"], "requested")
                if key == "droid_presets":
                    self.assertEqual(p["harness"], expected[n])

    def test_pre_ablation_shirt_records_are_not_marked_as_having_object_perception(self):
        self.assertEqual(
            recorded_condition({"preset": "amp1", "scene": "shirt", "amp1": {"depth": True}}), "RGB+C+D"
        )
        self.assertEqual(
            recorded_condition({"preset": "amp1", "scene": "robolab", "amp1": {"harness": "amp1_basic"}}),
            "RGB+C+D+T",
        )
        self.assertEqual(recorded_condition({"preset": "amp1-rgb"}), "RGB")
        self.assertIsNone(recorded_condition({"preset": "direct"}))

    @unittest.skipUnless(PINNED, "Optional Apple checkout")
    def test_generate_all_four_native_apple_harnesses_without_modifying_checkout(self):
        library()
        from amp.harnesses import overlays

        expected = [["no_perception", "rgb_only", "no_calibration"], ["rgb_only"], ["no_perception"], []]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(
                checkouts.checkout("ml-amp") / "src/amp/harnesses/amp1_basic", root / "amp1_basic"
            )
            for key, features in zip(IDS, expected, strict=True):
                name = PRESETS[key].apple_harness
                path = overlays.materialize(name, root)
                self.assertEqual(path.name, name)
                self.assertEqual((overlays.perception(path) or {}).get("overlays", []), features)


class Geometry(unittest.TestCase):
    def test_depth_holes_and_projection(self):
        frame = block()
        np.testing.assert_allclose(frame.point("head", 80, 60)["xyz_mm"], [400, 0, 1000], atol=0.005)
        frame.depth[60, 80] = 0
        self.assertIsNone(frame.point("head", 80, 60)["xyz_mm"])
        with self.assertRaises(InvalidCall):
            frame.point("head", -1, 3)
        xyz, rgb, counts = fuse({"head": frame}, None, stride=2, crop=False)
        self.assertEqual(xyz.shape, rgb.shape)
        self.assertEqual(counts, {"head": 4799})
        self.assertNotIn(0, xyz[:, 2])
        self.assertRaises(InvalidCall, fuse, {"head": frame}, None, cams="unsupported")

    @unittest.skipUnless(PINNED, "Optional Apple checkout")
    def test_amp_pixel_search_uses_server_patch_then_sdk_offsets(self):
        frame = block()
        frame.depth[60, 80] = 0
        near = frame.pick("head", 80, 60, search_px=0)
        self.assertNotIn("offset_px", near)
        self.assertAlmostEqual(near["depth"], 0.6, places=5)
        np.testing.assert_allclose(near["normal"], [0, 0, 1], atol=1e-6)
        frame.depth[:] = 0
        # The diagonal sample lies outside a radius-16 circle but is an SDK retry.
        frame.depth[76, 96] = 0.7
        with self.assertRaisesRegex(InvalidCall, "no valid depth"):
            frame.pick("head", 80, 60, search_px=0)
        self.assertEqual(frame.pick("head", 80, 60)["offset_px"], [16, 16])
        frame.depth[76, 96] = 0
        with self.assertRaisesRegex(InvalidCall, "no valid depth"):
            frame.pick("head", 80, 60)

    def test_camera_and_cloud_gates_are_host_side(self):
        for key in ("amp1-calibrated", "amp1-rgbd"):
            world = Mock(real=True, tabletop=False, views=HEAD)
            world.s.record = {"amp1": {}}
            world.s.actions = []
            world.capture.return_value = {"head": block(PRESETS[key].depth)}
            ep = Sensing(world, PRESETS[key])
            if key=="amp1-rgbd":
                self.assertRaises(InvalidCall, ep.request, "objects", [])
                self.assertRaises(InvalidCall, ep.request, "reperceive", [])
            self.assertRaises(InvalidCall, ep.request, "define_object", [None] * 6)
            if key == "amp1-calibrated":
                self.assertRaises(InvalidCall, ep.request, "depth", ["head"])
            world.capture.assert_not_called()
            self.assertEqual(ep.request("camera", ["head"])["frame"], "sg2_control")
            self.assertTrue(ep.request("rgb", ["head"]))
            if key=="amp1-calibrated":
                self.assertEqual(ep.request("objects", [])["objects"], [])
                self.assertEqual(ep.request("cloud", [None, 1, None, True])["xyz"]["shape"], [0,3])
            self.assertRaises(InvalidCall, ep.request, "rgb", ["wrist_left"])
            world.capture.assert_called_once()
            ep.invalidate()
            ep.request("rgb", ["head"])
            self.assertEqual(world.capture.call_count, 2)

    @unittest.skipUnless(PINNED, "Optional Apple checkout")
    def test_segmentation_and_edits_are_observation_driven(self):
        scene = Scene("shirt")
        frames = {"left": block(base=0)}
        scene.update(frames)
        (obj,) = scene.summary()["objects"]
        xyz = [0.4, 0, 0.1]
        self.assertEqual(scene.request("object_at", [xyz, 0.02])["id"], obj["id"])
        amended = scene.request("segment", [xyz, 11, None])
        scene.update(frames)
        self.assertEqual(scene.summary()["objects"][0]["id"], amended["id"])
        self.assertEqual(scene.summary()["objects"][0]["source"], "agent")
        with self.assertRaises(InvalidCall):
            scene.request("define_object", [None, None, None, "test", None, []])


class Notebook(unittest.TestCase):
    def test_can_cancel_a_long_sequence_of_requests(self):
        seen = []

        def check():
            if len(seen) >= 700:
                raise Cancelled()

        with Kernel(check) as kernel, self.assertRaises(Cancelled):
            kernel.run("for i in range(1000): ep.observe()", lambda op, args: seen.append(op))
        self.assertEqual(seen, ["observe"] * 700)


class CalibratedReal(OfflineLab, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.robot.base_transform.return_value = np.eye(4)
        self.robot.camera_joints.return_value = None
        self.robot.outside_arms.side_effect = lambda q, xyz, padding: np.ones(len(xyz), bool)
        self.fake = patch.object(sensors, "capture")
        self.capture = self.fake.start()
        self.addCleanup(self.fake.stop)
        self.capture.side_effect = lambda ip, views, depth, base, check, **kw: {k: block(depth) for k in views}

    def test_rgb_c_validates_only_calibration_and_shows_requested_images(self):
        r = self.run_policy(
            "amp1-calibrated",
            [
                cell("c=ep.camera('wrist_right'); print(c.fx,c.K.shape,c.frame); show(ep.rgb('head'))"),
                cell("ep.depth('head')"),
                cell("assert len(ep.objects())==len(ep.cloud().xyz)==0"),
                done(),
                report(),
            ],
        )
        self.assertEqual(r["camera_views"], ALL)
        self.assertEqual(r["status"], "no_action", r["error"])
        self.assertEqual([t["image_views"] for t in r["turns"]], [[], ["head"], [], [], []])
        self.assertTrue(r["turns"][1]["tool_calls"][0]["failed"])
        self.assertFalse(r["turns"][2]["tool_calls"][0]["failed"])
        self.assertNotIn("ep.depth", r["prompt"])
        self.assertTrue(all(not c.args[2] for c in self.capture.call_args_list))
        self.assertIn("180.0 (3, 3) sg2_control", r["turns"][0]["tool_calls"][0]["result"])
        self.device.execute.assert_not_called()

    def test_preview_and_two_pixel_grids_in_one_cell(self):
        frame = Frame(
            image(1, 672, 376),
            pinhole(360, 360, 320, 180),
            np.eye(4),
            np.full((376, 672), 0.7, dtype=np.float32),
            "fixture",
        )
        self.capture.side_effect = None
        self.capture.return_value = {"head": frame}
        code = """ep.preview([dict(kind='grip', hand='left', values=[5])])
def grid(us, vs):
    return [ep.point('head', u, v) for v in vs for u in us]
points = grid(range(100,231,5), range(220,341,5))
points += grid(range(20,660,30), range(180,376,15))"""
        r = self.run_policy(
            "amp1-rgbd", [cell(code), cell("print(len(points), points[-1]['depth_mm'])"), done(), report()]
        )
        self.assertEqual(r["status"], "no_action", r["error"])
        first, second = [t["tool_calls"][0] for t in r["turns"][:2]]
        self.assertFalse(first["failed"], first["result"])
        events = first["events"]
        self.assertEqual(events[0]["name"], "ep.preview")
        self.assertFalse(events[0]["result"]["executed"])
        self.assertEqual([e["name"] for e in events[1:]], ["ep.point"] * 983)
        self.assertEqual(events[-1]["arguments"], ["head", 650, 375])
        self.assertEqual({e["capture"] for e in events}, {1})
        self.assertIn("983 700", second["result"])
        self.assertEqual(r["turns"][1]["control_step"], 0)
        kernel = r["local_kernel"]
        self.assertRegex(kernel["sha256"], r"^[0-9a-f]{64}$")
        self.assertIsNone(kernel["sensor_requests_per_cell"])
        self.assertEqual(self.lab.summaries()[0]["local_kernel"], kernel)
        legacy = {k: v for k, v in r.items() if k != "local_kernel"}
        self.assertIsNone(self.lab.summaries([legacy])[0]["local_kernel"])
        row = next(csv.DictReader(io.StringIO(self.lab.csv())))
        self.assertEqual(row["local_kernel_sha256"], kernel["sha256"])
        self.assertEqual(row["sensor_requests_per_cell"], "unlimited")
        for request in self.planner.call_args_list:
            self.assertNotIn(kernel["sha256"], json.dumps(request.args[0]))
        self.capture.assert_called_once()
        self.device.execute.assert_not_called()

    def test_camera_names_are_exactly_the_selected_views(self):
        for wrists in ([], ["wrist_left"], ["wrist_left", "wrist_right"]):
            with self.subTest(wrists=wrists):
                r = self.run_policy(
                    "amp1-rgbd",
                    [cell("print(ep.observe()['cameras'])"), done(), report()],
                    wrist_cameras=wrists,
                )
                expected = ["head", *wrists]
                first = self.planner.call_args_list[0].args[0]["messages"][0]["content"]
                from .policy import load
                self.assertEqual(first,load(PRESETS["amp1-rgbd"].apple_harness).system)
                obs = r["turns"][0]["tool_calls"][0]["events"][0]["result"]
                self.assertGreater(obs["control_dt"], 0)
                self.assertEqual(list(obs["cameras"]), expected)
                self.assertEqual([c["name"] for c in obs["embodiment"]["cameras"]], expected)
                self.assertEqual(list(obs["calibration"]), expected)
                self.assertEqual(r["camera_views"], expected)
                self.device.execute.assert_not_called()

    def test_rgb_c_d_uses_one_frame_until_refresh_and_never_returns_objects(self):
        code = """obs=ep.observe()
cam=ep.cameras()["head"]
d=ep.depth("head")
xyz=cam.unproject(80,60,d[60,80])
uv,z=cam.project([xyz])
assert np.allclose(uv,[[80,60]]) and np.isclose(z[0],.6)
assert np.allclose(xyz,[.4,0,1])
cloud=ep.cloud(stride=3)
assert cloud.cams==["head"] and cloud.seq==obs["capture"]
assert len(cloud.xyz)==len(cloud.cam_index)==len(cloud.rgb)
assert ep.point("head",80,60)["xyz_mm"]==[400.,0.,1000.]
assert np.allclose(ep.pick("head",80,60)["point"],xyz)
show(ep.annotate("head",[xyz]))
show(d)"""
        r = self.run_policy("amp1-rgbd", [cell(code), cell("ep.objects()"), done(), report()])
        self.assertEqual(r["status"], "no_action", r["error"])
        self.assertEqual(r["camera_views"], HEAD)
        self.assertIn("**No perception.**", r["prompt"])
        call = r["turns"][0]["tool_calls"][0]
        self.assertFalse(call["failed"], call["result"])
        self.assertTrue(r["turns"][1]["tool_calls"][0]["failed"])
        self.assertEqual(len(r["turns"][1]["images"]), 2)
        self.assertEqual({e["capture"] for e in call["events"]}, {2})
        self.assertEqual(self.capture.call_count, 2)
        self.assertEqual(self.lab.summaries()[0]["amp1_condition"], "RGB+C+D")
        self.assertEqual(next(csv.DictReader(io.StringIO(self.lab.csv())))["amp1_condition"], "RGB+C+D")
        self.assertNotIn("array", json.dumps(call["events"]))
        self.device.execute.assert_not_called()

    @unittest.skipUnless(PINNED, "Optional Apple checkout")
    def test_reperceive_then_preview_keeps_the_displayed_capture(self):
        code = """obs=ep.observe()
items=ep.reperceive()
assert items.ids()==ep.objects().ids()
bad=ep.preview_both({'right':[rh.waypoint(1,[2.,2.,2.,1.,0.,0.,0.])]})
assert not bad['ok'] and bad['issues'] and bad['duration']==0 and bad['q']==[]"""
        r = self.run_policy("amp1", [cell(code), done(), report()])
        c = r["turns"][0]["tool_calls"][0]
        self.assertFalse(c["failed"], c["result"])
        self.assertEqual({e["capture"] for e in c["events"]}, {2})
        self.assertEqual(self.capture.call_count, 2)
        self.device.execute.assert_not_called()

    @unittest.skipUnless(PINNED, "Optional Apple checkout")
    def test_real_adapter_t_tools_from_synthetic_depth_no_motion(self):
        code = """items=ep.objects()
assert len(items)==1 and items[items.ids()[0]].n_points>0
item=items[0]
assert ep.object_at_pixel('head',80,60)['id']==item.id
assert ep.object_at(item.centroid)['id']==item.id
pts,colors=ep.object_points(item)
assert pts.shape==colors.shape and len(pts)>100
obj=ep.segment('head',80,60)
assert ep.reperceive().get(obj.id).source=='agent'
replacement=ep.define_object(aabb=obj.aabb,replace=[obj],label="red")
show(ep.render("top",size=(320,240)))
ep.forget_object(replacement)
assert not ep.objects().get(replacement.id)"""
        r = self.run_policy("amp1", [cell(code), done(), report()])
        self.assertEqual(r["status"], "no_action", r["error"])
        self.assertEqual(r["camera_views"], HEAD)
        call = r["turns"][0]["tool_calls"][0]
        self.assertFalse(call["failed"], call["result"])
        self.assertTrue(r["amp1"]["perception_revision"])
        self.assertTrue(r["amp1"]["perception_settings"]["arm_mask"])
        self.assertEqual(len(r["turns"][1]["images"]), 1)
        self.assertEqual({e["capture"] for e in call["events"]}, {1})
        self.assertNotIn("data:image", json.dumps(r["turns"][0]["context"]))
        self.device.execute.assert_not_called()

    def test_invalid_camera_conditions_stop_before_inference_or_motion(self):
        for data in ({}, {"head": block(False)}, {"head": block()}):
            with self.subTest(views=list(data)):
                self.capture.side_effect = None
                self.capture.return_value = data
                r = self.run_policy(
                    "amp1-rgbd",
                    [cell("ep.execute([])")],
                    wrist_cameras=["wrist_left"] if data and data["head"].depth is not None else [],
                )
                self.assertEqual(r["status"], "failed")
                self.planner.assert_not_called()
                self.device.execute.assert_not_called()
                self.robot.path.assert_not_called()
        self.lab.inputs = ["joints"]
        with self.assertRaises(ValueError):
            self.run_policy("amp1-calibrated", [])
