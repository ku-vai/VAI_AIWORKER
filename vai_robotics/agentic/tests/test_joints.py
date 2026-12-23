"""Viewer tests use local WebSocket clients and synthetic robot feedback only."""
import asyncio
import os
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
from aiohttp import WSCloseCode, WSServerHandshakeError, WSMsgType
from aiohttp.test_utils import TestClient, TestServer

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

from vai_robotics.agentic.dashboard import joints
from vai_robotics.agentic.dashboard.server import make_app
from vai_robotics.agentic.robots.sg2 import execution
from vai_robotics.agentic.runtime.joints import JointStream
from vai_robotics.agentic.simulations.shirt.simulation import ShirtSimulation


class Sockets(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stream = JointStream(execution.JOINT_NAMES)
        self.home = np.zeros(19)
        self.stream.reset("first", "sim", "arm", self.home)
        self.lab = Mock(joint_stream=self.stream, robot_ip="192.0.2.1")
        self.client = await self.enterAsyncContext(TestClient(TestServer(make_app(self.lab))))
        self.origin = str(self.client.make_url("/")).rstrip("/")

    async def connect(self):
        return await self.client.ws_connect("/api/joints", origin=self.origin)

    async def test_fresh_initial_pose_coalescing_and_reconnect(self):
        ws = await self.connect()
        init = await ws.receive_json(timeout=1)
        self.assertEqual((init["type"], init["session"], init["scene"], init["mode"], init["hz"]),
                         ("init", "first", "arm", "sim", 40))
        self.assertEqual(tuple(init["joint_names"]), execution.JOINT_NAMES)
        self.assertEqual(init["joint_names"][-2:], ["gripper_l_joint1", "gripper_r_joint1"])
        self.assertIsNone(init["faces"])
        first = await ws.receive_json(timeout=1)
        self.assertEqual(first["q"], self.home.tolist())
        self.assertEqual(first["type"], "pose")

        # Leave several socket ticks between changes. Idle frames must not queue.
        self.stream.publish(self.home.copy())
        await asyncio.sleep(.09)
        pose = self.home.copy()
        for i in range(1, 101):
            pose[-2:] = [i/100, i/200]
            self.stream.publish(pose)
        pose.fill(-1)
        latest = await ws.receive_json(timeout=1)
        self.assertEqual(latest["q"][-2:], [1, .5])
        self.assertEqual(latest["seq"], first["seq"] + 100)
        self.assertGreater(latest["t"], first["t"])
        await ws.close()

        other = await self.connect()
        self.assertEqual(await other.receive_json(timeout=1), init)
        self.assertEqual(await other.receive_json(timeout=1), latest)
        await other.close()

    async def test_session_reset_shirt_mesh_is_owned_and_topology_sent_once(self):
        ws = await self.connect()
        await ws.receive_json(timeout=1)
        await ws.receive_json(timeout=1)
        cloth = SimpleNamespace(faces=np.array([[0, 1, 2]]), uv=np.array([[0, 0], [1, 0], [0, 1]]),
                                vertices=np.array([[.3, .1, .86], [.4, .1, .86], [.3, .2, .86]]))
        self.stream.reset("second", "sim", "shirt", self.home, cloth)
        init = await ws.receive_json(timeout=1)
        self.assertEqual((init["session"], init["scene"]), ("second", "shirt"))
        self.assertEqual(init["faces"], [0, 1, 2])
        self.assertEqual(init["uv"], [0, 0, 1, 0, 0, 1])
        pose = await ws.receive_json(timeout=1)
        self.assertEqual(pose["vertices"], cloth.vertices.ravel().tolist())
        cloth.vertices[0, 2] = .87
        self.stream.publish(self.home, cloth.vertices)
        cloth.vertices[0, 2] = .88
        next_pose = await ws.receive_json(timeout=1)
        self.assertEqual(next_pose["type"], "pose")
        self.assertEqual(next_pose["vertices"][2], .87)
        self.assertNotIn("faces", next_pose)
        await ws.close()

    async def test_read_only_and_same_origin(self):
        for origin in (None, "http://example.com", "null"):
            with self.assertRaises(WSServerHandshakeError) as exc:
                await self.client.ws_connect("/api/joints", origin=origin)
            self.assertEqual(exc.exception.status, 403)
        ws = await self.connect()
        await ws.receive_json(timeout=1)
        await ws.receive_json(timeout=1)
        await ws.send_json({"action": "approve", "group": "ignored"})
        msg = await ws.receive(timeout=2)
        self.assertEqual((msg.type, msg.data), (WSMsgType.CLOSE, WSCloseCode.POLICY_VIOLATION))
        self.lab.control.assert_not_called()
        self.lab.start.assert_not_called()

    async def test_real_uses_one_passive_receiver_and_expires_stale_data(self):
        feedback = Mock()
        measured = self.home.copy()
        measured[-1] = .7
        feedback.latest.return_value = dict(ready=False, q=measured)
        self.stream.reset("real", "real", "arm", self.home)
        with patch.object(joints, "_feedback_receiver", return_value=feedback) as factory:
            a, b = await self.connect(), await self.connect()
            factory.assert_called_once_with(self.lab.robot_ip)
            for ws in (a, b):
                self.assertEqual((await ws.receive_json(timeout=1))["mode"], "real")
                self.assertIsNone((await ws.receive_json(timeout=1))["q"])
            feedback.latest.return_value = dict(ready=True, q=measured)
            for ws in (a, b):
                self.assertEqual((await ws.receive_json(timeout=1))["q"], measured.tolist())
            await a.close()
            feedback.close.assert_not_called()
            feedback.latest.return_value = dict(ready=False, q=measured)
            self.assertIsNone((await b.receive_json(timeout=1))["q"])
            self.stream.reset("sim", "sim", "arm", self.home)
            self.stream.publish(measured, session="real")
            self.assertEqual((await b.receive_json(timeout=1))["mode"], "sim")
            self.assertEqual((await b.receive_json(timeout=1))["q"], self.home.tolist())
            feedback.close.assert_called_once_with()
            await b.close()


class Producers(unittest.TestCase):
    def test_arm_updates_outnumber_jpegs_without_changing_recording_rate(self):
        robot, rec = Mock(), Mock()
        device = execution.Simulation(robot, np.zeros(19), rec)
        device.publish_joints = Mock()
        target = np.zeros(19)
        target[-2] = .01
        device.execute([(0, target)], 0, lambda: None, Mock())
        self.assertEqual(device.publish_joints.call_count, 3)
        np.testing.assert_array_equal(device.publish_joints.call_args.args[0], target)
        self.assertEqual(rec.capture.call_count, 1)
        self.assertEqual(rec.measure.call_count, 2)

    def test_shirt_pose_published_before_render(self):
        device = ShirtSimulation.__new__(ShirtSimulation)
        device.publish_joints = Mock()
        device.view, device.rec, device.frames = Mock(), Mock(), []
        q, vertices = np.zeros(19), np.zeros((3, 3))
        device.view.jpeg.side_effect = lambda *_: device.publish_joints.assert_called_once_with(q, vertices)
        device.capture(q, vertices)
        self.assertEqual(len(device.frames), 1)

    def test_real_reports_measured_pose_not_command(self):
        device = execution.RealRobot(Mock(), "192.0.2.1", "head", Mock())
        device.camera, device.publish_joints = Mock(), Mock()
        q = np.zeros(19)
        q[6] = q[13] = -1.5708
        measured, target = q.copy(), q.copy()
        measured[-1], target[-1] = .01, .02
        with patch.object(execution, "SafetyBoxClient") as factory:
            client = factory.return_value
            client.receiver.latest.return_value = dict(ready=True, q=q, stream_id="x", bridge_id="y",
                                                       owner_session_id=None)
            client.step.return_value = dict(state="ACTIVE", q_command=target, acknowledged_seq=3,
                                            feedback=dict(q=measured))
            client.sequence = 4
            with patch.object(execution.robot_client, "SG2RobotStateSubscriber",return_value=client):
                device.observe(lambda: None)
            device.execute([(0, target)], 0, lambda: None, Mock())
        observed = [call.args[0][-1] for call in device.publish_joints.call_args_list]
        # Observation, before/after command subscription, then measured feedback.
        self.assertEqual(observed, [0., 0., 0., .01])
