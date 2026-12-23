"""Exercise SG2 startup on loopback or in memory only. Never bind the robot port."""
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import zmq

from ..robots.sg2 import execution
from ..runtime.planners import Cancelled
from package.fixed_quest_transport import SG2RobotCommandPublisher
from package.intent_sim_bridge import IntentSimBridge


class CommandStartup(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros(19)
        self.q[6] = self.q[13] = -1.5708
        self.bridge = IntentSimBridge(self.q)
        self.device = execution.RealRobot(Mock(), "127.0.0.1", "head", Mock())
        self.device.camera = Mock()
        self.device.q = self.q.copy()
        self.target = self.q.copy()
        self.target[-1] = .02
        self.receiver = Mock()
        del self.receiver.cache
        self.receiver.latest = lambda: self.bridge.latest(time.monotonic())
        receiver = self.enterContext(patch("package.robot_client.SG2RobotStateReceiver"))
        receiver.return_value.start.return_value = self.receiver
        self.publisher = Mock()
        self.factory = self.enterContext(patch("package.robot_client.SG2RobotCommandPublisher",
                                               return_value=self.publisher))

    def run_motion(self, check=lambda: None):
        self.device.execute([(0, self.target)], 0, check, Mock())

    def test_delayed_subscriber_uses_a_separate_deadline_before_first_arm(self):
        # A real XPUB and SUB, both on loopback and an ephemeral port. Bring
        # the subscriber online *after* the old 0.5 second arming window.
        ctx = self.enterContext(zmq.Context())
        sub = self.enterContext(ctx.socket(zmq.SUB))
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.CONFLATE, 1)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        pub = self.enterContext(SG2RobotCommandPublisher(enabled=True, port=0, bind_ip="127.0.0.1",
                                                         track_subscriptions=True))
        self.factory.return_value = pub
        received = []
        started = time.monotonic()
        connected = False

        def check():
            nonlocal connected
            if not connected and time.monotonic() - started > .6:
                sub.connect(pub.endpoint)
                connected = True

        def feedback():
            now = time.monotonic()
            if sub.poll(0, zmq.POLLIN):
                packet = sub.recv_json()
                received.append((packet["mode"], now - started))
                self.bridge.now = now
                self.bridge.send(packet)
            return self.bridge.latest(now)

        self.receiver.latest = feedback
        with patch.object(pub, "send", wraps=pub.send) as send:
            self.run_motion(check)
            self.assertEqual(send.call_args.args[0]["mode"], "stop")
            self.assertEqual(sum(c.args[0]["mode"] == "arm" for c in send.call_args_list), 1)
        self.factory.assert_called_once()
        self.assertTrue(self.factory.call_args.kwargs["track_subscriptions"])
        self.assertEqual(received[0][0], "arm")
        self.assertGreaterEqual(received[0][1], .6)
        self.assertEqual(received[-1][0], "command")
        np.testing.assert_allclose(self.device.q, self.target, atol=1e-7)

    def test_timeout_stop_or_drift_before_subscription_sends_nothing(self):
        self.publisher.subscription_ready.return_value = False
        self.device.CONNECT_TIMEOUT = .04
        with self.assertRaisesRegex(TimeoutError, "제어권을 요청하지"):
            self.run_motion()
        self.publisher.send.assert_not_called()
        self.publisher.close.assert_called_once()
        self.publisher.reset_mock()
        def stop():
            if self.publisher.subscription_ready.called:
                raise Cancelled()
        with self.assertRaises(Cancelled):
            self.run_motion(stop)
        self.publisher.send.assert_not_called()
        self.publisher.close.assert_called_once()
        self.publisher.reset_mock()
        def drift(ip):
            self.bridge.q[-1] += .04
            return True
        self.publisher.subscription_ready.side_effect = drift
        with self.assertRaisesRegex(RuntimeError, "시작 자세"):
            self.run_motion()
        self.publisher.send.assert_not_called()
        self.publisher.close.assert_called_once()

    def test_other_owner_during_connection_is_never_preempted(self):
        def other_owner(ip):
            self.receiver.latest = lambda: dict(self.bridge.latest(time.monotonic()), owner_session_id="other")
            return True
        self.publisher.subscription_ready.side_effect = other_owner
        with self.assertRaisesRegex(RuntimeError, "다른 제어기"):
            self.run_motion()
        self.publisher.send.assert_not_called()
        self.publisher.close.assert_called_once()

    def test_subscription_does_not_replace_robot_acknowledgment(self):
        self.publisher.subscription_ready.return_value = True
        # All packets are accepted locally but none reaches the mock bridge.
        with self.assertRaisesRegex(RuntimeError, "제어권 승인을 받지 못했습니다"):
            self.run_motion()
        modes = [c.args[0]["mode"] for c in self.publisher.send.call_args_list]
        self.assertEqual(set(modes), {"arm", "stop"})
        self.assertEqual(modes[-1], "stop")
        self.publisher.close.assert_called_once()
