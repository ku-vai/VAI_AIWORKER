"""Exercise the container protocol without importing Isaac, Docker or a GPU runtime."""
import io
import json
import sys
import unittest
from unittest.mock import Mock, call, patch

from vai_robotics.agentic.benchmarks.robolab import isaac_worker


class IsaacWorker(unittest.TestCase):
    def test_rejects_invalid_actions_before_stepping(self):
        for values in ([0] * 6, [0] * 8, [True] * 7, [float("nan")] * 7,
                       [.08, .08, 0, 0, 0, 0, 0], [0, 0, 0, .4, .4, 0, 0],
                       [0] * 6 + [-.1], [0] * 6 + [1.1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                isaac_worker.read_action(io.BytesIO(json.dumps({"action": values}).encode() + b"\n"))
        for line in (b"", b'{"close":true}\n'):
            self.assertIsNone(isaac_worker.read_action(io.BytesIO(line)))

    def test_native_result_stops_episode_after_exactly_one_command(self):
        action = [0, .02, 0, 0, 0, 0, 1]
        line = json.dumps({"action": action}).encode() + b"\n"
        for success in (False, True):
            env = Mock(device="cuda:0")
            env.reset.side_effect = [("first", {}), ("second", {})]
            env.get_env_results.side_effect = [[{"success": None}], [{"success": success}]]
            env.step.return_value = ("final", 0, success, not success, {})
            torch, emit = Mock(), Mock()
            stream = io.BytesIO(line * 2)
            with patch.dict(sys.modules, torch=torch), patch.object(isaac_worker, "observation", return_value={}) as obs:
                isaac_worker.serve(env, stream, emit, {"seed": 10})
            self.assertEqual(env.reset.call_args_list, [call(), call()])
            self.assertEqual(obs.call_args_list, [call("second"), call("final")])
            torch.tensor.assert_called_once_with([action], dtype=torch.float32, device=env.device)
            env.step.assert_called_once_with(torch.tensor.return_value)
            self.assertEqual(emit.call_args_list, [
                call("observation", step=0, seed=10, success=False, truncated=False),
                call("observation", step=1, seed=10, success=success, truncated=not success),
            ])
            self.assertEqual(stream.read(), line)
