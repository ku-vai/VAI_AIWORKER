"""Offline checks for the Docker transport, action contract and dashboard trial path."""
import base64
import json
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from vai_robotics.agentic.benchmarks.robolab import catalog, client, policy, transport
from vai_robotics.agentic.runtime.experiments import Experiments
from vai_robotics.agentic.runtime.planners import Cancelled, ChatCompletions

TASK = "BananaInBowlTask"
ROW = [0, 0, .02, 0, 0, 0, 0]
FINISH = dict(assessment="satisfied", message="종료", actions=[])


def acting(*rows):
    return dict(assessment="acting", message="이동", actions=list(rows))


class Transport(unittest.TestCase):
    def worker(self, script, check=lambda: None):
        source = b"""
import json, os, sys, time
def emit(event, **fields):
    print('@@AGENTIC@@' + json.dumps(dict(event=event, **fields)))
emit('pid', pid=os.getpid())
""" + script
        self.enterContext(patch.object(transport, "SOURCE", Mock(read_bytes=Mock(return_value=source))))
        self.enterContext(patch.object(transport, "docker_command", return_value=[sys.executable, "-u"]))
        return transport.Worker(TASK, 0, check)

    def test_log_drain_short_loader_one_action_and_eof(self):
        with self.worker(b"""
print("x"*200000)
print("y"*200000, file=sys.stderr)
print("partial log", end="")
emit("observation", step=0, task=sys.argv[1], seed=sys.argv[2])
request = json.loads(sys.stdin.buffer.readline())
emit("observation", step=1, values=request["action"])
assert not sys.stdin.buffer.readline()
""") as worker:
            self.assertNotIn("\n", worker.launch)
            self.assertEqual(worker.observe(), dict(event="observation", step=0, task=TASK, seed="0"))
            self.assertEqual(worker.observe(ROW)["values"], ROW)
        self.assertEqual(worker.proc.returncode, 0)
        self.assertTrue(all(not thread.is_alive() for thread in worker.readers))

    def test_worker_failure_reports_without_hanging(self):
        with self.assertRaisesRegex(RuntimeError, "missing scene"), \
                self.worker(b'emit("error", error="missing scene")') as worker:
            worker.observe()
        self.assertIsNotNone(worker.proc.returncode)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux pidfd")
    def test_cancel_waiting_for_simulator_reaps_only_owned_process(self):
        stopped = False

        def check():
            if stopped:
                raise Cancelled()

        with self.assertRaises(Cancelled), self.worker(b'emit("observation")\ntime.sleep(10)', check) as worker:
            worker.observe()
            stopped = True
            worker.observe()
        self.assertEqual(worker.proc.returncode, -signal.SIGTERM)

    def test_timeout_closes_stdin(self):
        with patch.object(transport, "STEP_TIMEOUT", .05), self.assertRaises(TimeoutError), \
                self.worker(b'emit("observation")\nsys.stdin.buffer.read()') as worker:
            worker.observe()
            worker.observe(ROW)
        self.assertEqual(worker.proc.returncode, 0)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux procfs")
    def test_signal_refuses_a_process_with_a_different_launch_marker(self):
        with self.worker(b'emit("observation")\nsys.stdin.buffer.readline()\nemit("observation", step=1)') as worker:
            worker.observe()
            with patch.object(worker, "launch", worker.launch + "_different"):
                worker._signal(15)
            self.assertEqual(worker.observe(ROW)["step"], 1)
        self.assertEqual(worker.proc.returncode, 0)


class DROID(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.frames = {name: cv2.imencode(".jpg", np.full((36, 64, 3), i*100, np.uint8))[1].tobytes()
                       for i, name in enumerate(policy.VIEWS)}
        selection = dict(task=TASK, seed=1, variant="default", task_instruction="original")
        self.enterContext(patch.object(catalog, "selection", return_value=selection))
        self.worker = self.enterContext(patch.object(client, "Worker")).return_value.__enter__.return_value
        self.planner = ChatCompletions("offline", "http://localhost")
        self.planner.generate = Mock()
        robot = Mock(home=np.zeros(19))
        self.lab = Experiments(root, {"offline": self.planner}, robot_factory=lambda: robot)
        self.addCleanup(self.lab.close)

    def state(self, step, *, success=False, truncated=False):
        return dict(step=step, task=TASK, seed=1, instruction="original", hz=15, max_steps=750,
                    q=[step*.005]+[0]*7, ee_pos=[.4, .1, .5], ee_quat=[1, 0, 0, 0],
                    images={key: base64.b64encode(value).decode() for key, value in self.frames.items()},
                    success=success, truncated=truncated)

    def run_episode(self, states, generate, inputs=None):
        self.worker.observe.side_effect = states
        self.planner.generate.side_effect = generate
        self.lab.new_session("sim", "robolab", task=TASK, seed=1, inputs=inputs)
        self.lab.start(self.lab.session, "새 지시", ["offline"])
        self.lab.future.result(5)
        self.assertFalse(self.lab.error)
        record, = self.lab.gallery()
        return record

    def test_one_invalid_row_rejects_whole_chunk(self):
        self.assertEqual(policy.decode(acting(ROW), 1)["actions"], [dict(kind="droid", values=ROW)])
        for row in (ROW[:6], [True]*7, [0]*6+[-1], [0]*6+[1.1], [.09, .09]+[0]*5,
                    [0, 0, 0, 0, .4, .4, 1], [float("nan")]+[0]*6, [0]*6+[float("inf")]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                policy.decode(acting(ROW, row), 15)
        for plan in (acting(), acting(*[ROW]*16), dict(FINISH, actions=[ROW]), dict(FINISH, tool="run")):
            with self.assertRaises(ValueError):
                policy.decode(plan, 20)
        with self.assertRaises(ValueError):
            policy.decode(acting(ROW, ROW), 1)

    def test_research_stops_at_the_worker_verdict_without_sending_later_steps(self):
        cases={
            "saycan":[dict(skills=[dict(label=f"skill {i}",actions=[ROW,ROW],affordance=1.) for i in range(4)]),
                      dict(scores=[1,0,0,0,0])],
            "inner-monologue":[dict(objects=["banana"]),dict(goals=["in bowl"],skill="place",done=False),
                               dict(actions=[ROW,ROW])],
            "code-as-policies":[dict(code=f"ep.execute({[ROW,ROW]!r})")],
        }
        for name,replies in cases.items():
            with self.subTest(name=name):
                self.worker.reset_mock()
                self.worker.observe.side_effect=[self.state(0),self.state(1,success=True)]
                self.planner.generate.side_effect=[json.dumps(r) for r in replies]
                self.lab.new_session("sim","robolab",task=TASK,seed=1)
                self.lab.start(self.lab.session,"test",["offline"],preset=name)
                self.lab.future.result(5)
                self.assertFalse(self.lab.error)
                record=self.lab.gallery()[0]
                self.assertEqual(record["status"],"completed",record["error"])
                self.assertEqual(record["stop_reason"],"benchmark_terminated")
                self.assertTrue(record["benchmark_success"])
                self.assertEqual(record["robolab"]["steps"],1)
                self.assertEqual(self.worker.observe.call_count,2)
                self.worker.observe.assert_called_with(ROW)
                self.assertEqual(record["turns"][0]["image_views"],list(policy.VIEWS))
                self.assertEqual(record["turns"][-1]["plan"]["actions"],[dict(kind="droid",values=ROW)])

    def test_rejection_raw_io_and_early_official_success(self):
        snapshots = []
        replies = [acting(ROW, [0]*6+[2]), acting(ROW, ROW)]

        def generate(text, images, stop, schema):
            snapshots.append(self.lab.active_trial)
            return json.dumps(replies[len(snapshots)-1])

        record = self.run_episode([self.state(0), self.state(1, success=True)], generate)
        self.assertEqual((record["status"], record["video_status"]), ("completed", "ready"), record["error"])
        self.assertTrue(record["benchmark_success"])
        self.assertIsNone(record["rating"])
        self.assertEqual(self.worker.observe.call_count, 2)
        self.worker.observe.assert_called_with(ROW)
        self.assertEqual(record["joint_names"], policy.JOINT_NAMES)
        self.assertEqual(record["start_q"], [0]*8)
        self.assertGreater(record["motion_s"], 0)  # joint zero was the sole moving joint
        rejected, turn = record["turns"]
        self.assertTrue(rejected["rejected"])
        self.assertEqual(turn["context"]["last_rejection"], rejected["rejected"])
        self.assertEqual(turn["context"]["instruction"], "새 지시")
        self.assertNotIn("ee_pos", turn["context"])
        self.assertEqual(turn["actual"][0]["step"], 1)
        self.assertEqual(len(turn["actual"]), 1)
        self.assertEqual(len(self.lab.live["actions"]), 1)
        folder = Path(self.lab.root) / record["id"]
        self.assertTrue((folder / "motion.mp4").is_file())
        self.assertTrue((folder / "full.mp4").is_file())
        self.assertEqual(turn["images"], rejected["images"])
        self.assertEqual([(folder / name).read_bytes() for name in turn["images"]], list(self.frames.values()))
        self.assertEqual(self.planner.generate.call_args.args[1], list(self.frames.values()))
        self.assertEqual(snapshots[1]["turns"][1]["raw"], {"input": self.planner.generate.call_args.args[0]})
        self.assertEqual(json.loads(turn["raw"]["output"]), replies[1])

    def test_model_claim_is_not_a_benchmark_result_and_inputs_can_be_disabled(self):
        record = self.run_episode([self.state(0)], [json.dumps(FINISH)], inputs=[])
        self.assertIsNone(record["benchmark_success"])
        self.assertEqual(record["assessment"], "satisfied")
        self.assertEqual(record["turns"][0]["context"], {"instruction": "새 지시"})
        self.assertIsNone(self.planner.generate.call_args.args[1])
        self.assertFalse(list((self.lab.root / record["id"]).glob("policy-*.jpg")))
        self.assertIsNotNone(self.lab.frame)  # operator and video still have observations

    def test_official_truncation_stops_the_remaining_actions(self):
        record = self.run_episode([self.state(0), self.state(1, truncated=True)], [json.dumps(acting(ROW, ROW))])
        self.assertIs(record["benchmark_success"], False)
        self.assertEqual(record["robolab"]["steps"], 1)
        self.assertEqual(self.planner.generate.call_count, 1)

    def test_wrong_environment_is_rejected_before_inference(self):
        record = self.run_episode([dict(self.state(0), seed=5)], [])
        self.assertEqual((record["status"], record["video_status"]), ("failed", "failed"))
        self.assertIn("환경", record["error"])
        self.assertEqual(record["video_error"], "")
        self.assertIsNone(record["benchmark_success"])
        self.planner.generate.assert_not_called()

    def test_cancel_before_initial_frame_does_not_report_video_failure(self):
        record = self.run_episode([Cancelled()], [])
        self.assertEqual((record["status"], record["error"], record["video_error"]), ("stopped", "", ""))
        self.assertIsNone(record["benchmark_success"])
        self.planner.generate.assert_not_called()
