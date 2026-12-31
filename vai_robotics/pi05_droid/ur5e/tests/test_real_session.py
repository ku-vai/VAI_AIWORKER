"""Run whole START, STOP and RESET sessions against a robot that exists only in memory."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread, Timer
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.pi05_droid.ur5e.fingertips import Fingertips
from vai_robotics.pi05_droid.ur5e.kinematics import Control
from vai_robotics.pi05_droid.ur5e.real_session import Filtered, Limits, RealSession
from vai_robotics.pi05_droid.ur5e import real_session
from vai_robotics.pi05_droid.ur5e.recording import RealRecorder
from vai_robotics.ur5e.real import RealUR5e
from vai_robotics.pi05_droid.ur5e.scene import build_model
from vai_robotics.ur5e.rg2_visual import fingertip_rise_mm, rg2_angle
from .fake_robot import START, TOOL, FakeArm, FakeCameras, FakeGripper, FakeRTDE


class FakeWindow:
    """Report ten times a second like the real window, and keep what it was asked to display."""

    def __init__(self):
        self.requests, self.silent, self.shown = [], False, []

    def poll(self):
        pending, self.requests = self.requests, []
        return pending if self.silent else [*pending, dict(alive=True)]

    def live(self, status, images, **content):
        self.shown.append((status, images, content))


class RealSessionTest(unittest.TestCase):
    def setUp(self):
        self.arm, self.gripper, self.cameras, self.window = FakeArm(), FakeGripper(), FakeCameras(), FakeWindow()
        self.calls, self.delay, self.error, self.joint_velocity = 0, 0., None, .3
        self.close_gripper = 0.

    def infer(self, inputs):
        self.calls += 1
        if self.calls > 1:  # The first call is the warm-up.
            time.sleep(self.delay)
            if self.error:
                raise self.error
        chunk = np.zeros((15, 8), np.float32)
        chunk[:, 1], chunk[:, 7] = self.joint_velocity, self.close_gripper
        return {"actions": chunk}

    def open(self, *, limits=Limits(.0, .25), chunks=2, horizon=3, **options):
        session = RealSession(self.arm, self.gripper, self.cameras, self.window, yaw_deg=180., chunks=chunks,
                              horizon=horizon, limits=limits, **options)
        self.enterContext(session)
        server = Thread(target=session.serve, args=(self.infer,))
        server.start()
        self.addCleanup(server.join)
        self.addCleanup(session._closing.set)
        self.wait(lambda: self.phase == "idle")
        return session

    @property
    def phase(self):
        return self.window.shown[-1][0]["phase"] if self.window.shown and self.window.shown[-1][0] else None

    @property
    def note(self):
        return self.window.shown[-1][2]["note"]

    def wait(self, condition, seconds=10.):
        deadline = time.monotonic() + seconds
        while not condition():
            self.assertLess(time.monotonic(), deadline, f"timed out: {self.window.shown[-1][2] if self.window.shown else None}"[:400])
            time.sleep(.005)

    def start(self):
        self.window.requests.append(dict(run="reach"))
        self.wait(lambda: self.arm.commands)

    def assert_stopped(self, note):
        self.wait(lambda: note in self.note)
        self.assertFalse(self.arm.motion_enabled)
        count = len(self.arm.commands)
        time.sleep(.1)
        self.assertEqual(len(self.arm.commands), count)

    def test_moves_only_after_start_and_finishes(self):
        self.open()
        time.sleep(.1)
        self.assertFalse(self.arm.motion_enabled or self.arm.commands)
        self.start()
        self.assert_stopped("Finished.")
        self.assertEqual(self.calls, 3)
        self.assertGreater(np.abs(self.arm.q - START).max(), .01)
        self.assertEqual(self.gripper.driven, [])
        status, images, content = self.window.shown[-1]
        self.assertEqual(set(images), {"front", "wrist"})
        self.assertTrue(any(shown[2]["observation"] for shown in self.window.shown))

    def test_targets_stay_inside_the_workspace_without_jumps(self):
        session = self.open(limits=Limits(0., .02), chunks=2, horizon=8)
        self.start()
        self.assert_stopped("Finished.")
        path = np.array([xyz for _, xyz, _ in self.arm.commands])
        self.assertLessEqual(np.abs(path - session.reset_pose[0]).max(), .02 + 1e-6)
        self.assertGreater(np.abs(path - session.reset_pose[0]).max(), .019)
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        self.assertLessEqual(steps.max(), .025 + 1e-6)

    def test_the_whole_predicted_motion_is_executed(self):
        self.joint_velocity = .3
        session = self.open(limits=Limits(-1.), chunks=1, horizon=8)
        targets = []
        make = real_session._Trajectory
        with patch.object(real_session, "_Trajectory", lambda start, prediction, now:
                          targets.append(prediction.targets) or make(start, prediction, now)):
            self.start()
            self.assert_stopped("Finished.")
        goal = targets[0][-1][0]
        self.assertGreater(np.linalg.norm(goal - session.reset_pose[0]), .03)
        self.assertLess(np.linalg.norm(self.arm.pose()[0] - goal), .005)

    def test_lost_cameras_end_the_run_and_come_back_while_idle(self):
        opened = []

        def reopen(*, reset):
            opened.append((session._phase, reset))  # the window may still show the phase before
            if len(opened) == 1:
                raise RuntimeError("No device connected")
            self.cameras.error = None

        self.cameras.reopen = reopen
        with patch.object(real_session, "_CAMERA_REOPEN_S", .2):
            session = self.open(chunks=50)
            self.start()
            self.cameras.error = RuntimeError("Camera front: no frame")
            self.assert_stopped("no frame")
            self.wait(lambda: self.window.shown[-1][1] is not None and len(opened) == 2)
            sent = len(self.arm.commands)
            self.window.requests.append(dict(run="reach"))
            self.wait(lambda: len(self.arm.commands) > sent + 20)
        self.assertEqual(opened, [("idle", False), ("idle", True)])

    def test_does_not_start_without_images(self):
        self.cameras.error = RuntimeError("No D435i")
        session = self.open()
        self.wait(lambda: session._camera_error and session._ready)
        self.window.requests.append(dict(run="reach"))
        self.wait(lambda: "Cannot start. No camera images. No D435i" in session._note)
        self.assertEqual(self.arm.commands, [])

    def test_lowest_height_holds(self):
        low = FakeArm().pose()[0][2] - .01
        self.gripper.width_mm = 0.
        self.open(limits=Limits(low, .25), chunks=2, horizon=8)
        self.start()
        self.assert_stopped("Finished.")
        # The hand tilts during the run, so the fingertips are compared instead of the TCP.
        heights = np.array([xyz[2] + Fingertips().rise_m(rotation, TOOL, 0.) for _, xyz, rotation in self.arm.commands[::10]])
        self.assertAlmostEqual(heights.min(), low, delta=1e-6)

    def test_lowest_height_for_any_width_holds_with_an_open_gripper(self):
        low = FakeArm().pose()[0][2] - .01
        self.joint_velocity = .6
        self.open(limits=Limits(low - .1, .25, low), chunks=4, horizon=8)
        self.start()
        self.assert_stopped("Finished.")
        heights = np.array([xyz[2] for _, xyz, _ in self.arm.commands])
        self.assertAlmostEqual(heights.min(), low, delta=1e-6)

    def test_height_of_open_and_tilted_fingertips(self):
        """Compare with the vertices of the whole gripper, posed by MuJoCo."""
        model = build_model(objects=False)
        data, fingertips = mujoco.MjData(model), Fingertips()
        meshes = [(geom, model.mesh_vert[(start := model.mesh_vertadr[mesh]):start + model.mesh_vertnum[mesh]])
                  for geom, mesh in enumerate(model.geom_dataid) if mesh >= 0 and "finger" in model.body(model.geom_bodyid[geom]).name]

        def above_tcp(joints, width):
            data.qpos[:6], data.qpos[6:12] = joints, rg2_angle(width)
            mujoco.mj_kinematics(model, data)
            flange = Rotation.from_matrix(data.site("attachment_site").xmat.reshape(3, 3))
            lowest = min((data.geom_xpos[geom] + points @ data.geom_xmat[geom].reshape(3, 3).T)[:, 2].min() for geom, points in meshes)
            return flange, lowest - (data.site("attachment_site").xpos + flange.apply(TOOL))[2]

        _, closed = above_tcp(START, 0.)
        for tilt in ([0, 0, 0, 0, 0, 0], [0, 0, 0, .6, 0, 0], [0, 0, 0, -.4, .3, .8], [0, 0, 0, 0, -.6, 1.6]):
            for width in (0., 33., 80., 100.):
                flange, height = above_tcp(START + tilt, width)
                self.assertAlmostEqual(fingertips.rise_m(flange, TOOL, width), height - closed, delta=5e-4)
        for width in (0., 50., 110.):
            self.assertAlmostEqual(fingertips.rise_m(Rotation.from_euler("x", 180, degrees=True), TOOL, width),
                                   fingertip_rise_mm(width) / 1000, delta=1e-4)

    def test_neither_the_tool_nor_a_tilted_wrist_passes_the_wall(self):
        for tilt in (-.4, .4):
            with self.subTest(tilt=tilt):
                self.arm.q = START + [0, 0, 0, tilt, 0, 0]
                session = RealSession(self.arm, self.gripper, self.cameras, self.window, yaw_deg=180., chunks=1,
                                      horizon=8, limits=Limits(0.))
                xyz, rotation = self.arm.pose()
                # Move the wall to every side by turning the pose about the base.
                for turn in Rotation.from_euler("z", range(0, 360, 45), degrees=True):
                    session._limits = Limits(0., min_x_m=-.3)
                    low, _ = session._box(turn * rotation)
                    flange = low - (turn * rotation).apply(TOOL)
                    self.assertAlmostEqual(min(low[0], flange[0]), -.3)

    def test_wall_holds_during_a_run(self):
        pose = self.arm.pose()
        wall = min(pose[0][0], (pose[0] - pose[1].apply(TOOL))[0]) - .005
        for velocity in (.6, -.6):
            self.arm.commands.clear()
            self.arm.q, self.joint_velocity = START.copy(), velocity
            session = self.open(limits=Limits(0., min_x_m=wall), chunks=3, horizon=8)
            self.start()
            self.assert_stopped("Finished.")
            far = [min(xyz[0], (xyz - rotation.apply(TOOL))[0]) for _, xyz, rotation in self.arm.commands]
            self.assertGreaterEqual(min(far), wall - 1e-9)
            session._closing.set()

    def test_joint_targets_move_the_arm_to_them(self):
        control = Control(positions=True, response=(1., 0.), reach_m=.27517, lift_m=.07, continuous=True)

        def infer(inputs):
            q = np.asarray(inputs["observation/joint_position"], float)
            targets = q + np.arange(1, 16)[:, None] * [.01, 0, 0, 0, 0, 0, 0]
            return {"actions": np.c_[targets, np.zeros(15)].astype(np.float32)}

        self.infer = infer
        before = self.arm.pose()[1]
        self.open(chunks=1, horizon=8, control=control)
        self.start()
        self.assert_stopped("Finished.")
        turned = (self.arm.commands[-1][2] * before.inv()).as_rotvec()
        np.testing.assert_allclose(turned, [0., 0., .08], atol=1e-3)
        self.assertEqual(self.window.shown[-1][0]["filtered"]["speed"]["count"], 0)

    def test_filtered_actions_are_counted_by_their_limit(self):
        centre, targets = np.array([-.5, 0., .3]), ((-.5, 0., .3), (-.5, 0., .04), (-.62, 0., .03), (-.6, .3, .0495))
        # Count and largest change for each limit. The third action passes the wall, the floor and the speed.
        for limits, expected in (
                (Limits(.05, min_x_m=-.6), dict(height=(2, 20.), wall=(1, 20.), speed=(1, 50.))),
                (Limits(.05, .2, min_x_m=-.6), dict(height=(0, 0.), wall=(1, 20.), speed=(1, 50.), reach=(3, 100.)))):
            filtered, box = Filtered(), limits.box(centre, 0., np.zeros(3))
            for xyz, speed in zip(targets, (1., .5, -1.5, -.2)):
                filtered.add(limits.cut(np.array(xyz), centre, *box), np.full(7, speed))
            record = filtered.record()
            self.assertEqual(record.pop("actions"), 4)
            self.assertEqual({name: (kind["count"], kind["largest"]) for name, kind in record.items()}, expected)
            self.assertEqual(record["wall"]["now"], 0.)

    def test_filtered_actions_are_shown_and_start_again_with_each_run(self):
        self.joint_velocity = .6
        session = self.open(limits=Limits(0., min_z_m=FakeArm().pose()[0][2] - .01), chunks=3, horizon=8)
        for _ in range(2):
            self.start()
            self.wait(lambda: self.phase == "executing")
            self.wait(lambda: self.phase == "idle")
            filtered = self.window.shown[-1][0]["filtered"]
            self.assertEqual(filtered["actions"], 24)
            self.assertGreater(filtered["height"]["count"], 0)
            self.assertLess(filtered["height"]["count"], 25)
            self.assertEqual((filtered["wall"]["count"], filtered["speed"]["count"]), (0, 0))
        self.assertEqual(session._filtered.actions, 24)

    def test_open_gripper_may_go_lower_and_rises_while_it_closes(self):
        class SlowGripper(FakeGripper):
            def drive(self, closed):
                self.driven.append(closed)
                self.width_mm = max(0., self.width_mm - 1.5) if closed else 110.

        def infer(inputs):
            self.close_gripper = float(self.calls > 3)
            return RealSessionTest.infer(self, inputs)

        low = FakeArm().pose()[0][2] - .001
        self.gripper, self.joint_velocity = SlowGripper(), .6
        fingertips, command, shape = [], self.arm.command, Fingertips()

        def record(xyz, rotation):
            fingertips.append((xyz[2] + shape.rise_m(rotation, TOOL, self.gripper.width_mm) - low, xyz[2] - low))
            command(xyz, rotation)

        self.arm.command = record
        with patch.object(self, "infer", infer):
            self.open(limits=Limits(low, .25), chunks=8, horizon=8, use_gripper=True)
            self.start()
            self.assert_stopped("Finished.")
        above_table, height = np.array(fingertips).T
        self.assertLess(height.min(), -.03)
        self.assertGreater(above_table.min(), -1e-9)
        self.assertAlmostEqual(above_table[-1], 0., delta=1e-4)
        self.assertEqual(self.gripper.width_mm, 0.)
        self.assertLess(np.abs(np.diff(height)).max(), .015)

    def test_locked_gripper_stops_the_run_and_prevents_the_next(self):
        self.open(chunks=50, use_gripper=True)
        self.start()
        self.gripper.locked = True
        self.assert_stopped("locked by its safety switch")
        self.assertTrue(self.window.shown[-1][0]["gripper_locked"])
        sent = len(self.arm.commands)
        self.window.requests.append(dict(run="reach"))
        self.wait(lambda: self.note.startswith("Cannot start."))
        self.assertEqual(len(self.arm.commands), sent)
        self.window.requests.append(dict(reset=True))  # RESET moves the arm away and stays possible.
        self.wait(lambda: self.note == "At the reset pose.")
        self.gripper.locked = False
        self.start()
        self.wait(lambda: len(self.arm.commands) > sent)

    def test_grip_reset_restarts_a_locked_gripper_only_while_the_arm_is_idle(self):
        self.open(chunks=50, use_gripper=True)
        self.start()
        self.window.requests.append(dict(gripper=True))
        time.sleep(.1)
        self.assertEqual(self.gripper.restarts, 0)
        self.gripper.locked = True
        self.assert_stopped("press GRIP RESET")
        sent = len(self.arm.commands)
        self.window.requests.append(dict(gripper=True))
        self.wait(lambda: "power off and on" in self.note)
        for request in (dict(run="reach"), dict(reset=True), dict(gripper=True)):
            self.window.requests.append(request)
        time.sleep(.1)
        self.assertEqual((self.gripper.restarts, len(self.arm.commands), self.phase), (1, sent, "idle"))
        self.gripper.restarting = False
        self.wait(lambda: "press GRIP RESET" in self.note)  # Its switch is still pressed.
        self.window.requests.append(dict(gripper=True))
        self.wait(lambda: self.gripper.restarts == 2)
        self.gripper.locked = self.gripper.restarting = False
        self.wait(lambda: self.note == "The gripper is ready.")
        self.start()
        self.wait(lambda: len(self.arm.commands) > sent)

    def test_stop_shows_its_reason(self):
        self.open(chunks=50)
        self.start()
        self.window.requests.append(dict(stop=True, why="The phone does not respond."))
        self.assert_stopped("Stopped. The phone does not respond.")

    def test_stop_during_inference_discards_its_result(self):
        self.delay = .4
        self.open()
        self.start()
        self.wait(lambda: self.calls == 2)
        self.window.requests.append(dict(stop=True))
        self.wait(lambda: not self.arm.motion_enabled, seconds=.2)
        self.assert_stopped("Stopped.")
        time.sleep(.5)
        self.assertFalse(self.arm.motion_enabled)
        self.assertLess(np.abs(self.arm.q - START).max(), 1e-3)

    def test_reset_returns_to_the_first_pose(self):
        self.open()
        self.start()
        self.assert_stopped("Finished.")
        moved = np.abs(self.arm.q - START).max()
        self.window.requests.append(dict(reset=True))
        self.wait(lambda: "At the reset pose." in self.note)
        self.assertGreater(moved, .01)
        self.assertLess(np.abs(self.arm.q - START).max(), 1e-6)
        self.assertFalse(self.arm.motion_enabled)
        times, path = zip(*self.arm.joint_commands)
        self.assertLess(np.abs(np.diff(path, axis=0)).max(), np.deg2rad(20) * .1)
        self.assertEqual(self.gripper.driven, [])

    def test_reset_pose_can_be_given(self):
        given = START + [.1, 0, 0, 0, 0, 0]
        session = self.open(reset_deg=np.rad2deg(given))
        self.assertGreater(np.linalg.norm(session.reset_pose[0] - self.arm.pose()[0]), .03)
        self.window.requests.append(dict(reset=True))
        self.wait(lambda: "At the reset pose." in self.note)
        self.assertLess(np.abs(self.arm.q - given).max(), 1e-6)

    def test_every_run_is_recorded(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        recorder = self.enterContext(RealRecorder(root, dict(yaw_deg=180.)))
        self.open(recorder=recorder)
        self.start()
        self.assert_stopped("Finished.")
        self.wait(lambda: recorder.last_video)
        run, = root.iterdir()
        info = json.loads((run / "run.json").read_text())
        self.assertEqual((info["task"], info["predictions"], info["result"], info["yaw_deg"]), ("reach", 2, "Finished.", 180.))
        self.assertEqual((info["filtered"]["actions"], info["filtered"]["height"]["count"]), (6, 0))
        records = [json.loads(line) for line in (run / "trajectory.jsonl").read_text().splitlines()]
        self.assertEqual([record["index"] for record in records], [1, 2])
        self.assertTrue(all((run / record["observation_image"]).is_file() for record in records))
        states = [json.loads(line) for line in (run / "states.jsonl").read_text().splitlines()]
        with av.open(str(recorder.last_video)) as video:
            frames = [(frame.time, frame.to_ndarray(format="rgb24")) for frame in video.decode(video=0)]
        self.assertGreater(len(frames), 3)
        self.assertLessEqual(len(frames), len(states))
        self.assertAlmostEqual(frames[-1][0], info["seconds"], delta=.4)
        for x, colour in ((320, (200, 60, 40)), (960, (40, 90, 200))):
            self.assertLess(np.abs(frames[-1][1][240, x].astype(int) - colour).max(), 12)
        self.window.requests.append(dict(reset=True))
        self.wait(lambda: "At the reset pose." in self.note)
        self.assertEqual(len(list(root.iterdir())), 1)

    def test_a_failing_recorder_does_not_stop_the_robot(self):
        recorder = self.enterContext(RealRecorder(Path("/proc/no-such-directory"), {}))
        self.open(recorder=recorder)
        self.start()
        self.assert_stopped("Finished.")
        self.assertIsNone(recorder.last_video)

    def test_stop_during_reset(self):
        self.open()
        self.arm.q = START + [.5, 0, 0, 0, 0, 0]
        self.window.requests.append(dict(reset=True))
        self.wait(lambda: self.arm.joint_commands)
        self.window.requests.append(dict(stop=True))
        self.assert_stopped("Stopped.")
        self.assertGreater(np.abs(self.arm.q - START).max(), .3)

    def test_start_outside_the_workspace_is_refused(self):
        self.open(limits=Limits(0., .05))
        self.arm.q = START + [.5, 0, 0, 0, 0, 0]
        self.window.requests.append(dict(run="reach"))
        self.wait(lambda: "Press RESET first." in self.note)
        self.assertFalse(self.arm.motion_enabled or self.arm.commands)

    def test_reset_through_the_table_is_refused(self):
        lowest = self.arm.pose()[0][2] - .02
        self.gripper.width_mm = 0.
        self.open(limits=Limits(lowest, .25))
        self.arm.q = START + [0, 1.4, 1.3, 0, 0, 0]  # Both ends are high enough, the way between them is not.
        self.assertGreater(self.arm.pose()[0][2], lowest)
        self.window.requests.append(dict(reset=True))
        self.wait(lambda: "too low" in self.note)
        self.assertFalse(self.arm.motion_enabled or self.arm.joint_commands)

    def test_faults_stop_the_arm(self):
        def cameras():
            self.cameras.error = RuntimeError("Camera wrist: stale frame")

        def arm():
            self.arm.fault = RuntimeError("PROTECTIVE_STOP")

        def window():
            self.window.silent = True

        def policy():
            self.error = RuntimeError("policy server gone")

        self.open(chunks=50)
        for fail, note in ((cameras, "stale frame"), (arm, "PROTECTIVE_STOP"), (window, "window does not respond"),
                           (policy, "policy server gone")):
            with self.subTest(note):
                self.arm.commands.clear()
                self.start()
                fail()
                self.wait(lambda: note in self.note)
                self.assertFalse(self.arm.motion_enabled)
                self.cameras.error = self.arm.fault = self.error = None
                self.window.silent = False
                self.wait(lambda: self.phase == "idle" and self.window.shown[-1][1] is not None)

    def test_start_failure_is_shown(self):
        self.arm.enable_error = RuntimeError("The robot already has an active or paused program.")
        self.open()
        self.window.requests.append(dict(run="reach"))
        self.wait(lambda: "active or paused program" in self.note)
        self.assertFalse(self.arm.motion_enabled)

    def test_gripper_follows_the_policy_only_when_enabled(self):
        self.close_gripper = 1.
        self.open(use_gripper=True)
        self.start()
        self.assert_stopped("Finished.")
        self.assertEqual(set(self.gripper.driven), {True})
        self.assertGreater(self.gripper.stops, 0)
        self.window.requests.append(dict(reset=True))
        self.wait(lambda: "At the reset pose." in self.note)
        self.assertFalse(self.gripper.driven[-1])

    def test_start_waits_briefly_for_gripper_feedback(self):
        self.open()
        for delay, note in ((.4, "Finished."), (None, "Missing RG2 feedback")):
            with self.subTest(delay=delay):
                self.gripper.width_mm = None
                if delay:
                    timer = Timer(delay, setattr, (self.gripper, "width_mm", 110.))
                    self.addCleanup(timer.cancel)
                    timer.start()
                self.start()
                self.assert_stopped(note)

    def test_closing_the_window_ends_everything(self):
        session = self.open(chunks=50)
        self.start()
        self.window.requests.append(None)
        self.wait(session._closing.is_set, seconds=.3)
        self.wait(lambda: not self.arm.motion_enabled, seconds=.3)

    def test_requests_before_the_model_is_ready_are_ignored(self):
        ready = Event()
        session = RealSession(self.arm, self.gripper, self.cameras, self.window, yaw_deg=180., chunks=1, horizon=1,
                              limits=Limits(0., .25))
        with session:
            server = Thread(target=session.serve, args=(lambda inputs: ready.wait() and self.infer(inputs),))
            server.start()
            self.wait(lambda: self.phase == "loading")
            self.window.requests.append(dict(run="reach"))
            time.sleep(.1)
            ready.set()
            self.wait(lambda: self.phase == "idle")
            time.sleep(.1)
            self.assertFalse(self.arm.motion_enabled or self.arm.commands)
        server.join()

    def test_robot_driver_with_a_delayed_arm(self):
        rtde = FakeRTDE()
        self.enterContext(patch.dict(sys.modules, {
            "rtde_receive": SimpleNamespace(RTDEReceiveInterface=rtde),
            "rtde_control": SimpleNamespace(RTDEControlInterface=rtde)}))
        self.arm = self.enterContext(RealUR5e("test"))
        self.arm.MAX_POSITION_LEAD, self.arm.MAX_ANGLE_LEAD = .15, .8
        self.open(chunks=2, horizon=8)
        self.assertEqual(rtde.calls, [])
        self.window.requests.append(dict(run="reach"))
        self.wait(lambda: "Finished." in self.note)
        self.assertEqual(rtde.calls[-2:], ["servoStop", "stopScript"])
        moved = np.abs(np.array(rtde.getActualQ()) - START).max()
        self.assertGreater(moved, .05)

        self.window.requests.append(dict(reset=True))
        self.wait(lambda: "At the reset pose." in self.note)
        self.assertLess(np.abs(np.array(rtde.getActualQ()) - START).max(), np.deg2rad(1))

        rtde.calls.clear()
        self.window.requests.append(dict(run="reach"))
        self.wait(lambda: len(rtde.calls) > 20)
        self.window.requests.append(dict(stop=True))
        self.wait(lambda: rtde.calls[-1] == "stopScript", seconds=.2)

        self.window.requests.append(dict(run="reach"))
        self.wait(lambda: rtde.calls[-1] == "tcp")
        rtde.safety_mode = 3
        self.wait(lambda: "PROTECTIVE_STOP" in self.note)
        self.assertFalse(self.arm.motion_enabled)
        self.window.requests.append(dict(run="reach"))
        self.wait(lambda: "Cannot start." in self.note)
        self.assertFalse(self.arm.motion_enabled)


if __name__ == "__main__":
    unittest.main()
