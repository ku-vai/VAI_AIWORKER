"""Closed-loop policy runs on a real UR5e, started, stopped and reset from a window.

Three threads keep the robot independent of slow work. The control loop owns the arm and
the gripper, the feed passes camera images on, and the caller's thread runs the policy.
The arm accepts motion commands only between START or RESET and the next stop.
"""

from dataclasses import dataclass
from queue import Empty, Queue
import subprocess
from threading import Event, Thread
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.controllers import HZ, MAX_TICK_INTERVAL
from vai_robotics.ur5e.initial_pose import InitialPoseReturn
from vai_robotics.ur5e.rg2_visual import OPEN_WIDTH_MM, rg2_angle

from .. import DROID_HZ
from ..policy import infer_actions, prepare_inputs
from .fingertips import Fingertips
from .kinematics import Control, PANDA_RESET
from .policy import DroidPolicy, Observation
from .runner import image_pair, input_panel, prediction_record, prediction_text


_WINDOW_TIMEOUT_S = .5    # The window reports to the control loop ten times a second.
_CAMERA_TIMEOUT_S = 1.
_CAMERA_REOPEN_S = 2.     # without images while the arm is idle, before the cameras are opened again
_INFERENCE_TIMEOUT_S = 3.
_GRIPPER_START_S = 1.      # Taking control of the arm can hold up the gripper's readings for a moment.
_FEED_HZ = 15
_LOCKED = "The gripper is locked by its safety switch. Free it, then press GRIP RESET."
_CUT_MM = 1.              # Smaller changes to a target are not counted as filtered.
_CLOSING_LEAD_MM = 10.    # The arm rises for a gripper this much further closed, since it follows with a delay.
_IDLE = "idle"
_RUN_PHASES = "observing", "predicting", "executing"


@dataclass(frozen=True)
class Limits:
    """Where the policy may move the tool. The arm's own safety limits still apply."""

    min_z_closed_m: float    # lowest TCP height in the UR base frame with the gripper closed and pointing down
    reach_m: float = np.inf  # largest distance from the reset pose along each base axis
    min_z_m: float = -np.inf  # lowest TCP height for any width and tilt, which keeps the gripper's body off objects
    min_x_m: float = -np.inf  # wall in front of the robot, for the TCP and for the flange

    def lowest_z(self, rise_m=0.):
        """The TCP may go lower by as much as an open or tilted gripper has its fingertips higher, down to `min_z_m`."""
        return max(self.min_z_m, self.min_z_closed_m - rise_m)

    def box(self, centre, rise_m, tool):
        """Return the lowest and highest TCP position. `tool` leads from the flange to the TCP in the base frame."""
        low, high = centre - self.reach_m, centre + self.reach_m
        low[0] = max(low[0], self.min_x_m + max(0., tool[0]))  # A tilted hand can have its wrist nearer to the wall.
        low[2] = max(low[2], self.lowest_z(rise_m))
        return low, high

    def cut(self, xyz, centre, low, high):
        """Return by how many mm the box from `box` moves a target, for each limit."""
        change = 1000 * np.abs(np.clip(xyz, low, high) - xyz)
        floor, wall = low[2] > centre[2] - self.reach_m, low[0] > centre[0] - self.reach_m
        cut = dict(height=change[2] if floor and xyz[2] < low[2] else 0., wall=change[0] if wall and xyz[0] < low[0] else 0.)
        if np.isfinite(self.reach_m):
            change[2] -= cut["height"]
            change[0] -= cut["wall"]
            cut["reach"] = change.max()
        return cut


class Filtered:
    """Count the actions of a run that were not executed as predicted, by what changed them."""

    def __init__(self):
        self.actions, self._kinds = 0, {}

    def add(self, cut_mm, command):
        """Add one action with the result of `Limits.cut` and its predicted `UR5eTargets.commands`."""
        self.actions += 1
        excess = float(np.abs(command).max()) - 1.  # The conversion clips them to [-1, 1], as OpenPI does.
        for name, unit, now, least in (*((name, "mm", float(mm), _CUT_MM) for name, mm in cut_mm.items()),
                                       ("speed", "%", 100 * excess, .5)):
            kind = self._kinds.setdefault(name, dict(unit=unit, count=0, largest=0., now=0.))
            kind["now"] = round(now, 1) if now > least else 0.
            kind["count"] += now > least
            kind["largest"] = max(kind["largest"], kind["now"])

    def record(self):
        return dict(actions=self.actions, **{name: dict(kind) for name, kind in self._kinds.items()})


class _Trajectory:
    """Play TCP targets at 15 Hz with straight segments between them, starting from the current target."""

    def __init__(self, start, prediction, now):
        self.commands = prediction.trajectory.commands
        self.targets = prediction.targets
        self.index = None  # the action being played
        poses = [start, *prediction.targets]
        self._xyz = np.array([xyz for xyz, _ in poses])
        self._rotations = [rotation for _, rotation in poses]
        self._closed = prediction.trajectory.closed
        self._start = now

    def sample(self, now):
        """Return the pose, the gripper state and whether the last target has been reached."""
        steps = len(self._closed)
        progress = min((now - self._start) * DROID_HZ, steps)
        index = min(int(progress), steps - 1)
        part = progress - index
        self.index = index
        first, second = self._rotations[index:index + 2]
        turn = Rotation.from_rotvec(part * (second * first.inv()).as_rotvec())
        xyz = (1 - part) * self._xyz[index] + part * self._xyz[index + 1]
        return (xyz, turn * first), bool(self._closed[index]), progress >= steps


class RealSession:
    """Run the policy while the window allows it. Every fault ends in a stopped, receive-only arm."""

    def __init__(self, arm, gripper, cameras, window, *, yaw_deg, chunks, horizon, limits,
                 fingertip_offset_m=0., use_gripper=False, reset_deg=None, pose_file=None, recorder=None,
                 control=Control()):
        self._arm, self._gripper, self._cameras, self._window = arm, gripper, cameras, window
        self._yaw_deg, self._chunks, self._horizon = yaw_deg, chunks, horizon
        self._limits, self._use_gripper, self._recorder = limits, use_gripper, recorder
        self._fingertip_offset_m, self._model_control = fingertip_offset_m, control
        self._closing = Event()
        self._jobs, self._results = Queue(), Queue()
        self._phase, self._note, self._fault = _IDLE, "", ""
        self._ready = False
        self._run = 0  # Results of earlier runs are discarded by this number.
        self._panel = self._status = None
        self._filtered = Filtered()
        self._camera = None, {}  # when the latest images were requested, and the images
        self._camera_error = ""
        self._heard = time.monotonic()
        self._controller_thread = Thread(target=self._control, name="control")
        self._feed_thread = Thread(target=self._feed, name="feed", daemon=True)

        pose, joints = arm.pose(), arm.joints()
        self._home = InitialPoseReturn(fixed_deg=reset_deg, settings_path=pose_file)
        self._home.capture_session(joints)
        if self._home.target is None:
            raise ValueError(self._home.message)
        flange_xyz, flange = self._flange(joints)
        self._tool = flange.inv().apply(pose[0] - flange_xyz), flange.inv() * pose[1]
        self.reset_pose = self._tcp(self._home.target)
        self._closed = None
        self._restarting = False
        self._width = gripper.width_mm or 0.  # the last known one
        self._fingertips = Fingertips()
        if self.reset_pose[0][2] < limits.lowest_z():
            raise ValueError(f"The reset pose is at z = {1000 * self.reset_pose[0][2]:.0f} mm, "
                             f"below the lowest allowed height of {1000 * limits.lowest_z():.0f} mm.")

    def _box(self, rotation):
        """Return the limits of the TCP for this orientation of the tool.

        While the gripper closes, its fingertips move down and the lowest height rises with them.
        """
        width = self._width - (_CLOSING_LEAD_MM if self._closed else 0.)
        flange = rotation * self._tool[1].inv()
        rise = self._fingertips.rise_m(flange, self._tool[0], max(0., width))
        return self._limits.box(self.reset_pose[0], rise, flange.apply(self._tool[0]))

    @property
    def tool_length_mm(self):
        """Distance from the flange to the TCP that is active on the robot."""
        return 1000 * float(np.linalg.norm(self._tool[0]))

    def _flange(self, joints):
        model, data = self._home.model, self._home.data
        data.qpos[:] = joints
        mujoco.mj_kinematics(model, data)
        site = data.site("attachment_site")
        return site.xpos.copy(), Rotation.from_matrix(site.xmat.reshape(3, 3))

    def _tcp(self, joints):
        xyz, rotation = self._flange(joints)
        return xyz + rotation.apply(self._tool[0]), rotation * self._tool[1]

    def __enter__(self):
        self._controller_thread.start()
        self._feed_thread.start()
        return self

    def __exit__(self, *exc):
        self._closing.set()
        self._controller_thread.join()
        self._feed_thread.join(timeout=12)  # A window that hangs can block it until its process ends.

    # Policy, in the caller's thread

    def serve(self, infer):
        """Answer the control loop's observations until the window is closed."""
        blank = dict.fromkeys(("front", "wrist"), np.zeros((480, 640, 3), np.uint8))
        state = np.r_[PANDA_RESET, 0.].astype(np.float32)
        infer_actions(infer, prepare_inputs(state, blank, "warm up"))  # Compile before the arm may move.
        self._ready = True
        policy = current = None
        while not self._closing.is_set():
            try:
                run, index, task, obs = self._jobs.get(timeout=.1)
            except Empty:
                continue
            start = time.monotonic()
            try:
                if run != current:
                    # The reset pose stays the reference, wherever the run starts.
                    policy = DroidPolicy(infer, self.reset_pose, task, yaw_deg=self._yaw_deg, horizon=self._horizon,
                                         fingertip_offset_m=self._fingertip_offset_m, control=self._model_control)
                    current = run
                prediction, error = policy.predict(obs), None
            except Exception as exc:
                prediction, error = None, exc
            self._results.put((run, prediction, error))
            if prediction and run == self._run:
                elapsed_ms = (time.monotonic() - start) * 1000
                print(f"real {index}/{self._chunks} | {prediction_text(prediction, obs, elapsed_ms)}")
                images = image_pair(prediction.inputs)
                self._panel = input_panel(prediction, images, index, self._chunks, self._horizon)
                if self._recorder:
                    self._recorder.prediction(index, dict(elapsed_ms=elapsed_ms, **prediction_record(prediction, obs)), images)

    # Cameras and window, in the feed thread

    def _feed(self):
        sent, panel, seen, reset = 0., None, time.monotonic(), False
        while not self._closing.is_set():
            start = time.monotonic()
            try:
                self._camera, self._camera_error = (start, self._cameras.snapshot()), ""
                seen = time.monotonic()
            except Exception as exc:
                self._camera_error = str(exc)
            now = time.monotonic()
            if now - sent >= 1 / _FEED_HZ - .005:
                sent, status, observation = now, self._status, self._panel
                images = None if self._camera_error else self._camera[1]
                if self._recorder and status and status["phase"] in _RUN_PHASES:
                    self._recorder.frame(status, images)
                self._window.live(status, images, note=self._message(), camera_error=self._camera_error,
                                  observation=observation if observation is not panel else None)
                panel = observation
            # A run ends when its images stop, so this never hides a gap in an experiment.
            if now - seen > _CAMERA_REOPEN_S and self._phase == _IDLE and hasattr(self._cameras, "reopen"):
                print(f"Opening the cameras again. {self._camera_error}")
                try:
                    self._cameras.reopen(reset=reset)
                    print("The cameras are back.")
                    reset = False
                except Exception as exc:
                    self._camera_error = str(exc)
                    # A camera that is on the USB bus but gives no image often needs a restart.
                    reset = not getattr(exc, "missing", False)
                seen = time.monotonic()
            # Network cameras return at once, USB cameras wait for the next frame.
            self._closing.wait(max(0., 1 / 30 - (time.monotonic() - start)))

    def _message(self):
        return " ".join(filter(None, (self._note, self._fault)))

    # Robot, in the control thread

    def _control(self):
        tick = time.monotonic()
        try:
            while not self._closing.is_set():
                try:
                    self._tick(time.monotonic())
                    self._fault = ""
                except Exception as exc:
                    if self._phase == _IDLE:
                        self._fault = str(exc)
                    else:
                        self._halt(f"Stopped. {exc}")
                tick = max(tick + 1 / HZ, time.monotonic())
                self._closing.wait(tick - time.monotonic())
        finally:
            self._halt("Closed.")
            if self._use_gripper:
                time.sleep(.15)  # The gripper thread needs one more poll to send its stop.

    def _halt(self, note):
        """Stop the arm first, give up control of it, then stop the gripper."""
        self._run += 1
        ran = self._phase in _RUN_PHASES
        self._phase, self._note = _IDLE, note
        try:
            self._arm.set_motion_enabled(False)
        except Exception as exc:
            self._note += f" {exc}"
        finally:
            if self._use_gripper:
                self._gripper.stop()
            if self._recorder and ran:
                self._recorder.finish(self._note, self._filtered.record())

    def _tick(self, now):
        if self._read_window(now) or self._closing.is_set():
            return  # Taking control of the robot takes a second or two. Continue with a fresh tick.
        pose, joints, width = self._arm.pose(), self._arm.joints(), self._gripper.width_mm
        self._width = self._width if width is None else width
        qpos = np.r_[joints, [rg2_angle(OPEN_WIDTH_MM if width is None else width)] * 6]
        self._status = dict(phase=self._phase if self._ready else "loading", qpos=qpos.tolist(),
                            xyz_mm=(1000 * pose[0]).tolist(), width_mm=width,
                            gripper_locked=self._gripper.locked, reset_from=self._home.source,
                            filtered=self._filtered.record(),
                            video=bool(self._recorder and self._recorder.last_video))
        if self._phase == _IDLE:
            if self._restarting and not self._gripper.restarting:
                self._restarting = False
                self._note = (f"The gripper does not answer. {self._gripper.status}" if width is None else
                              _LOCKED if self._gripper.locked else "The gripper is ready.")
            return
        if now - self._heard > _WINDOW_TIMEOUT_S:
            raise RuntimeError("The window does not respond.")
        if self._phase in _RUN_PHASES:
            self._check_gripper()
        getattr(self, f"_{self._phase}")(now, pose, joints, width)

    def _read_window(self, now):
        """Apply the operator's requests. Return True if one of them tried to start a motion."""
        started = False
        for request in self._window.poll():
            self._heard = now
            if request is None:
                self._closing.set()
            elif "stop" in request:
                if self._phase != _IDLE:
                    self._halt(" ".join(filter(None, ("Stopped.", request.get("why")))))
            elif self._phase != _IDLE or not self._ready:
                continue
            elif "run" in request:
                started = True
                self._begin(self._start_run, request["run"])
            elif "reset" in request:
                started = True
                self._begin(self._start_reset)
            elif "gripper" in request:
                if not self._gripper.restarting:
                    print("GRIP RESET")
                    self._gripper.restart()
                    self._restarting, self._note = True, "Switching the gripper's power off and on..."
            elif "video" in request and self._recorder and self._recorder.last_video:
                # The desktop's own player. It outlives this program.
                subprocess.Popen(["xdg-open", self._recorder.last_video], start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return started

    def _begin(self, start, *args):
        if self._gripper.restarting:
            return  # The displayed note tells it.
        self._note = ""
        try:
            start(*args)
        except Exception as exc:
            self._halt(f"Cannot start. {exc}")

    def _enter(self, phase):
        self._phase, self._since = phase, time.monotonic()

    def _check_gripper(self):
        # RESET is still allowed, since it moves the arm away from what pressed the switch.
        if self._use_gripper and self._gripper.locked:
            raise RuntimeError(_LOCKED)

    def _start_run(self, task):
        self._check_gripper()
        if self._camera[0] is None or time.monotonic() - self._camera[0] > _CAMERA_TIMEOUT_S:
            raise RuntimeError(f"No camera images. {self._camera_error}")
        xyz, rotation = self._arm.pose()
        self._closed = None
        low, high = self._box(rotation)
        if np.any(xyz < low - .005) or np.any(xyz > high + .005):
            raise ValueError("The tool is outside the workspace. Press RESET first.")
        self._arm.set_motion_enabled(True)
        self._run += 1
        self._task, self._index = task, 0
        self._filtered = Filtered()
        self._panel, self._target = None, (xyz, rotation)
        self._moved = None
        print(f"START: {task}")
        if self._recorder:
            self._recorder.start(task)
        self._enter("observing")

    def _move(self, now):
        """Send the current target, kept inside the workspace. It is not slowed or shortened."""
        if self._moved is not None and now - self._moved > MAX_TICK_INTERVAL:
            raise RuntimeError(f"The control loop was held up for {1000 * (now - self._moved):.0f} ms.")
        self._moved = now
        xyz, rotation = self._target
        self._target = np.clip(xyz, *self._box(rotation)), rotation
        self._arm.command(*self._target)
        if self._use_gripper and self._closed is not None:
            self._gripper.drive(self._closed)

    def _observing(self, now, pose, joints, width):
        self._move(now)
        if width is None:
            if self._index == 0 and now - self._since < _GRIPPER_START_S:
                return  # The arm has not moved yet.
            raise RuntimeError(f"Missing RG2 feedback. {self._gripper.status}")
        requested, images = self._camera
        if self._camera_error or requested is None or requested < self._since:
            if now - self._since > _CAMERA_TIMEOUT_S:
                raise RuntimeError(f"No new camera images. {self._camera_error}")
            return
        self._index += 1
        self._jobs.put((self._run, self._index, self._task, Observation(pose, joints, width, images)))
        self._enter("predicting")

    def _predicting(self, now, pose, joints, width):
        self._move(now)
        while not self._results.empty():
            run, prediction, error = self._results.get()
            if run != self._run:
                continue
            if error is not None:
                raise error
            self._trajectory = _Trajectory(self._target, prediction, now)
            self._enter("executing")
            return
        if now - self._since > _INFERENCE_TIMEOUT_S:
            raise RuntimeError(f"No prediction within {_INFERENCE_TIMEOUT_S:g} s.")

    def _executing(self, now, pose, joints, width):
        if now - self._camera[0] > _CAMERA_TIMEOUT_S:
            raise RuntimeError(f"No new camera images. {self._camera_error}")
        previous = self._trajectory.index
        self._target, self._closed, done = self._trajectory.sample(now)
        for index in range(0 if previous is None else previous + 1, self._trajectory.index + 1):
            xyz, rotation = self._trajectory.targets[index]
            cut = self._limits.cut(xyz, self.reset_pose[0], *self._box(rotation))
            self._filtered.add(cut, self._trajectory.commands[index])
        self._move(now)
        if done and self._index < self._chunks:
            self._enter("observing")
        elif done:
            self._halt("Finished.")

    def _start_reset(self):
        joints = self._arm.joints()
        # The path may leave a low pose upwards, but not dip below the allowed height.
        rise = self._fingertips.rise_m(self._flange(joints)[1], self._tool[0], self._width)
        floor = min(self._limits.lowest_z(rise), self._tcp(joints)[0][2]) - .002
        steps = 2 + int(np.abs(self._home.target - joints).max() / np.deg2rad(1))
        if min(self._tcp(q)[0][2] for q in np.linspace(joints, self._home.target, steps)) < floor:
            raise ValueError("The way to the reset pose is too low. Raise the arm with the pendant first.")
        self._arm.set_motion_enabled(True)
        print("RESET")
        self._enter("opening")

    def _opening(self, now, pose, joints, width):
        if self._use_gripper and now - self._since < 2.:
            self._gripper.drive(False)
            if width is None or width < OPEN_WIDTH_MM - 5:
                return
        self._home.start(joints, now)
        self._enter("returning")

    def _returning(self, now, pose, joints, width):
        self._home.advance(self._arm, joints, now, dry_run=False, simulation=False)
        if self._home.phase == _IDLE:
            self._halt("At the reset pose.")
