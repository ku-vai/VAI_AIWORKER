"""A robot and cameras that follow commands without any hardware."""

from threading import Lock
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.sim import SCENE


START = np.deg2rad([-90., -90., 90., -90., -90., 0.])
TOOL = np.array([0., 0., .2])  # flange to TCP


class FakeArm:
    """Move at once to each target and keep everything that was sent."""

    motion_enabled = False

    def __init__(self, joints=START):
        self._model = mujoco.MjModel.from_xml_path(str(SCENE))
        self._data = mujoco.MjData(self._model)
        self._lock = Lock()
        self.q = np.array(joints)
        self.commands = []         # (time, xyz, rotation)
        self.joint_commands = []
        self.fault = None
        self.enable_error = None

    def set_motion_enabled(self, enabled):
        if enabled and self.enable_error:
            raise self.enable_error
        self.motion_enabled = enabled

    def _forward(self):
        self._data.qpos[:] = self.q
        mujoco.mj_forward(self._model, self._data)
        site = self._data.site("attachment_site")
        rotation = Rotation.from_matrix(site.xmat.reshape(3, 3))
        return site.xpos + rotation.apply(TOOL), rotation

    def pose(self):
        if self.fault:
            raise self.fault
        with self._lock:
            return self._forward()

    def joints(self):
        return self.q.copy()

    def command(self, xyz, rotation):
        assert self.motion_enabled
        self.commands.append((time.monotonic(), np.array(xyz), rotation))
        position, turn = np.zeros((3, 6)), np.zeros((3, 6))
        with self._lock:
            for _ in range(3):
                measured, orientation = self._forward()
                mujoco.mj_jac(self._model, self._data, position, turn, measured,
                              self._model.site("attachment_site").bodyid[0])
                error = np.r_[xyz - measured, (rotation * orientation.inv()).as_rotvec()]
                self.q += np.linalg.lstsq(np.r_[position, turn], error, rcond=1e-3)[0]

    def command_joints(self, q):
        assert self.motion_enabled
        self.joint_commands.append((time.monotonic(), np.array(q)))
        self.q = np.array(q)

    def check_return_waypoint(self, q):
        pass

    def hold(self):
        pass


class FakeRTDE:
    """Both ur_rtde interfaces of one arm, which follows each servo target with a delay."""

    DELAY_S = .1

    def __init__(self):
        self._arm = FakeArm()
        self._arm.motion_enabled = True
        self._lock = Lock()
        self._target, self._time = None, time.monotonic()
        self.safety_mode, self.running, self.calls = 1, False, []

    def __call__(self, *_):
        return self

    def _advance(self):
        with self._lock:
            now = time.monotonic()
            part, self._time = 1 - np.exp((self._time - now) / self.DELAY_S), now
            if self._target is not None:
                kind, target = self._target
                if kind == "joints":
                    self._arm.q = self._arm.q + part * (target - self._arm.q)
                else:
                    xyz, rotation = self._arm.pose()
                    turn = (Rotation.from_rotvec(target[3:]) * rotation.inv()).as_rotvec()
                    self._arm.command(xyz + part * (target[:3] - xyz), Rotation.from_rotvec(part * turn) * rotation)
            return self._arm.pose(), self._arm.joints()

    def isConnected(self):
        return True

    def getTimestamp(self):
        return time.monotonic()

    def getActualTCPPose(self):
        (xyz, rotation), _ = self._advance()
        return [*xyz, *rotation.as_rotvec()]

    def getActualQ(self):
        return self._advance()[1].tolist()

    def getRobotMode(self):
        return 7

    def getSafetyMode(self):
        return self.safety_mode

    def getRuntimeState(self):
        return 2 if self.running else 1

    def isProgramRunning(self):
        return self.running and self.safety_mode == 1

    def _servo(self, kind, target):
        self._advance()
        self._target = kind, np.array(target)
        self.calls.append(kind)
        return self.safety_mode == 1

    def servoL(self, target, *_):
        return self._servo("tcp", target)

    def servoJ(self, target, *_):
        return self._servo("joints", target)

    def servoStop(self):
        self._advance()
        self._target = None
        self.calls.append("servoStop")
        return True

    def setWatchdog(self, _):
        self.running = True
        return True

    def stopScript(self):
        self.running = False
        self.calls.append("stopScript")

    def kickWatchdog(self):
        return True

    def isPoseWithinSafetyLimits(self, _):
        return True

    isJointsWithinSafetyLimits = isPoseWithinSafetyLimits

    def disconnect(self):
        pass


class FakeGripper:
    status = "RG2"
    width_mm = 110.
    locked = restarting = False

    def __init__(self):
        self.driven, self.stops, self.restarts = [], 0, 0

    def restart(self):
        self.restarts, self.restarting = self.restarts + 1, True

    def drive(self, closed):
        self.driven.append(closed)
        self.width_mm = 50. if closed else 110.

    def stop(self):
        self.stops += 1


class FakeCameras:
    error = None

    def snapshot(self):
        if self.error:
            raise self.error
        return {name: np.full((480, 640, 3), colour, np.uint8)
                for name, colour in (("front", (200, 60, 40)), ("wrist", (40, 90, 200)))}
