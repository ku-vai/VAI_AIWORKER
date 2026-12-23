"""Deterministic PyBullet tabletop. The simulated fingers move objects only by contact."""

from __future__ import annotations

import importlib
import math
import sys

import cv2
import numpy as np

from .catalog import COLORS, layout
from .setup import ROOT, check_assets

HZ = 480
FPS = 12


def bullet():
    if not check_assets():
        raise RuntimeError(
            "Tabletop 자산을 설치하세요. python -m vai_robotics.agentic.benchmarks.tabletop.setup"
        )
    try:
        if (ROOT / "python").is_dir() and str(ROOT / "python") not in sys.path:
            sys.path.insert(0, str(ROOT / "python"))
        return importlib.import_module("pybullet")
    except ImportError as exc:
        raise RuntimeError("PyBullet 3.2.7을 설치하세요.") from exc


class Table:
    def __init__(self, task, seed):
        self.layout = layout(task, seed)
        self.ticks = 0
        self.motion = "fixed"
        self.gain = 0.02
        self.check = lambda: None
        self.capture = None
        self.step = 0
        p = self.p = bullet()
        self.client = p.connect(p.DIRECT)
        if self.client < 0:
            raise RuntimeError("PyBullet 초기화 실패")
        try:
            self._build()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.client is not None:
            self.p.disconnect(self.client)
            self.client = None

    def _build(self):
        p, c = self.p, self.client
        p.setTimeStep(1 / HZ, physicsClientId=c)
        p.setGravity(0, 0, -9.8, physicsClientId=c)
        p.setPhysicsEngineParameter(deterministicOverlappingPairs=1, physicsClientId=c)
        self._box([1.6, 1.6, 0.01], [0, -0.5, -0.011], [0.84, 0.87, 0.91, 1])
        self._box([0.3, 0.3, 0.001], [0, -0.5, 0], [0.2, 0.2, 0.2, 1])
        self.robot = p.loadURDF(
            str(ROOT / "ur5e/ur5e.urdf"),
            useFixedBase=True,
            flags=p.URDF_USE_MATERIAL_COLORS_FROM_MTL,
            physicsClientId=c,
        )
        self.joints = [
            i
            for i in range(p.getNumJoints(self.robot, physicsClientId=c))
            if p.getJointInfo(self.robot, i, physicsClientId=c)[2] == p.JOINT_REVOLUTE
        ]
        self.target = np.array([1.0, -1.0, 1.0, -1.0, 3.0, 0.0]) * math.pi / 2
        for index, angle in zip(self.joints, self.target, strict=True):
            p.resetJointState(self.robot, index, float(angle), physicsClientId=c)
        self.orientation = p.getQuaternionFromEuler([math.pi, 0, math.pi])
        self.grip = p.loadURDF(
            str(ROOT / "robotiq_2f_85/robotiq_2f_85.urdf"),
            [0.134, -0.492, 0.50],
            self.orientation,
            physicsClientId=c,
        )
        p.createConstraint(
            self.robot,
            9,
            self.grip,
            0,
            p.JOINT_FIXED,
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, -0.07],
            childFrameOrientation=p.getQuaternionFromEuler([0, 0, math.pi / 2]),
            physicsClientId=c,
        )
        for i in range(p.getNumJoints(self.grip, physicsClientId=c)):
            p.changeDynamics(
                self.grip,
                i,
                lateralFriction=10,
                spinningFriction=1,
                rollingFriction=1,
                frictionAnchor=True,
                physicsClientId=c,
            )
        self._fingers(False)
        self.objects = {}
        for name, xy in self.layout["positions"].items():
            color, kind = name.split()
            rgb = [v / 255 for v in bytes.fromhex(COLORS[color])] + [1.0]
            if kind == "block":
                body = self._box([0.02] * 3, [*xy, 0.03], rgb, 0.01)
            else:
                body = p.loadURDF(
                    str(ROOT / "bowl/bowl.urdf"), [*xy, 0], useFixedBase=True, physicsClientId=c
                )
                p.changeVisualShape(body, -1, rgbaColor=rgb, physicsClientId=c)
            self.objects[name] = body
        self._tick(240)
        self.ticks = 0

    def _box(self, half, pos, color, mass=0):
        p, c = self.p, self.client
        a = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=c)
        b = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color, physicsClientId=c)
        return p.createMultiBody(mass, a, b, basePosition=pos, physicsClientId=c)

    def positions(self):
        return {
            k: list(self.p.getBasePositionAndOrientation(body, physicsClientId=self.client)[0])
            for k, body in self.objects.items()
        }

    def tip(self):
        return np.asarray(self.p.getLinkState(self.robot, 10, physicsClientId=self.client)[0])

    def q(self):
        q = [i[0] for i in self.p.getJointStates(self.robot, self.joints, physicsClientId=self.client)]
        return np.asarray(q + [self.p.getJointState(self.grip, 1, physicsClientId=self.client)[0]])

    def _tick(self, count=1):
        p, c = self.p, self.client
        for _ in range(count):
            if self.ticks % 10 == 0:
                self.check()
            g = p.getJointState(self.grip, 1, physicsClientId=c)[0]
            p.setJointMotorControlArray(
                self.grip,
                [6, 3, 8, 5, 10],
                p.POSITION_CONTROL,
                targetPositions=[g, -g, -g, g, g],
                positionGains=[1] * 5,
                physicsClientId=c,
            )
            p.setJointMotorControlArray(
                self.robot,
                self.joints,
                p.POSITION_CONTROL,
                targetPositions=self.target,
                positionGains=[self.gain] * 6,
                physicsClientId=c,
            )
            p.stepSimulation(physicsClientId=c)
            self.ticks += 1
            if self.capture and self.ticks % (HZ // FPS) == 0:
                self.capture(self.q(), self.step, self.render())

    def _fingers(self, close):
        self.p.setJointMotorControl2(
            self.grip,
            1,
            self.p.VELOCITY_CONTROL,
            targetVelocity=1 if close else -1,
            force=10,
            physicsClientId=self.client,
        )

    def _move(self, target, tolerance=0.008):
        for _ in range(160):
            self.target = self.p.calculateInverseKinematics(
                self.robot, 10, target, self.orientation, maxNumIterations=100, physicsClientId=self.client
            )
            self._tick(6)
            if np.linalg.norm(self.tip() - target) < tolerance:
                return
        raise ValueError("The requested position is unreachable or obstructed.")

    def manipulate(self, pick, place, step):
        """The same generic pick and place primitive for every task and policy."""
        self.step = step
        if self.motion in ("saycan", "cap"):
            from .contact import ContactMotion

            self.gain = 0.01
            return ContactMotion(self).run(pick, place, cap=self.motion == "cap")
        if self.motion != "fixed":
            raise ValueError("Unknown motion controller")
        x, y, z = pick
        a, b, height = place
        try:
            self._move((x, y, 0.2))
            self._move((x, y, max(0.023, z + 0.003)), 0.004)
            self._fingers(True)
            self._tick(240)
            self._move((x, y, max(0.2, height + 0.1)))
            self._move((a, b, max(0.17, height + 0.1)))
            self._move((a, b, max(0.048, height + 0.032)), 0.011)
        finally:
            self._fingers(False)
        self._tick(240)
        self._move((a, b, 0.22))
        self._move((0, -0.50, 0.23))
        self._tick(70)

    def render(self):
        return self._view()[0]

    def observation(self, depth):
        """Use the exact RGB view/projection matrices to invert the same z-buffer."""
        from ...research.amp1.sensing.frame import Frame, pinhole

        jpeg, buffer, view, proj = self._view()
        h, w = buffer.shape
        k = pinhole(w * proj[0, 0] / 2, h * proj[1, 1] / 2, (w - 1) / 2, (h - 1) / 2)
        transform = np.linalg.inv(view) @ np.diag([1, -1, -1, 1])
        z = None
        if depth:
            z = np.where(buffer < 1, proj[2, 3] / (2 * buffer - 1 + proj[2, 2]), 0)
        return Frame(jpeg, k, transform, z, "PyBullet")

    def outside_robot(self, xyz):
        keep = np.ones(len(xyz), dtype=bool)
        for body in (self.robot, self.grip):
            for link in range(-1, self.p.getNumJoints(body, physicsClientId=self.client)):
                lo, hi = self.p.getAABB(body, link, physicsClientId=self.client)
                keep &= ~((xyz >= np.array(lo) - 0.003) & (xyz <= np.array(hi) + 0.003)).all(axis=1)
        return keep

    def _view(self):
        p = self.p
        w, h = 576, 416
        camera = p.computeViewMatrix([0, -1.07, 0.96], [0, -0.45, 0.08], [0, 1, 0])
        proj = p.computeProjectionMatrixFOV(48, w / h, 0.02, 4.0)
        _, _, rgba, buffer, _ = p.getCameraImage(
            w,
            h,
            viewMatrix=camera,
            projectionMatrix=proj,
            renderer=p.ER_TINY_RENDERER,
            shadow=1,
            lightDirection=[0.4, -0.5, 1.3],
            physicsClientId=self.client,
        )
        img = np.asarray(rgba, dtype="uint8").reshape(h, w, 4)
        jpeg = cv2.imencode(".jpg", img[:, :, :3][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 91])[1].tobytes()
        return (
            jpeg,
            np.asarray(buffer).reshape(h, w),
            np.reshape(camera, (4, 4)).T,
            np.reshape(proj, (4, 4)).T,
        )
