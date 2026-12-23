"""SIM-only tabletop task. MuJoCo flex dynamics driven by two kinematic SG2 fingertips."""

from __future__ import annotations

import math
import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from vai_robotics.agentic.robots.sg2.robot import JOINT_NAMES

TABLE = 0.86
RADIUS = 0.0028
HZ = 400
FPS = 25
ORIGIN = np.array([0.0, 0.0, TABLE])
HANDS = ("left", "right")
PINCH = 0.95 * 1.1
REFLECT = np.array([1.0, -1.0, 1.0])
PARK = np.array([0.38, 0.30, TABLE + 0.10])
MIRROR = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])


def pattern():
    """A short-sleeve pattern, open neckline facing the robot, metres."""
    vertices, indices, triangles, uv = [], {}, [], []
    for row in range(17):
        for col in range(-10, 11):
            if abs(col) > 6 and row > 5:
                continue
            indices[row, col] = len(vertices)
            sleeve = max(0, (abs(col) - 6) / 4)
            neck = 0.024 * math.sqrt(max(0, 1 - (col / 2.5) ** 2)) * max(0, 1 - row / 4)
            x = 0.245 + 0.021 * row + sleeve * (0.032 - 0.002 * row) + neck
            y = 0.021 * col * (1 + 0.015 * math.cos(row * 0.38))
            vertices.append([x, y, TABLE + RADIUS + 0.0001])
            uv.append([0.5 + col / 21, (row + 0.5) / 17])
            quad = [(row - 1, col - 1), (row, col - 1), (row, col), (row - 1, col)]
            if all(key in indices for key in quad):
                a, b, c, d = (indices[key] for key in quad)
                triangles.extend([(a, b, c), (a, c, d)] if (row + col) % 2 else [(a, b, d), (b, c, d)])
    return indices, np.array(vertices), np.array(triangles), np.array(uv)


def numbers(array):
    return " ".join(map(str, array.ravel()))


def footprint(vertices, faces):
    """Union of projected triangles, rasterized at 0.5 mm/px, returned in cm²."""
    pixels = np.rint((vertices[:, :2] - [0.1, -0.35]) * 2000).astype(np.int32)
    image = np.zeros((1400, 1400), np.uint8)
    for tri in pixels[faces]:
        cv2.fillConvexPoly(image, tri, 1)
    return cv2.countNonZero(image) / 400


class Shirt:
    def __init__(self, fps=FPS, table_height=TABLE):
        self.fps = fps
        self.table = table_height
        self.substeps = math.ceil(HZ / fps)
        self.index, self.initial, self.faces, self.uv = pattern()
        self.initial[:, 2] += self.table - TABLE
        # Coplanar patches spread table contacts over several collision pairs.
        table = "".join(
            f'<body><geom type="box" pos="{x} {y} {self.table-.025}" size=".075 .075 .025" '
            'friction="1.25 .005 .0001" solref=".006 1"/></body>'
            for x in (0.175, 0.325, 0.475, 0.625)
            for y in (-0.225, -0.075, 0.075, 0.225)
        )
        xml = f"""<mujoco>
          <option timestep="{1/(self.substeps*fps)}" solver="CG" jacobian="sparse" iterations="22"
                  tolerance="1e-8" cone="elliptic" integrator="implicitfast"/>
          <worldbody>{table}
            <flexcomp type="direct" name="tee" dim="2" point="{numbers(self.initial)}"
                      element="{numbers(self.faces)}" radius="{RADIUS}" mass=".10">
              <edge equality="true" solref=".005 1" solimp=".93 .98 .001"/>
              <elasticity young="3000" poisson=".3" thickness=".001" elastic2d="bend" damping=".0003"/>
              <contact selfcollide="bvh" friction=".6 .005 .0001" solref=".006 1"/>
            </flexcomp>
          </worldbody>
        </mujoco>"""
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.area = footprint(self.initial, self.faces)
        # Hand index -> vertex IDs and offsets in the local grasp patch.
        self.contacts = {}
        tri = self.initial[self.faces]
        self.weights = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)

    @property
    def vertices(self):
        return self.data.flexvert_xpos

    def close_at(self, hand, tip):
        """Grasp by proximity at the instant of closure, with no target snapping."""
        d = np.linalg.norm(self.vertices - tip, axis=1)
        center = int(d.argmin())
        if d[center] > 0.018:
            return
        # Neighbours in material space avoid gluing overlapping layers together.
        local = np.linalg.norm(self.initial - self.initial[center], axis=1)
        ids = np.flatnonzero((local < 0.031) & (d < 0.027))
        if any(np.intersect1d(ids, other).size for other, _ in self.contacts.values()):
            return
        self.contacts[hand] = (ids, self.vertices[ids] - tip)

    def advance(self, start, end, closure_before, closure_after):
        # Integrate gravity, contact and damping throughout each commanded frame.
        d = self.data
        count = self.substeps
        before = d.time
        for i in range(1, count + 1):
            alpha = i / count
            tips = start + (end - start) * alpha
            closure = closure_before + (closure_after - closure_before) * alpha
            for hand in range(2):
                if closure[hand] < PINCH:
                    self.contacts.pop(hand, None)
                elif closure_before[hand] < PINCH and hand not in self.contacts:
                    self.close_at(hand, tips[hand])
            d.qfrc_applied.fill(0)
            for hand, (ids, offsets) in self.contacts.items():
                delta = tips[hand] + offsets - self.vertices[ids]
                velocity = d.qvel.reshape(-1, 3)[ids]
                d.qfrc_applied.reshape(-1, 3)[ids] = 16 * delta - 0.075 * velocity
            mujoco.mj_step(self.model, d)
        mujoco.mj_forward(self.model, d)
        if (
            abs(d.time - before - 1 / self.fps) > 1e-7
            or not np.isfinite(self.vertices).all()
            or np.min(self.vertices[:, 2]) < self.table - 0.01
        ):
            raise RuntimeError("천이 작업대를 벗어났거나 물리 계산이 불안정합니다.")

    def metrics(self):
        v = self.vertices
        area = footprint(v, self.faces)
        tri = v[self.faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        up = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)

        # Use reference area to avoid counting stretched triangles more heavily.
        def pct(mask):
            return round(100 * float(np.average(mask, weights=self.weights)), 1)

        return dict(
            initial_area_cm2=self.area,
            area_cm2=area,
            reduction_pct=round(100 * (1 - area / self.area), 1),
            extent_mm=(1000 * np.ptp(v, axis=0)).round(1).tolist(),
            back_up_pct=pct(up < 0),
            flat_back_up_pct=pct(up < -0.8),
            flat_front_up_pct=pct(up > 0.8),
            attached=bool(self.contacts),
        )

    def observe(self):
        points = ((self.vertices - ORIGIN) * 1000).round(1)
        rows = [
            [
                points[self.index[i, j]].tolist()
                for j in (10, 8, 6, 5, 3, 0, -3, -5, -6, -8, -10)
                if (i, j) in self.index
            ]
            for i in (0, 2, 3, 5, 8, 12, 16)
        ]
        return dict(
            rows_mm=rows,
            metrics=self.metrics(),
            held={name: i in self.contacts for i, name in enumerate(HANDS)},
        )


class Fingertips:
    """Independent arm IK in symmetric local frames. Only the starting pose is fixed."""

    def __init__(self, robot):
        self.robot = robot
        m = self.model = robot.env.model
        self.fk = mujoco.MjData(m)
        self.wrist = self.fk.body("arm_l_link7")
        joints = [m.joint(name).id for name in JOINT_NAMES[3:10]]
        self.addr, self.limits = m.jnt_qposadr[joints], m.jnt_range[joints].T
        self.preferred = Rotation.from_euler("y", -0.49).as_matrix()
        seed = np.array([0.2, 0.18, 0.13, -2.26, 0.13, 1.56, -0.1])
        arm, tip = self.solve(PARK, seed)
        self.q = np.r_[robot.home[:3], arm, arm * MIRROR, 0.58, 0.58]
        self.tips = np.array([tip, tip * REFLECT])
        self.robot.check(self.q, self.q)

    def solve(self, p, previous):
        def residual(arm):
            self.fk.qpos[self.addr] = arm
            mujoco.mj_kinematics(self.model, self.fk)
            rot = self.wrist.xmat.reshape(3, 3)
            # Center of the closing pads, distinct from the wrist Safety Box TCP.
            tip = self.wrist.xpos - 0.223 * rot[:, 2]
            return np.concatenate(
                [
                    (tip - p) * 100,
                    (0.3 * (rot - self.preferred)[:, :2]).ravel(),
                    (rot - self.preferred)[:, 2],
                    0.22 * (arm - previous),
                    0.022 * arm,
                ]
            )

        arm = least_squares(residual, previous, bounds=self.limits, ftol=1e-6, xtol=1e-5).x
        error = residual(arm)[:3] / 100
        if np.linalg.norm(error) > 0.001:
            raise ValueError("집게가 도달할 수 없는 좌표입니다.")
        return arm, p + error

    @staticmethod
    def measure(q, tips):
        return {
            name: [*((tips[i] - ORIGIN) * 1000).round(2).tolist(), round(float(q[17 + i]) / 1.1 * 100, 2)]
            for i, name in enumerate(HANDS)
        }

    def path(self, actions, check, fps=FPS):
        """Preflight without moving the robot, the grippers, or the cloth."""
        result = []
        q, tips = self.q, self.tips
        for index, action in enumerate(actions):
            dest = np.array([action[h] for h in HANDS], dtype=float)
            goal = dest[:, :3] / 1000 + ORIGIN
            grip = dest[:, 3] / 100 * 1.1
            frames = round(fps * action["seconds"])
            start, initial = tips, q[17:]
            moving = np.linalg.norm(goal - start, axis=1) > 0.00005
            for i in range(1, frames + 1):
                check()
                t = i / frames
                u = t * t * (3 - 2 * t)
                xyz = start + (goal - start) * u
                candidate, actual = q.copy(), tips.copy()
                try:
                    if moving[0]:
                        candidate[3:10], actual[0] = self.solve(xyz[0], q[3:10])
                    if moving[1]:
                        arm, tip = self.solve(xyz[1] * REFLECT, q[10:17] * MIRROR)
                        candidate[10:17], actual[1] = arm * MIRROR, tip * REFLECT
                    candidate[17:] = initial + (grip - initial) * u
                    self.robot.check(q, candidate)
                except ValueError as exc:
                    raise ValueError(f"{index+1}번 경유점 {i}/{frames} · {exc}") from exc
                q, tips = candidate, actual
                result.append((index, q, tips))
        return result


def sg2_tips(robot, q):
    robot._place(q)
    tip = []
    for side in ("l", "r"):
        link = robot.env.data.body(f"arm_{side}_link7")
        tip.append(link.xpos - .223 * link.xmat.reshape(3, 3)[:, 2])
    return np.array(tip)


class WristState:
    """Cloth contact follows the checked SG2 joints. No secondary fingertip IK."""

    def __init__(self, robot):
        self.q = robot.home.copy()
        self.tips = sg2_tips(robot, self.q)
        robot.check(self.q, self.q)

    @staticmethod
    def measure(q, tips):
        return {name: [*(1000 * tips[i]).round(2).tolist(), round(float(q[17 + i]) / 1.1 * 100, 2)]
                for i, name in enumerate(HANDS)}


class ShirtSimulation:
    """One cloth state per SIM session. The two cameras share one GL renderer."""

    publish_joints = None

    def __init__(self, robot, fps=FPS, *, sg2=False, table_height=TABLE):
        self.robot = robot
        self.shirt = Shirt(fps, table_height)
        self.sg2 = sg2
        self.arms = WristState(robot) if sg2 else Fingertips(robot)
        self.view = None
        self.interrupted = False

    @property
    def q(self):
        return self.arms.q

    def preview(self):
        from .view import ShirtView

        view = ShirtView(self.robot, self.shirt)
        try:
            return view.jpeg(self.q, self.shirt.vertices)
        finally:
            view.close()

    def recording(self, folder, record, publish):
        from vai_robotics.agentic.runtime.recording import Recording

        # Replay physical simulation time, independent of GPU/CPU speed. Only
        # model calls advance the clock while the physics simulation is paused.
        def clock():
            return self.shirt.data.time + record["model_s"]

        self.rec = Recording(folder, False, publish, fps=self.shirt.fps, clock=clock)
        self.frames = []
        return self.rec

    def open(self, check):
        from .view import ShirtView

        check()
        if self.interrupted:
            raise ValueError("동작이 중단된 작업입니다. 새 세션에서 시작하세요.")
        self.view = ShirtView(self.robot, self.shirt)
        self.capture(self.q, self.shirt.vertices.copy())

    def capture(self, q, vertices):
        if self.publish_joints:
            self.publish_joints(q, vertices)
        self.jpeg = self.view.jpeg(q, vertices)
        self.rec.capture(self.jpeg)
        self.frames.append((self.rec.elapsed(), q, vertices))

    def observe(self, check):
        return self.q.copy(), self.jpeg

    def state(self):
        return dict(
            fingertips=self.arms.measure(self.q, self.arms.tips),
            table_z_mm=self.shirt.table * 1000,
            cloth=self.shirt.observe(),
        )

    def path(self, actions, check):
        return self.arms.path(actions, check, self.shirt.fps)

    def _wrist_frames(self, path):
        # Replay the same joint targets passed to the physical SG2. Physics
        # advances on the simulation clock without waiting for wall time.
        start = self.q
        durations = getattr(path, "durations", None)
        for i_path, (index, target) in enumerate(path):
            duration = durations[i_path] if durations is not None else np.max(np.abs(target-start)) / math.radians(15)
            count = max(1, math.ceil(duration * self.shirt.fps))
            for i in range(1, count+1):
                q = target if i == count else start + (target-start) * i / count
                yield index, q, sg2_tips(self.robot, q)
            start = target

    def execute(self, path, step_offset, check, progress):
        self.interrupted = True
        previous = None
        actual = []
        for idx, q, tips in self._wrist_frames(path) if self.sg2 else path:
            check()
            step = step_offset + idx
            if previous != step:
                progress(step)
                self.rec.measure(self.q, step)
                actual.append({})
                previous = step
            self.shirt.advance(self.arms.tips, tips, self.q[17:], q[17:])
            self.arms.q, self.arms.tips = q, tips
            self.rec.measure(q, step)
            self.capture(q, self.shirt.vertices.copy())
            actual[-1] = dict(
                step=step,
                t=self.rec.elapsed(),
                fingertips=self.arms.measure(q, tips),
                held=[HANDS[h] for h in self.shirt.contacts],
            )
        self.interrupted = False
        return actual

    def close(self):
        if self.view is not None:
            self.view.close()
            self.view = None
        if self.frames:
            t, q, vertices = zip(*self.frames)
            np.savez_compressed(
                self.rec.folder / "trajectory.npz", t=t, q=q, vertices=vertices, faces=self.shirt.faces
            )
            (self.rec.folder / "final.jpg").write_bytes(self.jpeg)
            self.frames.clear()
