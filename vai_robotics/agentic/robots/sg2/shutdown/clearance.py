"""Geometry checks for the operator's FFW-SG2 stow segments in either direction.

The deployed checkpoint-shutdown-20261007-v11 uses 10 mm and a 0.25 degree
joint grid.  Keep the standard collision pair list and add a conservative
front-of-robot exclusion volume and the worker fixture's vertical post.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ..inspection import PoseGeometry
from ..robot import ARMS, GRIPS, JOINT_NAMES, make_joint_groups

CLEARANCE = 0.010
STEP = math.radians(0.25)
# Worker table.xml: body at x=.45, half depth=.375, top=.86, underside=.82.
# Protect *all* space beyond the near edge below the original 950 mm work
# height, including legs. Do not treat perception estimates as calibration.
NEAR_X = 0.075
TOP_Z = 0.950
POST_MIN = np.array([0.375, 0.780, 0.860])
POST_MAX = np.array([0.395, 0.800, 1.440])


def box_distance(low, high, other_low, other_high):
    delta = np.maximum(np.maximum(low - other_high, other_low - high), 0.0)
    return np.linalg.norm(delta, axis=-1)


def table_clearance(low, high, top_z=TOP_Z):
    # The front exclusion volume has no open underside or lateral shortcut.
    front = np.hypot(np.maximum(NEAR_X - high[:, 0], 0), np.maximum(low[:, 2] - top_z, 0))
    return np.minimum(front, box_distance(low, high, POST_MIN, POST_MAX))


class Clearance:
    def __init__(self, robot):
        self.fk = PoseGeometry(robot.env.model)
        self.top_z = TOP_Z
        self.desk_margin = CLEARANCE
        if robot.surface is not None:
            table = robot.surface.table
            self.top_z = max(TOP_Z, table.top_mm / 1000)
            self.desk_margin = max(CLEARANCE, table.clearance_mm / 1000)
        m = self.fk.model
        self.names = [m.body(body).name for body in m.geom_bodyid]
        self.arms = {}
        for hand in ARMS:
            side = hand[0]
            self.arms[hand] = np.array(
                [
                    i
                    for i, name in enumerate(self.names)
                    if name.startswith((f"arm_{side}_link", f"gripper_{side}_"))
                    and (m.geom_contype[i] or m.geom_conaffinity[i])
                ]
            )
            if not len(self.arms[hand]):
                raise ValueError("SG2 · 양팔 충돌 형상이 누락됐습니다.")
        self.moving = np.concatenate(list(self.arms.values()))
        self.a, self.b = np.asarray(robot.guard.candidate_geom_pairs, dtype=int).T
        if not len(self.a):
            raise ValueError("SG2 충돌 쌍이 누락됐습니다.")
        self.planes = np.flatnonzero(m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        self.plane_pairs = np.isin(self.a, self.planes) | np.isin(self.b, self.planes)
        if [m.joint(i).name for i in self.fk.joints] != list(JOINT_NAMES):
            raise ValueError("SG2 · 관절 순서가 다릅니다.")
        limited = np.flatnonzero(m.jnt_limited)
        self.limits = m.jnt_range[limited]
        self.addresses = m.jnt_qposadr[limited]
        self.sides = {h: np.array([*ARMS[h], GRIPS[h]]) for h in ARMS}

    def _self_clearance(self, low, high):
        # Use conservative AABBs only to exclude distant pairs. A failed
        # narrow-phase query is never evidence of a clear path.
        bounds = box_distance(low[self.a], high[self.a], low[self.b], high[self.b])
        near = np.flatnonzero((bounds < CLEARANCE) | self.plane_pairs)
        points = np.zeros(6)
        cutoff = CLEARANCE + 1e-6
        for index in near:
            a, b = int(self.a[index]), int(self.b[index])
            points.fill(0)
            distance = mujoco.mj_geomDistance(self.fk.model, self.fk.data, a, b, cutoff, points)
            if not math.isfinite(distance) or distance < CLEARANCE:
                raise ValueError(f"로봇 충돌 여유 부족 · {self.names[a]} / {self.names[b]}")
            if distance == cutoff and not np.any(points):
                continue
            if (
                not np.isfinite(points).all()
                or abs(np.linalg.norm(points[:3] - points[3:]) - distance) > 1e-4
            ):
                raise ValueError("로봇 형상 간 거리를 확인할 수 없습니다.")

    def sample(self, q):
        make_joint_groups(q)
        self.fk.forward(q)
        m, d = self.fk.model, self.fk.data
        position = d.qpos[self.addresses]
        if np.any(position < self.limits[:, 0] - 1e-10) or np.any(position > self.limits[:, 1] + 1e-10):
            raise ValueError("SG2 · 경로가 관절 범위를 벗어납니다.")
        rotation = d.geom_xmat.reshape(-1, 3, 3)
        centers = d.geom_xpos + np.einsum("gij,gj->gi", rotation, m.geom_aabb[:, :3])
        extent = np.einsum("gij,gj->gi", np.abs(rotation), m.geom_aabb[:, 3:])
        low, high = centers - extent, centers + extent
        if not np.isfinite(low).all() or not np.isfinite(high).all():
            raise ValueError("SG2 · 잘못된 충돌 형상입니다.")
        gaps = table_clearance(low[self.moving], high[self.moving], self.top_z)
        nearest = int(np.argmin(gaps))
        gap = float(gaps[nearest])
        if not math.isfinite(gap) or gap < self.desk_margin:
            part = self.names[self.moving[nearest]]
            raise ValueError(f"책상 보호 구역과 {part} 사이 간격 부족 ({gap * 1000:.1f} mm)")
        self._self_clearance(low, high)
        return low, high, gap

    def arm_separation(self, low, high):
        left, right = self.arms["left"], self.arms["right"]
        # Each link's box covers its entire phase. This also covers different
        # progress of the two arms, not just equal-time intersections.
        gap = float(box_distance(low[left, None], high[left, None], low[right], high[right]).min())
        if not math.isfinite(gap) or gap < CLEARANCE:
            raise ValueError(f"양팔의 이동 공간이 너무 가깝습니다 ({gap * 1000:.1f} mm)")
        return gap
