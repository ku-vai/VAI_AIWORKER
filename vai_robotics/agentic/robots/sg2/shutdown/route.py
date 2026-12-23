"""Directional checks on fixed manual paths to and from the folded pose."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..manual import (
    MANUAL_TOLERANCE,
    bringup_target,
    is_folded,
    shutdown_checkpoints,
    shutdown_target,
    unfold_checkpoints,
)
from ..robot import safety_box
from .clearance import CLEARANCE, NEAR_X, STEP, Clearance


@dataclass(frozen=True)
class Segment:
    number: int
    first: np.ndarray
    last: np.ndarray
    wrists: np.ndarray
    desk_gap: float
    arm_gap: float

    def summary(self):
        return {
            "samples": len(self.wrists),
            "wrist_y_abs_max_mm": float(np.max(abs(self.wrists[:, :, 1])) * 1000),
            "wrist_z_min_mm": float(np.min(self.wrists[:, :, 2]) * 1000),
            "desk_gap_mm": self.desk_gap * 1000,
            "arm_gap_mm": self.arm_gap * 1000,
        }


def _check_wrist(number, hand, wrist):
    # X and the opposite sides of the box are never relaxed. Only the
    # outward sweep in steps 2/3 and the tucked descent in 3/4 may leave it.
    bounds = safety_box.SAFETY_BOX[hand]
    for index, axis in enumerate("xyz"):
        lo, hi = bounds[axis]
        value = wrist[index]
        if lo <= value <= hi:
            continue
        if (
            axis == "y"
            and number in (2, 3)
            and ((hand == "left" and value > hi) or (hand == "right" and value < lo))
        ):
            continue
        if axis == "z" and number in (3, 4) and value < lo and wrist[0] < NEAR_X - CLEARANCE:
            continue
        raise ValueError(f"Safety Box · {hand} 손목 {axis.upper()} {value * 1000:.1f} mm")


class _CheckpointRoute:
    """The segment number always identifies the original shutdown corridor."""

    def __init__(self, robot, start, check):
        check()
        self.robot = robot
        self.clearance = Clearance(robot)
        self.segments = []
        self.index = -1
        self.history = deque()
        self._last_command = self._last_measured = None
        self._prepare(start, check)

    def _prepare(self, start, check):
        if start.shape != MANUAL_TOLERANCE.shape or not np.all(np.isfinite(start)):
            raise ValueError(f"{self.label} · 잘못된 시작 자세입니다.")
        checkpoints = self._checkpoints(start)
        if not checkpoints:
            return
        previous = start.copy()
        for stage, (number, (name, target)) in enumerate(
            zip(self.numbers, checkpoints, strict=True), 1
        ):
            check()
            try:
                self.segments.append(self._segment(number, previous, target, check))
            except ValueError as exc:
                raise ValueError(f"{self.label} {stage}/4 · {name} · {exc}") from exc
            previous = target
        if len(self.segments) != 4 or not np.array_equal(previous, self.target(start)):
            raise ValueError(f"{self.label} · 정해진 4단계 경로가 필요합니다.")
        check()

    def recheck_start(self, measured, check):
        if self.index != -1 or not self.segments:
            raise ValueError(f"{self.label} · 유효한 시작 자세가 필요합니다.")
        if not np.array_equal(self.segments[0].first, measured):
            self.segments.clear()
            self._prepare(measured, check)
            if not self.segments:
                raise ValueError(f"{self.label} · 시작 자세가 바뀌었습니다.")

    def _pose(self, q, number):
        low, high, gap = self.clearance.sample(q)
        wrists = []
        for hand in ("left", "right"):
            wrist = self.clearance.fk.wrist(hand)
            _check_wrist(number, hand, wrist)
            wrists.append(wrist)
        return low, high, gap, np.array(wrists)

    def _segment(self, number, first, last, check):
        count = max(1, int(np.ceil(np.max(abs(last - first)) / STEP)))
        wrists = []
        desk_gap = float("inf")
        swept_low = swept_high = None
        for index, q in enumerate(np.linspace(first, last, count + 1)):
            if index % 16 == 0:
                check()
            low, high, gap, pose = self._pose(q, number)
            swept_low = low if swept_low is None else np.minimum(swept_low, low)
            swept_high = high if swept_high is None else np.maximum(swept_high, high)
            desk_gap = min(desk_gap, gap)
            wrists.append(pose)
        arm_gap = self.clearance.arm_separation(swept_low, swept_high)
        return Segment(number, first, last, np.asarray(wrists), desk_gap, arm_gap)

    def begin(self, index, target):
        if index != self.index + 1 or not 0 <= index < len(self.segments):
            raise ValueError(f"{self.label} · 단계 순서 오류")
        if not np.array_equal(target, self.segments[index].last):
            raise ValueError(f"{self.label} · 원본 체크포인트와 다른 목표입니다.")
        if index and (
            self._last_measured is None
            or np.any(
                abs(self._last_measured[3:] - self.segments[index].first[3:]) >= MANUAL_TOLERANCE[3:]
            )
        ):
            raise ValueError(f"{self.label} · 이전 단계에 도달하지 않았습니다.")
        self.index = index
        self.history.clear()

    def _validate(self, q):
        if not 0 <= self.index < len(self.segments):
            raise ValueError(f"{self.label} · 검사되지 않은 단계입니다.")
        phase = self.segments[self.index]
        # Lift and pitch may move only on the final in-box leg back to Bringup.
        low = np.minimum(phase.first[:3], phase.last[:3])
        high = np.maximum(phase.first[:3], phase.last[:3])
        if np.any(abs(q[:3] - np.clip(q[:3], low, high)) > MANUAL_TOLERANCE[:3]):
            raise ValueError(f"{self.label} · 리프트 또는 머리 위치가 변경됐습니다.")
        _, _, _, wrists = self._pose(q, phase.number)
        for side, indices in enumerate(self.clearance.sides.values()):
            # Only the current 1-D segment is valid, never a blanket Y/Z
            # override. Allow independent left/right progress as in v11.
            origin = phase.first[indices]
            delta = phase.last[indices] - origin
            measured = q[indices] - origin
            extent = float(delta @ delta)
            progress = float(np.clip(measured @ delta / extent, 0, 1)) if extent else 0.0
            deviation = abs(measured - progress * delta)
            if np.any(deviation[:-1] > 0.01) or deviation[-1] > 0.03:
                raise ValueError(f"{self.label} · 지정 관절 경로 이탈")
            # Derive the workspace corridor from this phase's samples, not
            # an enlarged global box. Bound tracking drift to 10 mm in XYZ.
            i = round(progress * (len(phase.wrists) - 1))
            if np.linalg.norm(wrists[side] - phase.wrists[i, side]) > CLEARANCE:
                raise ValueError(f"{self.label} · 손목이 해당 단계의 경로를 벗어났습니다.")

    def _follow(self, previous, q):
        self._validate(q)
        if previous is not None:
            steps = int(np.ceil(np.max(np.abs(q - previous)) / STEP))
            if steps > 1:
                for intermediate in np.linspace(previous, q, steps + 1)[1:-1]:
                    self._validate(intermediate)
        return q.copy()

    def verify(self, measured, command):
        # v11 additionally checks the measured progress against the last
        # second of commands. Do not rely on the longer arrival timeout.
        if not 0 <= self.index < len(self.segments):
            raise ValueError(f"{self.label} · 검사되지 않은 단계입니다.")
        now = time.monotonic()
        while len(self.history) > 1 and self.history[1][0] < now - 1.0:
            self.history.popleft()
        oldest = self.history[0][1] if self.history else self.segments[self.index].first
        tolerance = np.array([0.01] * 14 + [0.03] * 2)
        if np.any(measured[3:] < np.minimum(oldest, command)[3:] - tolerance) or np.any(
            measured[3:] > np.maximum(oldest, command)[3:] + tolerance
        ):
            raise ValueError(f"{self.label} · 측정 관절값이 최근 명령을 따라가지 못했습니다.")
        self._last_measured = self._follow(self._last_measured, measured)
        self._last_command = self._follow(self._last_command, command)
        self.history.append((now, self._last_command))

    def finish(self, measured):
        if self.index != 3:
            raise ValueError(f"{self.label} · 단계가 완료되지 않았습니다.")
        self._follow(self._last_measured, measured)


class FoldRoute(_CheckpointRoute):
    label = "Reset"
    numbers = (1, 2, 3, 4)
    target = staticmethod(shutdown_target)

    def _checkpoints(self, start):
        return () if is_folded(start) else shutdown_checkpoints(start)


class UnfoldRoute(_CheckpointRoute):
    """Only from shutdown4. Retrace the three stow legs, then use ordinary Bringup."""

    label = "Bringup"
    numbers = (4, 3, 2, 1)
    target = staticmethod(bringup_target)

    def _checkpoints(self, start):
        if not is_folded(start):
            raise ValueError("Bringup · 양팔과 그리퍼가 Reset 최종 자세에 있어야 펼칠 수 있습니다.")
        return unfold_checkpoints(start)

    def _segment(self, number, first, last, check):
        if number == 1:
            # Include the ordinary in-box return in preflight before requesting control.
            self.robot.check(first, last)
        return super()._segment(number, first, last, check)

    def _pose(self, q, number):
        pose = super()._pose(q, number)
        if number == 1:
            self.robot.check_safety_box(q, "Bringup")
        elif number == 2 and self.robot.surface is not None:
            # The arms are back above the table. Only the original Y sweep remains.
            self.robot.surface.check(q, "Bringup")
        return pose

    def verify(self, measured, command):
        if self.index == 0 and self._last_measured is None and not is_folded(measured):
            raise ValueError("Bringup · 제어권 요청 전 접기 자세가 변경됐습니다.")
        super().verify(measured, command)
