"""Cancellable, checked joint-space return for UR5e recording sessions."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import mujoco
import numpy as np

from .controllers import HZ, MAX_TICK_INTERVAL
from .sim import SCENE


START_TOLERANCE_DEG = 2  # A return ends within 1 degree of each joint.


def check_start(joints, expected_deg):
    """Reject a demonstration that does not begin where the policy will. Its Panda joints would be shifted."""
    off = np.abs(np.rad2deg(joints) - expected_deg)
    if off.max() > START_TOLERANCE_DEG:
        raise ValueError(f"시작 자세에서 벗어나 있습니다 (J{off.argmax() + 1} {off.max():.1f}°). "
                         "시작 자세로 이동한 뒤 녹화하세요.")


class InitialPoseReturn:
    @staticmethod
    def settings_path(robot_ip=None):
        directory = Path(__file__).resolve().parents[2] / ".cache" / "ur5e" / "initial_poses"
        name = f"real-{quote(robot_ip, safe='')}" if robot_ip else "sim"
        return directory / f"{name}.json"

    def __init__(self, *, fixed_deg=None, settings_path=None):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.settings = settings_path
        self.session_q = None
        self.target = None
        self.source = "session"
        self.phase = "idle"
        self.message = ""
        self.preview_q = None
        if fixed_deg is not None:
            self.target = self._fixed_joints(np.deg2rad(fixed_deg))
            self.source = "configured"
        elif self.settings is not None:
            try:
                degrees = json.loads(self.settings.read_text())["joints_deg"]
                self.target = self._fixed_joints(np.deg2rad(degrees))
                self.source = "captured"
            except FileNotFoundError:
                pass
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.source = "unavailable"
                self.message = f"고정 자세를 읽을 수 없습니다. Capture 또는 Use session pose를 선택하세요. {error}"

    def _fixed_joints(self, joints):
        q = np.asarray(joints, dtype=float)
        low, high = self.model.actuator_ctrlrange.T
        if q.shape != (6,) or not np.isfinite(q).all() or np.any(q < low) or np.any(q > high):
            raise ValueError("Initial pose에는 관절 범위 안의 J1–J6 각도 6개가 필요합니다.")
        return q.copy()

    def capture_session(self, joints):
        q = np.asarray(joints, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("세션 시작 자세에 유효한 J1–J6 실측값이 필요합니다.")
        self.session_q = q.copy()
        if self.source == "session":
            self.target = self.session_q.copy()

    def capture_override(self, joints):
        q = self._fixed_joints(joints)
        if self.settings is not None:
            self.settings.parent.mkdir(parents=True, exist_ok=True)
            output = NamedTemporaryFile(dir=self.settings.parent, mode="w", delete=False)
            temp = Path(output.name)
            try:
                with output:
                    json.dump({"joints_deg": np.rad2deg(q).tolist()}, output, allow_nan=False)
                temp.replace(self.settings)
            finally:
                temp.unlink(missing_ok=True)
        self.target = q
        self.source = "captured"
        self.message = "현재 실측 관절각을 고정 자세로 캡처했습니다."

    def use_session(self):
        if self.settings is not None:
            self.settings.unlink(missing_ok=True)
        self.target = self.session_q.copy()
        self.source = "session"
        self.message = "이번 세션의 시작 자세를 선택했습니다."

    def stop(self, message):
        self.phase = "idle"
        self.preview_q = None
        self.message = message

    def start(self, measured, now):
        self.origin = self._fixed_joints(measured)
        if self.target is None:
            raise ValueError("Initial pose와 현재 관절각을 확인하세요.")
        self._fixed_joints(self.target)
        self.delta = self.target - self.origin
        distance = float(np.max(np.abs(self.delta)))
        count = max(1, math.ceil(distance / np.deg2rad(2)))
        self.waypoints = iter(np.linspace(self.origin, self.target, count + 1))
        self.duration = max(.3, 1.875 * distance / np.deg2rad(20))  # Max speed of the quintic profile.
        self.last_tick = now
        self.phase = "checking"
        self.settled = 0
        self.message = "Initial pose · 복귀 경로 확인 중"

    def _check_model(self, q):
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)
        if self.data.ncon:
            raise ValueError("복귀 경로에서 UR5e 모델의 충돌이 감지됐습니다.")

    def advance(self, backend, measured, now, *, dry_run, simulation):
        if not 0 <= now - self.last_tick <= MAX_TICK_INTERVAL:
            raise ValueError("제어 주기 지연으로 복귀를 중단했습니다.")
        self.last_tick = now
        if self.phase == "checking":
            if np.max(np.abs(measured - self.origin)) > np.deg2rad(.5):
                raise ValueError("경로 확인 중 로봇 자세가 바뀌었습니다.")
            waypoint = next(self.waypoints, None)
            if waypoint is not None:
                self._check_model(waypoint)
                if not simulation and not dry_run:
                    backend.check_return_waypoint(waypoint)
                return
            self.started = now
            self.phase = "returning"
            self.message = "Initial pose · 복귀 중"
        elapsed = now - self.started
        t = min(1., elapsed / self.duration)
        fraction = t**3 * (10 + t * (-15 + 6 * t))
        q = self.origin + self.delta * fraction
        self._check_model(q)
        if dry_run:
            self.preview_q = q
        else:
            backend.command_joints(q)
        actual = q if dry_run else measured
        if t == 1. and np.max(np.abs(actual - self.target)) <= np.deg2rad(1):
            self.settled += 1
            if self.settled >= math.ceil(.1 * HZ):
                backend.hold()
                self.stop("DRY RUN · 복귀 미리보기 완료" if dry_run else "Initial pose · 복귀 완료")
        else:
            self.settled = 0
        if elapsed > self.duration + 2. and self.phase != "idle":
            raise ValueError("목표 자세 도달 시간이 초과됐습니다.")
