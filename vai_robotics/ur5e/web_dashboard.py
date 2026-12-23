"""Local Viser panel for the UR5e teleoperation session."""

from collections import deque
from contextlib import contextmanager
from html import escape
import threading
import time

import numpy as np


DASHBOARD_URL_PREFIX = "UR5e 웹 대시보드: "
PANEL_INTERVAL = 0.1
STALE_SECONDS = 1.5
TCP_AXES = ("X · mm", "Y · mm", "Z · mm", "Rx · °", "Ry · °", "Rz · °")
JOINT_AXES = tuple(f"J{i} · °" for i in range(1, 7))
STATES = {
    "ready": "조작 준비 완료", "waiting-device": "입력 장치 연결 대기",
    "waiting-input": "입력 신호 대기", "waiting-clutch": "Clutch 확인 대기",
    "waiting-feedback": "RTDE 피드백 대기", "release-clutch": "Clutch를 놓으세요",
    "checking-return": "복귀 경로 확인 중", "returning": "초기 자세 복귀 중",
}
RECORD_STATES = {"idle": "대기", "preparing": "준비 중", "recording": "녹화 중",
                 "saving": "저장 중", "error": "녹화 오류"}


class Dashboard:
    def __init__(self, *, simulation, device_name):
        self.simulation = simulation
        self.device_name = device_name
        self._started = time.monotonic()
        self._latest = None
        self._timestamp = None
        self._pose = None
        self._segment = 0
        self._lock = threading.Lock()
        self.changed = threading.Event()

    def publish(self, frame, pose):
        now = time.monotonic()
        with self._lock:
            # Preserve discontinuities even if the web thread skips an intermediate sample.
            if pose is not None and (self._pose is None or self._latest.get("dry_run") != frame.get("dry_run")):
                self._segment += 1
            self._timestamp = now
            self._latest = frame
            self._pose = pose
        self.changed.set()

    def snapshot(self):
        with self._lock:
            now = time.monotonic()
            stamp, frame, pose, segment = self._timestamp, self._latest, self._pose, self._segment
        return (dict(simulation=self.simulation, device=self.device_name, elapsed=now - self._started, segment=segment,
                     time=None if stamp is None else stamp - self._started,
                     age=None if stamp is None else now - stamp, frame=frame), pose)


def _readings(frame, key):
    values = frame.get(key)
    if values is None:
        return np.full(6, np.nan)
    return np.asarray(values, dtype=float).reshape(6)


def _number(value):
    return f"{value:.1f}" if value is not None and np.isfinite(value) else "—"


def _table(headers, rows):
    head = "".join(f"<th scope='col'>{escape(label)}</th>" for label in headers)
    body = []
    for label, *values in rows:
        cells = "".join(f"<td>{escape(str(v)) if v is not None else '—'}</td>" for v in values)
        body.append(f"<tr><th scope='row'>{escape(label)}</th>{cells}</tr>")
    return f"<table class='ur5e-values'><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


class TelemetryPanel:
    def __init__(self, gui, device):
        self.device = device
        gui.add_html("""<style>
          .ur5e-values { width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums }
          .ur5e-values th,.ur5e-values td { text-align:right; padding:4px 8px; border-bottom:1px solid #dce4e2 }
          .ur5e-values th:first-child { text-align:left; color:#526662; font-weight:500 }
          .ur5e-values thead th { color:#52716a; font-size:12px }
          .ur5e-session { margin:8px 0; padding:9px 12px; background:#edf5f2; color:#164b41; border-radius:6px }
          </style>""")
        self.status = gui.add_html("")
        with gui.add_folder("조작 상태"):
            self.controls = gui.add_html("")
        tabs = gui.add_tab_group()
        with tabs.add_tab("TCP"):
            self.tcp = gui.add_html("")
        with tabs.add_tab("관절"):
            self.joints = gui.add_html("")
        with gui.add_folder("에피소드 녹화"):
            self.recording = gui.add_html("")
        with gui.add_folder("최근 30초", expand_by_default=False):
            self.axis = gui.add_dropdown("실측 축", TCP_AXES + JOINT_AXES)
            self.plot = gui.add_uplot(
                (np.array([]), np.array([])), ({}, {"label": "실측", "stroke": "#17826e", "width": 2}),
                scales={"x": {"time": False}}, axes=({"label": "세션 시간 (s)"}, {}),
                aspect=1.8, visible=False,
            )
        self.history = deque()

    def update(self, state, pose_available):
        age = state["age"]
        fresh = age is not None and age < STALE_SECONDS
        frame = state["frame"] if fresh else {}
        mode = ("DRY RUN" if frame.get("dry_run") else "SIM RUN" if state["simulation"] else "REAL RUN")
        operator = frame.get("operator_state", "")
        connection = "실시간 연결" if pose_available else "3D 자세 수신 대기"
        if not fresh:
            mode = "SIM" if state["simulation"] else "REAL"
            connection = "첫 프레임 대기" if age is None else "세션 피드백 지연"
        elif operator == "waiting-feedback":
            connection = STATES[operator]
        self.status.content = (f"<div class='ur5e-session'><strong>{mode}</strong> · {connection}<br>"
                               f"{escape(self.device)}</div>")
        operation = STATES.get(operator, operator) or None
        if operator == "active":
            operation = f"{mode} 조작 중"
        rows = [("작업자", operation), ("Clutch", frame.get("clutch")),
                ("명령 모드", frame.get("command_mode")), ("제어 방식", frame.get("control_law")),
                ("그리퍼 폭 (mm)", _number(frame.get("gripper_width")))]
        note = frame.get("message") or frame.get("last_hold")
        if note:
            rows.append(("알림", note))
        self.controls.content = _table(("항목", "현재 상태"), rows)

        tcp = _readings(frame, "measured")
        joints = _readings(frame, "measured_joints")
        for handle, axes, measured, target in (
            (self.tcp, TCP_AXES, tcp, _readings(frame, "target")),
            (self.joints, JOINT_AXES, joints, _readings(frame, "target_joints")),
        ):
            handle.content = _table(("축", "실측", "목표"), (
                (axis, _number(actual), _number(goal)) for axis, actual, goal in zip(axes, measured, target)
            ))
        rec = frame.get("recording") or {}
        record_state = rec.get("state")
        self.recording.content = _table(("항목", "현재 상태"), (
            ("녹화", RECORD_STATES.get(record_state, record_state)), ("프레임", rec.get("frames")),
            ("저장된 에피소드", rec.get("episodes") if rec.get("episodes_known", True) else None),
            ("작업", rec.get("task")),
        ))
        if not fresh or operator == "waiting-feedback":
            self.history.clear()
        else:
            stamp = state["time"]
            self.history.append((stamp, np.concatenate((tcp, joints))))
            while self.history[0][0] < stamp - 30:
                self.history.popleft()
        self.plot.visible = len(self.history) >= 2
        if self.plot.visible:
            index = (TCP_AXES + JOINT_AXES).index(self.axis.value)
            self.plot.data = (np.array([t for t, _ in self.history]), np.array([v[index] for _, v in self.history]))


@contextmanager
def serve_dashboard(dashboard, port=8765, *, configure_gui=None):
    try:
        import viser
        from .web_scene import TeleopScene
    except ModuleNotFoundError as exc:
        raise RuntimeError("웹 대시보드 패키지를 설치하세요: python -m pip install -r "
                           "vai_robotics/requirements-dashboard.txt") from exc

    server = viser.ViserServer(host="127.0.0.1", port=port, label="UR5e Teleop", verbose=False)
    try:
        server.gui.configure_theme(control_layout="collapsible", control_width="medium", show_logo=False,
                                   show_share_button=False, brand_color=(23, 130, 110))
        scene = TeleopScene(server, stale_seconds=STALE_SECONDS)
        if configure_gui is not None:
            configure_gui(server.gui)
        panel = TelemetryPanel(server.gui, dashboard.device_name)
        stop = threading.Event()

        def refresh():
            last_pose = last_panel = last_status = None
            next_panel = 0.
            while not stop.is_set():
                dashboard.changed.clear()
                state, pose = dashboard.snapshot()
                fresh = state["age"] is not None and state["age"] < STALE_SECONDS
                status = (fresh, pose is not None, state["segment"])
                stamp = state["time"]
                update_pose = status != last_status or stamp != last_pose
                update_panel = status != last_status or (stamp != last_panel and state["elapsed"] >= next_panel)
                if update_pose or update_panel:
                    with server.atomic():
                        if update_pose:
                            scene.update(pose if fresh else None, stamp, state["segment"])
                            last_pose = stamp
                        if update_panel:
                            panel.update(state, pose is not None and fresh)
                            next_panel = state["elapsed"] + PANEL_INTERVAL
                            last_panel = stamp
                    server.flush()
                    last_status = status
                dashboard.changed.wait(PANEL_INTERVAL)

        thread = threading.Thread(target=refresh, daemon=True, name="ur5e-viser")
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.get_port()}/"
        finally:
            stop.set()
            dashboard.changed.set()
            thread.join()
    finally:
        server.stop()


def run_demo(port, *, sliders=False):
    """Drive only the bundled MuJoCo model so the page can be tried without hardware."""
    import mujoco
    from scipy.spatial.transform import Rotation

    from .rg2_visual import OPEN_WIDTH_MM
    from .sim import SCENE

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    home = data.qpos.copy()
    period = 1 / 50  # Match teleop playback without importing the Quest or HID input stack.
    steps = max(1, round(period / model.opt.timestep))
    dashboard = Dashboard(simulation=True, device_name="관절 슬라이더" if sliders else "MuJoCo 데모")
    controls = []

    def add_sim_sliders(gui):
        with gui.add_folder("시뮬레이션 관절 목표"):
            for i, (low, high) in enumerate(np.rad2deg(model.actuator_ctrlrange)):
                control = gui.add_slider(f"J{i + 1} (°)", min=float(low), max=float(high), step=0.1,
                                         initial_value=round(float(np.rad2deg(home[i])), 1))
                controls.append(control)

    with serve_dashboard(dashboard, port, configure_gui=add_sim_sliders if sliders else None) as url:
        print((DASHBOARD_URL_PREFIX if sliders else "UR5e 시뮬레이션 데모: ") + url, flush=True)
        while True:
            started = time.monotonic()
            if sliders:
                goal = np.deg2rad([control.value for control in controls])
            else:
                goal = home.copy()
                goal[:3] += np.sin(data.time * np.array([.45, .36, .3])) * [.55, .16, .21]
            data.ctrl[:] = goal
            mujoco.mj_step(model, data, nstep=steps)
            mujoco.mj_forward(model, data)
            site = data.site("attachment_site")
            pose = [(site.xpos * 1000).tolist(), Rotation.from_matrix(site.xmat.reshape(3, 3)).as_rotvec(degrees=True).tolist()]
            width = OPEN_WIDTH_MM if sliders else 55 + 45 * np.sin(data.time * .5)
            frame = dict(dry_run=False, operator_state="웹 슬라이더" if sliders else "시뮬레이션 데모",
                         command_mode="joint-absolute", control_law="position", clutch="해당 없음",
                         measured=pose, gripper_width=width,
                         measured_joints=np.rad2deg(data.qpos).tolist(), target_joints=np.rad2deg(goal).tolist())
            dashboard.publish(frame, (data.qpos.tolist(), width, None))
            time.sleep(max(0., started + period - time.monotonic()))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Open the local UR5e dashboard with a hardware-free MuJoCo demo.")
    parser.add_argument("--port", type=int, default=8765, help="first local port to try (default: 8765)")
    parser.add_argument("--sliders", action="store_true", help="set simulated joint targets from the web panel")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        run_demo(args.port, sliders=args.sliders)
    except KeyboardInterrupt:
        pass
