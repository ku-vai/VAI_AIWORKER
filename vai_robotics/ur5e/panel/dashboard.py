"""One window to record demonstrations: camera images, the robot, and the recording controls.

It speaks the same protocol as the settings panel, whose controls are on a second page.
"""

from pathlib import Path

from PyQt5.QtCore import QCoreApplication, QSize, Qt, QTimer
from PyQt5.QtGui import QFontDatabase
from PyQt5.QtWidgets import (
    QApplication, QFrame, QGridLayout, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QPushButton,
    QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from ..controllers import HZ
from ..camera_alignment_view import describe_cameras
from ..shared_image import DEFAULT_VIEW, SharedImage
from ..window_requests import WindowRequests
from .image_tiles import ImageStage, ImageTile, SceneTile
from .recording import EpisodeControls
from .tcp_speed import TCPSpeedComparison
from .widgets import add_section, make_label, set_status_text
from .window import PanelWindow, _panel_application


_PAGE_WIDTH = 370
_FONT = "Noto Sans CJK KR"
_STATES = {
    "idle": "녹화 대기", "preparing": "준비 중", "recording": "녹화 중", "saving": "저장 중",
    "discarding": "버리는 중", "error": "녹화 오류",
}
_MESSAGES = {
    "Opening dataset": "", "Waiting for the first frame": "첫 프레임을 기다립니다.", "Finalizing episode": "",
    "Discarding episode": "", "Episode discarded": "버렸습니다.",
    "Episode duration reached": "최대 길이가 되어 저장합니다.",
    "Discarding unfinished episode": "끝나지 않은 시연을 버립니다.",
    "Recording aborted: writer could not keep up": "저장 속도가 부족해 녹화를 중단했습니다.",
    "Switch to SIM RUN or REAL RUN to record a demonstration.": "녹화하려면 위에서 REAL RUN을 켜세요.",
}


def _set_tone(widget, tone):
    if widget.property("tone") != tone:
        widget.setProperty("tone", tone)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class EpisodeCard(EpisodeControls):
    """The recording controls with the ones used for every episode in reach."""

    def __init__(self, layout, settings, *, shortcuts):
        super().__init__(settings)  # The start pose and the dataset path stay there.
        self.card = layout.parentWidget()
        top = QHBoxLayout()
        self.dot = QFrame()
        self.dot.setObjectName("recordDot")
        self.dot.setFixedSize(10, 10)
        top.addWidget(self.dot, 0, Qt.AlignVCenter)
        self.state = make_label(_STATES["idle"], emphasis=2)
        top.addWidget(self.state, 1)
        self.saved = make_label("", role="muted")
        top.addWidget(self.saved)
        layout.addLayout(top)
        self.clock = make_label("0:00.0")
        self.clock.setObjectName("clock")
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        font.setPointSizeF(self.clock.font().pointSizeF() * 2.6)
        self.clock.setFont(font)
        layout.addWidget(self.clock, 0, Qt.AlignHCenter)

        captions = {"start": ("녹화 시작", "X"), "save": ("저장", "X"), "discard": ("버리기", "Y"),
                    "home": ("시작 자세로 이동", "A"), "cancel_home": ("이동 중지", None)}
        for name, (caption, key) in captions.items():
            button = self.buttons[name]
            button.setObjectName(name)
            button.setText(f"{caption}   {key}" if shortcuts and key else caption)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout.addWidget(self.buttons["start"])
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.buttons["save"], 1)
        row.addWidget(self.buttons["discard"], 1)
        layout.addLayout(row)
        self.note = make_label("", wrap=True)
        self.note.setObjectName("note")
        layout.addWidget(self.note)

    def refresh(self, recording, *, acknowledged=False):
        super().refresh(recording, acknowledged=acknowledged)
        state = recording["state"]
        self.state.setText(_STATES.get(state, state))
        _set_tone(self.dot, state)
        tenths = recording["frames"] * 10 // HZ if state in ("recording", "saving") else 0
        self.clock.setText(f"{tenths // 600}:{tenths // 10 % 60:02d}.{tenths % 10}")
        _set_tone(self.clock, state)
        self.saved.setText(f"저장 {recording['episodes']}개" if recording.get("episodes_known", True) else "")
        message = recording.get("message", "")
        if message.startswith("Saved episode "):
            message = f"{int(message.split()[-1]) + 1}번째 시연을 저장했습니다."
        message = _MESSAGES.get(message, message)
        set_status_text(self.note, message)
        self.note.setVisible(bool(message))
        _set_tone(self.note, "error" if state == "error" else "")
        set_status_text(self.home_status, recording.get("return_message", "").replace("Initial pose", "시작 자세"))
        self.home_status.setVisible(bool(self.home_status.text()))


class TaskPage(QWidget):
    """Choose a task that was recorded before, or type a new one. Every task has its own dataset."""

    def __init__(self, close):
        super().__init__()
        self._close = close
        self._request = None
        self._waiting = None
        self._shown = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        back = QPushButton("←  녹화로 돌아가기")
        back.clicked.connect(close)
        layout.addWidget(back)

        new = add_section(layout)
        new.addWidget(make_label("새 태스크", emphasis=1))
        self.text = QLineEdit()
        self.text.setMaxLength(200)
        self.text.setPlaceholderText("Put the green pepper in the steel pot.")
        self.text.returnPressed.connect(self._add)
        new.addWidget(self.text)
        self.add = QPushButton("이 태스크로 녹화")
        self.add.setObjectName("apply")
        self.add.setEnabled(False)
        self.add.clicked.connect(self._add)
        self.text.textChanged.connect(lambda text: self.add.setEnabled(bool(text.strip())))
        new.addWidget(self.add)
        new.addWidget(make_label("영어 지시문으로 씁니다. 정책을 실행할 때도 같은 문장을 쓰세요.", role="muted", wrap=True))
        self.error = make_label("", wrap=True)
        self.error.setObjectName("note")
        _set_tone(self.error, "error")
        self.error.hide()
        layout.addWidget(self.error)

        saved = add_section(layout)
        layout.setStretchFactor(saved.parentWidget(), 1)
        saved.addWidget(make_label("태스크 목록", emphasis=1))
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.itemClicked.connect(lambda item: self._choose(item.data(Qt.UserRole)))
        saved.addWidget(self.list, 1)

    def _add(self):
        if self.text.text().strip():
            self._choose(self.text.text())

    def _choose(self, task):
        self._request = self._waiting = " ".join(task.split())

    def take_request(self):
        request, self._request = self._request, None
        return request

    def refresh(self, tasks, current, error):
        shown = tasks, current
        if shown != self._shown:
            self._shown = shown
            self.list.clear()
            for entry in tasks:
                item = QListWidgetItem(self.list)
                item.setData(Qt.UserRole, entry["task"])
                # A list cuts off its own wrapped text, so a label shows it.
                label = make_label(f"{entry['task']}\n시연 {entry['episodes']}개", wrap=True)
                label.setAttribute(Qt.WA_TransparentForMouseEvents)
                label.setMargin(8)
                item.setSizeHint(QSize(0, label.heightForWidth(_PAGE_WIDTH - 50)))
                self.list.setItemWidget(item, label)
                item.setSelected(entry["task"] == current)
        if self._waiting is not None and self._request is None and self._waiting == current:
            self._waiting = None
            self.text.clear()
            self._close()
        set_status_text(self.error, error)
        self.error.setVisible(bool(error))


class RecordingDashboard(PanelWindow):
    def __init__(self, *, images, device_name, **settings):
        if QApplication.instance() is None:
            QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
        app = _panel_application()
        if _FONT in QFontDatabase().families():
            font = app.font()
            font.setFamily(_FONT)  # The default font has no Korean, so that two fonts would be mixed.
            app.setFont(font)
        sources = {name: SharedImage(path, shape) for name, (path, shape) in images.items()}
        self._make_tiles = lambda: {
            "front": ImageTile("전면", sources["front"]), "wrist": ImageTile("손목", sources["wrist"]),
            "scene": SceneTile("로봇", sources["scene"], DEFAULT_VIEW)}
        self._camera_requests = WindowRequests.for_cameras(sources["front"].path.parent)
        super().__init__(device_name=device_name, **settings)

    def _build_window(self, device_name, open_width_mm, robot_ip):
        self.window.setObjectName("dashboard")
        self.window.setAttribute(Qt.WA_QuitOnClose, False)
        self.window.setWindowTitle("UR5e 시연 녹화")
        outer = QVBoxLayout(self.window)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self._build_header(outer)
        self._arrange_header()
        content = QHBoxLayout()
        content.setContentsMargins(16, 14, 16, 14)
        content.setSpacing(16)
        outer.addLayout(content, 1)
        stage = QVBoxLayout()
        stage.setSpacing(12)
        self.tiles = self._make_tiles()
        self.stage = ImageStage(self.tiles.values())
        stage.addWidget(self.stage, 1)
        self._build_readings(stage, robot_ip)
        content.addLayout(stage, 1)

        self.pages = QStackedWidget()
        self.pages.setFixedWidth(_PAGE_WIDTH)
        content.addWidget(self.pages)
        settings = self._build_settings(device_name, open_width_mm)
        self.pages.addWidget(self._build_recording(settings, device_name))
        self.pages.addWidget(self.scroll)
        self.task_page = TaskPage(lambda: self.pages.setCurrentIndex(0))
        self.pages.addWidget(self.task_page)
        self.window.setStyleSheet(Path(__file__).with_name("dashboard.qss").read_text(encoding="utf-8"))

    def _arrange_header(self):
        """Put the state and the run mode on one line."""
        header = self.window.layout().itemAt(0).widget().layout()
        header.setContentsMargins(20, 10, 16, 10)
        title, modes = header.itemAt(0).layout(), header.itemAt(1).layout()
        header.removeItem(modes)
        modes.setParent(None)
        title.addLayout(modes)
        title.setSpacing(10)
        modes.setSpacing(0)
        self.state_dot.setFixedSize(10, 10)
        font = self.state_label.font()
        font.setPointSizeF(font.pointSizeF() * .85)
        self.state_label.setFont(font)
        self.dry_button.setText("DRY RUN")
        self.dry_button.setToolTip("로봇을 움직이지 않고 화면에서만 봅니다.")
        self.run_button.setText("REAL RUN")
        self.run_button.setToolTip("실제 로봇이 손동작을 따라 움직입니다.")

    def _build_readings(self, layout, robot_ip):
        strip = QFrame()
        strip.setObjectName("readings")
        grid = QGridLayout(strip)
        grid.setContentsMargins(16, 10, 16, 10)
        grid.setHorizontalSpacing(28)
        grid.setVerticalSpacing(2)
        self.clutch_reading, self.gripper_reading = make_label("—"), make_label("—", wrap=True)
        self.tcp_reading, robot = make_label("—"), make_label(robot_ip or "—")
        fields = (("Clutch", self.clutch_reading, 2), ("그리퍼", self.gripper_reading, 5),
                  ("TCP  X · Y · Z (mm)", self.tcp_reading, 3), ("로봇", robot, 2))
        for column, (name, value, stretch) in enumerate(fields):
            grid.addWidget(make_label(name, role="muted"), 0, column)
            grid.addWidget(value, 1, column, Qt.AlignTop)
            grid.setColumnStretch(column, stretch)
        layout.addWidget(strip)

    def _build_recording(self, settings, device_name):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.message_label = make_label("", wrap=True)
        self.message_label.setObjectName("message")
        self.message_label.hide()
        layout.addWidget(self.message_label)

        cameras = add_section(layout)
        self.camera_card = cameras.parentWidget()
        cameras.addWidget(make_label("카메라 연결 끊김", emphasis=1))
        self.camera_problem = make_label("", wrap=True)
        cameras.addWidget(self.camera_problem)
        cameras.addWidget(make_label("자동으로 계속 다시 연결합니다. 창을 닫지 않아도 됩니다.", role="muted", wrap=True))
        self.reconnect_button = QPushButton("카메라 다시 연결")
        self.reconnect_button.clicked.connect(lambda: self._camera_requests.ask("reconnect"))
        cameras.addWidget(self.reconnect_button)
        self._show_cameras()
        self._camera_timer = QTimer(page, interval=250)
        self._camera_timer.timeout.connect(self._show_cameras)
        self._camera_timer.start()

        task = add_section(layout)
        task.addWidget(make_label("태스크", role="muted"))
        self.task_label = make_label("", wrap=True, emphasis=1)
        task.addWidget(self.task_label)
        self.task_button = QPushButton("태스크 바꾸기")
        self.task_button.clicked.connect(lambda: self.pages.setCurrentIndex(2))
        task.addWidget(self.task_button)

        self.recording = EpisodeCard(add_section(layout), settings, shortcuts=device_name.startswith("Quest"))
        pose = add_section(layout)
        pose.addWidget(make_label("시작 자세", emphasis=1))
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.recording.buttons["home"], 3)
        buttons.addWidget(self.recording.buttons["cancel_home"], 2)
        pose.addLayout(buttons)
        pose.addWidget(self.recording.home_status)
        layout.addStretch()

        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        open_settings = QPushButton("설정")
        open_settings.clicked.connect(lambda: self.pages.setCurrentIndex(1))
        bottom.addWidget(open_settings, 1)
        leave = QPushButton("세션 종료")
        leave.clicked.connect(self.close)
        bottom.addWidget(leave, 1)
        layout.addLayout(bottom)
        return page

    def _show_cameras(self):
        problem, can_reconnect = describe_cameras(self._camera_requests.state())
        self.camera_card.setVisible(problem is not None)
        if problem is not None:
            set_status_text(self.camera_problem, problem)
        self.reconnect_button.setEnabled(can_reconnect)

    def _build_settings(self, device_name, open_width_mm):
        """Build the page with the controls of the settings panel. Return the layout for the recording settings."""
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.body.setObjectName("body")
        layout = QVBoxLayout(self.body)
        layout.setContentsMargins(0, 0, 10, 0)
        layout.setSpacing(12)
        back = QPushButton("←  녹화로 돌아가기")
        back.clicked.connect(lambda: self.pages.setCurrentIndex(0))
        layout.addWidget(back)
        layout.addWidget(make_label("파인튜닝용 시연을 모으는 중에는 바꾸지 마세요. 조건이 달라지면 정책이 배우기 어렵습니다.",
                                    role="muted", wrap=True))
        self._build_inputs(add_section(layout), device_name, open_width_mm)
        self.speed_comparison = None if self._simulation else TCPSpeedComparison(add_section(layout))
        recording = add_section(layout)
        self._build_targets(add_section(layout))
        layout.addStretch()
        self.scroll.setWidget(self.body)
        return recording

    def _state_presentation(self):
        title, tone = super()._state_presentation()
        return title.replace("Initial pose 복귀 중", "시작 자세로 이동 중"), tone

    def _open_window(self):
        self.window.ensurePolished()
        area = self.window.screen().availableGeometry()
        width = min(1500, int(.94 * area.width()))
        self.window.resize(width, self.window.height())
        self.window.layout().activate()
        around = self.window.height() - self.stage.height()
        height = around + self.stage.height_for(self.stage.width())
        self.window.resize(width, max(self.window.minimumSizeHint().height(), min(int(.9 * area.height()), height)))
        self.window.move(area.center() - self.window.rect().center())
        self.window.show()

    def _fit_window(self, *, initial=False, shrink=False):
        """The window has a fixed arrangement. Only the settings page scrolls."""

    def _set_message(self, message, *, reveal=False):
        set_status_text(self.message_label, message)
        self.message_label.setVisible(bool(message))
        if message and reveal:
            self.pages.setCurrentIndex(0)

    def _update_recording(self, recording, *, acknowledged=False):
        super()._update_recording(recording, acknowledged=acknowledged)
        set_status_text(self.task_label, recording["task"] or "태스크를 고르세요.")
        busy = recording["state"] not in ("idle", "error")
        self.task_button.setEnabled(not busy)
        self.task_button.setText("태스크 바꾸기" if recording["task"] else "태스크 고르기")
        if busy and self.pages.currentIndex() == 2:
            self.pages.setCurrentIndex(0)  # The Quest can start an episode while the list is open.
        self.task_page.refresh(recording.get("tasks", []), recording["task"], recording.get("task_error", ""))
        for name in ("front", "wrist"):
            self.tiles[name].set_recording(recording["state"] == "recording")

    def take_operator_events(self):
        events = super().take_operator_events()
        task = self.task_page.take_request()
        if task is not None:
            events["task"] = task
        return events

    def refresh(self, *, clutch, measured, gripper="", **state):
        super().refresh(clutch=clutch, measured=measured, gripper=gripper, **state)
        set_status_text(self.clutch_reading, clutch)
        parts = [part for part in gripper.split(" · ") if not part.startswith("Preview Width")]
        set_status_text(self.gripper_reading, " · ".join(parts).replace("Grip Force (set)", "파지력"))
        self.tcp_reading.setText("—" if measured is None else "  ".join(f"{value:.1f}" for value in measured[0]))
