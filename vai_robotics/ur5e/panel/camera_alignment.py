"""Window that shows how to move the front camera back to its place in a demonstration."""

import threading
import time

import numpy as np
from PyQt5.QtCore import QObject, QPoint, QRect, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPainter, QPixmap
from PyQt5.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from ..camera_alignment import USUAL_POSE, CameraEstimator, Correction
from ..camera_alignment_view import ROWS, STALE, STALE_S, Guide, Reading, describe, describe_cameras, describe_return, draw
from .window import _panel_application


_GREEN, _MUTED = "#4cc38a", "#8b949e"
_TONES = {"good": _GREEN, "adjust": "#e3b341", "error": "#ff8a80"}
_STYLE = """
* { font-family: "Noto Sans CJK KR"; }
QPushButton { font-size: 13pt; }
QWidget#alignment { background: #101215; }
QLabel { color: #e6e9ec; }
QPushButton { color: #e6e9ec; background: #23282e; border: 1px solid #323940; border-radius: 7px; padding: 10pt; }
QPushButton:disabled { color: #59626c; }
QPushButton:checked { background: #1f4d3a; border-color: #4cc38a; }
"""
class Tracker(QObject):
    """Estimate in one thread, since the renderer belongs to the thread that made it."""

    reading = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, demonstration, source, read_joints):
        super().__init__()
        self._demonstration, self._source, self._read_joints = demonstration, source, read_joints
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera alignment", daemon=True)

    def start(self):
        self._thread.start()

    def close(self):
        self._stop.set()
        self._thread.join(5)

    def _run(self):
        try:
            with CameraEstimator() as estimator:
                demo = self._demonstration
                reference = estimator.estimate(demo.image, demo.joints, USUAL_POSE)
                if reference is None:
                    raise RuntimeError("시연 영상에서 로봇을 찾지 못했습니다. --episode로 다른 시연을 골라 보세요.")
                guess = reference
                while not self._stop.is_set():
                    image = self._source.read()
                    if image is None:
                        self._stop.wait(.02)
                        continue
                    guess = self._measure(estimator, reference, guess, image) or reference
        except Exception as error:
            self.failed.emit(str(error))

    def _measure(self, estimator, reference, guess, image):
        reading = Reading(image)
        joints = pose = None
        try:
            joints = np.asarray(self._read_joints(), dtype=float)
        except (OSError, RuntimeError) as error:
            reading.error = f"로봇 관절값을 읽지 못했습니다. {error}"
        if joints is not None:
            reading.off_start_deg = float(np.degrees(np.abs(joints - self._demonstration.joints)).max())
            reading.outline = estimator.outline(reference, joints)[0]
            pose = estimator.estimate(image, joints, guess)
            if pose is not None:
                reading.correction = Correction.between(pose, reference)
        self.reading.emit(reading)
        return pose


class Picture(QWidget):
    """Scale the image only when the window is painted. Scaling each one held up the painting of a large window."""

    def __init__(self):
        super().__init__()
        self._image = None

    def show_image(self, pixels):
        height, width, _ = pixels.shape
        self._image = QImage(pixels.data, width, height, 3 * width, QImage.Format_RGB888).copy()
        self.update()

    def paintEvent(self, event):
        if self._image is None:
            return
        area = QRect(QPoint(), self._image.size().scaled(self.size(), Qt.KeepAspectRatio))
        area.moveCenter(self.rect().center())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawImage(area, self._image)


class AlignmentWindow(QWidget):
    def __init__(self, demonstration, source=None):
        """`source` leads to the recording window that can return the arm to its start pose."""
        super().__init__()
        self._source = source
        self.setObjectName("alignment")
        self.setStyleSheet(_STYLE)
        self.setWindowTitle("앞 카메라 맞추기")
        self._demonstration, self._reading = demonstration, None
        self._scale = self.logicalDpiX() / 96  # Text follows the screen's scale by itself, pixels do not.
        layout = QHBoxLayout(self)
        layout.setContentsMargins(*[self._px(20)] * 4)
        layout.setSpacing(self._px(24))
        self.picture = Picture()
        self.picture.setMinimumSize(640, 480)
        self.picture.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.picture, 1)
        panel = QWidget()
        panel.setFixedWidth(self._px(520))
        side = QVBoxLayout(panel)
        side.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel)
        self.state = self._label("재는 중", 26, bold=True)
        side.addWidget(self.state)
        self.note = self._label("", 13)
        self.note.setMinimumHeight(self._px(84))
        side.addWidget(self.note)
        grid = QGridLayout()
        grid.setVerticalSpacing(self._px(16))
        grid.setHorizontalSpacing(self._px(14))
        grid.setColumnStretch(1, 1)
        self.rows = []
        for index, row in enumerate(ROWS):
            name = self._label(row[-1], 13)
            name.setStyleSheet(f"color: {_MUTED};")
            action, amount = self._label("–", 17, bold=True), self._label("", 17, bold=True)
            amount.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            for column, label in enumerate((name, action, amount)):
                grid.addWidget(label, index, column)
            self.rows.append((action, amount))
        side.addLayout(grid)
        side.addSpacing(self._px(16))
        self.shift = self._label("", 13)
        side.addWidget(self.shift)
        self.brightness = self._label("", 13)
        side.addWidget(self.brightness)
        side.addStretch(1)
        self.reconnect = QPushButton("카메라 다시 연결")
        self.reconnect.clicked.connect(lambda: self._source.camera_requests.ask("reconnect"))
        self.reconnect.hide()
        side.addWidget(self.reconnect)
        side.addSpacing(self._px(12))
        self.home = QPushButton()
        self.home.clicked.connect(self._ask_return)
        side.addWidget(self.home)
        self.home_note = self._label("", 11)
        self.home_note.setStyleSheet(f"color: {_MUTED};")
        side.addWidget(self.home_note)
        self._show_return()
        side.addSpacing(self._px(12))
        self.compare = QPushButton("시연 영상 겹쳐 보기")
        self.compare.setCheckable(True)
        self.compare.toggled.connect(self._draw)
        side.addWidget(self.compare)
        page = QHBoxLayout()
        self.code, self.address = QLabel(), self._label("", 13)
        page.addWidget(self.code)
        page.addWidget(self.address, 1)
        side.addLayout(page)
        reference = self._label(f"기준 시연: {demonstration.name}\n방향은 모두 카메라 뒤에서 볼 때입니다.", 11)
        reference.setStyleSheet(f"color: {_MUTED};")
        side.addWidget(reference)
        self._update = QTimer(self, interval=30, singleShot=True)
        self._update.timeout.connect(self._show_newest)
        self._timer = QTimer(self, interval=200)
        self._timer.timeout.connect(self._check)
        self._timer.start()

    def _px(self, size):
        return round(size * self._scale)

    @staticmethod
    def _label(text, size, *, bold=False):
        label = QLabel(text)
        label.setWordWrap(True)
        font = label.font()
        font.setPointSize(size)
        font.setBold(bold)
        label.setFont(font)
        return label

    def _say(self, state, note, color):
        self.state.setText(state)
        self.state.setStyleSheet(f"color: {color};")
        self.note.setText(note)

    @property
    def _return_requests(self):
        return self._source.return_requests if self._source is not None else None

    def _show_return(self):
        requests = self._return_requests
        caption, self._return_action, note = describe_return(requests.state() if requests is not None else None)
        self.home.setText(caption)
        self.home.setEnabled(self._return_action is not None)
        self.home_note.setText(note)

    def _ask_return(self):
        requests = self._return_requests
        if requests is not None and self._return_action is not None:
            requests.ask(self._return_action)

    def show_error(self, message):
        self._show(Guide("잴 수 없음", message, "error"))

    def _show(self, guide):
        self.state.setText(guide.state)
        self.state.setStyleSheet(f"color: {_TONES[guide.tone]};")
        self.note.setText(guide.note)
        for index, (action, amount) in enumerate(self.rows):
            _, text, value, done = guide.rows[index] if guide.rows else (None, "–", "", None)
            action.setText(text)
            amount.setText(value)
            for label in (action, amount):
                label.setStyleSheet(f"color: {_MUTED if done is None else _GREEN if done else '#e6e9ec'};")
        self.shift.setText(guide.shift)
        self.brightness.setText(guide.brightness)

    def show_page(self, url):
        """Show the address of the page for a phone, as text and as a QR code."""
        import cv2

        code = cv2.copyMakeBorder(cv2.QRCodeEncoder_create().encode(url), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
        height, width = code.shape
        picture = QPixmap.fromImage(QImage(code.copy().data, width, height, width, QImage.Format_Grayscale8))
        self.code.setPixmap(picture.scaled(self._px(170), self._px(170), Qt.KeepAspectRatio))
        self.address.setText(f"휴대폰으로 보기\n{url}\n로봇과 같은 공유기의 Wi-Fi에 연결하세요.")

    def _check(self):
        self._show_return()
        cameras = self._source.camera_requests if self._source is not None else None
        problem, can_reconnect = describe_cameras(cameras.state() if cameras is not None else None)
        self.reconnect.setVisible(problem is not None)
        self.reconnect.setEnabled(can_reconnect)
        if problem is not None:
            self.show_error(f"{problem} 자동으로 다시 연결합니다.")
        elif self._reading is not None and time.monotonic() - self._reading.at > STALE_S:
            self.show_error(STALE)

    def show_reading(self, reading):
        """Show it the next time the window is free, skipping older ones."""
        self._reading = reading
        self._update.start()

    def _show_newest(self):
        self._show(describe(self._reading, self._demonstration))
        self._draw()

    def _draw(self, *_):
        if self._reading is None:
            return
        self.picture.show_image(draw(self._reading, self._demonstration, compare=self.compare.isChecked()))


def run(demonstration, source, robot_ip, *, page=None):
    """Show the window until it is closed. `page` is a started AlignmentPage for a phone."""
    from rtde_receive import RTDEReceiveInterface

    import cv2  # noqa: F401 — Before the application, which undoes the Qt paths that this import sets.

    app = _panel_application()
    robot = RTDEReceiveInterface(robot_ip, 10.)

    def read_joints():
        if not robot.isConnected() and not robot.reconnect():
            raise RuntimeError("연결이 끊겼습니다.")
        return robot.getActualQ()

    window = AlignmentWindow(demonstration, source)
    tracker = Tracker(demonstration, source, read_joints)
    tracker.reading.connect(window.show_reading)
    tracker.failed.connect(window.show_error)
    if page is not None:
        tracker.reading.connect(page.show_reading, Qt.DirectConnection)
        tracker.failed.connect(page.show_error, Qt.DirectConnection)
        window.show_page(page.url)
    window.resize(app.primaryScreen().availableGeometry().size() * .85)
    window.show()
    tracker.start()
    try:
        return app.exec_()
    finally:
        tracker.close()
        robot.disconnect()
