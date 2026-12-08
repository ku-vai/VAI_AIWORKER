"""Select and validate a Quest operator profile in the desktop process."""

from pathlib import Path

from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QPushButton
from VR_teleoperation.package.intent_profile_selector import profile_options

from ..quest_calibration import PROJECT_DIR, read_profile
from .widgets import make_label, set_status_text


class QuestProfilePicker:
    def __init__(self, layout, profile, *, simulation):
        self.real = not simulation
        self.applied = profile or read_profile(None, real=self.real)
        self.pending = None
        self.request = None
        self.available = False
        layout.addWidget(make_label("작업자 보정"))
        row = QHBoxLayout()
        self.combo = QComboBox()
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        row.addWidget(self.combo, 1)
        self.reload = QPushButton("새로고침")
        row.addWidget(self.reload)
        layout.addLayout(row)
        self.status = make_label("", role="muted", wrap=True)
        layout.addWidget(self.status)
        self.reload.clicked.connect(self.populate)
        self.combo.activated[int].connect(self.select)
        self.populate()
        self.set_available(False)

    def populate(self):
        self.combo.clear()
        self.combo.addItem("보정 미적용", None)
        for label, path in profile_options(PROJECT_DIR):
            self.combo.addItem(label, path)
        path = self.applied["path"]
        if path and self.combo.findData(path) < 0:
            self.combo.addItem(Path(path).name, path)
        self.show_applied()

    def show_applied(self, message=""):
        path = self.applied["path"]
        self.combo.setCurrentIndex(self.combo.findData(path))
        self.combo.setToolTip(path or "보정 미적용")
        label = f"{Path(path).name} · ID {self.applied['profile_id']}" if path else "보정 미적용"
        set_status_text(self.status, f"적용 중 · {label}" + (f"\n{message}" if message else ""))

    def select(self, index):
        if not self.available or self.pending is not None:
            self.show_applied()
            return
        try:
            self.pending = read_profile(self.combo.itemData(index), real=self.real)
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.show_applied(f"변경 실패 · {error}")
            return
        self.request = self.pending
        self.set_available(self.available)
        set_status_text(self.status, "보정 적용 대기")

    def take_request(self):
        request, self.request = self.request, None
        return request

    def finish(self, message):
        if self.pending is not None and not message:
            self.applied = self.pending
        self.pending = None
        self.show_applied(message)
        self.set_available(self.available)

    def set_available(self, available):
        self.available = available
        enabled = available and self.pending is None
        self.combo.setEnabled(enabled)
        self.reload.setEnabled(enabled)
