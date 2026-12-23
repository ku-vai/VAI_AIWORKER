"""Recording controls for one demonstration episode at a time."""

from PyQt5.QtWidgets import QHBoxLayout, QPushButton

from .widgets import make_label, set_status_text


class EpisodeControls:
    def __init__(self, layout):
        self.section = layout.parentWidget()
        self.section.hide()
        self._event = None
        self._pending = False

        heading = QHBoxLayout()
        heading.addWidget(make_label("Recording", emphasis=2))
        self.status = make_label("", role="muted", wrap=True)
        heading.addWidget(self.status, 1)
        layout.addLayout(heading)

        self.buttons = {}
        rows = (
            (("start", "Record"), ("save", "Save Episode"), ("discard", "Discard")),
            (("home", "Initial pose"), ("cancel_home", "Cancel return")),
            (("capture_home", "Capture pose"), ("session_home", "Use session pose")),
        )
        for commands in rows:
            row = QHBoxLayout()
            for command, caption in commands:
                button = QPushButton(caption)
                button.clicked.connect(lambda checked, value=command: self._request(value))
                self.buttons[command] = button
                row.addWidget(button)
            layout.addLayout(row)
        self.pose_target = make_label("", role="muted", wrap=True)
        layout.addWidget(self.pose_target)
        self.home_status = make_label("", wrap=True)
        layout.addWidget(self.home_status)

        self.destination = make_label("", role="muted", wrap=True)
        layout.addWidget(self.destination)
        self.message = make_label("", wrap=True)
        layout.addWidget(self.message)

    def _request(self, command):
        # Wait for the control loop to acknowledge this click, including refusals.
        self._event = command
        self._pending = True
        for button in self.buttons.values():
            button.setEnabled(False)

    def take_request(self):
        event, self._event = self._event, None
        return event

    def refresh(self, recording, *, acknowledged=False):
        if acknowledged:
            self._pending = False
        self.section.show()
        state = recording["state"]
        frames = recording["frames"]
        status = f"{state.title()} · {frames} frames"
        if recording.get("episodes_known", True):
            status += f" · {recording['episodes']} saved"
        self.status.setText(status)
        set_status_text(self.destination, f"Dataset   {recording['root']}\nTask   {recording['task']}")
        message = recording.get("message", "")
        set_status_text(self.message, message)
        self.message.setVisible(bool(message))

        can_start = state in ("idle", "error") and recording.get("can_start", True)
        self.buttons["start"].setEnabled(can_start and not self._pending)
        self.buttons["save"].setEnabled(state == "recording" and frames > 0 and not self._pending)
        self.buttons["discard"].setEnabled(state in ("preparing", "recording") and not self._pending)
        busy = recording.get("return_phase", "idle") != "idle"
        self.buttons["home"].setEnabled(not self._pending and not busy and recording.get("can_home", False))
        self.buttons["cancel_home"].setEnabled(busy and not self._pending)
        can_select = not busy and not self._pending and recording.get("can_select_pose", False)
        self.buttons["capture_home"].setEnabled(can_select)
        self.buttons["session_home"].setEnabled(can_select and recording.get("pose_source") != "session")
        source = {"session": "세션 시작", "captured": "캡처한 고정 자세", "configured": "직접 지정한 고정 자세"}
        angles = recording.get("return_joints_deg")
        target = ""
        if angles is not None:
            values = ", ".join(f"{v:.1f}" for v in angles)
            target = f"{source[recording['pose_source']]} · J1–J6 (°)\n{values}"
        set_status_text(self.pose_target, target)
        self.pose_target.setVisible(bool(target))
        set_status_text(self.home_status, recording.get("return_message", ""))
        self.home_status.setVisible(bool(self.home_status.text()))
