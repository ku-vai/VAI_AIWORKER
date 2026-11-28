"""Report gesture transitions using observations from the tick that ended the gesture."""

from .controllers import CLUTCH_RELEASED, INPUT_UNAVAILABLE


class GestureHistory:
    def __init__(self, event_sink=None):
        self.event_sink = event_sink
        self.last_hold = ""
        self.source = None
        self._phase = None
        self._active_context = None
        self._operator_state = None
        self.begin_tick()

    def begin_tick(self):
        self._reasons = []
        self._input_reason = None
        self._input_polled = False

    def observed_input(self, device):
        self._input_polled = True
        reason = getattr(device, "arm_input_reason", None)
        if isinstance(reason, str):
            self._input_reason = reason

    def note(self, reason):
        if reason and reason not in self._reasons:
            self._reasons.append(reason)

    def emit(self, line):
        if self.event_sink is not None:
            self.event_sink(line)
        print(line, flush=True)

    def _button_snapshot(self, device):
        button = getattr(device, "button", None)
        if not isinstance(button, int):
            return ""
        pressed = device.clutch_pressed
        level = {True: "pressed", False: "released", None: "unknown"}.get(pressed, "unknown")
        suffix = "" if self._input_polled else " (device not polled this tick)"
        return f" · last HID button {button}={level}{suffix}"

    def fault(self, error, context, device):
        self.note(str(error))
        if self._active_context is None:
            self.emit(f"Control fault · {context} · {error}{self._button_snapshot(device)}")

    def report(self, arm, context, device, source, operator_state):
        new_release_prompt = operator_state == "release-clutch" and self._operator_state != operator_state
        self._operator_state = operator_state
        if arm.active:
            phase = f"{source} active"
            if phase != self._phase:
                self.emit(f"{phase} · {context}")
            self.source = source
            self._phase = phase
            self._active_context = context
            return
        if self._active_context is None:
            if new_release_prompt:
                reason = " · ".join(self._reasons) or self._input_reason or "Waiting for a fresh Clutch release"
                self.emit(f"Clutch release required · {context} · {reason}{self._button_snapshot(device)}")
            return

        reason = " · ".join(self._reasons) or arm.stop_reason
        # An adapter can reject a sample while the physical button is still down.
        # Its observation only explains the stop if the planner stopped on input.
        if self._input_reason and reason in (CLUTCH_RELEASED, INPUT_UNAVAILABLE):
            reason = self._input_reason
        self.last_hold = reason or "Gesture became inactive (cause unavailable)"
        details = self._button_snapshot(device)
        if new_release_prompt:
            details += " · panel=release-clutch"
        if self._input_reason and self._input_reason != self.last_hold:
            details += f" · input observation: {self._input_reason}"
        modes = self._active_context
        if modes != context:
            modes += f" → {context}"
        self.emit(f"Holding · {modes} · {self.last_hold}{details}")
        self.source = None
        self._phase = None
        self._active_context = None
