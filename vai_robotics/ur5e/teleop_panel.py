"""Pipe protocol between the UR5e control loop and the separate Qt process."""

import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
import time

# A clicked target is an input event, just like a sample from the operator device.
TARGET_TIMEOUT = 0.15
PANEL_ACK_TIMEOUT = 1.5  # s, the operator display also expires its feedback after this interval
_CONFIG_REQUESTS = ("command_mode", "control_law", "impedance_gains")


def _incoming(stream):
    """Keep blocking pipe reads off the control and Qt event loops."""
    messages = Queue()
    reader_fd = os.dup(stream.fileno())

    def read():
        try:
            # A daemon reader must not hold Python's sys.stdin lock at exit.
            with os.fdopen(reader_fd, "rb") as reader:
                for line in reader:
                    messages.put(json.loads(line))
        finally:
            messages.put(None)  # EOF, including an unexpected peer exit

    Thread(target=read, daemon=True).start()
    return messages


def _drain(messages):
    while True:
        try:
            yield messages.get_nowait()
        except Empty:
            return


def _send(stream, message):
    stream.write(json.dumps(message, ensure_ascii=False) + "\n")
    stream.flush()


def _display_pose(pose):
    if pose is None:
        return None
    xyz, rotation = pose
    return (xyz * 1000).tolist(), rotation.as_rotvec(degrees=True).tolist()


def _finite_number(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _start_window_process(**settings):
    return subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), json.dumps(settings)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        # The controller handles terminal Ctrl+C. Qt exits on pipe EOF after cleanup.
        start_new_session=(os.name == "posix"),
    )


class TeleopPanel:
    """Qt owns the Cocoa event loop in a separate process from the MuJoCo viewer."""

    _targets_valid_since = -math.inf
    _tcp_hold_seen_at = None
    _tcp_hold_valid_since = -math.inf
    _tcp_hold_active = False
    tcp_hold_stop_reason = None
    _display_sent_at = None
    display_timed_out = False

    def __init__(self, *, simulation, device_name, dry_run, robot_ip=None, open_width_mm=None,
                 command_mode="eef-delta", control_law="position", joint_rings=False, quest_reverse_xy=None,
                 quest_profile=None, images=None):
        """Open the settings panel, or the recording dashboard if there are images by name to show."""
        from .rg2 import DEFAULT_OPEN_WIDTH_MM, normalize_open_width_mm

        if open_width_mm is None:
            open_width_mm = DEFAULT_OPEN_WIDTH_MM
        self.open_width_mm = normalize_open_width_mm(open_width_mm)
        self.quest_reverse_xy = quest_reverse_xy
        self._process = _start_window_process(
            simulation=simulation,
            device_name=device_name,
            dry_run=dry_run,
            robot_ip=robot_ip,
            open_width_mm=self.open_width_mm,
            command_mode=command_mode,
            control_law=control_law,
            joint_rings=joint_rings,
            quest_reverse_xy=quest_reverse_xy,
            quest_profile=quest_profile,
            **({} if images is None else
               {"images": {name: (str(image.path), image.shape) for name, image in images.items()}}),
        )
        self._messages = _incoming(self._process.stdout)
        self._open = True
        self._simulation = simulation
        self._dry_run = dry_run
        self._command_mode = command_mode
        self._control_law = control_law
        self._requests = {}
        self._record_request = None
        self._task = None
        self._target_event = None
        self._tcp_hold_event = None
        self.scale = 1.0
        self._can_send = True
        self._next_update = 0.0
        self._wait_until_ready()

    def _wait_until_ready(self):
        try:
            hello = self._messages.get(timeout=10)
            if not isinstance(hello, dict) or hello.get("ready") is not True:
                raise RuntimeError("UR5e 조작 패널을 열 수 없습니다.")
            self.rg2_mount = tuple(hello["rg2_mount"])
        except Empty:
            self.close()
            raise RuntimeError("UR5e 조작 패널이 시작 시간 안에 응답하지 않았습니다.") from None
        except BaseException:
            self.close()
            raise

    @property
    def is_open(self):
        return self._open and self._process.poll() is None

    def poll(self):
        """Drain pending UI events once per control tick, coalescing edits by kind."""
        run_mode = None
        self._requests = {}
        self._target_event = None
        self._tcp_hold_event = None
        self.tcp_hold_stop_reason = None
        now = time.monotonic()
        display_age = 0.0 if self._display_sent_at is None else now - self._display_sent_at
        for event in _drain(self._messages):
            if event is None:
                self._open = False
                break
            if "mode" in event:
                run_mode = event["mode"]
            for name in _CONFIG_REQUESTS:
                if name in event:
                    self._requests[name] = event[name]
            if isinstance(event.get("quest_profile"), dict):
                self._requests["quest_profile"] = event["quest_profile"]
            if "target" in event:
                self._target_event = event["target"]
            if "tcp_hold" in event:
                self._receive_tcp_hold(event["tcp_hold"])
            if event.get("record") in ("start", "save", "discard", "home", "cancel_home", "capture_home", "session_home"):
                # The panel permits one recording request until an explicit result arrives.
                self._record_request = event["record"]
            if isinstance(event.get("task"), str):
                self._task = event["task"]
            scale = event.get("scale")
            if _finite_number(scale) and scale >= 0.1:
                from .teleop_types import MAX_INPUT_SCALE

                self.scale = min(scale, MAX_INPUT_SCALE)
            if type(event.get("quest_reverse_xy")) is bool and self.quest_reverse_xy is not None:
                self.quest_reverse_xy = event["quest_reverse_xy"]
            if "open_width_mm" in event:
                self.open_width_mm = event["open_width_mm"]
            if "rg2_mount" in event:
                self.rg2_mount = tuple(event["rg2_mount"])
            if event.get("ack") is True:
                self._display_sent_at = None
                self._can_send = True
        self.display_timed_out = display_age >= PANEL_ACK_TIMEOUT
        if self.display_timed_out:
            self._tcp_hold_valid_since = now
            if self._tcp_hold_active or self._tcp_hold_event is not None:
                self._tcp_hold_event = {"enabled": False}
                timeout = (f"Panel feedback acknowledgement timed out after {display_age:.2f} s "
                           f"(limit {PANEL_ACK_TIMEOUT:g} s)")
                if self.tcp_hold_stop_reason:
                    timeout += f" · {self.tcp_hold_stop_reason}"
                self.tcp_hold_stop_reason = timeout
        if not self._open:
            self._requests.clear()
            if self._record_request != "save":
                self._record_request = None
        # A target captured before a switch must never drive the new configuration.
        pending_configuration = any(value is not None for value in self._requests.values())
        if not self._open or run_mode is not None or pending_configuration:
            self._target_event = None
            # A hold ON from the old configuration must not arm its replacement.
            if self._tcp_hold_event is not None and self._tcp_hold_event["enabled"]:
                self._tcp_hold_event = None
        elif self._tcp_hold_event is not None:
            self._target_event = None
        return run_mode

    def _receive_tcp_hold(self, event):
        if not isinstance(event, dict) or type(event.get("enabled")) is not bool:
            return
        stamp = event.get("time")
        if _finite_number(stamp):
            self._tcp_hold_seen_at = stamp
        # Release wins even if several clicks arrive in one control tick.
        if self._tcp_hold_event is None or not event["enabled"]:
            self._tcp_hold_event = event
        if not event["enabled"]:
            self.tcp_hold_stop_reason = "Hold TCP without Clutch switched OFF in panel"

    def take_tcp_hold(self):
        event, self._tcp_hold_event = self._tcp_hold_event, None
        if event is None:
            return None
        if not event["enabled"]:
            return False
        stamp = event.get("time")
        if (_finite_number(stamp) and max(self._targets_valid_since, self._tcp_hold_valid_since) <= stamp
                and 0 <= time.monotonic() - stamp <= TARGET_TIMEOUT
                and (self._simulation or self._dry_run)
                and self._command_mode == "eef-absolute" and self._control_law in ("impedance", "admittance")):
            return True
        return None

    def take_command_mode(self):
        return self._requests.pop("command_mode", None)

    def take_control_law(self):
        return self._requests.pop("control_law", None)

    def take_impedance_gains(self):
        return self._requests.pop("impedance_gains", None)

    def take_quest_profile(self):
        return self._requests.pop("quest_profile", None)

    def take_record_request(self):
        request, self._record_request = self._record_request, None
        return request

    def take_task(self):
        task, self._task = self._task, None
        return task

    def take_target(self):
        event, self._target_event = self._target_event, None
        if (not isinstance(event, dict) or event.get("command_mode") != self._command_mode
                or event.get("control_law") != self._control_law):
            return None
        stamp = event.get("time")
        if not _finite_number(stamp) or stamp < self._targets_valid_since:
            return None
        if not 0 <= time.monotonic() - stamp <= TARGET_TIMEOUT:
            return None
        values = event.get("values")
        if "action" in event or not isinstance(values, list) or len(values) != 6:
            return None
        if not all(map(_finite_number, values)):
            return None
        return values

    def discard_targets_before(self, now):
        """Invalidate clicks made before a clutch release, control change or fault."""
        self._targets_valid_since = max(self._targets_valid_since, now)
        self._target_event = None

    def refresh(self, *, dry_run, clutch, measured, target, message="", gripper="",
                measured_joints=None, target_joints=None, operator_state="waiting-input", recording=None,
                speed_comparison=None, tool_payload=None, tcp_hold=False, last_hold="", can_change_profile=False):
        self._dry_run = dry_run
        self._tcp_hold_active = tcp_hold
        now = time.monotonic()
        if not self.is_open or not self._can_send or now < self._next_update:
            return
        # At most one small display frame can be outstanding, even if Qt stalls.
        state = dict(dry_run=dry_run, clutch=clutch, operator_state=operator_state, measured=_display_pose(measured),
                     can_change_profile=can_change_profile,
                     tcp_hold=tcp_hold, tcp_hold_seen_at=self._tcp_hold_seen_at,
                     target=_display_pose(target), message=message[:256], gripper=gripper[:256],
                     last_hold=last_hold if len(last_hold) <= 512 else last_hold[:511] + "…",
                     measured_joints=None if measured_joints is None else list(map(math.degrees, measured_joints)),
                     target_joints=None if target_joints is None else list(map(math.degrees, target_joints)))
        if recording is not None:
            state["recording"] = recording
        if speed_comparison is not None:
            state["speed_comparison"] = speed_comparison
        if tool_payload is not None:
            state["tool_payload"] = tool_payload
        try:
            _send(self._process.stdin, state)
        except (BrokenPipeError, OSError):
            self._open = False
            return
        self._can_send = False
        self._display_sent_at = now
        self._next_update = now + 0.1

    def mode_result(self, *, dry_run, message=""):
        self._tcp_hold_valid_since = time.monotonic()
        self._dry_run = dry_run
        self._send_result("mode_result", message, dry_run=dry_run)

    def command_mode_result(self, *, command_mode, message=""):
        self._tcp_hold_valid_since = time.monotonic()
        self._command_mode = command_mode
        self._send_result("command_mode_result", message, command_mode=command_mode)

    def control_law_result(self, *, control_law, message=""):
        self._tcp_hold_valid_since = time.monotonic()
        self._control_law = control_law
        self._send_result("control_law_result", message, control_law=control_law)

    def impedance_gains_result(self, *, space, gains, message=""):
        if not message and gains is not None:
            # A late target tagged with the same mode and law can predate these gains.
            self.discard_targets_before(time.monotonic())
        self._send_result("impedance_gains_result", message, space=space, gains=gains)

    def recording_result(self, recording):
        self._send_result("recording_result", recording=recording)

    def quest_profile_result(self, message):
        self._send_result("quest_profile_result", message)

    def _send_result(self, key, message=None, **state):
        """Acknowledge an operator request independently of the telemetry frame rate."""
        if self.is_open:
            if message is not None:
                state["message"] = message[:256]
            try:
                _send(self._process.stdin, {key: state})
            except (BrokenPipeError, OSError):
                self._open = False

    def close(self):
        self._open = False
        try:
            self._process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self._process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._process.stdout.close()


def __getattr__(name):
    # Compatibility for callers importing the window here. Headless controllers
    # can import TeleopPanel without importing Qt or loading a platform plugin.
    if name == "_PanelWindow":
        from .panel.window import PanelWindow

        return PanelWindow
    raise AttributeError(name)


class _WindowConnection:
    """Qt side of the pipe. Each timer tick consumes updates before sending edits."""

    def __init__(self, window):
        self.window = window
        self.messages = _incoming(sys.stdin)
        self.result_handlers = {
            "mode_result": window.mode_result,
            "command_mode_result": window.command_mode_result,
            "control_law_result": window.control_law_result,
            "impedance_gains_result": window.impedance_gains_result,
            "recording_result": window.recording_result,
            "quest_profile_result": window.quest_profile_result,
        }
        self.previous_scale = window.scale
        self.previous_width = window.open_width_mm
        self.previous_mount = window.rg2_mount

    def exchange(self):
        if not self.window.is_open:
            self.window.app.quit()
            return
        reply = self._receive_updates()
        if reply is None:
            self.window.app.quit()
            return
        reply.update(self._take_operator_events())
        if reply:
            try:
                _send(sys.stdout, reply)
            except (BrokenPipeError, OSError):
                self.window.app.quit()

    def _receive_updates(self):
        """Apply controller messages, returning the telemetry acknowledgement or None on EOF."""
        reply = {}
        for state in _drain(self.messages):
            if state is None:
                return None
            for name, handler in self.result_handlers.items():
                if name in state:
                    handler(**state[name])
                    break
            else:
                self.window.refresh(**state)
                reply["ack"] = True
        return reply

    def _take_operator_events(self):
        events = self.window.take_operator_events()
        if self.window.scale != self.previous_scale:
            self.previous_scale = self.window.scale
            events["scale"] = self.previous_scale
        if self.window.open_width_mm != self.previous_width:
            self.previous_width = self.window.open_width_mm
            events["open_width_mm"] = self.previous_width
        if self.window.rg2_mount != self.previous_mount:
            self.previous_mount = self.window.rg2_mount
            events["rg2_mount"] = self.previous_mount
        return events


def _run_window(settings):
    from PyQt5.QtCore import QTimer

    if "images" in settings:
        from vai_robotics.ur5e.panel.dashboard import RecordingDashboard as Window
    else:
        from vai_robotics.ur5e.panel.window import PanelWindow as Window

    window = Window(**settings)
    connection = _WindowConnection(window)
    timer = QTimer()
    timer.timeout.connect(connection.exchange)
    timer.start(16)
    _send(sys.stdout, {"ready": True, "rg2_mount": window.rg2_mount})
    window.app.exec_()
    # Flush a Save click if the window closed before the 16 ms exchange timer.
    if window.recording.take_request() == "save":
        try:
            _send(sys.stdout, {"record": "save"})
        except (BrokenPipeError, OSError):
            pass
    window.close()


if __name__ == "__main__":
    # The controller launches this file by absolute path, including from notebooks
    # outside the repository. Give that child the same checkout's package root.
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    _run_window(json.loads(sys.argv[1]))
