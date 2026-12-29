"""Process one operator tick and publish its confirmed UR5e feedback."""

from dataclasses import dataclass
import sys

import numpy as np

from .connected_preview import ConnectedPreview
from .controllers import MAX_TICK_INTERVAL, TeleopController
from .gesture_history import GestureHistory
from .inputs.quest import QuestInput
from .inputs.spacemouse import SpaceMouseInput
from .joint_ring_input import JointRingInput
from .real import RobotControlStopped, StaleRobotFeedback, TargetValidationExpired
from .rg2 import DEFAULT_OPEN_WIDTH_MM
from .rg2_visual import OPEN_WIDTH_MM, RG2Preview
from .teleop_types import InputSample


def clutch_text(device, sample, active):
    if hasattr(device, "clutch_pressed"):
        pressed = device.clutch_pressed
        if pressed is None:
            state = device.status or "상태 확인 대기 · 한 번 눌렀다 놓으세요"
        elif not pressed:
            state = "놓음"
        elif active:
            state = "누름"
        else:
            state = "누름 · 놓았다가 다시 누르세요"
        return f"버튼 {device.button}: {state}"
    if sample is None:
        return "입력 대기"
    if active:
        return "누름"
    return "놓음" if not sample.enabled else "Clutch를 놓으세요"


def operator_state(device, sample, controller):
    """Summarize the latest control tick, including each input's release interlock."""
    if controller.active:
        return "active"
    if getattr(device, "connected", True) is False:
        return "waiting-device"
    if hasattr(device, "clutch_pressed"):
        if device.clutch_pressed is None:
            return "waiting-clutch"
        if device.clutch_pressed and not controller.ready_after_release:
            return "release-clutch"
    if getattr(device, "waiting_for_release", False) is True or (sample is not None and sample.enabled):
        return "release-clutch"
    if sample is not None and controller.ready_after_release:
        return "ready"
    return "waiting-input"


@dataclass(frozen=True)
class _PanelRequests:
    """All events received together, before the next operator sample."""

    dry_run: bool | None = None
    command_mode: str | None = None
    control_law: str | None = None
    gains: dict | None = None
    target: list[float] | None = None
    tcp_hold: bool | None = None

    @classmethod
    def poll(cls, panel):
        if panel is None:
            return cls()
        dry_run = panel.poll()
        if not panel.is_open:
            return None
        return cls(dry_run=dry_run, command_mode=panel.take_command_mode(), control_law=panel.take_control_law(),
                   gains=panel.take_impedance_gains(), target=panel.take_target(), tcp_hold=panel.take_tcp_hold())

    @property
    def config_count(self):
        return sum(value is not None for value in (self.command_mode, self.control_law, self.gains))

    @property
    def gain_space(self):
        space = self.gains.get("space") if isinstance(self.gains, dict) else None
        return space if space in ("eef", "joint", "admittance") else None

    def configure(self, controller, *, simulation, sample, device):
        """Apply a single settings request only after the execution mode is settled."""
        if self.config_count > 1:
            return "제어 설정은 한 번에 하나씩 변경하세요."
        if self.command_mode is not None:
            return controller.set_command_mode(self.command_mode, simulation=simulation, sample=sample, device=device)
        if self.control_law is not None:
            return controller.set_control_law(self.control_law, simulation=simulation, sample=sample, device=device)
        if self.gain_space is None:
            return "Stiffness / Damping을 적용할 대상(TCP 또는 Joint)을 확인하세요."
        return controller.set_impedance_gains(self.gain_space, self.gains.get("gains"),
                                              simulation=simulation, sample=sample, device=device)

    def acknowledge(self, panel, controller, *, simulation, run_switch_requested, message):
        if self.dry_run is not None:
            if not run_switch_requested:
                message = ""
            panel.mode_result(dry_run=controller.dry_run, message=message)
            run_mode = "DRY RUN" if self.dry_run else ("SIM RUN" if simulation else "REAL RUN")
            print(f"{run_mode} · {message or '전환 완료'}", flush=True)
            if self.config_count and not message:
                message = "실행 모드 전환 후 설정을 다시 선택하세요."
        if self.command_mode is not None:
            panel.command_mode_result(command_mode=controller.command_mode, message=message)
        if self.control_law is not None:
            panel.control_law_result(control_law=controller.control_law, message=message)
        if self.gains is not None:
            space = self.gain_space
            gains = controller.backend.get_impedance_gains(space) if space is not None else None
            panel.impedance_gains_result(space=space, gains=gains, message=message)
        return message


class _SessionGripper:
    """Track the displayed aperture, the dry-run baseline, and the hardware command separately."""

    def __init__(self, hardware, simulation, force_n):
        self.hardware = hardware
        self.simulation = simulation
        self.force_n = force_n
        self.preview = RG2Preview(force_n)
        self.open_width_mm = hardware.open_width_mm if hardware is not None else DEFAULT_OPEN_WIDTH_MM
        self.baseline_mm = self.open_width_mm if simulation else OPEN_WIDTH_MM
        self.chord = None

    @property
    def has_recorded_width(self):
        return self.simulation or self.hardware is not None

    def measured_width(self):
        if self.simulation:
            return self.baseline_mm
        return self.hardware.width_mm if self.hardware is not None else None

    def commanded_width(self, previous_width):
        if self.simulation:
            return self.preview.commanded_width(self.chord, previous_width)
        return self.hardware.recording_widths()[1]

    def set_open_width(self, width):
        if width != self.open_width_mm:
            self.open_width_mm = width
            if self.hardware is not None:
                self.hardware.set_open_width(width)

    @property
    def is_open(self):
        width = self.hardware.width_mm
        return width is not None and width >= self.open_width_mm - 5.

    def update(self, device, sample, *, dry_run, run_switch_requested, monotonic, release=False):
        """Follow the input, or open the real gripper whatever the input is if `release` is set."""
        chord = sample.gripper_chord if sample is not None else getattr(device, "gripper_chord", None)
        self.chord = chord
        measured = None
        if self.hardware is not None:
            if release and not dry_run:
                self.hardware.drive(False)
            else:
                self.hardware.update(None if dry_run or run_switch_requested else chord)
            measured = self.hardware.width_mm
            if measured is not None:
                self.baseline_mm = measured
        if not self.simulation and not dry_run:
            return measured

        command = sample.gripper_command if sample is not None else None
        if dry_run and chord is not True:
            # Released preview follows real feedback or the frozen SIM RUN state.
            self.preview.reset(self.baseline_mm)
            command = None
        width = self.preview.update(monotonic(), self.baseline_mm, command, chord,
                                    open_width_mm=self.open_width_mm)
        if self.simulation and not dry_run:
            self.baseline_mm = width
        return width

    def status(self, device, width, dry_run):
        if self.simulation:
            text = f"RG2 · Simulated Width {width:.1f} mm"
        else:
            text = self.hardware.status if self.hardware is not None else "RG2 · Gripper IP 미설정"
            if dry_run:
                text += f" · Preview Width {width:.1f} mm"
        text += f" · Grip Force (set) {self.force_n:g} N"
        if hasattr(device, "gripper_chord"):
            state = {True: "누름", False: "놓음", None: "입력 대기"}[device.gripper_chord]
            label = getattr(device, "gripper_button_label", "버튼 0+1")
            text = f"{label}: {state} · {text}"
        return text


class TeleopSession:
    def __init__(self, device, backend, *, simulation, dry_run, panel, gripper,
                 gripper_force_n, command_mode, control_law, monotonic, recording=None, event_sink=None, dashboard=None,
                 return_requests=None):
        self.device = device
        self.backend = backend
        self.simulation = simulation
        self.panel = panel
        self.dashboard = dashboard
        self.monotonic = monotonic
        self.recording = recording
        limits = None
        if simulation and (panel is not None or command_mode.startswith("joint-")):
            limits = backend.joint_limits()
        self.controller = TeleopController(backend, dry_run=dry_run, command_mode=command_mode,
                                          control_law=control_law, joint_limits=limits)
        self.connected_preview = ConnectedPreview() if not simulation and panel is not None else None
        self.ring_input = JointRingInput() if isinstance(device, SpaceMouseInput) else None
        self.gripper = _SessionGripper(gripper, simulation, gripper_force_n)
        self.message = ""
        self.gestures = GestureHistory(event_sink)
        self._last_report = float("-inf")
        self._last_preview_at = None
        self._preview_paused = False
        self._validation_release_required = False
        self.tcp_hold = False
        self._hold_received_input = False
        self.home = recording.home if recording is not None else None
        self._return_requests = return_requests if self.home is not None else None
        self.record_state = "idle"
        self.record_frames = 0
        self._home_deadline = 0.
        self._home_input_seen = False

    def step(self, view, started):
        """Return False when the panel closes, before sampling or sending commands."""
        self.gestures.begin_tick()
        requests = _PanelRequests.poll(self.panel)
        if requests is None:
            self._end_tcp_hold()
            if self.recording is not None and self.panel.take_record_request() == "save":
                self.recording.save_pending()
            return False
        record = self.panel.take_record_request() if self.recording is not None and self.panel is not None else None
        if self.recording is not None and self.panel is not None:
            self._select_task(self.panel.take_task())
        if self._return_requests is not None:
            record = self._return_requests.take() or record
        try:
            if self._preview_paused:
                if isinstance(self.device, QuestInput) and self.panel is not None:
                    if isinstance(self.panel.take_quest_profile(), dict):
                        self.panel.quest_profile_result("RTDE 피드백 복구 후 보정을 선택하세요.")
                self._resume_preview(view, started, requests, record)
            else:
                self._control_tick(view, started, requests, record)
        except StaleRobotFeedback as error:
            if self.simulation or (not self.controller.dry_run and self.panel is None):
                raise
            if not self.controller.dry_run:
                self._detach_to_preview(error)
            elif not self._preview_paused:
                self.gestures.fault(error, self._control_context, self.device)
            self._pause_preview(view, started, requests, record)
        if self._return_requests is not None:
            self._return_requests.publish(dry_run=self.controller.dry_run, phase=self.home.phase,
                                          message=self.home.message)
        return True

    @property
    def _control_context(self):
        arm = self.controller
        run = "DRY RUN" if arm.dry_run else ("SIM RUN" if self.simulation else "REAL RUN")
        return f"{run} / {arm.command_mode} / {arm.control_law}"

    def _read_input(self):
        reverse_xy = getattr(self.panel, "quest_reverse_xy", None)
        if type(reverse_xy) is bool and isinstance(self.device, QuestInput):
            self.device.set_reverse_xy(reverse_xy)
        sample = self.device.read()
        self.gestures.observed_input(self.device)
        return sample

    def _can_change_profile(self, sample):
        if (self.controller.active or self.tcp_hold or self.record_state not in ("idle", "error")
                or (self.home is not None and self.home.phase != "idle")):
            return False
        if sample is None:
            return self.controller.dry_run
        return not sample.enabled and sample.buttons_released

    def _apply_profile(self, requests, record, sample):
        profile = self.panel.take_quest_profile()
        if not isinstance(profile, dict):
            return sample
        message = ""
        try:
            if (not self._can_change_profile(sample) or record is not None or requests.config_count
                    or requests.dry_run is not None or requests.tcp_hold is not None or requests.target is not None):
                raise ValueError("조작·녹화·복귀를 마치고 grip과 트리거를 놓은 뒤 보정을 선택하세요.")
            if profile["matrices"] is not None and not self.simulation and profile["origin"] != "quest":
                raise ValueError("실기 세션에는 Quest로 수집한 보정이 필요합니다.")
            path, profile_id = profile["path"], profile["profile_id"]
            self.device.mapper.set_intent_profile(profile["matrices"], profile_id)
            self.device.require_fresh_release()
            self.gestures.emit(f"Quest 작업자 보정 · {path or '미적용'} · ID {profile_id or 'identity'}")
            sample = None
        except (ValueError, KeyError, TypeError) as error:
            message = str(error)
        self.panel.quest_profile_result(message)
        return sample

    def _report_gesture(self, operator_state):
        source = "Clutch"
        if self.tcp_hold:
            source = "TCP Hold"
        elif self.ring_input is not None and self.controller.joint_space and self.ring_input.dragging:
            source = "Joint ring"
        self.gestures.report(self.controller, self._control_context, self.device, source, operator_state)

    def _control_tick(self, view, started, requests, request):
        if self.panel is not None:
            self.gripper.set_open_width(self.panel.open_width_mm)
            if view is not None:
                view.set_rg2_mount(self.panel.rg2_mount)
        if self.ring_input is not None:
            self.ring_input.poll(view, self.controller)

        run_switch = requests.dry_run is not None and requests.dry_run != self.controller.dry_run
        if requests.dry_run is not None or requests.config_count:
            self._end_tcp_hold("Panel requested a run mode or control setting")
        # A return to preview takes priority over polling USB or network input.
        sample = None if run_switch and requests.dry_run else self._read_input()
        if self.home is not None:
            if not run_switch and request is None and isinstance(self.device, QuestInput):
                request = self.device.recording_action
            if request == "toggle":
                request = {"idle": "start", "error": "start", "recording": "save"}.get(self.record_state)
        if isinstance(self.device, QuestInput) and self.panel is not None:
            sample = self._apply_profile(requests, request, sample)
        if run_switch:
            sample = self._switch_run_mode(requests.dry_run, sample)

        acknowledge_record = request is not None
        observation = None
        returning = False
        try:
            if self.home is not None:
                if self.home.session_q is None:
                    self.backend.pose()  # Verify the feedback before capturing the session reference.
                    self.home.capture_session(self.backend.joints())
                returning = self._return_tick(requests, request, sample, started)
                if request not in ("start", "save", "discard") or (returning and request == "start"):
                    request = None
            observation = self.recording.observe(self.controller, self.gripper, request) if self.recording else None
            if not returning:
                self._advance_arm(requests, sample, run_switch, view)
        except RobotControlStopped as error:
            if self.simulation or self.panel is None or self.controller.dry_run:
                raise
            self._recover_to_preview(error)
            if self.ring_input is not None:
                self.ring_input.poll(view, self.controller, reset=True)
            sample = None

        self.message = requests.acknowledge(self.panel, self.controller, simulation=self.simulation,
                                            run_switch_requested=run_switch, message=self.message)
        width = self.gripper.update(None if returning else self.device, None if returning else sample,
                                    dry_run=self.controller.dry_run,
                                    run_switch_requested=returning or run_switch or self._validation_release_required,
                                    monotonic=self.monotonic,
                                    release=returning and self.home.phase in ("opening", "checking", "returning"))
        recording_status = self._record_tick(request, observation, started, acknowledge=acknowledge_record)
        self._render(view, width, started)
        self._report(sample, width, started, recording_status, view)

    def _pause_preview(self, view, started, requests, record):
        self._forget_return("로봇 피드백 중단 · 복귀 취소")
        arm = self.controller
        if not self._preview_paused:
            self._end_tcp_hold()
            if self.panel is not None:
                self.panel.discard_targets_before(self.monotonic())
            self._preview_paused = True
            arm.plan(None, self.monotonic(), measured=None)
            self._report_gesture("waiting-feedback")
            if self.ring_input is not None:
                self.ring_input.poll(view, arm, reset=True)
            self.gripper.preview.reset(self.gripper.baseline_mm)
            print("DRY RUN paused · waiting for fresh RTDE feedback.", file=sys.stderr, flush=True)
        if self.gripper.hardware is not None:
            self.gripper.hardware.update(None)
        message = "DRY RUN paused · RTDE feedback is stale. Waiting for a new frame."
        if self.message.startswith("DRY RUN 전환"):
            message = f"{self.message} · Waiting for a new frame."
        requests.acknowledge(self.panel, arm, simulation=False, run_switch_requested=True, message=message)
        status = self._record_tick(record, None, started)
        if self.dashboard is not None:
            self.dashboard.publish(dict(dry_run=True, operator_state="waiting-feedback", message=message,
                                        recording=status, last_hold=self.gestures.last_hold), None)
        if self.panel is not None:
            self.panel.refresh(dry_run=True, clutch="Waiting for RTDE", measured=None, target=None,
                               operator_state="waiting-feedback", message=message, recording=status, tcp_hold=False,
                               last_hold=self.gestures.last_hold)

    def _resume_preview(self, view, started, requests, record):
        # Drain the device and decline queued REAL/target requests even on the
        # first fresh tick. A new gesture must start against fresh measurements.
        self._read_input()
        arm = self.controller
        arm.update(None, self.monotonic())  # May still raise StaleRobotFeedback.
        if self.connected_preview is not None:
            self.connected_preview.read_feedback(arm)
        if self.ring_input is not None:
            self.ring_input.poll(view, arm, reset=True)
        self._preview_paused = False
        if self.panel is not None:
            self.panel.discard_targets_before(self.monotonic())
        self.message = "RTDE feedback restored · release the controls before starting a new gesture."
        self.gestures.emit(self.message)
        requests.acknowledge(self.panel, arm, simulation=False, run_switch_requested=True, message=self.message)
        status = self._record_tick(record, None, started)
        self._render(view, self.gripper.baseline_mm, started)
        self._report(None, self.gripper.baseline_mm, started, status, view)

    def _select_task(self, task):
        if not isinstance(task, str):
            return
        if self.record_state in ("idle", "error"):
            self.recording.select_task(task)
        else:
            self.recording.task_error = "녹화를 마친 뒤 태스크를 바꾸세요."

    def _record_tick(self, request, observation, started, *, acknowledge=False):
        if self.recording is None:
            return None
        status = self.recording.update(request, self.controller, self.gripper, observation, started)
        self.record_state, self.record_frames = status["state"], status["frames"]
        if status.pop("saved_for_return", False):
            self.home.phase = "waiting"
            self._home_deadline = self.monotonic() + 2.
            self.home.message = "저장 완료 · grip과 트리거를 놓으면 Initial pose로 복귀합니다."
        elif status.pop("saving_for_return", False):
            self.home.phase = "saving"
            self.home.message = "저장 중 · 완료 후 Initial pose 복귀"
        elif self.home.phase == "saving":
            self.home.stop("저장이 완료되지 않아 복귀를 취소했습니다.")
        status["return_phase"] = self.home.phase
        status["return_message"] = self.home.message
        status["pose_source"] = self.home.source
        status["return_joints_deg"] = np.rad2deg(self.home.target).tolist() if self.home.target is not None else None
        status["can_select_pose"] = (self.home.session_q is not None and not self._preview_paused
                                     and self.record_state in ("idle", "error"))
        status["can_home"] = self.home.target is not None and status["can_select_pose"]
        status["can_start"] = status["can_start"] and self.home.phase == "idle"
        if self.panel is not None and (acknowledge or request is not None):
            self.panel.recording_result(status)
        return status

    def _forget_return(self, reason):
        if self.home is not None:
            self.recording.cancel_auto_return()
            if self.home.phase != "idle":
                self.home.stop(reason)

    def _return_tick(self, requests, action, sample, now):
        home, arm = self.home, self.controller
        selecting = action in ("capture_home", "session_home")
        interrupted = (requests.dry_run is not None or requests.config_count or requests.target is not None
                       or requests.tcp_hold is True or getattr(self.panel, "display_timed_out", False) is True)
        if interrupted or action == "cancel_home":
            if home.phase != "idle":
                self._forget_return("Initial pose · 복귀 취소")
                self.backend.hold()
                self.message = home.message
                return True
            return False
        controls_down = (getattr(self.device, "waiting_for_release", False) is True
                         or getattr(self.device, "clutch_pressed", False) is True
                         or (self.ring_input is not None and self.ring_input.dragging)
                         or (sample is not None and (sample.enabled or not sample.buttons_released)))
        if selecting:
            busy = home.phase != "idle" or self.record_state not in ("idle", "error")
            if busy or controls_down or arm.active or self.tcp_hold:
                home.message = "녹화와 복귀를 마치고 조작 버튼을 놓은 뒤 자세를 선택하세요."
            else:
                try:
                    if action == "capture_home":
                        self.backend.pose()
                        home.capture_override(self.backend.joints())
                    else:
                        home.use_session()
                except (OSError, ValueError) as error:
                    home.message = f"Initial pose 설정 실패 · {error}"
        if home.phase == "idle":
            self._home_input_seen = sample is not None
            if action == "home":
                if controls_down or self.record_state not in ("idle", "error") or self.tcp_hold:
                    home.message = "녹화를 마치고 grip과 트리거를 놓은 뒤 Initial pose를 선택하세요."
                    return False
                home.phase = "waiting"
                self._home_deadline = now + 2.
            elif action == "save" and self.record_state == "recording" and self.record_frames:
                home.phase = "saving"
            else:
                return False
            self.backend.hold()
        if sample is not None:
            self._home_input_seen = True
        released = not controls_down and (sample is not None or not self._home_input_seen)
        self._end_tcp_hold()
        if self.panel is not None:
            self.panel.discard_targets_before(now)
        if self.connected_preview is not None:
            self.connected_preview.read_feedback(arm)
        measured = self.backend.pose()
        joints = self.backend.joints()
        arm.plan(None, now, measured=measured, measured_joints=joints)
        if self.connected_preview is not None:
            self.connected_preview.plan_comparison(arm, None, now, scale=1., values=None)
        if home.phase in ("saving", "waiting", "opening"):
            self.backend.hold()
        if home.phase == "saving":
            return True
        if home.phase == "waiting":
            if now > self._home_deadline:
                home.stop("복귀 대기 시간 초과 · grip과 트리거를 놓고 Initial pose를 다시 선택하세요.")
                return True
            if not released:
                return True
            if self.gripper.hardware is not None and not arm.dry_run:
                home.phase = "opening"  # Let go of the object before the arm moves.
                home.message = "Initial pose · 그리퍼 여는 중"
                self._home_deadline = now + 2.
                return True
        elif not released:
            self.backend.hold()
            home.stop("조작 입력 또는 추적 중단 · 복귀 취소")
            return True
        if home.phase == "opening" and not self.gripper.is_open and now <= self._home_deadline:
            return True
        try:
            if home.phase in ("waiting", "opening"):
                home.start(joints, now)
            home.advance(self.backend, joints, now, dry_run=arm.dry_run, simulation=self.simulation)
        except (ValueError, TargetValidationExpired) as error:
            self.backend.hold()
            home.stop(f"복귀 중단 · {error}")
        return True

    def _switch_run_mode(self, dry_run, sample):
        if not dry_run and self.ring_input is not None and self.ring_input.dragging:
            self.message = "Release the joint ring before switching run mode."
            self.gestures.note("Panel run mode request interrupted the joint ring input")
            return None
        hardware = self.gripper.hardware
        if hardware is not None:
            hardware.update(None)
        self.message = self.controller.set_mode(dry_run, simulation=self.simulation, sample=sample, device=self.device)
        if self.controller.dry_run != dry_run:
            return sample  # Request refused; the old mode still owns the input.
        self.gestures.note("Panel switched run mode")
        self._validation_release_required = False
        self.gripper.preview.reset(self.gripper.baseline_mm)
        if dry_run and hardware is not None:
            # Finish pending Modbus writes before confirming read-only control.
            hardware.wait_for_writes()
        return None  # Input captured before switching writers cannot arm the new mode.

    def _arm_input(self, requests, sample, run_switch, view):
        if self._validation_release_required:
            # Check the physical device before a ring can synthesize an idle
            # sample. A held button must never re-arm the discarded target.
            if sample is None or sample.enabled or not sample.buttons_released:
                return None, None
            self._validation_release_required = False
            self.message = ""
        values = None if run_switch else requests.target
        if requests.config_count:
            self.gestures.note("Arm input discarded for a panel control settings request")
            if self.ring_input is not None and self.ring_input.dragging:
                self.message = "Release the joint ring before changing settings."
            elif requests.dry_run is None:
                self.message = requests.configure(self.controller, simulation=self.simulation,
                                                  sample=sample, device=self.device)
            # Never consume a held sample or target in a different control space.
            sample = values = None
        if self.ring_input is not None:
            if requests.config_count or run_switch:
                self.ring_input.poll(view, self.controller, reset=True)
                if run_switch and self.controller.dry_run != requests.dry_run:
                    self.gestures.note("Arm input reset after the panel run mode request")
                sample = None
            elif self.controller.joint_space:
                real_motion = not (self.simulation or self.controller.dry_run)
                physical_clutch = sample is not None and sample.enabled
                if real_motion:
                    self.ring_input.real_clutch(view, self.controller, sample)
                sample = self.ring_input.arm_sample(
                    sample, require_clutch=real_motion, numeric_request=values is not None,
                )
                if (self.gestures.source == "Joint ring" and (sample is None or not sample.enabled)
                        and (not real_motion or physical_clutch)):
                    reason = ("Joint ring input unavailable from the viewer" if self.ring_input.selection is None
                              else "Joint ring drag ended in the viewer")
                    self.gestures.note(reason)
                if self.ring_input.dragging and values is not None:
                    values = None
                    self.message = "Release the joint ring before applying a panel target."
        return sample, values

    def _end_tcp_hold(self, reason=None):
        if self.tcp_hold:
            self.gestures.note(reason)
            self.tcp_hold = False
            now = self.monotonic()
            self.panel.discard_targets_before(now)
            self.controller.plan(None, now, measured=self.controller.measured)
            if self.simulation:
                self.backend.hold()

    def _tcp_hold_input(self, requests, sample, values, now):
        """Route the panel's virtual clutch only to the simulated arm."""
        if not self.tcp_hold and requests.tcp_hold is not True:
            return sample, values
        arm = self.controller
        eligible = ((self.simulation or arm.dry_run) and arm.command_mode == "eef-absolute"
                    and arm.control_law in ("impedance", "admittance"))
        if not eligible or requests.config_count or requests.dry_run is not None:
            self._end_tcp_hold()
            return sample, values

        buttons_down = ((sample is not None and (sample.enabled or not sample.buttons_released))
                        or getattr(self.device, "clutch_pressed", None) is True
                        or getattr(self.device, "waiting_for_release", False) is True)
        delayed = arm.last_tick is not None and not 0 <= now - arm.last_tick <= MAX_TICK_INTERVAL
        if self.tcp_hold:
            lost_input = self._hold_received_input and sample is None
            reason = None
            if requests.tcp_hold is False:
                reason = getattr(self.panel, "tcp_hold_stop_reason", None)
                if not isinstance(reason, str):
                    reason = "Hold TCP without Clutch switched OFF in panel"
            elif buttons_down:
                reason = "Physical controls interrupted the panel TCP Hold"
            elif lost_input:
                reason = "Panel TCP Hold lost its input sample"
            elif delayed:
                reason = (f"Panel TCP Hold control loop interval {(now - arm.last_tick) * 1000:.1f} ms "
                          f"(allowed 0–{MAX_TICK_INTERVAL * 1000:g} ms)")
            if reason:
                self._end_tcp_hold(reason)
                return None, None
        else:
            if buttons_down or arm.active or delayed or values is not None:
                self.gestures.note("Panel TCP Hold request discarded this tick's arm input")
                return None, None
            self.tcp_hold = True
            self._hold_received_input = False
            self.panel.discard_targets_before(now)
            # The panel has its own OFF→ON edge even if no physical device has ever sent a sample.
            arm.plan(InputSample.stationary(), now, measured=arm.measured)
        if sample is not None:
            self._hold_received_input = True
        return InputSample.stationary(enabled=True), values

    def _advance_arm(self, requests, sample, run_switch, view):
        sample, values = self._arm_input(requests, sample, run_switch, view)
        scale = self.panel.scale if self.panel is not None else 1.0
        if self.connected_preview is not None:
            self.connected_preview.read_feedback(self.controller)
        now = self.monotonic()
        sample, values = self._tcp_hold_input(requests, sample, values, now)
        try:
            notice = self.controller.update(sample, now, values=values, scale=scale)
        except TargetValidationExpired as error:
            self._pause_for_new_clutch(view, error)
            return
        if self.connected_preview is not None:
            self.connected_preview.plan_comparison(self.controller, sample, now, scale=scale, values=values)
        if notice or values is not None:
            self.message = notice or ""

    def _pause_for_new_clutch(self, view, error):
        self.gestures.fault(error, self._control_context, self.device)
        self._validation_release_required = True
        if self.recording is not None:
            self.recording.fail(str(error))
        now = self.monotonic()
        self.controller.update(None, now)
        if self.connected_preview is not None:
            self.connected_preview.plan_comparison(self.controller, None, now, scale=1., values=None)
        if self.ring_input is not None:
            self.ring_input.poll(view, self.controller, reset=True)
        self.message = str(error)
        print(f"{self._control_context} · {error}", file=sys.stderr, flush=True)

    def _detach_to_preview(self, error):
        self._forget_return("실기 제어 중단 · 복귀 취소")
        self.gestures.fault(error, self._control_context, self.device)
        if self.recording is not None:
            self.recording.fail(str(error))
        hardware = self.gripper.hardware
        if hardware is not None:
            hardware.update(None)
        stop_message = self.controller.set_mode(True, simulation=False, sample=None)
        self._validation_release_required = False
        if hardware is not None:
            hardware.wait_for_writes()
        self.gripper.preview.reset(self.gripper.baseline_mm)
        self.message = f"DRY RUN 전환 · {error}"
        if stop_message:
            self.message += f" · {stop_message}"
            self.gestures.note(stop_message)
        print(self.message, file=sys.stderr, flush=True)

    def _recover_to_preview(self, error):
        self._detach_to_preview(error)
        self.controller.update(None, self.monotonic())  # Confirm fresh feedback before rendering.
        if self.connected_preview is not None:
            self.connected_preview.read_feedback(self.controller)

    def _render(self, view, width, started):
        arm = self.controller
        return_joints = self.home.preview_q if self.home is not None else None
        if self.simulation:
            impedance_preview = arm.dry_run and arm.active and arm.control_law == "impedance"
            elapsed = None if self._last_preview_at is None else started - self._last_preview_at
            admittance_preview = arm.dry_run and arm.active and arm.control_law == "admittance"
            self._last_preview_at = started if impedance_preview or admittance_preview else None
            self.backend.tick(
                dry_run=arm.dry_run, target=arm.target,
                joint_target=return_joints if return_joints is not None else (arm.joint_target if arm.dry_run else None),
                gripper_width_mm=width, preview_impedance=impedance_preview, preview_admittance=admittance_preview,
                preview_delta=impedance_preview and arm.target_from_device, preview_dt=elapsed,
            )
        elif view is not None:
            self.connected_preview.render(view, arm, width, return_joints=return_joints)
        preview = self.backend if self.simulation else view
        if (arm.active and arm.control_law == "admittance" and (self.simulation or arm.dry_run)
                and preview is not None):
            reason = preview.admittance_stop_reason()
            if reason:
                panel_clutch = self.tcp_hold
                self._end_tcp_hold(reason)
                self._pause_for_new_clutch(view, reason)
                if panel_clutch:
                    # The virtual clutch is already off. A new panel ON edge can re-arm it.
                    self._validation_release_required = False

    def _operator_feedback(self, sample):
        arm = self.controller
        if self.tcp_hold:
            return ("active" if arm.active else "ready"), "TCP Hold · Panel"
        if self._validation_release_required:
            return "release-clutch", "Release Clutch to re-arm"
        state = operator_state(self.device, sample, arm)
        clutch = clutch_text(self.device, sample, arm.active)
        if self.home is not None and self.home.phase == "checking":
            return "checking-return", clutch
        if self.home is not None and self.home.phase in ("opening", "returning"):
            return "returning", clutch
        rings = self.ring_input
        if rings is None or not arm.joint_space:
            return state, clutch

        preview = self.simulation or arm.dry_run
        if arm.active and rings.dragging:
            selected = f"Mouse · J{rings.selection.joint + 1}"
            return state, selected if preview else f"{clutch} · {selected}"
        if not arm.active and preview:
            return "ready", "Mouse · Left-drag a joint ring"
        if not arm.active and sample is not None and sample.enabled:
            return "ready", f"버튼 {self.device.button}: 누름 · Left-drag a joint ring"
        return state, clutch

    def _report(self, sample, width, started, recording_status, view):
        arm = self.controller
        reporting = self.panel is not None or self.dashboard is not None
        state, clutch = self._operator_feedback(sample) if reporting else (None, None)
        self._report_gesture(state)
        if reporting:
            gripper_text = self.gripper.status(self.device, width, arm.dry_run)
            feedback = self.connected_preview.panel_status() if self.connected_preview else {}
            if isinstance(self.device, QuestInput):
                feedback["can_change_profile"] = self._can_change_profile(sample)
            values = dict(dry_run=arm.dry_run, clutch=clutch, operator_state=state, measured=arm.measured,
                          target=arm.target, measured_joints=arm.measured_joints, target_joints=arm.joint_target,
                          message=self.message, gripper=gripper_text, recording=recording_status,
                          tcp_hold=self.tcp_hold, last_hold=self.gestures.last_hold, **feedback)
            if self.panel is not None:
                self.panel.refresh(**values)
            if self.dashboard is not None:
                from .teleop_panel import _display_pose

                q = self.connected_preview.measured_joints(arm) if self.connected_preview else arm.measured_joints
                if q is None:
                    # Headless EEF mode has no joint sample in the controller.
                    # Missing optional telemetry must not interrupt its control tick.
                    try:
                        q = self.backend.joints()
                    except (OSError, RuntimeError):
                        q = None
                display = self.backend if self.simulation else view
                shown = q
                if self.simulation or arm.dry_run:
                    shown = None if display is None else display.display_joints()
                pose = None if shown is None else (list(shown), width, getattr(self.panel, "rg2_mount", None))
                values.update(measured=_display_pose(arm.measured), target=_display_pose(arm.target),
                              measured_joints=None if q is None else np.rad2deg(q).tolist(), command_mode=arm.command_mode,
                              control_law=arm.control_law, gripper_width=width,
                              target_joints=None if arm.joint_target is None else np.rad2deg(arm.joint_target).tolist())
                self.dashboard.publish(values, pose)
        elif arm.dry_run and arm.active and started - self._last_report >= 0.5:
            if arm.joint_space:
                print("Dry-run joints [rad]:", np.round(arm.joint_target, 4), flush=True)
            else:
                xyz, rot = arm.target
                print("Dry-run target [m, rad]:", np.round(np.r_[xyz, rot.as_rotvec()], 4), flush=True)
            self._last_report = started
