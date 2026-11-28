"""Read SpaceMouse HID reports and map the cap and buttons to teleop input."""

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..teleop_types import INPUT_TIMEOUT, InputSample

HID_DRAIN_LIMIT = 64


def _load_spacemouse():
    if sys.platform == "darwin":
        # easyhid 0.0.10 tests for "Darwin" in platform.platform(). Modern
        # Python reports "macOS", so pre-load hidapi symbols before importing it.
        from ctypes import CDLL, RTLD_GLOBAL
        from ctypes.util import find_library

        library = find_library("hidapi")
        if not library:
            for prefix in ("/opt/homebrew/lib", "/usr/local/lib"):
                candidate = Path(prefix) / "libhidapi.dylib"
                if candidate.is_file():
                    library = str(candidate)
                    break
        if not library:
            raise RuntimeError("Install the SpaceMouse HID library with: brew install hidapi")
        CDLL(library, mode=RTLD_GLOBAL)
    try:
        import pyspacemouse
        from easyhid import HIDException
    except ImportError as exc:
        raise RuntimeError("Install the optional SpaceMouse dependency: pip install pyspacemouse==2.1.0") from exc
    return pyspacemouse, HIDException


class SpaceMouseInput:
    """Integrate normalized SpaceMouse velocity while the clutch button is held."""

    def __init__(self, button=1, linear_speed=0.08, angular_speed=0.5, *, wait_for_device=False,
                 allow_mouse_only=False):
        if button < 0 or not all(np.isfinite(v) and v > 0 for v in (linear_speed, angular_speed)):
            raise ValueError("Use a nonnegative button index and positive, finite input speeds")
        self.button = button
        self.linear_speed = linear_speed
        self.angular_speed = angular_speed
        self.wait_for_device = wait_for_device
        self.allow_mouse_only = allow_mouse_only
        self._driver_error = ""
        self._connection_error = ""
        self.device = None
        self.arm_input_reason = None
        self._clutch_pressed = None
        self._reset_gripper_buttons()

    def _reset_gripper_buttons(self):
        self._gripper_chord = None
        self._gripper_armed = False
        self._gripper_engaged = False
        self._buttons_released = False

    def __enter__(self):
        self._driver_error = ""
        try:
            self.driver, self.hid_error = _load_spacemouse()
        except RuntimeError as error:
            if not self.allow_mouse_only:
                raise
            self._driver_error = str(error)
            return self
        self._try_connect()
        return self

    @property
    def connected(self):
        return self.device is not None

    @property
    def status(self):
        if self.connected:
            return ""
        return self._driver_error or self._connection_error or "SpaceMouse USB 연결 대기"

    @property
    def clutch_pressed(self):
        """Last selected-button HID observation; None before confirmation or after unplug."""
        return self._clutch_pressed if self.device is not None else None

    @property
    def gripper_chord(self):
        """Confirmed button 0+1 state, independent of the six-axis stream."""
        return self._gripper_chord if self.device is not None and self._gripper_armed else None

    def _try_connect(self):
        self._connection_error = ""
        try:
            self._connect()
        except (OSError, RuntimeError, self.hid_error) as error:
            if not self.allow_mouse_only:
                raise
            self._connection_error = str(error)

    def _connect(self):
        self.retry_at = time.monotonic() + 1.0
        devices = self.driver.get_connected_devices()
        if not devices:
            if self.wait_for_device:
                return
            raise RuntimeError("No connected SpaceMouse found. Connect a supported USB device.")
        self.last_tick = None
        self.report_time = -1.0
        self.motion_time = -1.0
        self._clutch_pressed = None
        self._reset_gripper_buttons()
        self.saw_release = False
        self.release_pending = False
        try:
            self.device = self.driver.open(device=devices[0], nonblocking=True,
                                           axis_convention=self.driver.AxisConvention.HID_Z_UP,
                                           button_callback=self._buttons, dof_callback=self._motion)
        except (RuntimeError, OSError, self.hid_error) as exc:
            # A removal between enumeration and open is a normal hot-plug race.
            if self.wait_for_device and devices[0] not in self.driver.get_connected_devices():
                return
            raise RuntimeError(f"Cannot open SpaceMouse: {exc} Check HID permissions and other drivers.") from exc

    def __exit__(self, *exc):
        if self.device is not None:
            self.device.close()
            self.device = None

    def _buttons(self, state, buttons):
        # Axis-only HID reports retain the driver's synthetic initial button
        # zeros. Only a real button report can establish a released clutch.
        if self.button < len(buttons):
            pressed = bool(buttons[self.button])
            if self._clutch_pressed and not pressed:
                self._release_edge_seen = True
            self._clutch_pressed = pressed
            self._buttons_released = not self._clutch_pressed and not any(buttons[:2])
            if not self._clutch_pressed:
                self.saw_release = True
                self.release_pending = True
        if len(buttons) >= 2:
            self._gripper_chord = bool(buttons[0] and buttons[1])
            if not any(buttons[:2]):
                self._gripper_armed = True

    def _motion(self, state):
        self.motion_time = state.t

    def read(self):
        """Read one sample and record any release or invalidation in arm_input_reason."""
        self.arm_input_reason = None
        self._release_edge_seen = False
        if self._driver_error:
            self.arm_input_reason = "SpaceMouse HID driver unavailable"
            return None
        if self.device is None:
            if time.monotonic() >= self.retry_at:
                self._try_connect()
            self.arm_input_reason = ("SpaceMouse awaiting first HID report" if self.connected
                                     else "SpaceMouse disconnected")
            return None

        state = self._latest_report()
        if state is None:
            return None
        now = time.perf_counter()  # Same clock as pyspacemouse HID reports.
        dt = 0 if self.last_tick is None else now - self.last_tick
        self.last_tick = now
        if self.report_time <= 0:
            self.arm_input_reason = "SpaceMouse awaiting first HID report"
            return None

        arm = self._arm_sample(state, now, dt)
        command = self._gripper_command(dt)
        if arm is None and command is None:
            return None
        if arm is None:
            arm = InputSample.stationary()
        return replace(arm, gripper_command=command, buttons_released=self._buttons_released,
                       gripper_chord=self.gripper_chord)

    def _latest_report(self):
        # Some models send separate reports for translation, rotation and buttons.
        # Drain the nonblocking HID queue so a queued release takes effect this tick.
        for _ in range(HID_DRAIN_LIMIT):
            try:
                state = self.device.read()
            except (self.hid_error, OSError) as error:
                self.arm_input_reason = f"SpaceMouse HID read failed ({error})"
                if not self.wait_for_device:
                    raise
                self.device.close()
                self.device = None
                self._reset_gripper_buttons()
                self.retry_at = time.monotonic() + 1.0
                return None
            if self.button >= len(state.buttons):
                raise ValueError(f"Button {self.button} unavailable; device has {len(state.buttons)} buttons.")
            if state.t == self.report_time:
                return state
            self.report_time = state.t

        # Queue overrun: wait for a fresh release before accepting motion.
        self.saw_release = False
        self.release_pending = False
        self._reset_gripper_buttons()
        self.last_tick = None
        self.arm_input_reason = f"SpaceMouse HID queue reached the {HID_DRAIN_LIMIT}-report drain limit"
        return None

    def _gripper_command(self, dt):
        # Coalesce fast edges within one poll to the operator's final intent.
        # A held button at startup or a delayed new close cannot acquire a grasp.
        if self._gripper_chord and not self._gripper_engaged and dt > INPUT_TIMEOUT:
            self._gripper_armed = False
        engaged = self._gripper_armed and self._gripper_chord is True
        if engaged == self._gripper_engaged:
            return None
        self._gripper_engaged = engaged
        return engaged

    def _arm_sample(self, state, now, dt):
        if self.release_pending:
            # Deliver an actual release even if a new press is already queued.
            self.release_pending = False
            observation = "released" if self._release_edge_seen else "up"
            self.arm_input_reason = f"SpaceMouse HID reported button {self.button} {observation}"
            if self._clutch_pressed:
                self.arm_input_reason += " (already pressed again)"
            return InputSample.stationary()
        if not self._clutch_pressed:
            # An idle, released SpaceMouse may send no further reports.
            if self._clutch_pressed is None:
                self.arm_input_reason = "SpaceMouse awaiting a button report"
            return InputSample.stationary() if self.saw_release else None
        # HID_Z_UP is (right, away, up). Facing the robot, UR base axes are
        # (toward the user, right, up), matching the calibrated Quest mapping.
        axes = np.array([-state.y, state.x, state.z, -state.pitch, state.roll, state.yaw])
        finite_axes = np.isfinite(axes).all()
        axes = np.clip(axes, -1, 1)
        axes[np.abs(axes) < 0.05] = 0
        # HID is event-driven. Silence while the cap is centered is expected
        # even with the button down; only a nonzero cached velocity can go stale.
        motion_age = now - self.motion_time
        if not finite_axes:
            self.arm_input_reason = "SpaceMouse reported non-finite motion axes"
        elif dt > INPUT_TIMEOUT:
            self.arm_input_reason = f"SpaceMouse poll gap {dt * 1000:.0f} ms (limit {INPUT_TIMEOUT * 1000:g} ms)"
        elif axes.any() and motion_age > INPUT_TIMEOUT:
            self.arm_input_reason = (f"SpaceMouse nonzero motion report is {motion_age * 1000:.0f} ms old "
                                     f"(limit {INPUT_TIMEOUT * 1000:g} ms)")
        if self.arm_input_reason is not None:
            self.saw_release = False
            return None
        if not self.saw_release:
            self.arm_input_reason = f"SpaceMouse waiting for a fresh button {self.button} release"
            return None
        return InputSample(axes[:3] * self.linear_speed * dt,
                           axes[3:] * self.angular_speed * dt, True)
