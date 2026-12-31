"""OnRobot RG2 on a single Quick Changer, via its Compute Box Modbus TCP server."""

import math
import threading
import time


DEFAULT_GRIP_FORCE_N = 40.0
DEFAULT_OPEN_WIDTH_MM = 75.0


def normalize_open_width_mm(width_mm):
    """Return an RG2 target width at the Compute Box's 0.1 mm resolution."""
    if not math.isfinite(width_mm) or not 0 <= width_mm <= 110.0:
        raise ValueError("RG2 open width must be between 0 and 110 mm.")
    return round(width_mm * 10) / 10


class RG2:
    """Poll measured aperture and handle button edges outside the arm's RTDE loop."""

    UNIT = 65
    # Encoder feedback can overshoot the nominal 110 mm travel at the end stop.
    # This plausibility check rejects grossly invalid words such as 0xffff.
    MAX_FEEDBACK_WIDTH_MM = 120.0
    INPUT_TIMEOUT = 0.15
    FEEDBACK_TIMEOUT = 0.30
    POWER_UNIT = 63     # The Compute Box itself, which switches the power of its tools.
    RESTART_TIME = 6.0  # An RG2 answered 3.3 s after its power was switched off and on.
    START_DELAY = 0.30  # A grip command may show up as busy only after a few polls.

    def __init__(self, host, *, port=502, force_n=DEFAULT_GRIP_FORCE_N, open_width_mm=DEFAULT_OPEN_WIDTH_MM):
        if not host or not host.strip():
            raise ValueError("Provide the RG2 Compute Box address.")
        if not 1 <= port <= 65535 or not math.isfinite(force_n) or not 3 <= force_n <= 40:
            raise ValueError("RG2 requires a valid TCP port and a gripping force from 3 to 40 N.")
        self.host, self.port = host, port
        self._force = round(force_n * 10)
        self._lock = threading.Lock()
        self.set_open_width(open_width_mm)
        self._write_gate = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._client = None
        self._width = None
        self._feedback_at = self._input_at = -math.inf
        self._status = "RG2 연결 대기"
        self._safety = False
        self._commanded_at = self._halt_until = self._restarted_at = -math.inf
        self._restart = False
        self._reset_input()

    def _reset_input(self):
        self._chord = None
        self._accepted_width_mm = None
        self._pending = None
        self._issued = None
        self._stopping = False
        self._own_motion = False

    def __enter__(self):
        if self._thread is not None:
            raise RuntimeError("RG2 session is already open.")
        try:
            from pymodbus.client import ModbusTcpClient
        except ImportError as exc:
            raise RuntimeError("Install vai_robotics/requirements-teleop.txt for RG2 support.") from exc
        self._client = ModbusTcpClient(self.host, port=self.port, timeout=0.20, retries=0)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="OnRobot RG2", daemon=True)
        self._thread.start()
        return self

    @property
    def open_width_mm(self):
        with self._lock:
            return self._open_width_mm

    def set_open_width(self, width_mm):
        """Set the target for the next open command, in 0.1 mm increments."""
        width_mm = normalize_open_width_mm(width_mm)
        with self._lock:
            self._open_width_mm = width_mm

    @property
    def width_mm(self):
        return self.recording_widths()[0]

    def recording_widths(self):
        """Sample fresh measured width and the last acknowledged Modbus target together."""
        with self._lock:
            if time.monotonic() - self._feedback_at >= self.FEEDBACK_TIMEOUT:
                return None, None
            target = self._accepted_width_mm
            return self._width, self._width if target is None else target

    @property
    def locked(self):
        """A pressed safety switch stops the RG2 until its power is switched off and on."""
        with self._lock:
            return self._safety and time.monotonic() - self._feedback_at < self.FEEDBACK_TIMEOUT

    def restart(self):
        """Switch the RG2's power off and on, which frees it from its safety stop. It must not be in use."""
        with self._lock:
            self._reset_input()
            self._restart, self._restarted_at = True, time.monotonic()

    @property
    def restarting(self):
        """Whether the RG2 may still be starting. It accepts no commands until then."""
        with self._lock:
            return self._is_restarting(time.monotonic())

    def _is_restarting(self, now):
        return now - self._restarted_at < self.RESTART_TIME

    @property
    def status(self):
        with self._lock:
            if self._width is not None and time.monotonic() - self._feedback_at >= self.FEEDBACK_TIMEOUT:
                return "RG2 피드백 지연"
            return self._status

    def update(self, chord):
        """Supply both-button state every tick in REAL, or None to revoke control."""
        now = time.monotonic()
        with self._lock:
            if (chord is None or self._safety or self._stop.is_set() or self._is_restarting(now) or
                    now - self._feedback_at >= self.FEEDBACK_TIMEOUT):
                self._reset_input()
                return
            if now - self._input_at >= self.INPUT_TIMEOUT:
                self._reset_input()
            self._input_at = now
            if chord and self._chord is False:
                self._pending = (True, 0)
            elif not chord and self._chord is True:
                # Release opens only after this session actually sent a close.
                self._pending = (False, round(self._open_width_mm * 10)) if self._issued is True else None
            self._chord = bool(chord)

    def drive(self, closed):
        """Supply the wanted state every tick from a program. Unlike a button, it also applies the first state."""
        now = time.monotonic()
        with self._lock:
            if (self._safety or self._stop.is_set() or self._is_restarting(now) or
                    now - self._feedback_at >= self.FEEDBACK_TIMEOUT):
                self._reset_input()
                return
            if now - self._input_at >= self.INPUT_TIMEOUT:
                self._reset_input()
            self._input_at = now
            closed = bool(closed)
            if closed != self._chord:
                self._pending = closed, 0 if closed else round(self._open_width_mm * 10)
                self._chord = closed
                self._halt_until = -math.inf

    def stop(self):
        """Revoke control and interrupt travel that this session started."""
        with self._lock:
            now = time.monotonic()
            if self._own_motion or now - self._commanded_at < self.START_DELAY:
                self._halt_until = now + self.START_DELAY
            self._reset_input()

    def wait_for_writes(self):
        """After update(None), drain an in-flight command during a mode change."""
        with self._write_gate:
            pass

    def _command_for_feedback(self, width, flags):
        busy = bool(flags & 1)
        now = time.monotonic()
        with self._lock:
            self._width = width / 10
            self._feedback_at = now
            self._safety = bool(flags & 0x7c)  # S1/S2 pushed, triggered, or safety error.
            self._status = f"RG2 {self._width:.1f} mm"
            if self._safety:
                self._status += f" · 안전 스위치 (0x{flags:04x})"
            if busy and now < self._halt_until:
                self._reset_input()
                return 2, [8]
            if self._safety or self._stop.is_set() or now - self._input_at >= self.INPUT_TIMEOUT:
                self._reset_input()
                return
            if not busy:
                self._own_motion = self._stopping = False
            if self._pending is None:
                return
            if busy:
                # A busy RG2 ignores new grip targets. Stop only our own travel,
                # then send the latest requested direction once idle.
                if not self._own_motion or self._stopping:
                    return
                self._stopping = True
                return 2, [8]
            self._issued, target_width = self._pending
            self._pending = None
            self._own_motion = True
            self._commanded_at = now
            # Force (0.1 N), width (0.1 mm), grip in the same reference as 267.
            return 0, [self._force, target_width, 1]

    def _poll(self):
        with self._lock:
            restart, self._restart = self._restart, False  # Never repeated, even if it fails.
        if restart:
            result = self._client.write_register(0, 2, device_id=self.POWER_UNIT)
            if result.isError():
                raise OSError(f"RG2 restart failed: {result}")
        # FC3, actual width (aluminum finger spacing in tenths of mm) and status.
        feedback = self._client.read_holding_registers(267, count=2, device_id=self.UNIT)
        if feedback.isError() or len(feedback.registers) != 2:
            raise OSError(f"RG2 feedback failed: {feedback}")
        width, flags = feedback.registers
        if not 0 <= width <= 10 * self.MAX_FEEDBACK_WIDTH_MM:
            raise OSError(f"Invalid RG2 actual width: {width / 10:.1f} mm")
        with self._write_gate:
            command = self._command_for_feedback(width, flags)
            if command is not None:
                address, values = command
                result = self._client.write_registers(address, values, device_id=self.UNIT)
                if result.isError():
                    raise OSError(f"RG2 command failed: {result}")
                with self._lock:
                    if self._chord is not None:
                        self._accepted_width_mm = values[1] / 10 if address == 0 else None

    def _disconnect(self, reason):
        with self._lock:
            self._reset_input()
            self._width = None
            self._feedback_at = -math.inf
            self._status = reason
        self._client.close()

    def _run(self):
        from pymodbus.exceptions import ModbusException

        try:
            while not self._stop.is_set():
                try:
                    self._poll()
                except (OSError, ModbusException) as error:
                    # Never replay an unacknowledged write after reconnect.
                    self._disconnect(f"RG2 연결 오류 · {error}")
                    self._stop.wait(1.0)
                else:
                    self._stop.wait(0.04)
        finally:
            self._disconnect("RG2 연결 종료")

    def close(self):
        if self._thread is not None:
            self._stop.set()
            self.update(None)
            self._thread.join()
            self._thread = None

    def __exit__(self, *exc):
        self.close()
