"""Read paired RGB observations from two local RealSense devices."""

from contextlib import ExitStack
import time

import numpy as np


IMAGE_SHAPE = 480, 640, 3


def _select(devices, role, model, serial):
    if serial is not None:
        if serial in devices:
            return serial
        raise RuntimeError(f"{role} camera {serial!r} not found. Connected devices: {devices}")
    matches = [s for s, name in devices.items() if model.lower() in name.lower()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {model} for {role}. Specify {role}_serial. Connected devices: {devices}")
    return matches[0]


class RealSenseCameras:
    """Open a front D435i and a wrist D405, or explicitly select each by serial."""

    def __init__(self, front_serial=None, wrist_serial=None, wrist_exposure_ms=None):
        self._requested = {"front": front_serial, "wrist": wrist_serial}
        self._wrist_exposure_ms = wrist_exposure_ms  # None leaves automatic exposure on
        self._pipes = {}

    def __enter__(self):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("Install pyrealsense2 in this Python environment for USB cameras.") from exc

        context = rs.context()
        hardware = {d.get_info(rs.camera_info.serial_number): d
                    for d in context.query_devices() if d.supports(rs.camera_info.serial_number)}
        devices = {s: d.get_info(rs.camera_info.name) for s, d in hardware.items()}
        self.serials = {role: _select(devices, role, model, self._requested[role])
                        for role, model in (("front", "D435i"), ("wrist", "D405"))}
        if self.serials["front"] == self.serials["wrist"]:
            raise RuntimeError("Select two distinct RealSense serial numbers for front and wrist.")

        self.fps, self._last, self._resources = {}, {}, ExitStack()
        with ExitStack() as stack:
            pipes = {}
            for role, serial in self.serials.items():
                pipe = rs.pipeline(context)
                usb = rs.camera_info.usb_type_descriptor
                usb2 = hardware[serial].supports(usb) and hardware[serial].get_info(usb).startswith("2")
                for fps in ((15,) if usb2 else (30, 15)):
                    config = rs.config()
                    config.enable_device(serial)
                    config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, fps)
                    try:
                        pipe.start(config)
                    except RuntimeError as exc:
                        if fps == 15:
                            raise RuntimeError(f"Cannot start {role} camera {serial} at 640x480 RGB. "
                                               f"Check USB access and close other camera apps. {exc}") from exc
                    else:
                        break
                stack.callback(pipe.stop)
                if role == "wrist" and self._wrist_exposure_ms is not None:
                    sensor = hardware[serial].first_depth_sensor()  # The D405 takes its colour image with this sensor.
                    stack.callback(sensor.set_option, rs.option.enable_auto_exposure, 1)
                    sensor.set_option(rs.option.enable_auto_exposure, 0)
                    sensor.set_option(rs.option.exposure, 1000 * self._wrist_exposure_ms)
                    sensor.set_option(rs.option.gain, 16)
                pipes[role], self.fps[role] = pipe, fps
                # Wait for each device to start before timing the paired observations.
                self._read(role, pipe, 5000)
            self._pipes = pipes
            self._resources = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self._pipes.clear()
        self._resources.close()

    def reopen(self):
        """Find and start both cameras again after a USB disconnect, with the same settings."""
        try:
            self.__exit__()
        except RuntimeError:
            pass  # A device that is gone cannot be stopped.
        self.__enter__()

    def _read(self, role, pipe, timeout_ms):
        try:
            color = pipe.wait_for_frames(timeout_ms).get_color_frame()
        except RuntimeError as exc:
            raise RuntimeError(f"No fresh {role} frame. Check camera {self.serials[role]}. {exc}") from exc
        if not color or color.get_frame_number() <= self._last.get(role, -1):
            raise RuntimeError(f"Missing or stale {role} RGB frame from {self.serials[role]}.")
        self._last[role] = color.get_frame_number()
        return color

    def snapshot(self):
        """Discard queued frames after inference and return independent RGB arrays."""
        if not self._pipes:
            raise RuntimeError("Open RealSenseCameras as a context manager first.")
        for pipe in self._pipes.values():
            pipe.poll_for_frames()
        start = time.monotonic()
        images = {}
        for role, pipe in self._pipes.items():
            color = self._read(role, pipe, 1000)
            rgb = np.asarray(color.get_data())
            if rgb.shape != IMAGE_SHAPE or rgb.dtype != np.uint8:
                raise RuntimeError(f"Invalid {role} frame. Expected 640x480 RGB8.")
            images[role] = rgb.copy()
        if time.monotonic() - start > .25:
            raise RuntimeError("Stale RealSense pair. Check USB bandwidth and camera connectivity.")
        return images
