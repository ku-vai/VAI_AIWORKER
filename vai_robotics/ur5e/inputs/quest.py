"""Map the tracked Quest controller to clutched UR base-frame deltas."""

from dataclasses import replace
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.core.quest import ControllerMapper, QuestControllerServer, create_self_signed_certificate
from ..teleop_types import INPUT_TIMEOUT, InputSample


DEFAULT_CERT_DIR = Path(__file__).resolve().parents[3] / ".cache" / "quest"
DEFAULT_REVERSE_XY = True
TRIGGER_PRESS = 0.65
TRIGGER_RELEASE = 0.35


class QuestInput:
    """One controller; facing yaw is taken from the first tracked, released frame."""

    def __init__(self, host, port=8443, hand="right", cert_dir=None, profile=None):
        self.host = host
        self.port = port
        self.hand = hand
        self.gripper_button_label = "오른손 트리거" if hand == "right" else "왼손 트리거"
        self.gripper_chord = None
        self.reverse_xy = DEFAULT_REVERSE_XY
        self.cert_dir = cert_dir or DEFAULT_CERT_DIR
        self.mapper = ControllerMapper(tracked_hand=hand, timeout_s=INPUT_TIMEOUT,
                                       scale=1.0, max_translation_m=None)
        self.receiver = None
        self.reference = {hand: np.eye(4)}
        self.previous_pose = None
        self.last_received = None
        self.waiting_for_release = False
        self._release_after = -float("inf")
        self._button_frame = None
        self._face_buttons = {}
        self.recording_action = None
        if profile is not None:
            self.mapper.set_intent_profile(profile["matrices"], profile["profile_id"])

    def __enter__(self):
        if self.host in ("0.0.0.0", "::", "[::]"):
            raise ValueError("Set --quest-host to the operator PC's LAN IP address.")
        cert, key = create_self_signed_certificate(self.cert_dir, self.host)
        self.receiver = QuestControllerServer(self.host, self.port, cert, key).start()
        self.mapper.reset()
        self.gripper_chord = None
        self.previous_pose = self.last_received = None
        self.waiting_for_release = False
        self._face_buttons.clear()
        self._button_frame = self.recording_action = None
        print(f"Quest Browser: {self.receiver.url}  |  {self.hand} grip  |  certificate: {cert}", flush=True)
        return self

    def __exit__(self, *exc):
        self.receiver.close()

    def require_fresh_release(self):
        """Discard the previous gesture and wait for a new, tracked grip release."""
        self._release_after = time.monotonic()
        self.mapper.require_release()
        self.previous_pose = None
        self.gripper_chord = None
        self._face_buttons.clear()
        self.recording_action = None

    def set_reverse_xy(self, enabled):
        if enabled != self.reverse_xy:
            self.reverse_xy = enabled
            self.require_fresh_release()

    def read(self):
        self.recording_action = None
        frame = self.receiver.latest()
        if frame is not None and frame["received_at"] <= self._release_after:
            frame = None
        if frame is not None:
            received = frame["received_at"]
            if self.last_received is not None and received - self.last_received > INPUT_TIMEOUT:
                self.mapper.require_release()
                self.gripper_chord = None
                self._face_buttons.clear()
            self.last_received = received
        result = self.mapper.update(frame, self.reference, enabled=True, independent_triggers=True)
        self.waiting_for_release = result["state"] == "WAIT_RELEASE"
        trigger = result["triggers"].get(self.hand)
        if trigger is None:
            self.gripper_chord = None
            self.previous_pose = None
            self._face_buttons.clear()
            return None

        self._read_face_buttons(frame)
        previous_trigger = self.gripper_chord
        # A held trigger at startup or after tracking loss needs a release before it can close.
        if trigger <= TRIGGER_RELEASE:
            self.gripper_chord = False
        elif trigger >= TRIGGER_PRESS and previous_trigger is not None:
            self.gripper_chord = True
        command = None
        if previous_trigger is not None and self.gripper_chord != previous_trigger:
            command = self.gripper_chord
        arm = self._arm_sample(result["targets"].get(self.hand))
        return replace(arm, gripper_command=command, gripper_chord=self.gripper_chord,
                       buttons_released=not arm.enabled and self.gripper_chord is False)

    def _read_face_buttons(self, frame):
        key = frame["session_id"], frame["origin_id"], frame["seq"]
        if key == self._button_frame:
            return
        self._button_frame = key
        buttons = frame.get("buttons")
        for hand, name, action in (("right", "a", "home"), ("left", "x", "toggle"), ("left", "y", "discard")):
            tracking = frame["hands"].get(hand, {})
            side = buttons.get(hand) if isinstance(buttons, dict) else None
            pressed = side.get(name) if isinstance(side, dict) else None
            tracked = isinstance(tracking, dict) and tracking.get("valid") is True and tracking.get("emulated") is False
            if not tracked or type(pressed) is not bool:
                self._face_buttons.pop(name, None)
                continue
            if pressed and self._face_buttons.get(name) is False and self.recording_action is None:
                self.recording_action = action
            self._face_buttons[name] = pressed

    def _arm_sample(self, target):
        previous = self.previous_pose
        self.previous_pose = target
        if target is None or previous is None:
            return InputSample.stationary(enabled=target is not None)
        relative = target[:3, :3] @ previous[:3, :3].T
        translation = target[:3, 3] - previous[:3, 3]
        rotation = Rotation.from_matrix(relative).as_rotvec()
        if self.reverse_xy:
            # A half turn about base Z rotates both the displacement and the rotation axis.
            translation[:2] *= -1
            rotation[:2] *= -1
        return InputSample(translation, rotation, True)
