"""What the camera alignment window and its page for a phone show."""

import time
from dataclasses import dataclass, field

import numpy as np

from .camera_alignment import SAME_POSE_DEG, TOLERANCE_DEG, TOLERANCE_MM, Correction


STALE_S = 2.
STALE = "영상이 끊겼습니다. 녹화 창이 열려 있는지 확인하세요."
# Attribute of Correction, unit, tolerance, and what to do for a positive and a negative value.
ROWS = (
    ("pan_right_deg", "°", TOLERANCE_DEG, "→ 오른쪽으로 돌리기", "← 왼쪽으로 돌리기", "좌우 방향"),
    ("tilt_up_deg", "°", TOLERANCE_DEG, "↑ 위를 보게 들기", "↓ 아래를 보게 숙이기", "위아래 방향"),
    ("roll_clockwise_deg", "°", TOLERANCE_DEG, "↻ 시계 방향으로 기울이기", "↺ 반시계 방향으로 기울이기", "기울기"),
    ("right_mm", "mm", TOLERANCE_MM, "→ 오른쪽으로 옮기기", "← 왼쪽으로 옮기기", "좌우 위치"),
    ("up_mm", "mm", TOLERANCE_MM, "↑ 위로 올리기", "↓ 아래로 내리기", "높이"),
    ("forward_mm", "mm", TOLERANCE_MM, "앞으로 밀기", "뒤로 당기기", "앞뒤 위치"),
)


def instruction(correction, row):
    """Return what to do, the amount, and whether that direction is already right."""
    name, unit, tolerance, positive, negative, _ = row
    value = getattr(correction, name)
    done = abs(value) <= tolerance
    amount = f"{abs(value):.1f}{unit}" if unit == "°" else f"{abs(value):.0f} {unit}"
    return ("맞음" if done else positive if value > 0 else negative), amount, done


@dataclass
class Reading:
    image: np.ndarray
    outline: np.ndarray | None = None  # where the arm would be if the camera were in its place
    correction: Correction | None = None
    off_start_deg: float = 0.
    error: str = ""
    at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class Guide:
    """Texts for one reading. The tone is good, adjust or error, and each row is (name, what to do, amount, done)."""

    state: str
    note: str
    tone: str
    rows: tuple = ()
    shift: str = ""
    brightness: str = ""


def describe(reading, demonstration):
    brightness = f"영상 밝기: 시연 {demonstration.image.mean():.0f}, 지금 {reading.image.mean():.0f}"
    correction = reading.correction
    if reading.error or correction is None:
        return Guide("잴 수 없음", reading.error or "영상에서 로봇 윤곽을 찾지 못했습니다. 영상 속 로봇이 초록 선에 가까워지도록 "
                                                "카메라를 크게 옮겨 주세요.", "error", brightness=brightness)
    exact = reading.off_start_deg <= SAME_POSE_DEG
    note = "" if exact else (f"팔이 시연의 시작 자세에서 {reading.off_start_deg:.0f}° 벗어나 있어 1 cm, 1° 정도 틀릴 수 있습니다. "
                             "마지막에는 시작 자세(A 버튼)로 보내고 맞추세요.")
    if correction.aligned:
        state, tone = ("시연과 같습니다", "good") if exact else ("거의 맞습니다", "adjust")
    else:
        state, tone, note = "카메라를 옮겨 주세요", "adjust", note or "차이가 큰 것부터 하나씩 맞추면 됩니다."
    return Guide(state, note, tone, tuple((row[-1], *instruction(correction, row)) for row in ROWS),
                 f"테이블이 화면에서 {correction.shift_px:.1f}픽셀 어긋나 있습니다.", brightness)


def describe_return(arm):
    """Return the caption of the button for the start pose, the action it asks for or None, and a note.

    `arm` is the state that the recording window publishes, or None if there is no such window.
    """
    if arm is None:
        return "시작 자세로 이동", None, "녹화 창이 열려 있을 때 쓸 수 있습니다."
    note = arm["message"].replace("Initial pose", "시작 자세")
    if arm["phase"] != "idle":
        return "이동 중지", "cancel_home", note
    if arm["dry_run"]:
        return "시작 자세로 이동", None, "녹화 창에서 REAL RUN을 켜면 쓸 수 있습니다."
    return "시작 자세로 이동", "home", note or "그리퍼를 먼저 열고 팔이 움직입니다."


def describe_cameras(state):
    """Return what is wrong with the cameras, or None if they work, and whether the button to reconnect can be used."""
    if state is None or state["connected"]:
        return None, False
    return state["message"], not state["busy"]


def draw(reading, demonstration, *, compare=False):
    """Draw where the arm belongs on the image, and optionally the demonstration's image over it."""
    import cv2

    image = reading.image.copy()
    if compare:
        image = cv2.addWeighted(image, .5, demonstration.image, .5, 0)
    if reading.outline is not None:
        contours, _ = cv2.findContours(reading.outline.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(image, [contour for contour in contours if len(contour) >= 40], -1, (76, 230, 138), 2)
    return image
