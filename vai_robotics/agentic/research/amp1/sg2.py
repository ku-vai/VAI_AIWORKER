"""One AMP1 policy for both SG2 backends. Camera choices belong to the trial."""

from .local import prompt, schema
from .presets import REPORT

__all__ = ["camera_views", "prompt", "schema", "spec"]

WRIST_CAMERAS = ("wrist_left", "wrist_right")


def camera_views(primary, wrist_cameras=None):
    """Freeze the allowlist. The agent chooses what to request and in which order."""
    if wrist_cameras is not None and (
        not isinstance(wrist_cameras, list)
        or any(name not in WRIST_CAMERAS for name in wrist_cameras)
        or len(wrist_cameras) != len(set(wrist_cameras))
    ):
        raise ValueError("손목 카메라는 왼쪽과 오른쪽을 중복 없이 선택하세요.")
    selected = WRIST_CAMERAS if wrist_cameras is None else wrist_cameras
    return [primary, *(name for name in WRIST_CAMERAS if name in selected and name != primary)]


def spec(p):
    return dict(
        source=REPORT,
        python=True,
        horizon=p.horizon,
        **p.sensors(),
        views=["head", *WRIST_CAMERAS],
        frame="sg2_control",
        wrist_cameras=WRIST_CAMERAS,
        description=p.describe(),
    )
