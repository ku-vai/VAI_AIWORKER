"""AMP1 Fig. 5C image conditions. One mapping drives native exports and interactive sessions."""

from dataclasses import dataclass

from .local import names
from .policy import REVISION, SYSTEM_SHA256

REPORT = "https://apple-aiml-research.github.io/ml-amp/"


@dataclass(frozen=True)
class Preset:
    id: str
    condition: str
    apple_harness: str
    effort: str = "high"
    policy: str = "amp1"
    horizon: tuple[int, int] = (1, 8)
    local: bool = True

    @property
    def label(self):
        return f"Apple AMP1 · {self.condition}"

    @property
    def calibration(self):
        return "+C" in self.condition

    @property
    def depth(self):
        return "+D" in self.condition

    @property
    def perception(self):
        return "+T" in self.condition

    def sensors(self):
        return {
            "condition": self.condition,
            "harness": self.apple_harness,
            "revision": REVISION,
            "system_sha256": SYSTEM_SHA256[self.apple_harness],
            "calibration": self.calibration,
            "depth": self.depth,
            "perception": self.perception,
            "observation_mode": "requested",
            "tools": names(),
        }

    def describe(self):
        return {
            "RGB": "RGB 이미지를 조회합니다.",
            "RGB+C": "RGB와 카메라 내부·외부 보정값을 조회합니다.",
            "RGB+C+D": "RGB, 보정값, 깊이와 3D 포인트 클라우드를 조회합니다.",
            "RGB+C+D+T": "RGB, 보정값과 깊이에 물체 분할, 추적, 장면 편집 도구를 추가합니다.",
        }[self.condition]

    def spec(self):
        return dict(
            id=self.id,
            label=self.label,
            policy=self.policy,
            effort=self.effort,
            local=True,
            horizon=self.horizon,
            source=REPORT,
            history_mode="tool_transcript",
            action="tcp_waypoints",
            python=True,
            **self.sensors(),
            description=self.describe() + " 에이전트가 관측을 요청하고 양손 경로를 검사·실행합니다.",
        )


PRESETS = {
    p.id: p
    for p in (
        Preset("amp1", "RGB+C+D+T", "amp1_basic"),
        Preset("amp1-rgbd", "RGB+C+D", "amp1_basic_noperc"),
        Preset("amp1-calibrated", "RGB+C", "amp1_basic_rgb_only"),
        Preset("amp1-rgb", "RGB", "amp1_basic_noperc_rgb_only_nocal"),
    )
}


def recorded_condition(record):
    """Retain the meaning of old SG2 runs saved before all four conditions were selectable."""
    meta = record.get("amp1") or {}
    if meta.get("condition"):
        return meta["condition"]
    if record.get("preset") == "amp1-rgb":
        return "RGB"
    if record.get("preset") == "amp1":
        if meta.get("harness") == "amp1_basic":
            return "RGB+C+D+T"
        if record.get("scene") == "shirt" and (meta.get("depth") or meta.get("harness") == "sg2_rgbd"):
            return "RGB+C+D"
    return None
