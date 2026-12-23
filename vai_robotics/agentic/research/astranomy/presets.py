"""Astranomy experiment conditions shared by SG2 SIM and the official RoboLab runner."""
from dataclasses import asdict, dataclass, replace
from typing import Optional

from ..protocol import HEIGHT, HZ, WIDTH

REPORT = "https://research.nvidia.com/labs/srl/projects/astranomy/"
REVISION = "364f1b8888b6e15f45a87bc918f815cc5ac845ab"
REPOSITORY = f"https://github.com/NVlabs/RoboLab/tree/{REVISION}/policies/ai_native"
SEEDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class Preset:
    id: str
    label: str
    policy: str = "direct"
    action: str = "eef"
    horizon: tuple[int, int] = (3, 15)
    offsets: tuple[int, ...] = (14, 7, 0)
    geometry: str = "gripper_camera_geometry_prompt"
    text: str = "none"
    visual: str = "sampled"
    persistent: bool = False
    planning: str = "off"
    feedback: bool = False
    tools: bool = False
    instruction: str = "default"
    effort: str = "medium"
    model: str = "gpt-6-astra"

    @property
    def local(self):
        # Policy conditions implemented by both local robot adapters.
        return (self.action in ("eef", "relative_eef", "delta_eef") and not self.tools
                and self.instruction == "default" and self.model == "gpt-6-astra")

    def spec(self):
        return {**asdict(self), "local": self.local, "control_hz": HZ, "image_size": [WIDTH, HEIGHT],
                "source": REPORT, "revision": REVISION}


DIRECT = Preset("direct", "Direct · 기본")
AGENTIC = Preset("agentic", "Agentic · 전체 이력", policy="agentic", horizon=(1, 5),
                 offsets=(0,), text="full", visual="full", persistent=True, planning="explicit", feedback=True)
REPLAY = replace(AGENTIC, persistent=False)
PRESETS = {p.id: p for p in (
    DIRECT,
    replace(DIRECT, id="direct-now", label="Direct · 현재만", offsets=(0,)),
    replace(DIRECT, id="direct-wide", label="Direct · 2초 3시점", offsets=(29, 14, 0)),
    replace(DIRECT, id="direct-dense", label="Direct · 2초 5시점", offsets=(29, 21, 14, 7, 0)),
    replace(DIRECT, id="direct-long", label="Direct · 긴 동작 묶음", horizon=(16, 32)),
    replace(DIRECT, id="direct-legacy", label="Direct · 초기 설정", horizon=(1, 15)),
    replace(DIRECT, id="direct-base", label="Direct · 기하 정보 없음", geometry="baseline"),
    replace(DIRECT, id="direct-gripper", label="Direct · 그리퍼 기하만", geometry="gripper_geometry_prompt"),
    replace(DIRECT, id="direct-camera", label="Direct · 카메라 기하만", geometry="camera_geometry_prompt"),
    replace(DIRECT, id="direct-relative", label="Direct · 현재 위치 기준 EEF", action="relative_eef"),
    replace(DIRECT, id="direct-delta", label="Direct · 직전 목표 기준 EEF", action="delta_eef"),
    replace(DIRECT, id="direct-xhigh", label="Direct · xhigh", effort="xhigh"),
    replace(DIRECT, id="direct-joint", label="Direct · 절대 관절", action="jointpos"),
    replace(DIRECT, id="direct-joint-relative", label="Direct · 상대 관절", action="relative_jointpos"),
    replace(DIRECT, id="direct-joint-delta", label="Direct · 관절 증분", action="delta_jointpos"),
    replace(DIRECT, id="direct-bspline", label="Direct · 관절 B-spline", action="bspline_jointpos", horizon=(6, 15)),
    replace(DIRECT, id="direct-vague", label="Direct · 모호한 지시", instruction="vague"),
    replace(DIRECT, id="direct-sol", label="Direct · GPT-6 Sol", model="gpt-6-sol"),
    replace(DIRECT, id="direct-luna", label="Direct · GPT-6 Luna", model="gpt-6-luna"),
    replace(DIRECT, id="direct-opus", label="Direct · Claude Opus 5.5", model="claude-opus-5-5"),
    AGENTIC,
    replace(REPLAY, id="agentic-text", label="Agentic · 이전 텍스트만", visual="current"),
    replace(REPLAY, id="agentic-visual", label="Agentic · 이전 이미지만", text="none"),
    replace(REPLAY, id="agentic-recent-images", label="Agentic · 전체 텍스트와 최근 이미지",
            visual="sampled", offsets=(30, 15, 0)),
    replace(REPLAY, id="agentic-recent", label="Agentic · 최근 텍스트와 이미지",
            text="sampled", visual="sampled", offsets=(30, 15, 0)),
    replace(AGENTIC, id="agentic-base", label="Agentic · 기하 정보 없음", geometry="baseline"),
    replace(AGENTIC, id="agentic-no-plan", label="Agentic · 계획 지시 생략", planning="off"),
    replace(AGENTIC, id="agentic-discourage", label="Agentic · 계획 억제", planning="discourage"),
    replace(AGENTIC, id="agentic-no-feedback", label="Agentic · 오차 피드백 없음", feedback=False),
    replace(AGENTIC, id="agentic-joint", label="Agentic · 절대 관절", action="joint"),
    replace(AGENTIC, id="agentic-tools", label="Agentic · 도구 허용", tools=True),
    replace(AGENTIC, id="agentic-vague", label="Agentic · 모호한 지시", instruction="vague"),
    replace(AGENTIC, id="agentic-demo", label="Agentic · 시범 영상", instruction="video"),
    Preset("orchestrated", "Orchestrated · Cosmos3 + Astra", policy="orchestrated", action="cosmos",
           horizon=(1, 15), offsets=(0,), text="bounded", visual="current", persistent=True),
)}


ARM_IDS = frozenset(("direct", "direct-now", "direct-xhigh", "agentic", "agentic-text",
                     "agentic-visual", "agentic-no-plan", "agentic-discourage", "agentic-no-feedback"))


def local_preset(name: Optional[str], mode: str, scene: str):
    if name is None:
        return None
    p = PRESETS.get(name) if isinstance(name, str) else None
    simulated = mode == "sim" and scene in ("shirt", "robolab")
    physical = mode == "real" and scene == "arm" and p and p.id in ARM_IDS
    if not p or not p.local or not (simulated or physical):
        raise ValueError("현재 환경에서 지원하지 않는 Astranomy 프리셋입니다.")
    return p


DESCRIPTIONS = {
    "direct": "현재와 7·14스텝 전의 이미지와 로봇 상태를 보고 한 번에 3~15개 목표를 보냅니다.",
    "agentic": "작업 내 이전 이미지와 응답을 모두 보고 한 번에 목표 하나를 1~5스텝 실행합니다.",
    "direct-now": "현재 이미지와 로봇 상태만 사용합니다.",
    "direct-wide": "현재와 14·29스텝 전의 관측을 사용합니다.",
    "direct-dense": "현재와 7·14·21·29스텝 전의 관측을 사용합니다.",
    "direct-long": "한 번에 16~32개 목표를 보냅니다.",
    "direct-legacy": "한 번에 1~15개 목표를 보냅니다.",
    "direct-base": "카메라와 그리퍼의 기하 정보를 생략합니다.",
    "direct-gripper": "그리퍼 기하 정보만 추가합니다.",
    "direct-camera": "카메라 보정 정보만 추가합니다.",
    "direct-relative": "각 목표를 현재 측정한 집게 위치에 대한 변위로 지정합니다.",
    "direct-delta": "각 목표를 직전 목표 위치에 대한 변위로 지정합니다.",
    "direct-xhigh": "모델에 xhigh 추론 강도를 요청합니다.",
    "agentic-text": "현재 이미지와 이전 응답을 사용합니다.",
    "agentic-visual": "이전 응답을 제외하고 추론 시점의 이미지를 모두 사용합니다.",
    "agentic-recent-images": "현재와 15·30스텝 전 이미지에 모든 이전 응답을 추가합니다.",
    "agentic-recent": "현재와 15·30스텝 전 이미지에 각 과거 시점의 최근 응답을 추가합니다.",
    "agentic-base": "카메라와 그리퍼의 기하 정보를 생략합니다.",
    "agentic-no-plan": "모델에게 계획 작성을 요청하는 문구를 생략합니다.",
    "agentic-discourage": "측정과 관찰 결과만 보고하도록 요청합니다.",
    "agentic-no-feedback": "직전 목표와 실제 위치의 오차 피드백을 생략합니다.",
}
