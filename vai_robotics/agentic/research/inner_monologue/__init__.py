"""Language feedback ablations for closed-loop planning."""

from ..profiles import Profile, enum, flag, number


def controls(scene):
    fields = {
        "feedback": enum(
            "피드백",
            "scene",
            objects="물체 목록",
            success="물체 + 직전 성공 여부",
            scene="물체 + 달성한 하위 목표",
            both="물체 + 성공 여부 + 하위 목표",
        ),
        "max_decisions": number("최대 계획 단계", 15, 1, 100),
    }
    if scene == "tabletop":
        fields.update(
            few_shot=flag("논문 예시 사용", True),
            generation=enum(
                "계획 생성 방식", "structured", structured="구조화 응답", completion="논문 대화 문장 이어쓰기"
            ),
            threshold_mm=number("성공 피드백 반경 (mm)", 40, 5, 100),
            place_noise_mm=number("놓기 위치 표준편차 (mm)", 20, 0, 50),
        )
    return fields


PROFILE = Profile(
    "inner-monologue",
    "Inner Monologue",
    "https://innermonologue.github.io/",
    "Inner Monologue · Simulated Tabletop",
    "InstructGPT 1.3B",
    "실행 뒤 성공 여부나 달성한 목표를 말로 전달해 매 단계 계획을 갱신합니다.",
    "matching",
    controls,
    "논문의 피드백과 잡음 조건을 적용합니다. 집기 모델은 논문 전용 모델과 학습 데이터가 다른 Google SayCan 공개 가중치입니다.",
)
