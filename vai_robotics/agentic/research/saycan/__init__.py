"""Language likelihood times grounded skill affordance."""

from ..profiles import Profile, enum, flag, number


def controls(scene):
    fields = {
        "scoring": enum("언어 점수", "auto", auto="모델별 기본", logprobs="후보별 로그 확률", rank="모델 점수"),
        "fusion": enum(
            "후보 선택 기준",
            "product",
            product="언어 × 실행 가능성",
            language="언어만",
            affordance="실행 가능성만",
        ),
        "affordance_weight": number("실행 가능성 지수", 1.0, 0, 3, 0.1),
        "done_prior": number("종료 후보 가중치", 0.2, 0, 1, 0.01),
        "max_decisions": number("최대 선택 횟수", 5, 1, 100),
    }
    if scene == "tabletop":
        fields.update(
            describe_objects=flag("언어 모델에 물체 목록 제공", False),
            plan_first=flag("전체 순서 선택 후 실행", True),
        )
    else:
        fields.update(candidates=number("매 단계 동작 후보 수", 4, 2, 8))
    return fields


PROFILE = Profile(
    "saycan",
    "SayCan",
    "https://say-can.github.io/",
    "Google SayCan · Robot Pick & Place",
    "text-davinci-002",
    "언어 적합도와 현재 가능한 동작의 점수를 결합해 다음 기술을 선택합니다.",
    "saycan-demo",
    controls,
    "공개 데모의 후보 점수식과 집기 가중치를 사용합니다. ViLD 물체 검출은 시뮬레이터의 물체 목록으로 대체합니다.",
)
