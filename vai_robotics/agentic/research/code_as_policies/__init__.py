"""Generate a program and synthesize missing functions recursively."""

from ..profiles import Profile, enum, flag, number


def controls(scene):
    fields = {
        "hierarchical": flag("누락된 함수 생성", True),
        "helper_depth": number("함수 생성 깊이", 5, 1, 8),
        "max_calls": number("최대 코드 생성 호출", 24, 1, 100),
        "repairs": number("오류 수정 시도", 0, 0, 4),
    }
    if scene == "tabletop":
        fields.update(
            few_shot=flag("공개 예시 프롬프트", True),
            generation=enum(
                "코드 생성 방식", "structured", structured="구조화 응답", completion="원본 Completion 형식"
            ),
        )
    return fields


PROFILE = Profile(
    "code-as-policies",
    "Code as Policies",
    "https://code-as-policies.github.io/",
    "Google CaP · Interactive Demo",
    "code-davinci-002",
    "모델이 관측과 제어 API를 조합해 Python 프로그램을 작성하고 필요한 함수를 생성합니다.",
    "cap-demo",
    controls,
    "공개 데모의 프롬프트와 로봇 자산을 사용합니다. 코드는 격리된 로컬 커널에서 실행하며 동작은 공통 물리 제어기를 거칩니다.",
)
