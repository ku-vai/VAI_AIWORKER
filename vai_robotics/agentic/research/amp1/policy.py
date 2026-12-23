"""The Apple AMP1 model interface. Neither the device nor the task chooses the prompt."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

REVISION = "d887c5f2accb258a633cd6d3db308adc677a7a27"

# Lock the assembled prompt including the SDK manual and the condition-specific
# overlays, not only the file called amp1.md. A dirty checkout must not silently
# become a different experiment, even if HEAD still points at the pinned commit.
TEMPLATE_SHA256 = "04e143d8719b16731e2eacc5c2f268239c674591f0c343b9763aab7acb8a083d"
SYSTEM_SHA256 = {
    "amp1_basic": "c8eec4a9f5fbc19a9732976e9f72eb6176842a99c2bf828305e8084ce18d14ee",
    "amp1_basic_noperc": "33ce42ce1cff90b4827dcbb43851a422e4d80ef755769a6f3c7267fe5ec1cc2a",
    "amp1_basic_rgb_only": "b8523ef2a0ec6f5aa273c00cbda0fa5bcfe20ab3a2d253b751fa2edbb604c723",
    "amp1_basic_noperc_rgb_only_nocal": "40acfde773dd75db5e122f2cbc304a94c2855d941367d89cb56505f259db1468",
}
FIRST_SHA256 = "4a9f31afa5e9689a91629895d54ee1fc4632a4a1c718aef4dfea3f49e42e67f2"
TOOLS_SHA256 = "61534a7a9ece3515b1ede832a5ad65e5aa0b2338b4bae8b1537715220aad1ad0"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Policy:
    system: str
    opening: list
    tools: list
    sdk: Path
    metadata: dict

    def verify(self, messages, tools):
        expected = [{"role": "system", "content": self.system}, {"role": "user", "content": self.opening}]
        if messages != expected or tools != self.tools:
            raise RuntimeError("AMP1 원본과 실제 첫 입력 또는 도구 정의가 다릅니다. 모델 호출을 중단했습니다.")


def load(harness: str) -> Policy:
    """Use the same builders, registry, tool schemas and zero-shot opening as ml-amp."""
    from .. import checkouts

    src = checkouts.checkout("ml-amp") / "src"
    sys.path.insert(0, str(src))
    try:
        from amp.agents import loop, prompt, surface, tools
        from amp.agents.llm.openai_chat import to_openai
        from amp.harnesses import registry

        if not Path(prompt.__file__).resolve().is_relative_to(src):
            raise RuntimeError("다른 amp 패키지가 로드되었습니다. ml-amp 경로를 확인하세요.")
        spec = registry.load(harness)
        template = prompt.prompt_text("amp1")
        text = prompt.system_text("amp1", registry.reference_text(spec))
        system = [{"type": "text", "text": text}]
        first = [{"type": "text", "text": loop.FIRST_USER_ZERO_SHOT}]
        raw_tools = tools.tools_for(spec.preloaded, surface.self_judged("amp1"))
        if (
            digest(template) != TEMPLATE_SHA256
            or loop.system_sha256(system) != SYSTEM_SHA256[harness]
            or digest(loop.FIRST_USER_ZERO_SHOT) != FIRST_SHA256
            or tools.tools_sha256(raw_tools) != TOOLS_SHA256
        ):
            raise RuntimeError(f"AMP1 원본 프롬프트 또는 도구가 변경되었습니다. ml-amp {REVISION[:7]} 확인 필요")
        msgs, schema = to_openai(system, [{"role": "user", "content": first}], raw_tools)
        return Policy(
            msgs[0]["content"],
            msgs[1]["content"],
            schema,
            registry.sdk_source(spec),
            dict(
                prompt="amp1", revision=REVISION, apple_harness=harness, harness_version=spec.version,
                zero_shot=True, template_sha256=TEMPLATE_SHA256, system_sha256=SYSTEM_SHA256[harness],
                tools_sha256=TOOLS_SHA256, turn1_sha256=loop.turn1_sha256(system, raw_tools, first),
                image_policy=tools.DEFAULT_IMAGE_POLICY,
            ),
        )
    except (ImportError, OSError, KeyError) as exc:
        raise RuntimeError(f"AMP1 원본을 불러올 수 없습니다. {checkouts.SETUP} --amp1-perception · {exc}") from exc
    finally:
        sys.path.remove(str(src))
