"""SayCan skill ranking. Model-assigned scores and measured likelihoods stay distinct."""

from __future__ import annotations

import math

from ..interaction.structured import NUMBER, array, obj, stringify


def continuation_scores(choices, labels):
    """Sum only option-token log probabilities following the prompt's last newline."""
    result = [None] * len(labels)
    if len(choices) != len(labels):
        raise ValueError("후보별 로그 확률 수가 일치하지 않습니다.")
    for pos, choice in enumerate(choices):
        i = choice.get("index", pos)
        if type(i) is not int or not 0 <= i < len(labels) or result[i] is not None:
            raise ValueError("후보 응답 순서가 유효하지 않습니다.")
        details = choice.get("logprobs") or {}
        pairs = list(zip(details.get("tokens", []), details.get("token_logprobs", []), strict=True))
        total, suffix = 0.0, ""
        for token, p in reversed(pairs):
            if token == "\n":
                break
            if type(p) not in (int, float) or not math.isfinite(p) or p > 0:
                raise ValueError("토큰 로그 확률이 유효하지 않습니다.")
            total += p
            suffix = token + suffix
        if suffix != labels[i]:
            raise ValueError(
                "후보 문자열과 echo 토큰이 일치하지 않습니다. /completions의 echo 지원을 확인하세요."
            )
        result[i] = total
    return result


def score(s, prompt, labels):
    if s.record["configuration"]["scoring"] == "logprobs":
        choices = s.completion(
            {
                "prompt": [prompt + item for item in labels],
                "max_tokens": 0,
                "temperature": 0,
                "echo": True,
                "logprobs": 1,
            },
            role="saycan.logprobs",
        )
        return continuation_scores(choices, labels)
    n = len(labels)
    query = (
        prompt + "\nScore each possible continuation between 0 and 1 by how likely it is to be the "
        "next line, based on the instruction and the preceding lines. Consider completion of the "
        f"instruction when scoring done(). Return exactly {n} scores in the order below.\n" + stringify(labels)
    )
    schema = obj(scores=dict(array(dict(NUMBER, minimum=0, maximum=1)), minItems=n, maxItems=n))
    values = s.ask(query, schema, role="saycan.rank", context={"candidates": labels}).get("scores")
    if (
        not isinstance(values, list)
        or len(values) != n
        or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values)
    ):
        raise ValueError(f"모델은 0~1 사이의 후보 점수 {n}개를 반환해야 합니다.")
    return [math.log(v) if v else -math.inf for v in values]


def fuse(options, language, affordances, params):
    """Normalize by the best joint score. Work in log space to avoid underflow."""
    rows, combined = [], []
    for label, logp, f in zip(options, language, affordances, strict=True):
        weight = params["affordance_weight"]
        if params["fusion"] == "language":
            value = logp
        elif params["fusion"] == "affordance":
            value = math.log(f) if f else -math.inf
        elif f or weight == 0:
            value = logp + (weight * math.log(f) if weight else 0.0)
        else:
            value = -math.inf
        rows.append({"option": label, "language": math.exp(logp), "affordance": f})
        combined.append(value)
    best = max(combined)
    for row, value in zip(rows, combined, strict=True):
        row["score"] = math.exp(value - best) if math.isfinite(best) else 0.0
    return combined.index(best) if math.isfinite(best) else None, rows
