"""Validate a complete task × policy × model experiment before scheduling any trial."""
from itertools import product

from ..benchmarks.robolab import catalog as robolab
from ..benchmarks.tabletop import catalog as tabletop
from ..research import catalog as studies
from ..research.profiles import freeze
from .planners import ChatCompletions, Codex, MAX_AGENTIC_TURNS, trial_limits

MAX_TRIALS = 30
MAX_TABLE_TRIALS = 1200  # Eight tasks, three feedback conditions and fifty seeded episodes.


def check_instruction(text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 2000:
        raise ValueError("지시를 1~2000자로 입력하세요.")
    return text.strip()


def task_cases(current, instruction, tasks, compare):
    """Keep the active case first. Additional cases default to their own benchmark instruction."""
    cases = [dict(current, instruction=check_instruction(instruction))]
    if tasks is None:
        return cases
    if not current or compare is not True or not isinstance(tasks, list) or not 1 <= len(tasks) <= MAX_TRIALS:
        raise ValueError("여러 과제는 RoboLab 또는 Tabletop 비교 실험에서만 선택할 수 있습니다.")
    if tasks[0] != current["task"]:
        raise ValueError("첫 과제는 현재 세션의 과제여야 합니다.")
    seen = {current["task"]}
    suite = tabletop if current["task_revision"] == tabletop.REVISION else robolab
    source = robolab.catalog() if len(tasks) > 1 and suite is robolab else None
    for item in tasks[1:]:
        if isinstance(item, str):
            item = {"task": item}
        if (not isinstance(item, dict) or set(item) - {"task", "instruction"}
                or not isinstance(item.get("task"), str) or item["task"] in seen):
            raise ValueError("비교할 과제를 중복 없이 선택하세요.")
        seen.add(item["task"])
        task = suite.selection(item["task"], current["seed"], current["variant"], source=source)
        if task["task_revision"] != current.get("task_revision"):
            raise ValueError("과제 버전이 바뀌었습니다. 새 세션을 시작하세요.")
        cases.append(dict(task, instruction=check_instruction(item.get("instruction", task["task_instruction"]))))
    return cases


def expand_seeds(cases,seed_count):
    """All policies within a pair see the same seed-specific objects and instruction."""
    for offset in range(seed_count):
        for case in cases:
            task=tabletop.selection(case["task"],case["seed"]+offset)
            original=case["instruction"]==case["task_instruction"]
            yield dict(task,seed_count=seed_count,seed_start=case["seed"],task_default=original,
                       instruction=task["task_instruction"] if original else case["instruction"])


def jobs(group, cases, *, mode, scene, inputs, default, planners, models, repeats, compare,
         preset, presets, persistent, agentic_turns=None, real_turns=None, real_steps=None,
         settings=None, variants=None, seed_count=1):
    if (not isinstance(models, list) or not models
            or any(not isinstance(m, str) or m not in planners for m in models)
            or len(models) != len(set(models)) or type(repeats) is not int
            or not 1 <= repeats <= 10 or type(compare) is not bool):
        raise ValueError("모델 목록과 반복 횟수를 확인하세요.")
    if (compare and mode == "real") or (not compare and len(models)*repeats != 1):
        raise ValueError("반복 및 모델 비교는 SIM에서만 가능합니다.")
    if type(persistent) is not bool or (persistent and (
            mode != "sim" or not all(isinstance(planners[m], Codex) for m in models))):
        raise ValueError("지속형 세션은 시뮬레이션의 Codex 모델에서만 사용할 수 있습니다.")

    setups = [default]
    if preset is not None:
        if compare or presets is not None or not studies.supports_policies(mode, scene):
            raise ValueError("현재 환경의 단일 실행에서 사용할 정책을 선택하세요.")
        setups = [studies.local_preset(preset, mode, scene)]
    if presets is not None:
        if (not compare or not isinstance(presets, list) or not presets
                or any(not isinstance(name, str) for name in presets)
                or len(set(presets)) != len(presets)):
            raise ValueError("비교할 정책을 중복 없이 선택하세요.")
        setups = [studies.local_preset(name, mode, scene) for name in presets]
    if settings is not None and compare:
        raise ValueError("비교 실험의 설정은 각 실험 조건에 지정하세요.")
    overrides = [settings] * len(setups)
    if variants is not None:
        if (not compare or presets is not None or preset is not None or not isinstance(variants, list)
                or not 1 <= len(variants) <= MAX_TRIALS or any(
                    not isinstance(v, dict) or set(v) - {"preset","settings"} or not isinstance(v.get("preset"),str)
                    for v in variants)):
            raise ValueError("비교할 정책과 설정을 확인하세요.")
        setups = [studies.local_preset(v["preset"], mode, scene) for v in variants]
        overrides = [v.get("settings") for v in variants]
    if scene == "tabletop" and None in setups:
        raise ValueError("Tabletop에서는 집기 동작을 지원하는 정책을 선택하세요.")
    if persistent and None not in setups and any(
            studies.history_mode(p, codex=True, scene=scene) != "codex_thread" for p in setups):
        raise ValueError("연구 정책은 이력 방식을 자동으로 결정합니다. 대화 유지 옵션을 빼고 실행하세요.")
    if scene == "robolab" and any(setups) and "image" not in inputs:
        raise ValueError("RoboLab 연구 정책에는 카메라 입력이 필요합니다.")
    if agentic_turns is not None and (
            mode != "sim" or not any(p and p.policy == "agentic" for p in setups)
            or type(agentic_turns) is not int or not 1 <= agentic_turns <= MAX_AGENTIC_TURNS):
        raise ValueError(f"Agentic 시뮬레이션의 호출 한도는 1~{MAX_AGENTIC_TURNS} 사이 정수로 지정하세요.")
    if (type(seed_count) is not int or not 1<=seed_count<=50 or
            (seed_count>1 and (not compare or scene!="tabletop" or mode!="sim"))):
        raise ValueError("서로 다른 배치는 Tabletop 비교 실험에서 1~50개까지 지정할 수 있습니다.")
    total = len(cases)*len(setups)*len(models)*repeats*seed_count
    maximum=MAX_TABLE_TRIALS if scene=="tabletop" else MAX_TRIALS
    if total > maximum:
        raise ValueError(f"과제와 정책, 모델, 반복 횟수를 조합해 한 번에 최대 {maximum}회까지 가능합니다.")
    if seed_count>1:
        cases=list(expand_seeds(cases,seed_count))
    result = []
    conditions = list(zip(setups, overrides, strict=True))
    seen = set()
    for setup, override in conditions:
        cfg = freeze(setup, scene, models[0], override)
        key = (setup.id if setup else None, cfg["id"] if cfg else None)
        if key in seen:
            raise ValueError("같은 정책의 설정이 중복됩니다. 조건을 바꾸거나 반복 횟수를 지정하세요.")
        seen.add(key)
    for number, (repeat, case, pair, model) in enumerate(product(range(1, repeats+1), cases, conditions, models), 1):
        setup, override = pair
        name = setup.id if setup else None
        history = studies.history_mode(setup, codex=isinstance(planners[model], Codex), manual=persistent, scene=scene)
        metadata = dict(case, group=group, model=model, repeat=repeat, number=number, total=total,
                        preset=name, study=studies.study_id(name), history_mode=history,
                        limits=trial_limits(mode, scene, setup.policy if setup else None, agentic_turns=agentic_turns,
                                            real_turns=real_turns, real_steps=real_steps),
                        persistent=history == "codex_thread")
        cfg = freeze(setup, scene, model, override)
        if cfg:
            params = cfg["parameters"]
            if params.get("scoring") == "logprobs" or params.get("generation") == "completion":
                if not isinstance(planners[model], ChatCompletions):
                    raise ValueError(f"{model}에서는 /completions 형식을 사용할 수 없습니다. 언어 점수나 코드 생성 방식을 변경하세요.")
            if "scoring" in params:
                cfg["scoring"] = ("logprobs" if params["scoring"] == "logprobs" or (
                    params["scoring"] == "auto" and isinstance(planners[model],ChatCompletions)
                    and planners[model].model == setup.reference_model) else "rank")
            metadata["configuration"] = cfg
        result.append((setup, metadata))
    return result
