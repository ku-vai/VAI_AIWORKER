"""Portable, SIM-only comparison plans. Validation never creates an environment or calls a model."""

from __future__ import annotations

from ...runtime import matrix
from . import catalog

FORMAT = "agentic.tabletop/1"
FIELDS = {
    "format",
    "task_revision",
    "tasks",
    "instruction",
    "seed",
    "seed_count",
    "variants",
    "models",
    "repeats",
    "agentic_turns",
    "resolved",
    "total",
}


def validate(data, planners):
    """Resolve all job parameters using the exact same validation as the run endpoint."""
    if not isinstance(data, dict) or data.get("format") != FORMAT or set(data) - FIELDS:
        raise ValueError("Agentic Tabletop 비교 설정 파일을 확인하세요.")
    if data.get("task_revision", catalog.REVISION) != catalog.REVISION:
        raise ValueError("Tabletop 과제 버전이 다릅니다.")
    tasks, conditions = data.get("tasks"), data.get("variants")
    if not isinstance(tasks, list) or not tasks or not all(isinstance(t, str) for t in tasks) or not conditions:
        raise ValueError("비교할 과제와 정책이 필요합니다.")
    if not isinstance(data.get("models"), list) or any(
        not isinstance(m, str) or m not in planners for m in data["models"]
    ):
        raise ValueError("파일에 포함된 모델이 이 서버에 등록되어 있지 않습니다.")
    first = catalog.selection(tasks[0], data.get("seed", 0))
    cases = matrix.task_cases(first, data.get("instruction", first["task_instruction"]), tasks, True)
    opts = {
        "variants": conditions,
        "models": data["models"],
        "seed_count": data.get("seed_count", 1),
        "repeats": data.get("repeats", 1),
        "agentic_turns": data.get("agentic_turns"),
    }
    jobs = matrix.jobs(
        "preview",
        cases,
        mode="sim",
        scene="tabletop",
        inputs=["objects"],
        default=None,
        planners=planners,
        compare=True,
        preset=None,
        presets=None,
        persistent=False,
        **opts,
    )
    # The first task/seed contains every condition × model pair, regardless of sweep length.
    variants, resolved = [], []
    n = len(opts["models"])
    for k in range(len(conditions)):
        pairs = jobs[k * n : k * n + n]
        row = pairs[0][1]
        cfg = row.get("configuration", {})
        variants.append({"preset": row["preset"], "settings": cfg.get("changes", {})})
        resolved.append(
            {
                "preset": row["preset"],
                "parameters": cfg.get("parameters", {}),
                "id": cfg.get("id"),
                "revision": cfg.get("revision"),
                "limits": row["limits"],
                "source_revision": cfg.get("source_revision"),
                "scoring": {
                    m["model"]: m["configuration"]["scoring"]
                    for _, m in pairs
                    if "scoring" in m.get("configuration", {})
                },
            }
        )
    if "resolved" in data and data["resolved"] != resolved:
        raise ValueError("저장한 조건과 현재 정책의 세부 설정이 다릅니다. 설정 파일과 정책 버전을 확인하세요.")
    if "total" in data and data["total"] != len(jobs):
        raise ValueError("저장한 실행 수와 현재 설정이 다릅니다.")
    opts.update(
        variants=variants,
        format=FORMAT,
        task_revision=catalog.REVISION,
        total=len(jobs),
        seed=first["seed"],
        tasks=tasks,
        instruction=cases[0]["instruction"],
        resolved=resolved,
    )
    return opts


def from_trials(records, planners):
    """Rebuild a complete plan, including old height-based runs, without replaying recorded actions."""
    if not records:
        raise ValueError("저장한 비교 실행을 찾을 수 없습니다.")
    rows = sorted(records, key=lambda r: r.get("number", 0))
    first = rows[0]
    if first.get("total") != len(rows) or any(
        row.get("number") != i
        or row.get("mode") != "sim"
        or row.get("scene") != "tabletop"
        or row.get("group") != first["group"]
        or row.get("task_revision") != catalog.REVISION
        for i, row in enumerate(rows, 1)
    ):
        raise ValueError("같은 버전으로 끝까지 실행한 Tabletop 비교 묶음이 필요합니다.")
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    models = list(dict.fromkeys(r["model"] for r in rows))
    variants = {}
    budget = None
    for r in rows:
        cfg = r.get("configuration", {})
        key = (r["preset"], cfg.get("id"))
        if key not in variants:
            settings = dict(cfg.get("changes", {}))
            if cfg.get("revision") == 2:
                settings["motion"] = "fixed"
            elif cfg and cfg["revision"] != 3:
                raise ValueError("다른 버전의 정책입니다.")
            variants[key] = {"preset": r["preset"], "settings": settings}
        if r["preset"] == "agentic":
            budget = r["limits"]["turns"]
        if r["task"] != first["task"] and r["instruction"] != r["task_instruction"]:
            raise ValueError("추가 과제별 지시를 바꾼 실행은 개별 기록에서 다시 여세요.")
    plan = validate(
        {
            "format": FORMAT,
            "seed": first["seed"],
            "seed_count": first.get("seed_count") or 1,
            "repeats": max(r["repeat"] for r in rows),
            "total": len(rows),
            "tasks": tasks,
            "models": models,
            "variants": list(variants.values()),
            "instruction": first["instruction"],
            "agentic_turns": budget,
        },
        planners,
    )
    expected = {(v["preset"], v["id"]): v for v in plan["resolved"]}
    for r in rows:
        cfg = r.get("configuration", {})
        if cfg.get("revision") == 2:
            continue
        item = expected.get((r["preset"], cfg.get("id")))
        if (
            not item
            or item["limits"] != r["limits"]
            or cfg.get("scoring") != item["scoring"].get(r["model"])
            or item["source_revision"] != cfg.get("source_revision")
        ):
            raise ValueError("저장한 실험과 정책 설정이 일치하지 않습니다.")
    return plan
