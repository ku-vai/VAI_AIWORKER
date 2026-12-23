"""Reference settings are immutable. Each job freezes its own overrides before scheduling."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from hashlib import sha256

from ..runtime.planners import trial_limits
from .protocol import HZ, VIEWS


def enum(label, default, **choices):
    return {"label": label, "default": default, "kind": "select", "choices": choices}


def number(label, default, low, high, step=1):
    return {"label": label, "default": default, "kind": "number", "min": low, "max": high, "step": step}


def flag(label, default):
    return {"label": label, "default": default, "kind": "boolean"}


@dataclass(frozen=True)
class Profile:
    id: str
    label: str
    source: str
    reference: str
    reference_model: str
    description: str
    task: str
    controls: object
    difference: str
    effort: str = "high"
    horizon: tuple = (1, 8)
    depth: bool = False

    @property
    def policy(self):
        return self.id

    def fields(self, scene):
        options = self.controls(scene)
        if scene == "tabletop" and self.id in ("saycan", "inner-monologue"):
            options.update(
                skill=enum(
                    "집기 정책", "transporter", transporter="CLIP + Transporter", poses="시뮬레이터 물체 좌표"
                ),
                rgb_noise=number("RGB 잡음 표준편차", 3, 0, 25, 0.5),
                depth_noise_mm=number("깊이 잡음 표준편차 (mm)", 3, 0, 20, 0.5),
                heatmap_noise=number(
                    "히트맵 잡음 표준편차", 2.5 if self.id == "inner-monologue" else 0, 0, 10, 0.1
                ),
            )
        if scene == "tabletop":
            options["motion"] = enum(
                "집기 동작 제어",
                "cap" if self.id == "code-as-policies" else "saycan",
                saycan="SayCan · 접촉 감지",
                cap="CaP · 접촉 감지",
                fixed="고정 높이 · 공통 제어",
            )
        return {**options, "suffix": {"kind": "text", "label": "추가 지시문", "default": "", "max": 2000}}

    def spec(self, scene):
        from ..benchmarks.tabletop.catalog import DEMO_SEEDS

        tabletop = scene == "tabletop"
        is_code = self.id == "code-as-policies"
        inputs = {
            "arm": [],
            "shirt": ["image", "joints", "fingertips"],
            "robolab": ["image", "joints"],
            "tabletop": ["objects"],
        }[scene]
        views = {"arm": [], "tabletop": []}.get(scene, VIEWS)
        robot, control = {
            "arm": ("FFW-SG2", "sg2_wrist"),
            "shirt": ("FFW-SG2", "fingertips"),
            "robolab": ("DROID", "droid_relative_ik"),
            "tabletop": ("UR5e", "tabletop_pick_place"),
        }[scene]
        gap = (
            self.difference
            if tabletop
            else "선택한 환경의 카메라와 동작 인터페이스를 사용합니다. "
            + (
                "물체 API 대신 관측과 제어 함수를 제공합니다."
                if is_code
                else "고정된 집기 기술 대신 모델이 현재 장면에 맞는 동작을 생성합니다."
            )
        )
        spec = {
            "id": self.id,
            "label": self.label,
            "policy": self.id,
            "study": self.id,
            "source": self.source,
            "reference": self.reference,
            "reference_model": self.reference_model,
            "description": self.description,
            "reference_task": self.task,
            "reference_seed": DEMO_SEEDS.get(self.task, 0),
            "differences": gap,
            "controls": self.fields(scene),
            "effort": self.effort,
            "local": True,
            "native": False,
            "python": is_code,
            "depth": False,
            "calibration": False,
            "inputs": inputs,
            "views": views,
            "controller": control,
            "action": control,
            "history_mode": "explicit_replay",
            "api_history_mode": "explicit_replay",
            "persistent": False,
            "embodiment": robot,
            "horizon": self.horizon,
            "limits": trial_limits("real" if scene == "arm" else "sim", scene, self.id),
        }
        if scene == "arm":
            spec.update(wrist_cameras=["wrist_left", "wrist_right"], input_source="session")
        else:
            spec.update(control_hz=480 if tabletop else HZ)
        return spec


def freeze(preset, scene, model, overrides=None):
    if not isinstance(preset, Profile):
        if overrides is not None and overrides != {}:
            raise ValueError("이 정책에서 조정할 수 없는 설정입니다.")
        return None
    fields = preset.fields(scene)
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict) or set(overrides) - set(fields):
        raise ValueError("정책 설정 키를 확인하세요.")
    defaults = {k: f["default"] for k, f in fields.items()}
    actual = defaults.copy()
    for k, v in overrides.items():
        field = fields[k]
        kind = field["kind"]
        if kind == "number":
            valid = (
                type(v) in (int, float)
                and field["min"] <= v <= field["max"]
                and math.isfinite(v)
                and math.isclose(v / field["step"], round(v / field["step"]), abs_tol=1e-7)
            )
            if valid:
                v = int(v) if field["step"] == 1 else float(v)
        elif kind == "select":
            valid = isinstance(v, str) and v in field["choices"]
        elif kind == "boolean":
            valid = type(v) is bool
        else:
            valid = isinstance(v, str) and len(v) <= field["max"]
        if not valid:
            raise ValueError(f"{field['label']} 설정값을 확인하세요.")
        actual[k] = defaults[k] if v == defaults[k] else v
    # Ignore inactive parameters in both the condition ID and effective settings.
    inactive = set()
    if actual.get("feedback") == "objects":
        inactive.add("threshold_mm")
    if actual.get("skill") == "poses":
        inactive.update(("rgb_noise", "depth_noise_mm", "heatmap_noise"))
    if actual.get("hierarchical") is False:
        inactive.add("helper_depth")
    if actual.get("fusion") == "language":
        inactive.add("done_prior")
    if actual.get("fusion") in ("language", "affordance"):
        inactive.add("affordance_weight")
    for k in inactive.intersection(defaults):
        actual[k] = defaults[k]
    changed = {k: v for k, v in actual.items() if v != defaults[k]}
    # The ID is independent of the selected model and task, so the same condition can be paired.
    details = {"revision": 3, "preset": preset.id, "environment": scene, "parameters": actual}
    digest = sha256(json.dumps(details, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
    revision = None
    if scene == "tabletop":
        if preset.id == "inner-monologue":
            from .inner_monologue.examples import DIGEST

            revision = "arxiv:2207.05608v1 sha256:" + DIGEST
        else:
            from ..benchmarks.tabletop.prompts import BLOBS

            revision = "google-research blob:" + BLOBS[preset.id][0]
    return dict(
        **details,
        id=digest,
        source_revision=revision,
        reference=preset.reference,
        reference_model=preset.reference_model,
        source=preset.source,
        baseline=defaults,
        changes=changed,
        label="변경" if changed else "기준",
        model=model,
        paper_replication=False,
        differences=preset.spec(scene)["differences"],
    )


def trial_fields(preset, scene, model, inputs):
    spec = preset.spec(scene)
    return {
        "controller": spec["controller"],
        "prompt": preset.description,
        "schema": {},
        "research": {
            "id": preset.id,
            "model": model,
            "inputs": inputs,
            "reference": preset.reference,
            "model_reference": preset.reference_model,
            "source": preset.source,
            "effort": preset.effort,
            "paper_replication": False,
        },
    }
