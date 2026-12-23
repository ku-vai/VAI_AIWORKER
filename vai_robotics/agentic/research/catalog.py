"""Independent policy registry. Resolve the robot adapter only at the execution boundary."""
from .protocol import VIEWS
from ..runtime.planners import MAX_AGENTIC_TURNS, trial_limits
from .amp1 import presets as amp1, sg2 as sg2_amp1, runner as droid_amp1
from .astranomy import presets as astranomy, sg2 as sg2_astranomy, runner as droid_astranomy
from .astranomy import arm as arm_astranomy
from . import profiles
from .saycan import PROFILE as SAYCAN
from .inner_monologue import PROFILE as MONOLOGUE
from .code_as_policies import PROFILE as CAP

PROFILES = {p.id:p for p in (SAYCAN, MONOLOGUE, CAP)}

STUDIES = (
    dict(id="baseline", label="Baseline", source=astranomy.REPORT,
         description="같은 작업에서 Direct와 Agentic의 동작과 응답 시간을 비교합니다."),
    dict(id="apple", label="Apple AMP1", source=amp1.REPORT,
         description="모델이 관측·경로 검사·실행 도구를 직접 선택합니다."),
    dict(id="astranomy", label="NVIDIA Astranomy", source=astranomy.REPORT,
         description="관측 이력, 동작 표현, 기하 정보, 계획과 피드백 조건을 하나씩 바꿉니다."),
    *(dict(id=p.id, label=p.label, source=p.source, description=p.description) for p in PROFILES.values()),
)
BASELINES = {"direct": astranomy.DIRECT, "agentic": astranomy.AGENTIC}
PRESETS = {
    **BASELINES,
    **amp1.PRESETS,
    **{key: p for key, p in astranomy.PRESETS.items() if p.local and key not in BASELINES},
    **PROFILES,
}
ADAPTERS = {
    "arm": {"astranomy": arm_astranomy, "amp1": sg2_amp1},
    "shirt": {"astranomy": sg2_astranomy, "amp1": sg2_amp1},
    "robolab": {"astranomy": droid_astranomy, "amp1": droid_amp1},
}
ARM_PRESETS = {k: p for k, p in PRESETS.items() if k in astranomy.ARM_IDS or k in amp1.PRESETS or k in PROFILES}
TABLE_PRESETS = {**PROFILES, **BASELINES, **amp1.PRESETS}


def supports_policies(mode, scene):
    return (mode, scene) in (("sim", "shirt"), ("sim", "robolab"), ("sim", "tabletop"), ("real", "arm"))


def study_id(name):
    if name in PROFILES:
        return name
    if name in BASELINES:
        return "baseline"
    if name in amp1.PRESETS:
        return "apple"
    if name in astranomy.PRESETS:
        return "astranomy"
    return None


def local_preset(name, mode, scene):
    if name is None or name == "manual":
        return None
    available = {"arm":ARM_PRESETS, "tabletop":TABLE_PRESETS}.get(scene, PRESETS)
    if not supports_policies(mode, scene) or not isinstance(name, str) or name not in available:
        raise ValueError("현재 실행 환경에서 지원하는 정책을 선택하세요.")
    return available[name]


def preset_inputs(preset):
    """Required inputs for the SG2 virtual camera rig."""
    if preset.policy == "amp1":
        return ["image", "joints"]
    return ["image", "fingertips"] if preset.policy == "agentic" else ["image", "joints", "fingertips"]


def history_mode(preset, *, codex, manual=False, scene="shirt"):
    """Choose history per policy and model. A thread cannot enforce a filtered history."""
    if preset is None:
        return "codex_thread" if manual and codex else "independent"
    if isinstance(preset, profiles.Profile) or (scene == "tabletop" and preset.policy == "agentic"):
        return "explicit_replay"
    if preset.policy == "amp1":
        return "codex_thread" if codex else "tool_transcript"
    if preset.policy == "direct":
        return "sampled_observations" if len(preset.offsets) > 1 else "independent"
    if codex and preset.persistent:
        return "codex_thread"
    return "explicit_replay"


def local_spec(preset, scene="shirt"):
    if isinstance(preset, profiles.Profile):
        return preset.spec(scene)
    if scene == "tabletop":
        local_preset(preset.id, "sim", scene)
        history = history_mode(preset, codex=True, scene=scene)
        spec = dict(id=preset.id, label=preset.label, policy=preset.policy, effort=preset.effort,
                    study=study_id(preset.id), embodiment="UR5e", controller="tabletop_pick_place",
                    inputs=["image","objects"], views=["overhead"], native=False, local=True,
                    action="tabletop_pick_place", control_hz=480, history_mode=history,
                    api_history_mode=history_mode(preset, codex=False, scene=scene),
                    persistent=history == "codex_thread", limits=trial_limits("sim", scene, preset.policy),
                    horizon=preset.horizon, description="카메라와 물체 목록을 보고 집을 블록과 목표를 선택합니다.")
        if preset.policy == "amp1":
            spec.update(source=amp1.REPORT, python=True, **preset.sensors(),
                        description=preset.describe()+" 작업대의 블록 이름으로 집기 동작을 실행합니다.")
        return spec
    if scene == "arm" or (scene == "shirt" and preset.policy == "amp1"):
        mode = "real" if scene == "arm" else "sim"
        local_preset(preset.id, mode, scene)
        _, module = adapter(preset, scene)
        history = history_mode(preset, codex=True, scene=scene)
        apple = preset.policy == "amp1"
        return dict(id=preset.id, label=preset.label, policy=preset.policy, effort=preset.effort,
                    study=study_id(preset.id), embodiment="FFW-SG2", controller="sg2_wrist",
                    native=False, local=True, inputs=preset_inputs(preset) if apple else [], input_source="session",
                    action="tcp_waypoints" if apple else "bounded_wrist",
                    limits=trial_limits(mode, scene, preset.policy), history_mode=history, persistent=history == "codex_thread",
                    api_history_mode=history_mode(preset, codex=False, scene=scene), **module.spec(preset))
    spec = droid_amp1.spec(preset) if scene == "robolab" and preset.policy == "amp1" else preset.spec()
    if preset.policy != "amp1":
        spec.update(reference_model=spec.pop("model"), description=astranomy.DESCRIPTIONS[preset.id])
    codex_mode = history_mode(preset, codex=True, scene=scene)
    spec["limits"] = trial_limits("sim", scene, preset.policy)
    if preset.policy == "agentic":
        spec["max_turns"] = MAX_AGENTIC_TURNS
    spec.update(study=study_id(preset.id), views=VIEWS, history_mode=codex_mode,
                api_history_mode=history_mode(preset, codex=False, scene=scene), persistent=codex_mode == "codex_thread")
    if scene == "robolab":
        agent = preset.policy == "agentic"
        spec.update(embodiment="DROID", inputs=["image"] if agent else ["image", "joints"],
                    orientation="quaternion_wxyz", measured_pose="base_link",
                    controller="droid_joint_ik" if agent else "droid_absolute_ik", native=True)
        if preset.policy == "amp1":
            spec.update(controller="amp1_sdk", views=["ego_l", "ego_r", "wrist"])
        else:
            spec.update(task_revision=astranomy.REVISION)
            if agent:
                spec.update(reference_turns=150)
    else:
        spec.update(inputs=preset_inputs(preset), embodiment="FFW-SG2", orientation="ik", native=False)
    return spec


def catalog():
    return dict(studies=[s.copy() for s in STUDIES], presets=[local_spec(p) for p in PRESETS.values()],
                arm_presets=[local_spec(p, "arm") for p in ARM_PRESETS.values()],
                tabletop_presets=[local_spec(p, "tabletop") for p in TABLE_PRESETS.values()],
                droid_presets=[local_spec(p, "robolab") for p in PRESETS.values()])


def adapter(preset, scene):
    key = "amp1" if preset.policy == "amp1" else "astranomy"
    return key, ADAPTERS[scene][key]


def trial_fields(preset, model, max_completion_tokens, *, persistent=False, scene="shirt", inputs=None):
    """Freeze the effective policy settings, prompt and output contract in the trial log."""
    if isinstance(preset, profiles.Profile):
        return profiles.trial_fields(preset, scene, model, inputs)
    if preset.policy == "amp1" and scene != "robolab":
        from .amp1.policy import load

        policy = load(preset.apple_harness)
        spec = local_spec(preset, scene)
        spec.update(policy.metadata, model=model, max_completion_tokens=max_completion_tokens,
                    persistent=persistent, history_mode=history_mode(preset, codex=persistent, scene=scene))
        if inputs is not None:
            spec["inputs"] = list(inputs)
        spec.pop("limits")
        spec.pop("api_history_mode")
        return dict(amp1=spec, prompt=policy.system, schema=policy.tools, controller=spec["controller"])
    if scene == "tabletop":
        key = "baseline"
        return {key:dict(local_spec(preset, scene), model=model), "prompt":"", "schema":{},
                "controller":"tabletop_pick_place"}
    key, module = adapter(preset, scene)
    spec = local_spec(preset, scene)
    spec.update(model=model, max_completion_tokens=max_completion_tokens)
    spec.pop("limits")
    spec.pop("max_turns", None)
    if inputs is not None:
        spec["inputs"] = list(inputs)
    spec.update(persistent=persistent, history_mode=history_mode(preset, codex=persistent, scene=scene))
    spec.pop("api_history_mode")
    if scene == "arm":
        return {key: spec, "prompt": module.prompt(preset, spec["inputs"]), "schema": module.schema(preset),
                "controller": spec["controller"]}
    if scene == "robolab":
        if module is droid_amp1:
            spec.pop("max_completion_tokens")
        else:
            spec.update(max_completion_tokens=8192 if preset.policy == "direct" else None)
        return {key: spec}
    return {key: spec, "prompt": module.prompt(preset), "schema": module.schema(preset)}


def create_policy(preset, folder, check):
    """Build an SG2 policy. The RoboLab runners own their own control loops."""
    if preset is None:
        return None
    _, module = adapter(preset, "shirt")
    return module.Policy(preset, folder)
