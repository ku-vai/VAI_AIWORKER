"""Route manipulation studies to their policy, independently of the selected environment."""


def run_policy(world, preset):
    if preset.policy == "amp1":
        from ..amp1.local import Agent

        return Agent(world, preset).run()
    if preset.policy == "saycan":
        from ..saycan.policy import run
    elif preset.policy == "inner-monologue":
        from ..inner_monologue.policy import run
    elif preset.policy == "code-as-policies":
        from ..code_as_policies.policy import run
    elif world.tabletop and preset.policy in ("agentic", "direct"):
        from ...benchmarks.tabletop.baseline import run
    else:
        raise ValueError(f"지원하지 않는 정책입니다. {preset.id}")
    return run(world, preset)


def rollout(lab, folder, record, planner, rec, device):
    from .session import Session
    from .sg2 import SG2

    with Session(folder, record, planner, rec, lab._check, lab._publish_turn, lab._update, lab.stop) as s:
        run_policy(SG2(s, device, lab.robot, lab._operator, lab.history), lab.preset)
