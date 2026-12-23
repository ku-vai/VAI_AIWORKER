"""Language planning with selectable object, success and achieved-goal feedback."""

from __future__ import annotations

from ...benchmarks.tabletop.catalog import PLACES, satisfied
from ..interaction.kernel import InvalidCall
from ..interaction.structured import (
    BOOL,
    TEXT,
    action_type,
    array,
    choices,
    obj,
    sensor_context,
    stringify,
    task,
)
from . import continuation
from .examples import examples


def observe_objects(world):
    if world.tabletop:
        return world.names
    s = world.s
    query = (
        "List visible objects relevant to the task using concise names. Do not propose actions.\n"
        + sensor_context(world)
    )
    return s.ask(query, obj(objects=array(TEXT)), role="monologue.objects", frames=world.images())["objects"]


def state_sentence(goal):
    if isinstance(goal, str):
        return goal
    return f"{goal['pick'].capitalize()} is on the {goal['place']}."


def decide(world, transcript, need_goals):
    s = world.s
    if world.tabletop:
        picks = [n for n in world.names if n.endswith(" block")]
        places = [*world.names, *PLACES]
        fields = {"pick": choices(["", *picks]), "place": choices(["", *places])}
        goal = obj(pick=choices(picks), place=choices(places))
    else:
        fields, goal = {"skill": TEXT}, TEXT
    schema = obj(**({"goals": array(goal)} if need_goals else {}), done=BOOL, **fields)
    prompt = transcript + "\n"
    if need_goals:
        prompt += "Give the desired sub-goals for the entire instruction. "
    prompt += "Choose one next pick and place." if world.tabletop else "Choose one short next robot skill."
    prompt += " If no more actions are needed set done to true and leave the action fields empty."
    return s.ask(prompt, schema, role="monologue.plan")


def ground(world, skill):
    s = world.s
    query = (
        f"Execute only this skill: {skill}\nReturn up to {min(s.steps_left, 8)} actions.\n"
        + world.action_spec
        + "\n"
        + sensor_context(world)
    )
    proposal = s.ask(query, obj(actions=array(action_type(world))), role="monologue.skill", frames=world.images())
    return proposal["actions"]


def feedback(world, skill, goals, rejected, success, scene):
    """Report the current state, including sub-goals that became unsatisfied again."""
    s = world.s
    if not (success or scene):
        return {}
    if world.tabletop:
        poses = world.poses()

        def reached(g):
            return satisfied(g["pick"], g["place"], poses, s.options["threshold_mm"] / 1000)

        data = {}
        if success:
            data["success"] = not rejected and reached(skill)
        if scene:
            data["achieved"] = [state_sentence(g) for g in goals if reached(g)]
        return data

    schema, question = {}, "Evaluate only the visible results of the last robot skill."
    if success:
        schema["success"] = BOOL
        question += "\nWas this skill successful? " + skill
    if scene:
        schema["achieved"] = array(TEXT)
        question += "\nList exactly the goals currently satisfied from: " + stringify(goals)
    data = s.ask(
        question + "\n" + sensor_context(world), obj(**schema), role="monologue.feedback", frames=world.images()
    )
    if success and rejected:
        data["success"] = False
    if scene:
        data["achieved"] = [g for g in data["achieved"] if g in goals]
    return data


def run(world, preset):
    s = world.s
    mode = s.options["feedback"]
    success, scene = mode in ("success", "both"), mode in ("scene", "both")
    prefix = examples(mode) + "\n" if s.options.get("few_shot") else ""
    names = observe_objects(world)
    transcript = prefix + "===============\nScene: There is " + ", ".join(names) + ".\nHuman: " + task(s)
    goals = []
    literal = world.tabletop and s.options.get("generation") == "completion"
    if literal and scene:
        goals, line = continuation.goals(world, transcript)
        transcript += "\nRobot thought: Goal state is " + line
    for index in range(s.options["max_decisions"]):
        if not s.steps_left:
            s.end("step_limit")
        plan = (
            continuation.action(world, transcript) if literal else decide(world, transcript, scene and index == 0)
        )
        if plan["done"]:
            s.feedback({"done": True}, summary="계획 종료")
            return
        if scene and index == 0 and not literal:
            goals = plan["goals"]
            if not isinstance(goals, list) or len(goals) > 100:
                raise ValueError("하위 목표 형식이 잘못되었습니다.")
            transcript += "\nGoal state is " + stringify([state_sentence(g) for g in goals])
        if world.tabletop:
            skill = {"pick": plan["pick"], "place": plan["place"]}
            label = f"Pick the {skill['pick']} and place it on the {skill['place']}."
            actions = [skill]
        else:
            skill = label = plan["skill"]
            s.feedback({"skill": skill}, summary=label)
            actions = ground(world, skill)
        transcript += "\nRobot action: " + label
        turn = s.turns[-1]
        turn["plan"]["message"] = label
        try:
            execution = world.act(actions, True, turn)
            rejected = False
        except InvalidCall as exc:
            turn["rejected"] = str(exc)
            execution, rejected = {"error": str(exc)}, True
        if not world.tabletop:
            s.feedback(execution, summary=label)
        data = feedback(world, skill, goals, rejected, success, scene)
        if success:
            transcript += "\nSuccess: " + ("yes" if data["success"] else "no")
        if scene:
            transcript += "\nScene: You have completed " + stringify(data["achieved"])
        if data or world.tabletop:
            latest = s.turns[-1]
            latest["feedback"] = dict(mode=mode, **data)
            s.feedback({"execution": execution, "feedback": data}, summary=label)
    s.record["stop_reason"] = "decision_limit"
