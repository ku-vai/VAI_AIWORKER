"""One closed-loop visual pick and place per model observation."""

from ...research.interaction.kernel import InvalidCall
from ...research.interaction.structured import BOOL, TEXT, choices, obj, stringify
from .catalog import PLACES


def run(world, preset):
    s = world.s
    history = []
    schema = obj(
        message=TEXT, done=BOOL, pick=choices(["", *world.names]), place=choices(["", *world.names, *PLACES])
    )
    while s.steps_left and s.turns_left:
        prompt = (
            world.action_spec
            + "\nChoose the next pick and place. Set done when finished.\n"
            + s.record["instruction"]
            + "\n"
            + stringify(world.observe())
        )
        if preset.policy == "agentic":
            prompt += "\nPrevious actions and results: " + stringify(history)
        result = s.ask(prompt, schema, role=preset.policy, frames=world.images())
        if result["done"]:
            s.feedback("done")
            return
        action = {"pick": result["pick"], "place": result["place"]}
        try:
            outcome = world.act([action], True, s.turns[-1])
        except InvalidCall as exc:
            outcome = {"error": str(exc)}
            s.turns[-1]["rejected"] = str(exc)
        history.append({"action": action, "result": outcome})
        s.feedback(outcome)
    s.end("step_limit" if not s.steps_left else "turn_limit")
