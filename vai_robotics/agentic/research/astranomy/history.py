"""Observation offsets and public text history shared by the SG2 and DROID adapters."""


def select_history(p, turns, step):
    """Offsets refer to simulator ticks. Only earlier assistant replies are matched by decision."""
    steps = [step - offset for offset in p.offsets if offset <= step]
    if p.visual == "full":
        steps = [t["control_step"] for t in turns] + [step]
    if p.text == "full":
        return steps, turns
    selected = []
    if p.text == "sampled":
        for tick in steps[:-1]:
            match = next((t for t in reversed(turns) if t["control_step"] <= tick), None)
            if match is not None and (not selected or selected[-1] is not match):
                selected.append(match)
    return steps, selected
