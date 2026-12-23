"""The eight rearrangement task families in Inner Monologue, Table 1."""

from __future__ import annotations

import math
import random

import numpy as np

REVISION = "google-tabletop-local-v2"
# Google's SayCan cell fixes np.random.seed(2). CaP leaves this open; 18 samples both example colours.
DEMO_SEEDS = {"saycan-demo": 2, "cap-demo": 18}
COLORS = {
    "blue": "4e79a7",
    "red": "ff5759",
    "green": "59a94f",
    "orange": "f28e2b",
    "yellow": "edc948",
    "purple": "b07aa1",
    "pink": "ff9da7",
    "cyan": "76b7b2",
    "brown": "9c755f",
    "gray": "bab0ac",
}
PLACES = dict(
    zip(
        (
            "top left corner",
            "top side",
            "top right corner",
            "left side",
            "middle",
            "right side",
            "bottom left corner",
            "bottom side",
            "bottom right corner",
        ),
        ((x, y, 0.0) for y in (-0.25, -0.50, -0.75) for x in (-0.25, 0.0, 0.25)),
        strict=True,
    )
)
CORNERS = tuple(k for k in PLACES if "corner" in k)
TASKS = {
    "saycan-demo": ("SayCan 공개 데모", "put all the blocks in different corners."),
    "cap-demo": ("Code as Policies 공개 데모", "put the {block} on the {bowl}"),
    "pick-place": ("블록 하나 옮기기", "Put the {block} in the {bowl}."),
    "stack": ("모든 블록 쌓기", "Stack all the blocks."),
    "all-at": ("한쪽으로 모으기", "Put all the blocks on the {location}."),
    "all-in": ("한 그릇에 담기", "Put all the blocks in the {bowl}."),
    "corners": ("모서리에 나눠 놓기", "Put all the blocks in different corners."),
    "matching": ("같은 색 그릇에 담기", "Put the blocks in their matching bowls."),
    "mismatched": ("다른 색 그릇에 담기", "Put the blocks in mismatched bowls."),
    "stack-at": ("지정 위치에 쌓기", "Stack all the blocks on the {location}."),
}
DEFAULT = "pick-place"


def layout(task, seed):
    if task in DEMO_SEEDS:
        rng = np.random.RandomState(seed)
        if task == "saycan-demo":
            blocks = [c + " block" for c in ("red", "yellow", "green", "blue")]
            bowls = ["red bowl"]
        else:
            blocks = [str(c) + " block" for c in rng.choice(list(COLORS), 3, replace=False)]
            bowls = [str(c) + " bowl" for c in rng.choice(list(COLORS), 3, replace=False)]
        goal = {
            "block": "blue block" if "blue block" in blocks else blocks[0],
            "bowl": "yellow bowl" if "yellow bowl" in bowls else bowls[0],
        }

        def sample():
            return np.float32([rng.uniform(-0.2, 0.2), rng.uniform(-0.7, -0.3)]).tolist()
    else:
        rng = random.Random(seed)
        colors = rng.sample(list(COLORS), 4)
        matching = task in ("matching", "mismatched")
        blocks = [c + " block" for c in colors[: 3 if matching else rng.randint(2, 4)]]
        bowl_colors = colors[:3] if matching else rng.sample(list(COLORS), rng.randint(1, 3))
        bowls = [c + " bowl" for c in bowl_colors]
        goal = {"block": rng.choice(blocks), "bowl": rng.choice(bowls), "location": rng.choice(list(PLACES))}

        def sample():
            return [rng.uniform(-0.2, 0.2), rng.uniform(-0.7, -0.3)]

    for _ in range(256):
        positions = {}
        for name in blocks + bowls:
            for _ in range(128):
                p = sample()
                if all(math.dist(p, q) > 0.15 for q in positions.values()):
                    positions[name] = p
                    break
            else:
                break
        if len(positions) == len(blocks + bowls):
            return {"goal": goal, "positions": positions}
    raise RuntimeError("초기 배치를 찾지 못했습니다.")


def selection(task=None, seed=0, variant="default", *, source=None):
    task = DEFAULT if task is None else task
    if not isinstance(task, str) or task not in TASKS or variant != "default":
        raise ValueError("Tabletop 과제를 확인하세요.")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("시드는 0부터 2147483647 사이 정수여야 합니다.")
    values = layout(task, seed)["goal"]
    title, template = TASKS[task]
    return {
        "task": task,
        "task_title": title,
        "task_instruction": template.format(**values),
        "seed": seed,
        "variant": variant,
        "task_revision": REVISION,
    }


def catalog(seed=0):
    return [
        dict(selection(task, seed), inner_monologue=task not in ("saycan-demo", "cap-demo")) for task in TASKS
    ]


def satisfied(obj, target, poses, threshold=0.04):
    if obj not in poses or obj == target or (target not in poses and target not in PLACES):
        return False
    a, b = poses[obj], PLACES.get(target, poses.get(target))
    return bool(math.dist(a[:2], b[:2]) < threshold and (target in PLACES or a[2] > b[2]))


def score(task, goal, poses):
    blocks = [k for k in poses if k.endswith(" block")]
    bowls = [k for k in poses if k.endswith(" bowl")]
    if task in ("pick-place", "cap-demo"):
        return satisfied(goal["block"], goal["bowl"], poses)
    if task == "all-at":
        return all(satisfied(b, goal["location"], poses) for b in blocks)
    if task == "all-in":
        return all(satisfied(b, goal["bowl"], poses) for b in blocks)
    if task in ("corners", "saycan-demo"):
        return len({p for p in CORNERS if any(satisfied(b, p, poses) for b in blocks)}) == len(blocks)
    if task in ("matching", "mismatched"):
        return all(
            any(
                satisfied(b, t, poses) and ((b.split()[0] == t.split()[0]) == (task == "matching")) for t in bowls
            )
            for b in blocks
        )
    if task not in ("stack", "stack-at"):
        raise ValueError("Unknown tabletop task")
    ordered = sorted(blocks, key=lambda b: poses[b][2])
    return (task == "stack" or satisfied(ordered[0], goal["location"], poses)) and all(
        satisfied(a, b, poses, 0.028) and 0.03 < poses[a][2] - poses[b][2] < 0.055
        for a, b in zip(ordered[1:], ordered)
    )
