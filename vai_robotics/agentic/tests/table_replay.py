"""Closed-loop fixture with no network or hardware access."""

import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

from ..benchmarks.tabletop.catalog import DEMO_SEEDS, selection
from ..benchmarks.tabletop.runner import Workspace
from ..research.interaction.session import Session
from ..research.profiles import freeze
from ..runtime.planners import trial_limits

PICK = {"pick": "blue block", "place": "yellow bowl"}


@contextmanager
def episode(policy, *answers, planner=None, task="cap-demo", **overrides):
    settings = freeze(policy, "tabletop", "mock", overrides)
    if policy.policy == "saycan":
        settings.update(scoring=overrides.get("scoring", "rank"))
    case = selection(task, DEMO_SEEDS.get(task, 0))
    record = dict(
        **case,
        model="mock",
        scene="tabletop",
        model_s=0.0,
        instruction=case["task_instruction"],
        inputs=["objects"],
        configuration=settings,
        turns=[],
        limits=trial_limits("sim", "tabletop", policy.policy),
    )
    rec = Mock()
    rec.elapsed.return_value = 0.0
    table = Mock()
    table.positions.return_value = {"blue block": [0.0, -0.45, 0.02], "yellow bowl": [0.15, -0.4, 0.0]}
    model = Mock(side_effect=answers) if planner is None else planner
    with (
        tempfile.TemporaryDirectory() as tmp,
        Session(Path(tmp), record, model, rec, Mock(), Mock(), Mock(), threading.Event()) as session,
    ):
        yield Workspace(session, table)
