"""RoboLab task classes shared by the Apple and NVIDIA evaluation clients."""
import json
from pathlib import Path

_tasks = json.loads(Path(__file__).with_name("tasks.json").read_text())
SUITES = {"ablation30": _tasks["ablation30"], "full120": _tasks["ablation30"] + _tasks["other90"]}
