"""Executed via docker exec in the installed RoboLab checkout, independent of Isaac."""
import ast
import json
from pathlib import Path
import subprocess


def read_tasks(folder):
    tasks = {}
    for file in sorted(folder.rglob("*.py")):
        for cls in ast.parse(file.read_text()).body:
            if not isinstance(cls, ast.ClassDef):
                continue
            fields = {}
            for statement in cls.body:
                if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                    continue
                target = statement.targets[0] if isinstance(statement, ast.Assign) else statement.target
                if isinstance(target, ast.Name) and target.id in ("instruction", "attributes"):
                    try:
                        fields[target.id] = ast.literal_eval(statement.value)
                    except (TypeError, ValueError):
                        continue
            variants = fields.get("instruction")
            if not isinstance(variants, dict):
                continue
            instructions = {key: variants[key] for key in ("default", "vague", "specific")
                            if isinstance(variants.get(key), str) and variants[key].strip()}
            if "default" in instructions:
                tasks[cls.name] = dict(id=cls.name, instruction=instructions, tags=fields.get("attributes", []))
    return tasks


if __name__ == "__main__":
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    assets = all(Path("assets", name).is_dir() for name in ("robots", "scenes", "objects"))
    print(json.dumps(dict(revision=revision, assets=assets, tasks=read_tasks(Path("robolab/tasks/benchmark")))))
