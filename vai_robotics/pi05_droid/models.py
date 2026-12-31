"""Find the public checkpoint, our trainings and the models merged from them, and tell what they were made from."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import NamedTuple

from .download import CHECKPOINT, JOINT_POSITION_CHECKPOINT


PUBLIC = "pi05_droid"
JOINT_POSITION = "pi05_droid_jointpos"  # another public model, trained on joint targets instead of velocities
MODELS = Path(__file__).resolve().parents[2] / "checkpoints" / "pi05_droid"
INFO_FILE = "assets/model.json"
# The meaning of its actions, see ur5e.kinematics.Control. The public model learned the targets given to DROID's
# Franka, so it is followed like that arm. The virtual Panda is the one of our fine-tuning, which has the reach of
# DROID's Robotiq gripper.
JOINT_POSITION_CONTROL = {"positions": True, "response": [.0855, .698], "reach_m": .27517, "lift_m": .07,
                          "continuous": True}


class Trains(NamedTuple):
    language: str  # OpenPI's Gemma variant of the language model
    action: str    # and of the action expert
    frozen: str | None  # regular expression for the paths of the weights that stay fixed


# Weights with "_1" in their path belong to the action expert, the rest of "llm" to the language model.
TRAINS = {
    "all": Trains("gemma_2b", "gemma_300m", None),
    "lora": Trains("gemma_2b_lora", "gemma_300m_lora", r"(?!.*lora).*llm.*"),
    "lora_language": Trains("gemma_2b_lora", "gemma_300m", r"(?!.*lora)(?!.*llm.*_1).*llm.*"),
    "no_language": Trains("gemma_2b", "gemma_300m", r"(?!.*llm.*_1).*llm.*"),
}


@dataclass(frozen=True)
class Model:
    """A directory with params/ and assets/, as OpenPI saves them."""

    path: Path
    info: dict

    @property
    def name(self):
        return self.info["name"]

    @property
    def positions(self):
        """Whether the arm actions are joint positions. Models without a record of it use joint velocities."""
        return self.info.get("control", {}).get("positions", False)

    @property
    def public_name(self):
        """The public model that this one descends from."""
        return JOINT_POSITION if self.positions else PUBLIC

    def record(self):
        """Return what belongs into the record of an experiment."""
        return dict(self.info, path=str(self.path))

    def check_robot(self, **settings):
        """Refuse a robot setup other than the one the demonstrations were converted for."""
        trained = self.info.get("robot", {})
        different = {key: (trained[key], value) for key, value in settings.items()
                     if key in trained and trained[key] != value}
        if different:
            raise ValueError(f"{self.name} was trained with another setup (trained, now): {different}")


def steps(directory):
    """Return the checkpoints of a training in ascending order. They hold only the trained weights."""
    return sorted((path for path in Path(directory).iterdir() if path.name.isdigit()), key=lambda path: int(path.name))


def _read(path):
    return Model(path.resolve(), json.loads((path / INFO_FILE).read_text(encoding="utf-8")))


def _directory(name):
    root = next((path for path in (MODELS / name, Path(name).expanduser()) if path.is_dir()), None)
    if root is None:
        raise ValueError(f"No model {name} in {MODELS}.")
    return root


def find_training(name):
    """Return a checkpoint of a training: <name> for the last one, or <name>/<step>."""
    root = _directory(name)
    path = root if (root / INFO_FILE).is_file() else (steps(root) or [root])[-1]
    if not (path / INFO_FILE).is_file() or _read(path).info["kind"] != "finetuned":
        raise ValueError(f"{root} has no checkpoint of a training.")
    return _read(path)


def find_model(name):
    """Return a complete model: a public one, or ours by its name below checkpoints/pi05_droid or its path.

    Ours are merged models, or trainings of all weights.
    """
    if isinstance(name, Model):
        return name
    if str(name) == PUBLIC:
        return Model(CHECKPOINT, {"name": PUBLIC, "kind": "public"})
    if str(name) == JOINT_POSITION:
        return Model(JOINT_POSITION_CHECKPOINT,
                     {"name": JOINT_POSITION, "kind": "public", "control": JOINT_POSITION_CONTROL})
    root = _directory(name)
    info = _read(root).info if (root / INFO_FILE).is_file() else {}
    if info.get("kind") != "merged" and info.get("trains") != "all":
        raise ValueError(f"{root} is not a merged model. Make one with finetune merge. Alpha 1 keeps the training's result.")
    return _read(root)
