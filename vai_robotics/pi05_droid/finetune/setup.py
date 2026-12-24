"""Read a fine-tuning setup. Every value that affects the result is in its file, without defaults."""

from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path
import tomllib

from ..models import TRAINS


SETUPS = Path(__file__).with_name("setups")


@dataclass(frozen=True)
class Setup:
    trains: str
    steps: int
    batch_size: int
    warmup_steps: int
    decay_steps: int
    peak_lr: float
    end_lr: float
    task_share: float
    ema_decay: float
    ignore_padding: bool
    seed: int

    @classmethod
    def load(cls, name):
        """Load a setup by its name in setups/ or by the path of a file."""
        path = SETUPS / f"{name}.toml"
        if not path.is_file():
            path = Path(name)
        if not path.is_file():
            raise ValueError(f"No setup {name}. Available: {', '.join(names())}.")
        with open(path, "rb") as file:
            values = tomllib.load(file)
        types = {field.name: field.type for field in fields(cls)}
        if values.keys() != types.keys():
            raise ValueError(f"{path}: missing or unknown settings {sorted(values.keys() ^ types.keys())}.")
        for key, value in values.items():
            valid = type(value) in (int, float) and math.isfinite(value) if types[key] is float else type(value) is types[key]
            if not valid:
                raise ValueError(f"{path}: {key} = {value!r}, expected {types[key].__name__}.")
        setup = cls(**values)
        if (setup.trains not in TRAINS or min(setup.steps, setup.batch_size) < 1 or setup.seed < 0
                or not 0 < setup.warmup_steps < setup.decay_steps or not 0 < setup.end_lr <= setup.peak_lr
                or not 0 < setup.task_share <= 1 or not 0 <= setup.ema_decay < 1):
            raise ValueError(f"{path}: a value is out of range. trains is one of {', '.join(TRAINS)}.")
        return setup

    def record(self):
        return asdict(self)


def names():
    return sorted(path.stem for path in SETUPS.glob("*.toml"))
