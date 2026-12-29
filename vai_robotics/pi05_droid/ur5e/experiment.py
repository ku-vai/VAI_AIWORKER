"""Load the settings that affect the results on the real robot from one file."""

from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path
import tomllib

from .. import HORIZON


PATH = Path(__file__).parents[1] / "experiment.toml"


@dataclass(frozen=True)
class Experiment:
    """The meaning of every value is explained in experiment.toml. None of them has a default."""

    predictions: int
    steps_per_prediction: int
    initial_joints_deg: list
    fingertip_offset_mm: float
    wrist_exposure_ms: float | None
    use_gripper: bool
    gripper_force_n: float
    min_x_mm: float
    min_z_mm: float
    min_z_closed_mm: float
    reach_mm: float
    stop_lag_mm: float
    stop_lag_rad: float

    @classmethod
    def load(cls, path=PATH):
        with open(path, "rb") as file:
            values = tomllib.load(file)
        names = {field.name for field in fields(cls)}
        if values.keys() != names:
            raise ValueError(f"{path}: missing or unknown settings {sorted(values.keys() ^ names)}.")

        def check(name, valid, expected):
            if not valid(values[name]):
                raise ValueError(f"{path}: {name} = {values[name]!r}, expected {expected}.")

        def number(low, high):
            return lambda value: type(value) in (int, float) and low <= value <= high

        def positive(value):
            return number(0, math.inf)(value) and value > 0

        def joints(value):
            return isinstance(value, list) and len(value) == 6 and all(map(number(-360, 360), value))

        check("predictions", lambda value: type(value) is int and value > 0, "a positive integer")
        check("steps_per_prediction", lambda value: type(value) is int and 1 <= value <= HORIZON, f"1 to {HORIZON}")
        check("initial_joints_deg", joints, "six joint angles")
        check("fingertip_offset_mm", number(0, 300), "0 to 300")
        check("wrist_exposure_ms", lambda value: value == "auto" or number(1, 60)(value), '1 to 60 or "auto"')
        check("use_gripper", lambda value: isinstance(value, bool), "true or false")
        check("gripper_force_n", number(3, 40), "3 to 40")
        for name in ("min_x_mm", "min_z_mm", "min_z_closed_mm"):
            check(name, lambda value: number(-math.inf, math.inf)(value) and math.isfinite(value), "a finite number")
        for name in ("reach_mm", "stop_lag_mm", "stop_lag_rad"):
            check(name, positive, "a positive number")
        if values["wrist_exposure_ms"] == "auto":
            values["wrist_exposure_ms"] = None
        return cls(**values)

    def record(self):
        """Return the values for run.json, which has no infinity. None means unlimited or automatic."""
        return {name: None if value == math.inf else value for name, value in asdict(self).items()}
