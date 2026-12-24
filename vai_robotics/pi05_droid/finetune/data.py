"""Read converted demonstrations for training and evaluation."""

import json
import os
from pathlib import Path

import numpy as np

from .. import DROID_HZ, HORIZON
from ..download import CACHE
from ..droid_dataset import SETTINGS_FILE


ROBOT_SETTINGS = "yaw_deg", "fingertip_offset_mm"


class Demonstrations:
    """One local dataset written by `convert` or `droid`. The last episodes can be held out."""

    def __init__(self, path, *, holdout=0):
        self.path = Path(path).expanduser().resolve()
        try:
            self.settings = json.loads((self.path / SETTINGS_FILE).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ValueError(f"{self.path} is not a dataset written by this package's convert or droid.") from None
        from ..ur5e.kinematics import FRANKA_RESPONSE

        # DROID itself records commands, so only our own labels depend on the response.
        if self.settings.get("franka_response", list(FRANKA_RESPONSE)) != list(FRANKA_RESPONSE):
            raise ValueError(f"{self.path} was converted with another Franka response. Convert it again.")
        os.environ.setdefault("HF_DATASETS_CACHE", str(CACHE.parent / "datasets-cache"))
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        self.frames = LeRobotDataset("local/droid", root=self.path,
                                     delta_timestamps={"actions": [i / DROID_HZ for i in range(HORIZON)]})
        self.tasks = self.frames.meta.tasks
        lengths = [self.frames.meta.episodes[i]["length"] for i in range(self.frames.meta.total_episodes)]
        if not 0 <= holdout < len(lengths):
            raise ValueError(f"{self.path} has {len(lengths)} episodes. Hold out fewer than that.")
        self.episodes, self.holdout = len(lengths), holdout
        self._split = sum(lengths[:len(lengths) - holdout])

    def indices(self, *, held_out=False):
        return range(self._split, len(self.frames)) if held_out else range(self._split)

    def record(self):
        return dict(path=str(self.path), episodes=self.episodes, held_out_last=self.holdout,
                    frames=len(self.indices()), settings={k: v for k, v in self.settings.items() if k != "episodes"})


def robot_settings(demonstrations):
    """Return the robot setup shared by all of our own datasets."""
    found = [{key: d.settings[key] for key in ROBOT_SETTINGS} for d in demonstrations]
    if any(settings != found[0] for settings in found):
        raise ValueError(f"The datasets were converted for different robot setups: {found}")
    return found[0]


def sampling_weights(task_frames, pretrain_frames, task_share):
    """Give each frame its probability, so that the share does not depend on the sizes of the datasets."""
    if bool(pretrain_frames) != (task_share < 1):
        raise ValueError("--pretrain-data is needed exactly for the setups with a task_share below 1.")
    parts = [np.full(task_frames, task_share / task_frames)]
    if pretrain_frames:
        parts.append(np.full(pretrain_frames, (1 - task_share) / pretrain_frames))
    return np.concatenate(parts)
