"""Write 15 Hz demonstrations in the LeRobot v2.1 format that OpenPI's DROID training reads."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import DROID_HZ


_RGB = {"dtype": "image", "shape": (3, 224, 224), "names": ["channels", "height", "width"]}
_FEATURES = {
    "exterior_image_1_left": _RGB,
    "exterior_image_2_left": _RGB,
    "wrist_image_left": _RGB,
    "joint_position": {"dtype": "float32", "shape": (7,), "names": None},
    "gripper_position": {"dtype": "float32", "shape": (1,), "names": None},
    "actions": {"dtype": "float32", "shape": (8,), "names": None},
}
SETTINGS_FILE = "meta/vai_dataset.json"
_TAIL = 8  # Steps kept after the last motion, enough for the gripper to finish and the arm to settle.


def moving_range(joints, gripper_command, threshold_rad=.002):
    """Return the slice from the first to the last motion, for (N + 1, 7) positions and N gripper commands.

    Waiting before and after a demonstration would teach the policy to stand still.
    """
    moves = np.abs(np.diff(joints, axis=0)).max(axis=1) > threshold_rad
    moves[1:] |= np.abs(np.diff(gripper_command)) > .05
    steps = np.flatnonzero(moves)
    return slice(steps[0], min(steps[-1] + 1 + _TAIL, len(moves))) if len(steps) else slice(0, 0)


def write_dataset(output, episodes, settings):
    """Write a new dataset from (task, rows) pairs and return the numbers of episodes and rows.

    Rows are (joint_position, gripper_position, action, front image, wrist image). `settings` may be filled in
    while the episodes are read. It is saved last, and nothing is left behind if an episode fails.
    """
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError("Run this with the pi05_droid uv project's local dependency group.") from exc

    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Choose a new output directory. {output} already exists.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        writer = LeRobotDataset.create("local/droid", fps=DROID_HZ, root=staged, robot_type="panda",
                                       features=_FEATURES, use_videos=False)
        for task, rows in episodes:
            for q, grip, action, front, wrist in rows:
                # OpenPI's LeRobot repack requires both exteriors. DroidInputs uses only the first.
                writer.add_frame({
                    "joint_position": np.asarray(q, np.float32),
                    "gripper_position": np.asarray(grip, np.float32).reshape(1),
                    "actions": np.asarray(action, np.float32),
                    "exterior_image_1_left": front, "exterior_image_2_left": front,
                    "wrist_image_left": wrist, "task": task,
                })
            writer.save_episode()
            # The pinned v2.1 writer keeps all embedded images in memory after saving.
            writer.hf_dataset = writer.create_hf_dataset()
        if not writer.meta.total_episodes:
            raise ValueError("No episodes to write.")
        (staged / SETTINGS_FILE).write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output directory appeared during conversion: {output}")
        staged.rename(output)
        return writer.meta.total_episodes, writer.meta.total_frames
