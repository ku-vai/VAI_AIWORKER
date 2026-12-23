"""Convert local UR5e LeRobot v3 demonstrations to OpenPI's LeRobot v2.1 format."""

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import av
import numpy as np

from vai_robotics.ur5e.rg2_visual import OPEN_WIDTH_MM

from .. import DROID_HZ
from ..policy import prepare_image
from .ur5e_to_panda import convert_recording


_RGB = {"dtype": "image", "shape": (3, 224, 224), "names": ["channels", "height", "width"]}
_FEATURES = {
    "exterior_image_1_left": _RGB,
    "exterior_image_2_left": _RGB,
    "wrist_image_left": _RGB,
    "joint_position": {"dtype": "float32", "shape": (7,), "names": None},
    "gripper_position": {"dtype": "float32", "shape": (1,), "names": None},
    "actions": {"dtype": "float32", "shape": (8,), "names": None},
}

SETTINGS_FILE = "meta/ur5e_conversion.json"


def _shard(root, episode, key, extension):
    chunk, file = episode[f"{key}/chunk_index"], episode[f"{key}/file_index"]
    return root / key / f"chunk-{chunk:03d}" / f"file-{file:03d}.{extension}"


def _images(root, episode, camera, indices, fps):
    """Select RGB frames by episode-local index, including episodes sharing one video shard."""
    key = f"videos/{camera}"
    start = round(episode[f"{key}/from_timestamp"] * fps)
    with av.open(str(_shard(root, episode, key, "mp4"))) as video:
        row = 0
        for index, frame in enumerate(video.decode(video=0)):
            while index == start + indices[row]:
                yield prepare_image(frame.to_ndarray(format="rgb24"))
                row += 1
                if row == len(indices):
                    return
    raise ValueError(f"Missing {camera} frame for episode {episode['episode_index']}")


def _transitions(root, episode, yaw_deg):
    import pyarrow.parquet as pq

    columns = ["frame_index", "control.elapsed_s", "observation.eef_pose", "observation.state", "action"]
    frames = pq.read_table(_shard(root, episode, "data", "parquet"), columns=columns,
                           filters=[("episode_index", "=", episode["episode_index"])])
    if not np.array_equal(frames["frame_index"].to_numpy(), np.arange(episode["length"])):
        raise ValueError(f"Missing or unordered frames in episode {episode['episode_index']}")
    elapsed, pose, state, action = (np.asarray(frames[key].to_pylist()) for key in columns[1:])
    return convert_recording(elapsed.reshape(-1), pose, state, action, yaw_deg=yaw_deg)


def export_dataset(source, output, *, yaw_deg, front="front", wrist="wrist"):
    """Write a new local dataset, returning the numbers of episodes and 15 Hz transitions.

    The settings are saved with it, since the rows alone do not reveal the yaw they were made with.
    """
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("Choose a new output directory outside the source dataset.")
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0" or info.get("robot_type") != "ur5e":
        raise ValueError("Expected a LeRobot v3.0 UR5e recording.")
    if not isinstance(info.get("fps"), int) or info["fps"] <= 0:
        raise ValueError("Expected a positive integer recording frame rate.")
    if front == wrist or not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", c) for c in (front, wrist)):
        raise ValueError("Specify two different recording camera names.")
    cameras = [f"observation.images.{c}" for c in (front, wrist)]
    for camera in cameras:
        if info["features"].get(camera, {}).get("dtype") != "video":
            raise ValueError(f"Missing recorded RGB video for {camera}")

    try:
        import pyarrow.parquet as pq
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError("Run export with the pi05_droid uv project's local dependency group.") from exc

    columns = ["episode_index", "length", "tasks", "data/chunk_index", "data/file_index"]
    columns.extend(f"videos/{c}/{k}" for c in cameras for k in ("chunk_index", "file_index", "from_timestamp"))
    episodes = pq.read_table(source / "meta/episodes", columns=columns).sort_by("episode_index").to_pylist()
    if not episodes or [e["episode_index"] for e in episodes] != list(range(info["total_episodes"])):
        raise ValueError("Missing or duplicate UR5e episodes.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        writer = LeRobotDataset.create("local/ur5e_droid", fps=DROID_HZ, root=staged, robot_type="panda",
                                       features=_FEATURES, use_videos=False)
        for episode in episodes:
            if len(episode["tasks"]) != 1 or not episode["tasks"][0].strip():
                raise ValueError("Each UR5e demonstration needs exactly one task.")
            try:
                batch = _transitions(source, episode, yaw_deg)
            except ValueError as exc:
                raise ValueError(f"Episode {episode['episode_index']}: {exc}") from exc
            indices = batch.source_indices
            if not len(indices) or np.any(indices < 0) or np.any(indices >= episode["length"]):
                raise ValueError(f"Invalid frame selection for episode {episode['episode_index']}")
            views = [_images(source, episode, camera, indices, info["fps"]) for camera in cameras]
            rows = zip(batch.joint_position, batch.gripper_position, batch.actions, *views, strict=True)
            for q, grip, action, base, hand in rows:
                # OpenPI's LeRobot repack requires both exteriors. DroidInputs uses only the first.
                writer.add_frame({
                    "joint_position": np.asarray(q, np.float32),
                    "gripper_position": np.asarray(grip, np.float32).reshape(1),
                    "actions": np.asarray(action, np.float32),
                    "exterior_image_1_left": base, "exterior_image_2_left": base,
                    "wrist_image_left": hand, "task": episode["tasks"][0],
                })
            writer.save_episode()
            # The pinned v2.1 writer keeps all embedded images in memory after saving.
            writer.hf_dataset = writer.create_hf_dataset()
        settings = dict(source=source.name, yaw_deg=yaw_deg, front=front, wrist=wrist, open_width_mm=OPEN_WIDTH_MM)
        (staged / SETTINGS_FILE).write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output directory appeared during conversion: {output}")
        staged.rename(output)
        return writer.meta.total_episodes, writer.meta.total_frames
