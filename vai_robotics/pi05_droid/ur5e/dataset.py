"""Convert local UR5e LeRobot v3 demonstrations to OpenPI's LeRobot v2.1 format."""

import json
from pathlib import Path
import re

import av
import numpy as np

from vai_robotics.ur5e.initial_pose import check_start
from vai_robotics.ur5e.rg2_visual import OPEN_WIDTH_MM, fingertip_rise_mm

from ..droid_dataset import moving_range, write_dataset
from ..policy import prepare_image
from .kinematics import FRANKA_RESPONSE
from .ur5e_to_panda import convert_recording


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


def _transitions(root, episode, start_joints_deg, **settings):
    """Return the converted episode and two heights in mm of every recorded frame: that of the TCP, and the one
    at which the TCP of a closed gripper would have its fingertips at the same place."""
    import pyarrow.parquet as pq

    columns = ["frame_index", "control.elapsed_s", "observation.eef_pose", "observation.state", "action"]
    frames = pq.read_table(_shard(root, episode, "data", "parquet"), columns=columns,
                           filters=[("episode_index", "=", episode["episode_index"])])
    if not np.array_equal(frames["frame_index"].to_numpy(), np.arange(episode["length"])):
        raise ValueError("Missing or unordered frames")
    elapsed, pose, state, action = (np.asarray(frames[key].to_pylist()) for key in columns[1:])
    if start_joints_deg is not None:
        check_start(state[0, :6], start_joints_deg)
    return convert_recording(elapsed.reshape(-1), pose, state, action, response=FRANKA_RESPONSE, **settings), \
        1000 * pose[:, 2], 1000 * pose[:, 2] + [fingertip_rise_mm(width) for width in state[:, -1]]


def _read_source(source, cameras):
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0" or info.get("robot_type") != "ur5e":
        raise ValueError("Expected a LeRobot v3.0 UR5e recording.")
    if not isinstance(info.get("fps"), int) or info["fps"] <= 0:
        raise ValueError("Expected a positive integer recording frame rate.")
    for camera in cameras:
        if info["features"].get(camera, {}).get("dtype") != "video":
            raise ValueError(f"Missing recorded RGB video for {camera}")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Run export with the pi05_droid uv project's local dependency group.") from exc

    columns = ["episode_index", "length", "tasks", "data/chunk_index", "data/file_index"]
    columns.extend(f"videos/{c}/{k}" for c in cameras for k in ("chunk_index", "file_index", "from_timestamp"))
    episodes = pq.read_table(source / "meta/episodes", columns=columns).sort_by("episode_index").to_pylist()
    if not episodes or [e["episode_index"] for e in episodes] != list(range(info["total_episodes"])):
        raise ValueError("Missing or duplicate UR5e episodes.")
    return info["fps"], episodes


def export_dataset(source, output, *, yaw_deg, fingertip_offset_mm, start_joints_deg=None,
                   min_z_mm=-np.inf, min_z_closed_mm=-np.inf, front="front", wrist="wrist", skip=()):
    """Write a new local dataset, returning the numbers of episodes and 15 Hz transitions.

    Every episode must begin at `start_joints_deg`, because the virtual Panda is placed relative to the start.
    Steps below `min_z_mm`, or below `min_z_closed_mm` for the gripper's width, are only counted. The policy cannot
    reach them.
    The settings are saved with it, since the rows alone do not reveal what they were made with.
    """
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("Choose a new output directory outside the source dataset.")
    if front == wrist or not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", c) for c in (front, wrist)):
        raise ValueError("Specify two different recording camera names.")
    cameras = [f"observation.images.{c}" for c in (front, wrist)]
    fps, episodes = _read_source(source, cameras)
    if unknown := set(skip) - {episode["episode_index"] for episode in episodes}:
        raise ValueError(f"No such episodes to skip: {sorted(unknown)}")
    takes, report, failed = [], [], {}
    for episode in episodes:
        index = episode["episode_index"]
        if index in skip:
            continue
        try:
            if len(episode["tasks"]) != 1 or not episode["tasks"][0].strip():
                raise ValueError("Each UR5e demonstration needs exactly one task.")
            batch, height, as_closed = _transitions(source, episode, start_joints_deg, yaw_deg=yaw_deg,
                                         fingertip_offset_m=fingertip_offset_mm / 1000)
            kept = moving_range(batch.path, batch.actions[:, 7])
            indices = batch.source_indices[kept]
            if not len(indices):
                raise ValueError("Nothing moves.")
        except ValueError as exc:
            failed[index] = f"Episode {index}: {exc}"
            continue
        takes.append((episode, batch, kept, indices))
        report.append(dict(source_episode=index, task=episode["tasks"][0], steps=len(indices),
                           idle_steps_removed=len(batch.actions) - len(indices),
                           clipped_steps=int(batch.clipped[kept].sum()),
                           lowest_tcp_mm=round(float(height[indices].min()), 1),
                           lowest_as_closed_mm=round(float(as_closed[indices].min()), 1),
                           steps_too_low=int(((height < min_z_mm) | (as_closed < min_z_closed_mm))[indices].sum())))
        print("Episode {source_episode}: {steps} steps, {idle_steps_removed} idle removed, "
              "{clipped_steps} too fast, {steps_too_low} too low | {task}".format(**report[-1]), flush=True)
    if failed:
        raise ValueError("\n".join([*failed.values(), "Nothing was saved. To leave these episodes out, add "
                                    f"--skip-episodes {' '.join(map(str, sorted({*skip, *failed})))}"]))

    def convert():
        for episode, batch, kept, indices in takes:
            views = [_images(source, episode, camera, indices, fps) for camera in cameras]
            yield episode["tasks"][0], zip(batch.joint_position[kept], batch.gripper_position[kept],
                                           batch.actions[kept], *views, strict=True)

    settings = dict(source=f"{source.parent.name}/{source.name}", yaw_deg=yaw_deg, fingertip_offset_mm=fingertip_offset_mm,
                    start_joints_deg=start_joints_deg,
                    **{name: value for name, value in (('min_z_mm', min_z_mm), ('min_z_closed_mm', min_z_closed_mm))
                       if np.isfinite(value)},
                    franka_response=list(FRANKA_RESPONSE), front=front, wrist=wrist, open_width_mm=OPEN_WIDTH_MM,
                    skipped=sorted(skip), episodes=report)
    return write_dataset(output, convert(), settings)
