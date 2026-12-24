"""Download a random part of the public DROID dataset, to keep general skills in training or to test them."""

from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import av
import numpy as np

from ..droid_dataset import moving_range, write_dataset
from ..policy import prepare_image


_REVISION = "56b622ac23335c2bb5909e1e3c72416033c65acf"
_URL = f"https://huggingface.co/datasets/cadene/droid_1.0.1/resolve/{_REVISION}"
_EPISODES = 95600
_COLUMNS = ("observation.state.joint_position", "observation.state.gripper_position", "action.joint_velocity",
            "action.gripper_position", "language_instruction", "is_episode_successful")


def _download(name, path):
    with urlopen(f"{_URL}/{name}", timeout=60) as response, path.open("wb") as file:
        shutil.copyfileobj(response, file, length=1024 * 1024)
    return path


def _frames(path):
    with av.open(str(path)) as video:
        return [prepare_image(frame.to_ndarray(format="rgb24")) for frame in video.decode(video=0)]


def _episode(index, exterior, folder):
    """Return (task, rows) of a successful episode with an instruction, or None."""
    import pyarrow.parquet as pq

    chunk = f"chunk-{index // 1000:03d}"
    path = _download(f"data/{chunk}/episode_{index:06d}.parquet", folder / f"{index}.parquet")
    table = pq.read_table(path, columns=list(_COLUMNS)).to_pydict()
    path.unlink()
    q, grip, velocity, command = (np.array(table[key], float).reshape(len(table[key]), -1) for key in _COLUMNS[:4])
    task = np.ravel(table["language_instruction"][:1])[0].strip()
    if not task or not np.ravel(table["is_episode_successful"][:1])[0] or len(q) < 2:
        return None
    kept = moving_range(q, command[:-1, 0])
    if kept.stop - kept.start < 15:
        return None
    images = []
    for camera in (exterior, "wrist_left"):
        name = f"videos/{chunk}/observation.images.{camera}/episode_{index:06d}.mp4"
        path = _download(name, folder / f"{index}-{camera}.mp4")
        images.append(_frames(path))
        path.unlink()
        if len(images[-1]) != len(q):
            return None
    actions = np.column_stack([velocity, command]).astype(np.float32)
    return task, list(zip(q[kept], grip[kept], actions[kept], *(view[kept] for view in images), strict=True))


def _attempt(job):
    try:
        return _episode(*job)
    except (OSError, av.FFmpegError) as exc:
        print(f"DROID episode {job[0]} skipped: {exc}", flush=True)
        return None


def download_droid(output, episodes, seed):
    """Write randomly chosen successful episodes. DROID's own commands are the actions."""
    if not 0 < episodes <= 10000:
        raise ValueError("Expected 1 to 10000 episodes.")
    rng, used = np.random.default_rng(seed), []
    order = rng.permutation(_EPISODES)
    exteriors = rng.choice(["exterior_1_left", "exterior_2_left"], _EPISODES)
    settings = dict(source="cadene/droid_1.0.1", seed=seed, source_episodes=used)
    output = Path(output).expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output.parent) as folder, ThreadPoolExecutor(6) as pool:
        def chosen():
            jobs = ((int(index), exteriors[index], Path(folder)) for index in order)
            # Small groups in a fixed order: reproducible, and only a few episodes in memory.
            while len(used) < episodes and (group := list(islice(jobs, 6))):
                for (index, *_), episode in zip(group, pool.map(_attempt, group), strict=True):
                    if episode is not None and len(used) < episodes:
                        used.append(index)
                        print(f"{len(used)}/{episodes} DROID episode {index}: {episode[0]}", flush=True)
                        yield episode

        return write_dataset(output, chosen(), settings)
