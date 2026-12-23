"""Offline LeRobot conversion with two tasks sharing Parquet and MP4 shards."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
import numpy as np

from vai_robotics.pi05_droid.ur5e.dataset import SETTINGS_FILE, export_dataset


@unittest.skipUnless(find_spec("pyarrow") and find_spec("lerobot") and find_spec("lerobot.common"),
                     "requires the pi05_droid local dependency group")
class DatasetTest(unittest.TestCase):
    def setUp(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source, self.output = self.root / "ur5e", self.root / "panda"
        cameras = ["observation.images.tripod", "observation.images.hand"]
        info = dict(codebase_version="v3.0", robot_type="ur5e", fps=50, total_episodes=2,
                    features={camera: {"dtype": "video"} for camera in cameras})
        episodes, rows = [], []
        for episode in range(2):
            meta = {"episode_index": episode, "tasks": [f"task {episode}"], "length": 12,
                    "data/chunk_index": 0, "data/file_index": 0}
            for camera in cameras:
                key = f"videos/{camera}"
                meta.update({f"{key}/chunk_index": 0, f"{key}/file_index": 0,
                             f"{key}/from_timestamp": episode * 12 / 50})
            episodes.append(meta)
            for i in range(12):
                rows.append({
                    "episode_index": episode, "frame_index": i, "control.elapsed_s": i / 50,
                    "observation.eef_pose": [.3 + .0001 * i, .2, .4, 1., 0., 0., 0.],
                    "observation.state": [0.] * 6 + [110. - 55. * episode],
                    "action": [0.] * 6 + [110. * episode],
                })
        for name, data in (("meta/episodes", episodes), ("data", rows)):
            path = self.source / name / "chunk-000/file-000.parquet"
            path.parent.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist(data), path)
        (self.source / "meta/info.json").write_text(json.dumps(info))
        for role, camera in enumerate(cameras):
            path = self.source / "videos" / camera / "chunk-000/file-000.mp4"
            path.parent.mkdir(parents=True)
            with av.open(str(path), "w") as video:
                stream = video.add_stream("libx264", rate=50)
                stream.width, stream.height = 64, 32
                stream.pix_fmt = "yuv420p"
                for i in range(24):
                    level = 20 + role * 100 + i * 5
                    image = np.full((32, 64, 3), level, dtype=np.uint8)
                    video.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
                video.mux(stream.encode())

    def test_two_episodes_roundtrip_with_images_tasks_and_actions(self):
        import datasets
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        counts = export_dataset(self.source, self.output, yaw_deg=180., front="tripod", wrist="hand")
        self.assertEqual(counts, (2, 6))
        self.assertEqual(json.loads((self.output / SETTINGS_FILE).read_text()), {
            "source": "ur5e", "yaw_deg": 180., "front": "tripod", "wrist": "hand", "open_width_mm": 110.})
        with patch.object(datasets.config, "HF_DATASETS_CACHE", self.root / "cache"):
            result = LeRobotDataset("local/ur5e_droid", root=self.output,
                                    delta_timestamps={"actions": [i / 15 for i in range(16)]})
        self.assertEqual((result.meta.info["codebase_version"], result.fps, len(result)), ("v2.1", 15, 6))
        for episode in range(2):
            row = result[episode * 3]
            self.assertEqual(row["task"], f"task {episode}")
            self.assertEqual(row["joint_position"].shape, (7,))
            self.assertAlmostEqual(row["gripper_position"].item(), .5 * episode)
            self.assertEqual(row["actions"].shape, (16, 8))
            np.testing.assert_allclose(row["actions"][:, 7], 1 - episode)
            front = row["exterior_image_1_left"]
            self.assertEqual(front.shape, (3, 224, 224))
            np.testing.assert_array_equal(front, row["exterior_image_2_left"])
            for step, source_frame in enumerate((0, 3, 6)):
                sample = result[episode * 3 + step]
                expected = 20 + episode * 60 + source_frame * 5
                self.assertAlmostEqual(sample["timestamp"].item(), step / 15)
                for camera, level in (("exterior_image_1_left", expected), ("wrist_image_left", expected + 100)):
                    self.assertAlmostEqual(sample[camera][:, 112, 112].mean().item() * 255, level, delta=4)

    def test_no_partial_publication_when_later_episode_video_is_truncated(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.source / "meta/episodes/chunk-000/file-000.parquet"
        episodes = pq.read_table(path).to_pylist()
        episodes[1]["videos/observation.images.hand/from_timestamp"] = 23 / 50
        pq.write_table(pa.Table.from_pylist(episodes), path)
        with self.assertRaisesRegex(ValueError, "Missing .*hand frame for episode 1"):
            export_dataset(self.source, self.output, yaw_deg=90., front="tripod", wrist="hand")
        self.assertFalse(self.output.exists())

    def test_invalid_destinations_and_camera_names_fail_before_conversion(self):
        self.output.mkdir()
        for path in (self.output, self.source / "nested"):
            with self.assertRaisesRegex(ValueError, "new output"):
                export_dataset(self.source, path, yaw_deg=90.)
        with self.assertRaisesRegex(ValueError, "Missing recorded"):
            export_dataset(self.source, self.root / "missing", yaw_deg=90.)
