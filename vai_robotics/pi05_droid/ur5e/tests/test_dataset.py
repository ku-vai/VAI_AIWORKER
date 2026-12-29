"""Offline LeRobot conversion with two tasks sharing Parquet and MP4 shards."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
import numpy as np

from vai_robotics.pi05_droid.droid_dataset import SETTINGS_FILE, moving_range
from vai_robotics.pi05_droid.ur5e.dataset import export_dataset
from vai_robotics.pi05_droid.ur5e.kinematics import FRANKA_RESPONSE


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
                    "observation.eef_pose": [.3 + .001 * i, .2, .4, 1., 0., 0., 0.],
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

        counts = export_dataset(self.source, self.output, yaw_deg=180., fingertip_offset_mm=80., front="tripod", wrist="hand")
        self.assertEqual(counts, (2, 6))
        settings = json.loads((self.output / SETTINGS_FILE).read_text())
        self.assertEqual((settings["yaw_deg"], settings["fingertip_offset_mm"], settings["franka_response"]),
                         (180., 80., list(FRANKA_RESPONSE)))
        self.assertEqual([(e["source_episode"], e["steps"], e["clipped_steps"]) for e in settings["episodes"]],
                         [(0, 3, 0), (1, 3, 0)])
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
            export_dataset(self.source, self.output, yaw_deg=90., fingertip_offset_mm=0., front="tripod", wrist="hand")
        self.assertFalse(self.output.exists())

    def test_invalid_destinations_and_camera_names_fail_before_conversion(self):
        self.output.mkdir()
        for path in (self.output, self.source / "nested"):
            with self.assertRaisesRegex(ValueError, "new output"):
                export_dataset(self.source, path, yaw_deg=90., fingertip_offset_mm=0.)
        with self.assertRaisesRegex(ValueError, "Missing recorded"):
            export_dataset(self.source, self.root / "missing", yaw_deg=90., fingertip_offset_mm=0.)

    def test_all_failing_episodes_are_named_together(self):
        with patch("vai_robotics.pi05_droid.ur5e.dataset.convert_recording", side_effect=ValueError("bad")), \
                self.assertRaisesRegex(ValueError, "(?s)Episode 0: bad.*Episode 1: bad.*--skip-episodes 0 1"):
            export_dataset(self.source, self.output, yaw_deg=180., fingertip_offset_mm=0., front="tripod", wrist="hand")
        self.assertFalse(self.output.exists())

    def test_episodes_that_begin_elsewhere_are_refused_and_low_ones_counted(self):
        options = dict(yaw_deg=180., fingertip_offset_mm=0., front="tripod", wrist="hand")
        with self.assertRaisesRegex(ValueError, "(?s)Episode 0: .*J3 5.0.*--skip-episodes 0 1"):
            export_dataset(self.source, self.output, start_joints_deg=[0, 0, 5, 0, 0, 0], **options)
        self.assertFalse(self.output.exists())
        export_dataset(self.source, self.output, start_joints_deg=[0, 0, 1, 0, 0, 0], min_z_closed_mm=443, **options)
        settings = json.loads((self.output / SETTINGS_FILE).read_text())
        # Both are at 400 mm, but the fingertips are 44 mm higher when open and 8 mm higher at 55 mm.
        self.assertEqual([(e["steps_too_low"], e["lowest_as_closed_mm"]) for e in settings["episodes"]],
                         [(0, 443.6), (3, 408.4)])
        export_dataset(self.source, self.root / "other", min_z_mm=401, **options)  # for any width
        settings = json.loads((self.root / "other" / SETTINGS_FILE).read_text())
        self.assertEqual([(e["steps_too_low"], e["lowest_tcp_mm"]) for e in settings["episodes"]], [(3, 400.)] * 2)

    def test_skipped_episodes_are_left_out(self):
        options = dict(yaw_deg=180., fingertip_offset_mm=0., front="tripod", wrist="hand")
        self.assertEqual(export_dataset(self.source, self.output, skip=[0], **options), (1, 3))
        with self.assertRaisesRegex(ValueError, "No such episodes"):
            export_dataset(self.source, self.root / "other", skip=[5], **options)


class MovingRangeTest(unittest.TestCase):
    def test_waiting_at_both_ends_is_removed_but_not_in_between(self):
        joints, grip = np.zeros((41, 7)), np.zeros(40)
        joints[11:, 2], joints[21:, 2] = .1, .2
        grip[24:] = 1.
        self.assertEqual(moving_range(joints, grip), slice(10, 33))
        self.assertEqual(moving_range(np.zeros((41, 7)), np.zeros(40)), slice(0, 0))
