"""The one file with the settings of the real experiment."""

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from vai_robotics.pi05_droid.models import find_model
from vai_robotics.pi05_droid.ur5e import __main__ as cli
from vai_robotics.pi05_droid.ur5e.experiment import PATH, Experiment
from vai_robotics.pi05_droid.ur5e.kinematics import Control
from vai_robotics.pi05_droid.ur5e.real_session import Limits


class ExperimentTest(unittest.TestCase):
    def load(self, old="", new=""):
        text = PATH.read_text()
        self.assertIn(old, text)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.toml"
            path.write_text(text.replace(old, new, 1))
            return Experiment.load(path)

    def test_the_file_is_complete_and_can_be_recorded(self):
        experiment = Experiment.load()
        self.assertEqual((experiment.predictions, experiment.steps_per_prediction), (100, 8))
        json.dumps(experiment.record(), allow_nan=False)
        self.assertIsNone(self.load("reach_mm = inf", "reach_mm = inf").record()["reach_mm"])
        self.assertIsNone(self.load("wrist_exposure_ms = ", 'wrist_exposure_ms = "auto"  # ').wrist_exposure_ms)

    def test_missing_unknown_and_invalid_values_are_refused(self):
        for old, new, message in (("min_z_closed_mm = ", "# ", "min_z_closed_mm"), ("min_z_closed_mm = ", "speed = 1\nmin_z_closed_mm = ", "speed"),
                                  ("min_z_closed_mm = ", "min_z_closed_mm = nan  # ", "min_z_closed_mm"),
                                  ("min_z_mm = ", "min_z_mm = nan  # ", "min_z_mm"),
                                  ("gripper_force_n = 20", "gripper_force_n = 50", "gripper_force_n"),
                                  ("use_gripper = true", "use_gripper = 1", "use_gripper"),
                                  ("reach_mm = inf", "reach_mm = 0", "reach_mm")):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, message):
                self.load(old, new)

    def test_real_takes_them_from_nowhere_else(self):
        command = ["real", "--robot-ip", "arm", "--gripper-ip", "gripper"]
        cli.parse_args(command)
        for option in ("--min-z-mm", "--reach-mm", "--chunks", "--gripper-force-n"):
            with self.subTest(option=option), patch("sys.stderr"), self.assertRaises(SystemExit):
                cli.parse_args([*command, option, "20"])

    def test_real_passes_every_value_on_and_records_it(self):
        experiment = Experiment.load()
        with TemporaryDirectory() as directory, patch.object(cli, "connect") as connect, \
                patch.object(cli, "open_window"), patch("vai_robotics.pi05_droid.serve.load_policy"), patch("builtins.print"), \
                patch("vai_robotics.pi05_droid.ur5e.recording.RealRecorder") as recorder, \
                patch("vai_robotics.pi05_droid.ur5e.real_session.RealSession") as session:
            connect.return_value.__enter__.return_value = "arm", "gripper", "cameras"
            opened = session.return_value.__enter__.return_value
            opened.tool_length_mm, opened.reset_pose = 130., (np.zeros(3), None)
            cli.run(cli.parse_args(["real", "--robot-ip", "arm", "--gripper-ip", "gripper", "--seed", "7",
                                    "--record-dir", directory]))
        hardware, options = connect.call_args.kwargs, session.call_args.kwargs
        self.assertEqual(hardware["force_n"], experiment.gripper_force_n)
        self.assertEqual(hardware["wrist_exposure_ms"], experiment.wrist_exposure_ms)
        self.assertEqual(hardware["max_lead"], (experiment.stop_lag_mm / 1000, experiment.stop_lag_rad))
        self.assertEqual(options["chunks"], experiment.predictions)
        self.assertEqual(options["horizon"], experiment.steps_per_prediction)
        self.assertEqual(options["limits"], Limits(
            experiment.min_z_closed_mm / 1000, experiment.reach_mm / 1000, experiment.min_z_mm / 1000,
            experiment.min_x_mm / 1000))
        self.assertEqual([round(1000 * options["limits"].lowest_z(rise)) for rise in (0., .007, .1)],
                         [experiment.min_z_closed_mm, max(experiment.min_z_closed_mm - 7, experiment.min_z_mm), experiment.min_z_mm])
        self.assertEqual(options["fingertip_offset_m"], experiment.fingertip_offset_mm / 1000)
        self.assertEqual(options["use_gripper"], experiment.use_gripper)
        self.assertEqual(options["reset_deg"], experiment.initial_joints_deg)
        self.assertEqual(options["control"], Control(positions=False, response=(.0855, .698)))
        self.assertEqual(recorder.call_args.args[1], {
            "yaw_deg": 180., "control": asdict(Control()), "seed": 7,
            "model": find_model("pi05_droid").record()} | experiment.record())


if __name__ == "__main__":
    unittest.main()
