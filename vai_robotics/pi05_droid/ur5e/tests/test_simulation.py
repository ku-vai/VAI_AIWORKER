"""Exercise the UR5e preview without a display, graphics driver or robot."""

from dataclasses import replace
import os
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.pi05_droid.ur5e.kinematics import PandaFrame
from vai_robotics.pi05_droid.ur5e.rig import SIM_RIG
from vai_robotics.pi05_droid.ur5e.scene import BLOCK_SIZE_M, BLOCK_START_M, TABLE_TOP_M
from vai_robotics.pi05_droid.ur5e.simulation import Simulation


class SimulationTest(unittest.TestCase):
    def test_seed_and_step(self):
        q = np.array([-1.5, -1.5, 1.5, -1.5, -1.5, 0.])
        with Simulation(objects=False) as sim:
            sim.reset(joints=q, width_mm=75.)
            np.testing.assert_array_equal(sim.joints(), q)
            self.assertAlmostEqual(sim.width_mm(), 75.)
            xyz, rot = sim.pose()
            goal = xyz + [.15, 0, 0], Rotation.from_rotvec([0, 0, .8]) * rot
            for _ in range(15):
                sim.step(goal, True)
            self.assertAlmostEqual(sim._data.time, 1., places=2)
            position, orientation = sim.pose()
            self.assertLess(np.linalg.norm(position - goal[0]), .005)  # .15 m within a second
            self.assertLess((orientation * goal[1].inv()).magnitude(), .02)
            self.assertLess(sim.width_mm(), .5)
            sim.step(sim.pose(), False)
            self.assertGreater(sim.width_mm(), 0.)

    def test_default_yaw_agrees_with_the_wrist_camera(self):
        """In DROID, Panda -X moves the wrist view up and Panda +Y moves it right."""
        def block_centre(sim):
            red, green, blue = sim.images()["wrist"].astype(int).transpose(2, 0, 1)
            rows, columns = np.nonzero((red > 40) & (red > 2 * green) & (red > 2 * blue))
            return np.array([columns.mean(), rows.mean()])

        for panda_motion, view_motion in (([-.04, 0, 0], [0, -1]), ([0, .04, 0], [1, 0])):
            with self.subTest(panda_motion=panda_motion), Simulation() as sim:
                xyz, rot = sim.pose()
                before = block_centre(sim)
                motion = PandaFrame((xyz, rot), yaw_deg=SIM_RIG.yaw_deg)._base.apply(panda_motion)
                for _ in range(15):
                    sim.step((xyz + motion, rot), False)
                moved = before - block_centre(sim)  # the block drifts against the motion of the view
                self.assertGreater(np.linalg.norm(moved), 10)
                self.assertGreater(moved @ view_motion / np.linalg.norm(moved), .95)

    def test_invalid_samples_do_not_advance_physics(self):
        with Simulation() as sim:
            start = sim.joints()
            for invalid in (dict(width_mm=np.nan), dict(joints=np.zeros(7)), dict(joints=[9.] * 6)):
                with self.assertRaises(ValueError):
                    sim.reset(**invalid)
            with self.assertRaises(ValueError):
                sim.step(([0, 0, np.inf], Rotation.identity()), False)
            with self.assertRaises(ValueError):
                sim.step(sim.pose(), None)
            np.testing.assert_array_equal(sim.joints(), start)

    def test_grasps_lifts_and_releases_the_block_then_resets(self):
        with Simulation() as sim:
            start = sim.qpos()
            rot = sim.pose()[1]
            x, y, z = BLOCK_START_M

            def move(height, closed, steps):
                begin = sim.pose()[0]
                for part in np.linspace(0, 1, steps + 1)[1:]:
                    sim.step((begin + part * ([x, y, height] - begin), rot), closed)
                for _ in range(8):  # let the arm catch up
                    sim.step(([x, y, height], rot), closed)

            move(.40, False, 30)
            move(z + .212, False, 35)
            self.assertAlmostEqual(sim.block_lift_mm(), 0., places=1)
            move(z + .212, True, 20)
            # The fingers stop on the block and report its width instead of closing fully.
            self.assertAlmostEqual(sim.width_mm(), 1000 * BLOCK_SIZE_M, delta=1.5)
            move(.40, True, 40)
            lift = sim.block_lift_mm()
            self.assertGreater(lift, 100.)
            move(.40, True, 75)
            self.assertAlmostEqual(sim.block_lift_mm(), lift, delta=2.)
            move(.40, False, 20)
            self.assertAlmostEqual(sim.block_lift_mm(), 0., delta=1.)
            sim.reset()
            np.testing.assert_array_equal(sim.qpos(), start)

    def test_control_point_stays_in_place_while_the_wrist_turns(self):
        with Simulation(rig=replace(SIM_RIG, tcp_z_m=.21)) as sim:
            (flange, _), (xyz, rot) = sim._flange(), sim.pose()
            np.testing.assert_allclose(rot.inv().apply(xyz - flange), [0, 0, .21], atol=1e-12)
            for _ in range(45):
                sim.step((xyz, Rotation.from_rotvec([.3, 0, 0]) * rot), False)
            position, orientation = sim.pose()
            self.assertGreater((orientation * rot.inv()).magnitude(), .25)
            self.assertLess(np.linalg.norm(position - xyz), .003)
            self.assertGreater(np.linalg.norm(sim._flange()[0] - flange), .04)

    def test_table_and_floor_stop_the_fingers(self):
        for position, surface in (((.05, .40), TABLE_TOP_M), ((.42, .40), 0.)):
            with self.subTest(surface=surface), Simulation() as sim:
                rot = sim.pose()[1]
                for height in (.45, surface + .17):  # 2 cm below contact
                    for _ in range(120):
                        sim.step(([*position, height], rot), False)
                for side in ("left", "right"):
                    pad = sim._data.geom(f"rg2_{side}_finger_pad")
                    lowest = pad.xpos[2] - np.abs(pad.xmat.reshape(3, 3)[2]) @ sim._model.geom_size[pad.id]
                    self.assertAlmostEqual(lowest, surface, delta=.003)

    def test_hardware_preview_has_no_table_or_block(self):
        with Simulation(objects=False) as sim:
            self.assertEqual(sim.qpos().size, 12)
            with self.assertRaises(KeyError):
                sim.block_lift_mm()

    @unittest.skipUnless(os.getenv("MUJOCO_GL") == "osmesa", "Set MUJOCO_GL=osmesa for software rendering.")
    def test_rgb_views(self):
        with Simulation() as sim:
            images = sim.images()
            self.assertEqual(set(images), {"front", "wrist"})
            for frame in images.values():
                self.assertEqual(frame.dtype, np.uint8)
                self.assertEqual(frame.shape, (240, 320, 3))
                self.assertGreater(frame.std(), 1.)
            self.assertFalse(np.array_equal(images["front"], images["wrist"]))
            sim.step(sim.pose(), True)
            self.assertFalse(np.array_equal(sim.images()["wrist"], images["wrist"]))
