from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.pi05_droid.benchmarks.export_urdf import export_urdf
from vai_robotics.pi05_droid.benchmarks.kinematics import BASE_ROTATION, HOME_RAD, ArmKinematics
from vai_robotics.pi05_droid.ur5e.scene import ARM, DRIVE, build_model
from vai_robotics.ur5e.rg2_visual import OPEN_STOP_RAD


class UrdfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(objects=False)
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.urdf = export_urdf(Path(folder.name) / "robot")
        cls.arm = ArmKinematics(cls.urdf)

    def simulate(self, q, closing=0.):
        data = mujoco.MjData(self.model)
        data.qpos[ARM], data.qpos[DRIVE:DRIVE + 6] = q, OPEN_STOP_RAD + closing
        mujoco.mj_forward(self.model, data)
        return data

    def test_link_poses_match_the_mujoco_model(self):
        settings = f'<mujoco><compiler meshdir="{self.urdf.parent}/meshes" fusestatic="false"/></mujoco>'
        exported = mujoco.MjModel.from_xml_string(self.urdf.read_text().replace(
            '<robot name="ur5e_rg2">', f'<robot name="ur5e_rg2">{settings}'))
        q, closing = np.array([.4, -1.2, .9, -.5, .7, -.3]), .8
        source, copy = self.simulate(q, closing), mujoco.MjData(exported)
        copy.qpos[:] = closing
        for joint, angle in zip(range(6), q, strict=True):
            copy.joint(self.model.joint(joint).name).qpos[0] = angle
        mujoco.mj_forward(exported, copy)
        for body in ("wrist_3_link", "rg2_left_finger", "rg2_right_finger", "rg2_left_inner"):
            np.testing.assert_allclose(BASE_ROTATION.apply(copy.body(body).xpos), source.body(body).xpos, atol=1e-6)

    def test_one_drive_moves_every_gripper_joint(self):
        joints = [joint for joint in ElementTree.parse(self.urdf).iterfind("joint") if joint.get("type") == "revolute"]
        coupled = [joint for joint in joints if joint.find("mimic") is not None]
        self.assertEqual((len(joints), len(coupled)), (12, 5))
        self.assertEqual({joint.find("mimic").get("joint") for joint in coupled}, {"finger_joint"})

    def test_forward_kinematics_match_the_mujoco_flange(self):
        np.testing.assert_allclose(HOME_RAD, self.model.key("home").qpos[ARM])
        for q in (HOME_RAD, np.array([.4, -1.2, .9, -.5, .7, -.3])):
            site = self.simulate(q).site("attachment_site")
            xyz, rotation = self.arm.pose(q)
            np.testing.assert_allclose(xyz, site.xpos, atol=1e-6)
            np.testing.assert_allclose(rotation.as_matrix(), site.xmat.reshape(3, 3), atol=1e-6)

    def test_control_point_moves_along_the_tool_axis(self):
        flange, rotation = self.arm.pose(HOME_RAD)
        tip, _ = ArmKinematics(self.urdf, tcp_z_m=.2).pose(HOME_RAD)
        np.testing.assert_allclose(tip - flange, rotation.apply([0, 0, .2]), atol=1e-9)

    def test_inverse_kinematics_reaches_a_nearby_pose(self):
        xyz, rotation = self.arm.pose(HOME_RAD)
        target = xyz + [.03, -.02, -.04], Rotation.from_rotvec([.1, -.05, .2]) * rotation
        reached = self.arm.pose(self.arm.joints(target, HOME_RAD))
        np.testing.assert_allclose(reached[0], target[0], atol=1e-5)
        self.assertLess((reached[1] * target[1].inv()).magnitude(), 1e-5)


if __name__ == "__main__":
    unittest.main()
