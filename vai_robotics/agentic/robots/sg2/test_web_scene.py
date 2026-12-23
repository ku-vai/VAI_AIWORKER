"""Offline equivalence checks for the SG2 WebGL asset and MuJoCo."""
import json
from pathlib import Path
import struct
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.agentic.robots.sg2.robot import GRIPS, JOINT_NAMES
from vai_robotics.agentic.robots.sg2.web_scene import robot_asset
from utils import get_sg2_gripper_joint_names, get_sg2_gripper_qpos_from_driver_qpos


def transform(item):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(item["quat"]).as_matrix()
    result[:3, 3] = item["pos"]
    return result


def browser_pose(body, q):
    pose = transform(body)
    if joint := body["joint"]:
        value = q[joint["index"]] * joint["scale"] + joint["offset"]
        delta = np.eye(4)
        axis = np.array(joint["axis"])
        if joint["kind"] == "slide":
            delta[:3, 3] = axis * value
        else:
            delta[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            delta[:3, 3] = joint["pos"] - delta[:3, :3] @ joint["pos"]
        pose = pose @ delta
    return pose


class WebScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scene = Path(__file__).resolve().parents[4] / "VR_teleoperation/xml/ffw_sg2.xml"
        cls.model = mujoco.MjModel.from_xml_path(str(scene))
        cls.blob = robot_asset(cls.model)
        size, = struct.unpack_from("<I", cls.blob)
        cls.manifest = json.loads(cls.blob[4:4+size])
        cls.data = memoryview(cls.blob)[4+size:]
        cls.addClassCleanup(robot_asset.cache_clear)

    def test_compact_indexed_meshes(self):
        self.assertIs(self.blob, robot_asset(self.model))
        self.assertEqual(self.manifest["version"], 1)
        self.assertEqual(self.manifest["joint_names"], list(JOINT_NAMES))
        self.assertEqual(len(self.manifest["meshes"]), self.model.nmesh + 1)
        self.assertEqual(len(self.manifest["bodies"]), self.model.nbody)
        for mesh in self.manifest["meshes"]:
            if mesh["name"] == "wrist_camera":
                vertices = np.frombuffer(self.data, "<f4", mesh["vertices"] * 3, mesh["position"]).reshape(-1, 3)
                normals = np.frombuffer(self.data, "<f4", mesh["vertices"] * 3, mesh["normal"]).reshape(-1, 3)
                faces = np.frombuffer(self.data, "<u2", mesh["indices"], mesh["index"]).reshape(-1, 3)
                boxes = (self.model.geom_type == mujoco.mjtGeom.mjGEOM_BOX) & (self.model.geom_rgba[:, 3] > 0)
                self.assertEqual(sum(boxes), 2)
                for size in self.model.geom_size[boxes]:
                    np.testing.assert_allclose(np.max(np.abs(vertices), axis=0), size)
                a, b, c = vertices[faces].transpose(1, 0, 2)
                self.assertTrue(np.all((np.cross(b-a, c-a) * normals[faces[:, 0]]).sum(axis=1) > 0))
                continue
            index = self.model.mesh(mesh["name"]).id
            for key, values, start in (
                ("position", self.model.mesh_vert, self.model.mesh_vertadr[index]),
                ("normal", self.model.mesh_normal, self.model.mesh_normaladr[index]),
            ):
                self.assertEqual(mesh[key] % 4, 0)
                data = np.frombuffer(self.data, "<f4", mesh["vertices"] * 3, mesh[key])
                np.testing.assert_array_equal(data.reshape(-1, 3), values[start:start + mesh["vertices"]])
            faces = np.frombuffer(self.data, "<u2", mesh["indices"], mesh["index"])
            start = self.model.mesh_faceadr[index]
            np.testing.assert_array_equal(faces.reshape(-1, 3),
                                          self.model.mesh_face[start:start + self.model.mesh_facenum[index]])

    def test_transforms_include_gripper_followers_and_mesh_local_frames(self):
        model = self.model
        data = mujoco.MjData(model)
        limits = np.array([model.joint(name).range for name in JOINT_NAMES])
        rng = np.random.default_rng(27)
        for q in rng.uniform(*limits.T, size=(3, len(limits))):
            for name, value in zip(JOINT_NAMES, q, strict=True):
                data.joint(name).qpos[:] = value
            for hand, index in GRIPS.items():
                values = get_sg2_gripper_qpos_from_driver_qpos(q[index])
                for name, value in zip(get_sg2_gripper_joint_names(hand), values, strict=True):
                    data.joint(name).qpos[:] = value
            mujoco.mj_forward(model, data)
            world = {-1: np.eye(4)}
            for i, body in enumerate(self.manifest["bodies"]):
                world[i] = world[body["parent"]] @ browser_pose(body, q)
                np.testing.assert_allclose(world[i][:3, 3], data.xpos[i], atol=1e-10)
                np.testing.assert_allclose(world[i][:3, :3], data.xmat[i].reshape(3, 3), atol=1e-10)
                visible = np.flatnonzero((model.geom_bodyid == i) & (model.geom_group != 3)
                                         & (model.geom_rgba[:, 3] > 0))
                for g, geom in zip(visible, body["geoms"], strict=True):
                    actual = world[i] @ transform(geom)
                    mesh = model.geom_dataid[g]
                    self.assertEqual(self.manifest["meshes"][geom["mesh"]]["name"],
                                     model.mesh(mesh).name if mesh >= 0 else "wrist_camera")
                    np.testing.assert_allclose(actual[:3, 3], data.geom_xpos[g], atol=1e-10)
                    np.testing.assert_allclose(actual[:3, :3], data.geom_xmat[g].reshape(3, 3), atol=1e-10)
