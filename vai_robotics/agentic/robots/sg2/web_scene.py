"""One immutable WebGL asset for the fixed-base SG2.

Version 1 is a little-endian uint32 header length, padded UTF-8 JSON and a
4-byte aligned buffer. Mesh offsets are bytes relative to that buffer. Positions
and normals are float32 triples; indices are uint16. All poses are local (meters,
xyzw) with the joint motion applied after the fixed body transform.
"""
from functools import lru_cache
import json
import struct

import mujoco
import numpy as np

from .robot import JOINT_NAMES


def _joint_map(model):
    """Resolve the 19 streamed coordinates and each finger's linear mimic joint."""
    drivers = {}
    for index, name in enumerate(JOINT_NAMES):
        joint = model.joint(name).id
        reference = float(model.qpos0[model.jnt_qposadr[joint]])
        drivers[joint] = (index, 1.0, -reference)
    for eq in range(model.neq):
        if model.eq_type[eq] != mujoco.mjtEq.mjEQ_JOINT or not model.eq_active0[eq]:
            continue
        source = model.eq_obj2id[eq]
        if source not in drivers:
            continue
        # MuJoCo equalities act on displacement from each joint's qpos0.
        constant, slope, *higher = model.eq_data[eq, :5]
        if any(higher):
            raise ValueError("SG2 WebGL expects linear joint followers.")
        index, scale, offset = drivers[source]
        drivers[model.eq_obj1id[eq]] = (index, float(slope * scale), float(constant + slope * offset))

    joints = {}
    kinds = {mujoco.mjtJoint.mjJNT_HINGE: "hinge", mujoco.mjtJoint.mjJNT_SLIDE: "slide"}
    for joint, (index, scale, offset) in drivers.items():
        body = model.jnt_bodyid[joint]
        if body in joints or model.jnt_type[joint] not in kinds:
            raise ValueError("SG2 WebGL expects one slide or hinge per driven body.")
        joints[body] = dict(kind=kinds[model.jnt_type[joint]], index=index, scale=scale, offset=offset,
                            pos=model.jnt_pos[joint].tolist(), axis=model.jnt_axis[joint].tolist())
    return joints


def _pose(pos, quat):
    return dict(pos=pos.tolist(), quat=quat[[1, 2, 3, 0]].tolist())


def _stl(model, index):
    start = model.mesh_vertadr[index]
    n = int(model.mesh_vertnum[index])
    normal = model.mesh_normaladr[index]
    face = model.mesh_faceadr[index]
    triangles = slice(face, face + model.mesh_facenum[index])
    faces = model.mesh_face[triangles]
    if (n > 65536 or model.mesh_normalnum[index] != n
            or not np.array_equal(faces, model.mesh_facenormal[triangles])):
        raise ValueError(f"Unsupported SG2 WebGL mesh layout: {model.mesh(index).name}")
    return (model.mesh(index).name, model.mesh_vert[start:start+n],
            model.mesh_normal[normal:normal+n], faces)


def _camera_box(size):
    """The wrist cameras use MJCF box primitives instead of STL assets."""
    positions, normals, faces = [], [], []
    axes = np.eye(3)
    for i in range(3):
        for side in (-1, 1):
            normal = side * axes[i]
            u, v = axes[(i + 1) % 3], side * axes[(i + 2) % 3]
            base = len(positions)
            positions.extend([normal-u-v, normal+u-v, normal+u+v, normal-u+v])
            normals.extend([normal] * 4)
            faces.extend([(base, base+1, base+2), (base, base+2, base+3)])
    return "wrist_camera", np.array(positions) * size, np.array(normals), np.array(faces)


def _mesh(buffer, name, positions, normals, faces):
    """Pack each visual once, including geometry shared between the hands."""
    def append(values, dtype):
        offset = len(buffer)
        buffer.extend(values.astype(dtype, copy=False).tobytes())
        buffer.extend(b"\0" * (-len(buffer) % 4))
        return offset

    return dict(name=name, vertices=len(positions), indices=faces.size,
                position=append(positions, "<f4"), normal=append(normals, "<f4"),
                index=append(faces, "<u2"))


@lru_cache(maxsize=1)
def robot_asset(model: mujoco.MjModel) -> bytes:
    """Read only static model arrays. The simulation's current pose is never touched."""
    joints = _joint_map(model)
    bodies = [
        dict(name=model.body(i).name, parent=int(model.body_parentid[i]) if i else -1,
             joint=joints.get(i), geoms=[], **_pose(model.body_pos[i], model.body_quat[i]))
        for i in range(model.nbody)
    ]
    meshes, ids, buffer = [], {}, bytearray()
    for geom in range(model.ngeom):
        # Include the mounting plates in group 0 as well as the group 2 visuals.
        kind = model.geom_type[geom]
        if model.geom_group[geom] == 3 or kind not in (mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_BOX):
            continue
        material = model.geom_matid[geom]
        color = model.mat_rgba[material] if material >= 0 else model.geom_rgba[geom]
        if color[3] <= 0:
            continue
        box = kind == mujoco.mjtGeom.mjGEOM_BOX
        mesh = tuple(model.geom_size[geom]) if box else model.geom_dataid[geom]
        if mesh not in ids:
            ids[mesh] = len(meshes)
            geometry = _camera_box(mesh) if box else _stl(model, mesh)
            meshes.append(_mesh(buffer, *geometry))
        bodies[model.geom_bodyid[geom]]["geoms"].append(
            dict(mesh=ids[mesh], rgba=color.tolist(), **_pose(model.geom_pos[geom], model.geom_quat[geom]))
        )
    manifest = dict(version=1, joint_names=JOINT_NAMES, meshes=meshes, bodies=bodies)
    header = json.dumps(manifest, separators=(",", ":"), allow_nan=False).encode("utf-8")
    header += b" " * (-len(header) % 4)
    return b"".join((struct.pack("<I", len(header)), header, buffer))
