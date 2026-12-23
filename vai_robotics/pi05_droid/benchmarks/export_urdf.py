"""Export the UR5e and RG2 used by the MuJoCo simulation to a URDF for Isaac Lab.

RG2 joint angles start at zero when open and increase as the gripper closes.
"""

import argparse
from pathlib import Path
import shutil

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.rg2_visual import OPEN_STOP_RAD
from vai_robotics.ur5e.sim import SCENE

from ..ur5e.scene import build_model


# RoboLab finds the gripper mount and its drive by these names.
_LINK_NAMES = {"base": "ur_base", "rg2_visual_mount": "base_link"}
_GRIPPER_DRIVE = "finger_joint"
# Visual gripper bodies have no mass. PhysX needs a little to stay stable.
_MIN_MASS_KG = .05
_MIN_INERTIA = 5e-5


def _numbers(values):
    return " ".join(f"{value:.9g}" for value in values)


def _origin(xyz, rotation):
    return f'<origin xyz="{_numbers(xyz)}" rpy="{_numbers(rotation.as_euler("xyz"))}"/>'


def _rotation(wxyz):
    return Rotation.from_quat(wxyz, scalar_first=True)


def _mesh_files(spec, output):
    folder = output / "meshes"
    folder.mkdir()
    files = {}
    for mesh in spec.meshes:
        source = SCENE.parent / "assets" / mesh.file
        shutil.copy(source, folder)
        files[mesh.name or source.stem] = f"meshes/{source.name}"
    return files


def _inertial(model, body):
    mass = max(model.body_mass[body], _MIN_MASS_KG)
    ixx, iyy, izz = np.maximum(model.body_inertia[body], _MIN_INERTIA)
    return (f"<inertial>{_origin(model.body_ipos[body], _rotation(model.body_iquat[body]))}"
            f'<mass value="{mass:.6g}"/>'
            f'<inertia ixx="{ixx:.6g}" iyy="{iyy:.6g}" izz="{izz:.6g}" ixy="0" ixz="0" iyz="0"/></inertial>')


def _mesh(model, geom, files):
    """Return visual elements, and a collision hull where the source model collides with the mesh."""
    mesh = model.geom_dataid[geom]
    # MuJoCo recentres meshes when compiling. Undo that to use the original files.
    rotation = _rotation(model.geom_quat[geom]) * _rotation(model.mesh_quat[mesh]).inv()
    xyz = model.geom_pos[geom] - rotation.apply(model.mesh_pos[mesh])
    material = model.geom_matid[geom]
    rgba = model.geom_rgba[geom] if material < 0 else model.mat_rgba[material]
    shape = _origin(xyz, rotation) + f'<geometry><mesh filename="{files[model.mesh(mesh).name]}"/></geometry>'
    name = "_".join(f"{255 * channel:.0f}" for channel in rgba)
    color = f'<material name="rgba_{name}"><color rgba="{_numbers(rgba)}"/></material>'
    collision = f"<collision>{shape}</collision>" if model.geom_conaffinity[geom] else ""
    return f"<visual>{shape}{color}</visual>{collision}"


def _primitive(model, geom):
    radius, half_length, _ = model.geom_size[geom]
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        shape = f'<box size="{_numbers(2 * model.geom_size[geom])}"/>'
    elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        shape = f'<cylinder radius="{radius:.6g}" length="{2 * half_length:.6g}"/>'
    else:
        raise ValueError(f"Unsupported collision geometry {kind}")
    origin = _origin(model.geom_pos[geom], _rotation(model.geom_quat[geom]))
    return f"<collision>{origin}<geometry>{shape}</geometry></collision>"


def _link_name(model, body):
    name = model.body(body).name
    return _LINK_NAMES.get(name, name)


def _link(model, body, files):
    first = model.body_geomadr[body]
    geoms = range(first, first + model.body_geomnum[body])
    shapes = [_mesh(model, geom, files) if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
              else _primitive(model, geom) for geom in geoms]
    return f'<link name="{_link_name(model, body)}">{_inertial(model, body)}{"".join(shapes)}</link>'


def _joint(model, body):
    link, rotation = _link_name(model, body), _rotation(model.body_quat[body])
    ends = f'<parent link="{_link_name(model, model.body_parentid[body])}"/><child link="{link}"/>'
    if not model.body_jntnum[body]:
        return f'<joint name="{link}_fixed" type="fixed">{ends}{_origin(model.body_pos[body], rotation)}</joint>'
    joint = model.joint(model.body_jntadr[body])
    name, (low, high), coupling = joint.name, joint.range, ""
    if name.startswith("rg2_"):
        rotation *= Rotation.from_rotvec(OPEN_STOP_RAD * joint.axis)
        low, high = 0., high - OPEN_STOP_RAD
        if name == "rg2_left_outer":
            name = _GRIPPER_DRIVE
        else:  # One motor moves the whole linkage, so an object cannot push the fingers apart.
            name, coupling = f"{name}_joint", f'<mimic joint="{_GRIPPER_DRIVE}" multiplier="1" offset="0"/>'
    return (f'<joint name="{name}" type="revolute">{ends}{_origin(model.body_pos[body], rotation)}'
            f'<axis xyz="{_numbers(joint.axis)}"/>'
            f'<limit lower="{low:.6g}" upper="{high:.6g}" effort="150" velocity="3.14"/>{coupling}</joint>')


def export_urdf(output):
    """Write ur5e_rg2.urdf and its meshes to a new directory."""
    output = Path(output)
    output.mkdir(parents=True)
    model = build_model(objects=False)
    files = _mesh_files(mujoco.MjSpec.from_file(str(SCENE)), output)
    bodies = range(1, model.nbody)  # 0 is the world
    elements = [_link(model, body, files) for body in bodies] + [_joint(model, body) for body in bodies[1:]]
    path = output / "ur5e_rg2.urdf"
    path.write_text('<robot name="ur5e_rg2">\n' + "\n".join(elements) + "\n</robot>\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the URDF and meshes")
    print(export_urdf(parser.parse_args().output))


if __name__ == "__main__":
    main()
