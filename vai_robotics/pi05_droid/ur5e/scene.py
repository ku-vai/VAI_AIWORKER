"""MuJoCo model in which the RG2 can grasp a block on a table.

The shared UR5e assets pose the RG2 as massless visual bodies. This module adds
joints, contact and a force-limited drive on top of them without editing the files.
"""

import math

import mujoco
import numpy as np

from vai_robotics.ur5e.rg2 import DEFAULT_GRIP_FORCE_N
from vai_robotics.ur5e.rg2_visual import (
    LINK_LENGTH_MM, LINK_OFFSET_RAD, OPEN_STOP_RAD, OPEN_WIDTH_MM, PAD_INSET_MM,
)
from vai_robotics.ur5e.sim import SCENE


ARM = slice(0, 6)   # qpos and ctrl of the UR5e, before the gripper and the block
DRIVE = 6           # qpos and ctrl of the RG2 linkage angle

TABLE_TOP_M = .02
BLOCK_SIZE_M = .06
BLOCK_START_M = (-.17, .52, TABLE_TOP_M + BLOCK_SIZE_M / 2)
BLOCK_MASS_KG = .11  # wood, about 500 kg/m3

_LINKS = [f"rg2_{side}_{part}" for side in ("left", "right") for part in ("outer", "finger", "inner")]
_GRIPPER = 4  # Contact bit. RG2 parts touch the surroundings, never each other or the arm.
# A light block squeezed by 40 N sinks visibly into pads with MuJoCo's default softness.
_STIFF = dict(solref=[.004, 1.], solimp=[.95, .99, .001, .5, 2.])


def rg2_angle(width_mm):
    """Linkage angle in radians for a fingertip aperture, increasing as the RG2 closes."""
    projection = (np.clip(width_mm, 0., OPEN_WIDTH_MM) / 2 + PAD_INSET_MM) / LINK_LENGTH_MM
    return max(OPEN_STOP_RAD, math.acos(min(1., projection)) - LINK_OFFSET_RAD)


_CLOSED_RAD = rg2_angle(0.)
_MESH_OPEN_MM = 2 * (LINK_LENGTH_MM * math.cos(OPEN_STOP_RAD + LINK_OFFSET_RAD) - PAD_INSET_MM)


def rg2_width_mm(angle):
    """Aperture reported for a linkage angle. The meshes stop at 104 mm, where an RG2 reads 110 mm."""
    gap = 2 * (LINK_LENGTH_MM * math.cos(angle + LINK_OFFSET_RAD) - PAD_INSET_MM)
    return float(np.interp(gap, (0., 100., _MESH_OPEN_MM), (0., 100., OPEN_WIDTH_MM)))


def _add_gripper(spec):
    for name in _LINKS:
        body = spec.body(name)
        # The left links start parallel to the tool. The right ones are the same parts turned about Z.
        body.quat = [1, 0, 0, 0] if "_left_" in name or name.endswith("finger") else [0, 0, 0, 1]
        finger = name.endswith("finger")
        body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1 if finger else -1, 0, 0],
                       limited=True, range=[OPEN_STOP_RAD, _CLOSED_RAD], armature=.0005, damping=.005)
        body.mass, body.ipos, body.inertia, body.explicitinertial = .02, [0, 0, 0], [1e-5] * 3, True
        contact = dict(contype=0, conaffinity=_GRIPPER, group=3, mass=0, friction=[1., .01, .0001], **_STIFF)
        if finger:
            # Flat inner face of inner_finger.stl. Boxes give the face contact that a mesh hull does not.
            body.add_geom(name=f"{name}_pad", type=mujoco.mjtGeom.mjGEOM_BOX,
                          pos=[0, .0132, .034], size=[.010, .0057, .0188], **contact)
        elif name.endswith("outer"):
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[.006, 0, 0],
                          fromto=[0, 0, 0, 0, -.039592, .038177], **contact)
    spec.body("rg2_visual_mount").first_geom().conaffinity = _GRIPPER  # hull of the RG2 housing

    for name in _LINKS[1:]:
        spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                          name1=name, name2=_LINKS[0], data=[0, 1] + [0] * 9, **_STIFF)
    # Two pads share the drive torque. Size the limit for the rated force on this block.
    lever = LINK_LENGTH_MM / 1000 * math.sin(rg2_angle(BLOCK_SIZE_M * 1000) + LINK_OFFSET_RAD)
    torque = 2 * DEFAULT_GRIP_FORCE_N * lever
    drive = spec.add_actuator(name="rg2", trntype=mujoco.mjtTrn.mjTRN_JOINT, target=_LINKS[0],
                              ctrllimited=True, ctrlrange=[OPEN_STOP_RAD, _CLOSED_RAD],
                              forcelimited=True, forcerange=[-torque, torque])
    drive.set_to_position(kp=60., kv=1.)


def build_model(*, objects=True):
    """Compile the UR5e with a working RG2. Leave out the table and block for hardware previews."""
    spec = mujoco.MjSpec.from_file(str(SCENE))
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.  # hold a grasp without creep
    for body in spec.body("base").find_all("body") + [spec.body("base")]:
        body.gravcomp = 1.
    _add_gripper(spec)
    home = spec.key("home")
    qpos, ctrl = list(home.qpos) + [OPEN_STOP_RAD] * len(_LINKS), list(home.ctrl) + [OPEN_STOP_RAD]
    if objects:
        spec.geom("floor").contype |= _GRIPPER
        contact = dict(contype=1 | _GRIPPER, conaffinity=1, **_STIFF)
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-.1, .46, TABLE_TOP_M / 2],
                                size=[.38, .30, TABLE_TOP_M / 2], rgba=[.55, .46, .34, 1.], **contact)
        block = spec.worldbody.add_body(name="block", pos=BLOCK_START_M)
        block.add_freejoint(name="block")
        block.add_geom(name="block", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK_SIZE_M / 2] * 3,
                       mass=BLOCK_MASS_KG, rgba=[.76, .035, .02, 1.], **contact)
        qpos += [*BLOCK_START_M, 1., 0., 0., 0.]
    home.qpos, home.ctrl = qpos, ctrl
    return spec.compile()
