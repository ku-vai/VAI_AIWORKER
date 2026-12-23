"""Isaac Lab configuration of the MuJoCo simulation's UR5e and RG2, with the cameras of rig.py.

The robot stands so that the center of RoboLab's objects takes the place of the red block.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs.mdp import JointPositionActionCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass
import numpy as np
from pxr import PhysxSchema, Usd, UsdShade
from robolab.robots.droid import BinaryJointPositionZeroToOneActionCfg
from scipy.spatial.transform import Rotation

from vai_robotics.ur5e.rg2 import DEFAULT_GRIP_FORCE_N
from vai_robotics.ur5e.rg2_visual import (
    LINK_LENGTH_MM, LINK_OFFSET_RAD, OPEN_STOP_RAD, OPEN_WIDTH_MM, PAD_INSET_MM, rg2_angle,
)

from ..ur5e.rig import SIM_RIG
from .kinematics import ARM_JOINTS, BASE_ROTATION, HOME_RAD


_ROBOT = "{ENV_REGEX_NS}/robot"
_FINGERS = ("rg2_left_finger", "rg2_right_finger")
CONTACT_GRIPPER = {"gripper": f"{_ROBOT}/{_FINGERS[0]}"}

# Block and table top in ur5e/scene.py, in the UR frame (m).
_BLOCK_XY = (-.17, .52)
_TABLE_TOP = .02
# Median object position and table height over the 49 RoboLab-120 scenes (m).
_ROBOLAB_OBJECTS_XY = (.464, .023)
_ROBOLAB_TABLE_TOP = .003
_UR_TO_WORLD = Rotation.from_euler("z", -90, degrees=True)  # UR +Y points away from the robot, along world +X
_BASE_XYZ = np.r_[_ROBOLAB_OBJECTS_XY, _ROBOLAB_TABLE_TOP] - _UR_TO_WORLD.apply([*_BLOCK_XY, _TABLE_TOP])

# RG2 linkage, with angles measured from the open stop as in the exported URDF.
_DRIVE = "finger_joint"
_COUPLED = "rg2_.*_joint"
_CLOSED_RAD = rg2_angle(0.) - OPEN_STOP_RAD
_MESH_OPEN_MM = 2 * (LINK_LENGTH_MM * math.cos(OPEN_STOP_RAD + LINK_OFFSET_RAD) - PAD_INSET_MM)
_GRIP_LEVER_M = math.sqrt(LINK_LENGTH_MM ** 2 - (30 + PAD_INSET_MM) ** 2) / 1000  # at a 60 mm grasp
_PAD_FRICTION = 1.


def _tuple(values):
    return tuple(float(value) for value in values)


def _camera(prim_path, view, *, frame, origin):
    """Camera of ur5e/simulation.py: 4:3 with a 45 degree vertical field of view, placed like the rig's view."""
    back = np.subtract(view.eye, view.look)
    back /= np.linalg.norm(back)
    right = np.cross(view.up, back)
    right /= np.linalg.norm(right)
    rotation = frame * Rotation.from_matrix(np.column_stack([right, np.cross(back, right), back]))
    focal_length = 2.8
    aperture = 2 * focal_length * math.tan(math.radians(45) / 2)
    return TiledCameraCfg(
        prim_path=prim_path, width=640, height=480, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=focal_length, focus_distance=28.,
                                         horizontal_aperture=aperture * 4 / 3, vertical_aperture=aperture),
        offset=TiledCameraCfg.OffsetCfg(pos=_tuple(origin + frame.apply(view.eye)),
                                        rot=_tuple(rotation.as_quat(scalar_first=True)), convention="opengl"),
    )


@configclass
class FrontCameraCfg:
    """Fixed tripod view. RoboLab's name for the external camera is kept."""

    over_shoulder_left_camera = _camera("{ENV_REGEX_NS}/front_camera", SIM_RIG.front,
                                        frame=_UR_TO_WORLD, origin=_BASE_XYZ)


@configclass
class WristCameraCfg:
    """View from the flange, whose frame coincides with the gripper mount."""

    wrist_cam = _camera(f"{_ROBOT}/base_link/wrist_cam", SIM_RIG.wrist, frame=Rotation.identity(), origin=np.zeros(3))


def _joint_positions(env, names):
    robot = env.scene["robot"]
    return robot.data.joint_pos[:, [robot.joint_names.index(name) for name in names]]


def _gripper_width_mm(env):
    """Torch version of rg2_visual.rg2_width_mm: the meshes stop at 104 mm, where an RG2 reads 110 mm."""
    angle = _joint_positions(env, [_DRIVE]) + OPEN_STOP_RAD
    gap = 2 * (LINK_LENGTH_MM * (angle + LINK_OFFSET_RAD).cos() - PAD_INSET_MM)
    stretched = 100 + (gap - 100) * (OPEN_WIDTH_MM - 100) / (_MESH_OPEN_MM - 100)
    return gap.where(gap < 100, stretched).clamp(0, OPEN_WIDTH_MM)


@configclass
class ProprioceptionCfg(ObservationGroupCfg):
    arm_joint_pos = ObservationTermCfg(func=_joint_positions, params={"names": ARM_JOINTS})
    gripper_width_mm = ObservationTermCfg(func=_gripper_width_mm)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class ActionsCfg:
    body = JointPositionActionCfg(asset_name="robot", joint_names=list(ARM_JOINTS), preserve_order=True,
                                  use_default_offset=False)
    finger_joint = BinaryJointPositionZeroToOneActionCfg(
        asset_name="robot", joint_names=[_DRIVE],
        open_command_expr={_DRIVE: 0.}, close_command_expr={_DRIVE: _CLOSED_RAD},
    )


def _spawn_robot(prim_path, cfg, *args, **kwargs):
    prim = sim_utils.spawn_from_urdf(prim_path, cfg, *args, **kwargs)
    material = sim_utils.RigidBodyMaterialCfg(static_friction=_PAD_FRICTION, dynamic_friction=_PAD_FRICTION,
                                              friction_combine_mode="max")
    for robot in sim_utils.find_matching_prim_paths(prim_path):
        pad = UsdShade.Material(material.func(f"{robot}/pad_material", material))
        for finger in _FINGERS:
            # Imported collision meshes are instanced, so bind the material to the link that contains them.
            link = prim.GetStage().GetPrimAtPath(f"{robot}/{finger}")
            UsdShade.MaterialBindingAPI.Apply(link).Bind(pad, UsdShade.Tokens.strongerThanDescendants, "physics")
        for joint in Usd.PrimRange(prim.GetStage().GetPrimAtPath(robot)):
            if joint.HasAPI(PhysxSchema.PhysxMimicJointAPI):
                # The importer couples joints with a soft 25 Hz spring. Zero makes the linkage rigid.
                for name in ("naturalFrequency", "dampingRatio"):
                    joint.GetAttribute(f"physxMimicJoint:rotX:{name}").Set(0.)
    return prim


def _drive(joints, *, effort, speed, stiffness, damping):
    return ImplicitActuatorCfg(joint_names_expr=list(joints), effort_limit_sim=effort, velocity_limit_sim=speed,
                               stiffness=stiffness, damping=damping)


def robot_cfg(urdf):
    """Return the scene configuration of the robot and its wrist camera."""
    gains = sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=100., damping=10.)  # overridden below
    articulation = ArticulationCfg(
        prim_path=_ROBOT,
        spawn=sim_utils.UrdfFileCfg(
            func=_spawn_robot, asset_path=str(urdf), usd_dir=str(urdf.parent / "usd"), fix_base=True,
            merge_fixed_joints=False, convert_mimic_joints_to_normal_joints=True,  # Creates PhysX mimic joints.
            collider_type="convex_hull", activate_contact_sensors=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(gains=gains),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=64, solver_velocity_iteration_count=0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=_tuple(_BASE_XYZ), rot=_tuple((_UR_TO_WORLD * BASE_ROTATION).as_quat(scalar_first=True)),
            joint_pos=dict(zip(ARM_JOINTS, _tuple(HOME_RAD), strict=True)) | {_DRIVE: 0., _COUPLED: 0.},
        ),
        soft_joint_pos_limit_factor=1.,
        actuators={
            # Torque limits of ur5e.xml. The gains track position targets closely, like the real servo.
            "arm": _drive(ARM_JOINTS[:3], effort=150., speed=3.14, stiffness=2000., damping=150.),
            "wrist": _drive(ARM_JOINTS[3:], effort=28., speed=3.14, stiffness=500., damping=30.),
            # Rated force at both pads. Full travel takes about one second.
            "grip": _drive([_DRIVE], effort=2 * DEFAULT_GRIP_FORCE_N * _GRIP_LEVER_M, speed=1.3, stiffness=60.,
                           damping=1.),
            "linkage": _drive([_COUPLED], effort=0., speed=1.3, stiffness=0., damping=0.),
        },
    )

    @configclass
    class RobotCfg:
        robot = articulation
        wrist_cam = WristCameraCfg().wrist_cam

    return RobotCfg
