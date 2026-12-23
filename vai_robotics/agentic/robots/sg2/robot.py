"""Fixed-base FFW-SG2 kinematics, path validation and offscreen observation."""
from __future__ import annotations

import math
from pathlib import Path
import runpy

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

# Load the same vendored parser and joint definitions as the SG2 notebooks.
runpy.run_path(str(Path(__file__).resolve().parents[4] / "VR_teleoperation/package/init_project.py"))
from package import safety_box
from package.intent_teleop import IntentTeleopSettings, build_models
from package.posture_ik import SG2PostureIK
from package.worker.fixed_quest_protocol import JOINT_NAMES, make_joint_groups
from utils import get_sg2_gripper_joint_names, get_sg2_gripper_qpos_from_driver_qpos
from utils import SG2_ARM_JOINT_NAMES, SG2_HAND_TYPES, get_sg2_wrist_control_T, set_sg2_gripper_qpos

ARMS = {h: [JOINT_NAMES.index(n) for n in names] for h, names in SG2_ARM_JOINT_NAMES.items()}
GRIPS = {h: JOINT_NAMES.index(f"gripper_{h[0]}_joint1") for h in SG2_HAND_TYPES}


def wrist_bounds_mm():
    """JSON-safe limits for the planner, UI and trial log. Null means unbounded."""
    return {hand: {axis: [v * 1000 if math.isfinite(v) else None for v in bounds]
                   for axis, bounds in axes.items()}
            for hand, axes in safety_box.SAFETY_BOX.items()}


class SG2:
    """One worker thread owns both the GL context and all mutable model data."""

    def __init__(self):
        models = build_models(IntentTeleopSettings(TELEOP_COLLISION_CHECK=True))
        self.env = models["env"]
        self.guard = models["guard"]
        self.surface = None
        # wrist_safety_box_violations mutates qpos. Keep it separate from IK,
        # rendering and the collision guard, as in the SG2 policy runtime.
        self.safety_env = models["env_measured"]
        self.home = self.env.get_qpos(joint_names=list(JOINT_NAMES)).copy()
        self.solvers = {h: SG2PostureIK(self.env, h, max_solve_time_s=.2) for h in SG2_HAND_TYPES}
        self.renderer = None

    def close(self):
        if self.renderer is not None:
            self.renderer.close()

    def _place(self, q):
        self.env.forward(q=q, joint_names=list(JOINT_NAMES), clip_position=False)
        for h, index in GRIPS.items():
            set_sg2_gripper_qpos(self.env, h, q[index])

    def base_transform(self):
        """Fixed transform from the ROS base_link to SG2's control frame, in metres."""
        base=self.env.model.body("base_link")
        result=np.eye(4)
        result[:3,:3]=Rotation.from_quat(np.roll(base.quat,-1)).as_matrix()
        result[:3,3]=base.pos
        return result

    def camera_joints(self, frame):
        """ROS joint samples are used for image masking only, never for safety or control."""
        values=frame.joints or {}
        if not all(name in values for name in JOINT_NAMES):
            return None
        q=np.array([values[name] for name in JOINT_NAMES],float)
        return q if np.isfinite(q).all() else None

    def outside_arms(self, q, xyz, padding=.004):
        """Exclude arms/grippers without mutating the robot, solver or safety state."""
        model=self.env.model
        data=mujoco.MjData(model)
        for name,value in zip(JOINT_NAMES,q,strict=True):
            data.joint(name).qpos[0]=value
        for hand,index in GRIPS.items():
            names=get_sg2_gripper_joint_names(hand)
            values=get_sg2_gripper_qpos_from_driver_qpos(q[index])
            for name,value in zip(names,values):
                if name in self.env.rev_pri_joint_names:
                    data.joint(name).qpos[0]=value
        mujoco.mj_forward(model,data)
        keep=np.ones(len(xyz),dtype=bool)
        for i,body in enumerate(model.geom_bodyid):
            if not model.body(body).name.startswith(("arm_l_", "arm_r_", "gripper_")):
                continue
            box=model.geom_aabb[i]
            local=(xyz-data.geom_xpos[i]) @ data.geom_xmat[i].reshape(3,3)
            keep &= np.any(np.abs(local-box[:3])>box[3:]+padding,axis=1)
        return keep

    def observe(self, q):
        self._place(q)
        return {h: {"wrist_mm": (1000 * get_sg2_wrist_control_T(self.env, h)[:3, 3]).round(1).tolist(),
                    "closure_percent": round(float(q[GRIPS[h]]) / 1.1 * 100, 1)}
                for h in SG2_HAND_TYPES}

    def render(self, q):
        self._place(q)
        if self.renderer is None:
            model = self.env.model
            model.vis.global_.offwidth, model.vis.global_.offheight = 960, 540
            model.vis.quality.offsamples = 2
            model.vis.headlight.ambient[:] = .25
            model.vis.headlight.diffuse[:] = .43
            model.vis.rgba.haze[:] = [.16, .18, .22, 1]
            model.mat_rgba[model.material("groundplane").id] = [.53, .57, .63, 1.]
            model.material("black").rgba[:] = [.17, .19, .23, 1.]
            model.material("black").specular[:] = .65
            sky = np.flatnonzero(model.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX)[0]
            start = model.tex_adr[sky]
            size = model.tex_width[sky] * model.tex_height[sky] * 3
            model.tex_data[start:start+size].reshape(-1, 3)[:] = [92, 103, 121]
            self.camera = mujoco.MjvCamera()
            self.camera.distance = 1.55
            self.camera.elevation = -17
            self.camera.azimuth = 143
            self.camera.lookat[:] = [.17, 0, 1.16]
            self.options = mujoco.MjvOption()
            self.options.geomgroup[3] = 0  # hide the collision hulls
            self.renderer = mujoco.Renderer(model, height=540, width=960)
        self.renderer.update_scene(self.env.data, self.camera, self.options)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        rgb = self.renderer.render()
        return cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()

    def check_safety_box(self, q, source="경로"):
        q = np.asarray(q, dtype=float)
        if q.shape != (len(JOINT_NAMES),) or not np.isfinite(q).all():
            raise ValueError(f"Safety Box · {source} 관절값이 올바르지 않습니다.")
        violations = safety_box.wrist_safety_box_violations(self.safety_env, q, JOINT_NAMES)
        if violations:
            details = []
            for hand, (point, limit) in violations.items():
                side = "왼쪽" if hand == "left" else "오른쪽"
                for axis, position, bound in zip("XYZ", point, limit):
                    if position != bound:
                        details.append(f"{side} 손목 {axis} {position*1000:.2f} mm "
                                       f"(경계 {bound*1000:.2f} mm)")
            raise ValueError(f"Safety Box 위반 · {source} · " + ", ".join(details))
        if self.surface is not None:
            self.surface.check(q, source)

    def check(self, start, target):
        make_joint_groups(target)
        check = self.guard.check(start, target, check_collision=True)
        if not check["accepted"]:
            raise ValueError(f"SG2 경로 거부 ({check['reason']})")
        # Joint interpolation follows a curved wrist path, even for restore.
        samples = max(2, check["samples_checked"])
        if self.surface is not None:
            from .shutdown.clearance import STEP
            samples = max(samples, 1 + math.ceil(np.max(np.abs(target - start)) / STEP))
        for q in np.linspace(start, target, samples):
            self.check_safety_box(q)

    def path(self, q, actions, initial, check_running):
        """Preflight all interpolated waypoints before allowing any execution."""
        self._place(q)
        for solver in self.solvers.values():
            solver.capture_reference(self.env.data.qpos)
        result = []
        for index, action in enumerate(actions):
            kind, hand = action["kind"], action["hand"]
            hands = SG2_HAND_TYPES if hand == "both" else (hand,)
            values = np.asarray(action["values"], dtype=float)
            self._place(q)
            poses = {h: get_sg2_wrist_control_T(self.env, h) for h in hands}
            # Keep the constrained IK close to the previous joint solution.
            n = 1
            if kind in ("rotate", "move"):
                n = max(1, math.ceil(np.linalg.norm(values) / (8 if kind == "rotate" else 20)))
            for step in range(1, n + 1):
                check_running()
                self._place(q)
                candidate = q.copy()
                for h in hands:
                    if kind == "restore":
                        selected = ARMS[h] + [GRIPS[h]]
                        candidate[selected] = initial[selected]
                    elif kind == "grip":
                        candidate[GRIPS[h]] = values[0] / 100 * 1.1
                    else:
                        target = poses[h].copy()
                        delta = values * (step / n)
                        if kind == "move":
                            target[:3, 3] += delta / 1000
                        elif kind == "rotate":
                            rot = Rotation.from_rotvec(delta, degrees=True)
                            target[:3, :3] = rot.as_matrix() @ poses[h][:3, :3]
                        else:
                            raise ValueError("지원하지 않는 동작")
                        ik = self.solvers[h].solve(self.env, target)
                        if not ik["success"]:
                            raise ValueError(f"{index+1}번 동작 {h} IK 실패 ({ik['reason']})")
                        candidate[ARMS[h]] = ik["qpos_used_best"]
                self.check(q, candidate)
                if np.max(np.abs(candidate - q)) > 1e-7:
                    result.append((index, candidate))
                q = candidate
        return result
