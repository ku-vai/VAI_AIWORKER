"""MuJoCo velocity-level preview of the translational RTDE speedL controller."""

import mujoco
import numpy as np

from .admittance import AdmittanceMotion, AdmittanceStopped, START_LOAD, translation_joint_rates


class SimAdmittance:
    def __init__(self, model):
        self.tool = model.body("wrist_3_link").id
        self.tool_bodies = model.body_weldid == self.tool
        self.motion = AdmittanceMotion()
        self.stopped = None
        self.started = False

    def tool_force(self, model, data):
        # xfrc_applied includes the mouse and any explicit external test load.
        force = data.xfrc_applied[self.tool_bodies, :3].sum(axis=0)
        wrench = np.empty(6)
        for index, contact in enumerate(data.contact):
            if contact.efc_address < 0 or min(contact.geom) < 0:
                continue
            tool1, tool2 = self.tool_bodies[model.geom_bodyid[contact.geom]]
            if tool1 == tool2:
                continue
            mujoco.mj_contactForce(model, data, index, wrench)
            reaction = contact.frame.reshape(3, 3).T @ wrench[:3]
            force += reaction if tool2 else -reaction
        return force

    def step(self, model, data, target_xyz, tcp_xyz, jacobian, settings, dt, mouse, replay_force=None):
        if self.stopped:
            return
        wrist_load = data.xfrc_applied[self.tool].copy()
        try:
            if replay_force is None and mouse is not None and mouse.active:
                data.xfrc_applied[self.tool] = 0
                mujoco.mjv_applyPerturbForce(model, data, mouse.viewer.pert)
                data.xfrc_applied[self.tool] += wrist_load
            force = self.tool_force(model, data) if replay_force is None else np.asarray(replay_force)
            if not self.started and np.linalg.norm(force) > START_LOAD:
                raise AdmittanceStopped("Start TCP Admittance with the tool unloaded.")
            velocity = self.motion.advance(force, tcp_xyz - target_xyz, settings, dt)
            rates = translation_joint_rates(jacobian, velocity)
            q = data.qpos + rates * dt
            if np.any(q < model.jnt_range[:, 0]) or np.any(q > model.jnt_range[:, 1]):
                raise AdmittanceStopped("TCP Admittance reached a joint limit.")
            self.started = True
            data.qpos[:] = q
            data.qvel[:] = rates
        except AdmittanceStopped as error:
            self.stopped = str(error)
            data.qvel[:] = 0
        finally:
            data.xfrc_applied[self.tool] = wrist_load
        data.ctrl[:] = data.qpos
        mujoco.mj_forward(model, data)
