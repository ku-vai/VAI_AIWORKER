"""Apply a viewer drag at its picked contact point on the simulated tool."""

import glfw
import mujoco
import numpy as np


class ToolMousePush:
    def __init__(self, viewer):
        self.viewer = viewer
        self.wrist = viewer.model.body("wrist_3_link").id
        self.enabled = False
        self._previous_button = glfw.set_mouse_button_callback(viewer.window, self._button)
        # The generic viewer would overwrite xfrc_applied once per render. The
        # impedance loop evaluates the drag at the physics rate instead.
        viewer.perturbation = False

    def set_enabled(self, enabled):
        self.enabled = enabled
        if not enabled:
            self._release()
        elif self.active:
            window = self.viewer.window
            if (not glfw.get_window_attrib(window, glfw.FOCUSED)
                    or glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) != glfw.PRESS):
                self._release()

    @property
    def active(self):
        pert = self.viewer.pert
        return self.enabled and pert.select == self.wrist and pert.active == mujoco.mjtPertBit.mjPERT_TRANSLATE

    def _release(self):
        self.viewer.pert.active = 0
        self.viewer.pert.select = 0

    def _pick_tool(self, window):
        viewer = self.viewer
        width, height = glfw.get_window_size(window)
        fb_width, fb_height = glfw.get_framebuffer_size(window)
        x, y = glfw.get_cursor_pos(window)
        if min(fb_width, fb_height) <= 0 or not (0 <= x < width and 0 <= y < height):
            return

        point = np.zeros(3)
        geom, flex, skin = np.full((3, 1), -1, dtype=np.int32)
        body = mujoco.mjv_select(viewer.model, viewer.data, viewer.vopt, fb_width / fb_height,
                                 x / width, 1 - y / height, viewer.scn, point, geom, flex, skin)
        # The RG2 meshes are welded, massless children of the last wrist link.
        if not (0 < body < viewer.model.nbody and 0 <= geom[0] < viewer.model.ngeom):
            return
        if viewer.model.body_weldid[body] != self.wrist or not np.isfinite(point).all():
            return
        wrist = viewer.data.body(self.wrist)
        viewer.pert.select = self.wrist
        viewer.pert.localpos[:] = wrist.xmat.reshape(3, 3).T @ (point - wrist.xpos)

    def _button(self, window, button, action, mods):
        self._release()
        if self.enabled and button == glfw.MOUSE_BUTTON_RIGHT and action == glfw.PRESS and mods == glfw.MOD_CONTROL:
            self._pick_tool(window)
        # The existing callback starts the drag for a valid selection and
        # handles ordinary camera controls. Joint ring callbacks remain chained.
        if self._previous_button:
            self._previous_button(window, button, action, mods)

    def step(self, model, data):
        load = data.xfrc_applied[self.wrist]
        external = load.copy()
        try:
            load[:] = 0
            mujoco.mjv_applyPerturbForce(model, data, self.viewer.pert)
            load += external
            mujoco.mj_step2(model, data)
        finally:
            load[:] = external
