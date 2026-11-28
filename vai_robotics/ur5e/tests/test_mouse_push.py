import unittest
from unittest.mock import patch

import glfw
import mujoco
import numpy as np

from vai_robotics.ur5e._mouse_push import ToolMousePush
from vai_robotics.ur5e.sim_teleop import SimBackend


class MousePushTest(unittest.TestCase):
    def setUp(self):
        self.arm = self.enterContext(SimBackend(headless=True))
        from ri_motion_v5_package.mujoco_sim.parser import MinimalCallbacks

        # Exercise the actual viewer callbacks and ray pick without a GLFW window.
        self.viewer = viewer = MinimalCallbacks()
        viewer.window, viewer._scale = object(), 2.0
        viewer.model, viewer.data = self.arm.sim.model, self.arm.sim.data
        viewer.vopt, viewer.pert = mujoco.MjvOption(), mujoco.MjvPerturb()
        viewer.scn, viewer.cam = mujoco.MjvScene(viewer.model, maxgeom=100), mujoco.MjvCamera()
        finger_geom = viewer.model.body("rg2_left_finger").geomadr[0]
        viewer.cam.lookat[:] = viewer.data.geom_xpos[finger_geom]
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 120, -20, 1.9
        mujoco.mjv_updateScene(viewer.model, viewer.data, viewer.vopt, viewer.pert, viewer.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, viewer.scn)

        self.cursor = self.enterContext(patch.object(glfw, "get_cursor_pos", return_value=(320, 240)))
        self.enterContext(patch.object(glfw, "get_window_size", return_value=(640, 480)))
        self.enterContext(patch.object(glfw, "get_framebuffer_size", return_value=(1280, 960)))
        self.enterContext(patch.object(glfw, "get_key", return_value=glfw.RELEASE))
        self.enterContext(patch.object(glfw, "get_time", return_value=1.))
        self.focused = self.enterContext(patch.object(glfw, "get_window_attrib", return_value=True))
        self.enterContext(patch.object(glfw, "get_mouse_button", return_value=glfw.PRESS))
        register = self.enterContext(patch.object(glfw, "set_mouse_button_callback",
                                                return_value=viewer._mouse_button_callback))
        self.arm._mouse_push = self.push = ToolMousePush(viewer)
        self.button = register.call_args.args[1]
        self.arm.command_cartesian_impedance(*self.arm.pose())
        self.arm.tick()

    def test_tool_drag_moves_arm_and_release_restores_tracking(self):
        start = self.arm.pose()[0]
        self.button(self.viewer.window, glfw.MOUSE_BUTTON_RIGHT, glfw.PRESS, glfw.MOD_CONTROL)
        self.assertTrue(self.push.active)
        self.viewer._cursor_pos_callback(self.viewer.window, 336, 240)
        for _ in range(12):
            self.arm.tick()
        deflection = np.linalg.norm(self.arm.pose()[0] - start)
        self.assertGreater(deflection, .001)
        self.button(self.viewer.window, glfw.MOUSE_BUTTON_RIGHT, glfw.RELEASE, glfw.MOD_CONTROL)
        self.assertFalse(self.push.active)
        for _ in range(80):
            self.arm.tick()
        self.assertLess(np.linalg.norm(self.arm.pose()[0] - start), deflection * .25)
        np.testing.assert_array_equal(self.arm.sim.data.xfrc_applied, 0.)

    def test_clutched_admittance_shadow_responds_to_rg2_drag(self):
        self.arm.hold()
        target = self.arm.pose()
        def tick():
            self.arm.tick(dry_run=True, target=target, preview_admittance=True)
        tick()
        self.viewer.data = self.arm._shadow
        self.button(self.viewer.window, glfw.MOUSE_BUTTON_RIGHT, glfw.PRESS, glfw.MOD_CONTROL)
        self.assertTrue(self.push.active)
        self.viewer._cursor_pos_callback(self.viewer.window, 336, 240)
        for _ in range(12):
            tick()
        self.assertIsNone(self.arm.admittance_stop_reason())
        distance = np.linalg.norm(self.arm.preview_pose()[0] - target[0])
        self.assertGreater(distance, .0001)
        self.button(self.viewer.window, glfw.MOUSE_BUTTON_RIGHT, glfw.RELEASE, glfw.MOD_CONTROL)
        for _ in range(200):
            tick()
        self.assertLess(np.linalg.norm(self.arm.preview_pose()[0] - target[0]), .0001)

    def test_non_tool_picks_and_mode_transitions_cancel_the_drag(self):
        window = self.viewer.window
        right = glfw.MOUSE_BUTTON_RIGHT
        self.button(window, right, glfw.PRESS, 0)  # ordinary camera pan
        self.assertFalse(self.push.active)
        self.cursor.return_value = (0, 0)
        self.button(window, right, glfw.PRESS, glfw.MOD_CONTROL)
        self.assertFalse(self.push.active)
        self.cursor.return_value = (320, 240)
        for mode_args in ({"dry_run": True}, {"measured_q": self.arm.joints()}):
            self.arm.tick()
            self.button(window, right, glfw.PRESS, glfw.MOD_CONTROL)
            self.assertTrue(self.push.active)
            self.arm.tick(**mode_args)
            self.button(window, right, glfw.PRESS, glfw.MOD_CONTROL)
            self.assertFalse(self.push.active)
            self.arm.tick()
            self.assertFalse(self.push.active)
        self.button(window, right, glfw.PRESS, glfw.MOD_CONTROL)
        self.arm.hold()
        self.assertFalse(self.push.active)

    def test_window_losing_focus_releases_drag_and_preserves_existing_load(self):
        self.button(self.viewer.window, glfw.MOUSE_BUTTON_RIGHT, glfw.PRESS, glfw.MOD_CONTROL)
        self.viewer._cursor_pos_callback(self.viewer.window, 333, 240)
        load = [0., 0., 1., 0., 0., 0.]
        self.viewer.data.xfrc_applied[self.push.wrist] = load
        self.arm.tick()
        np.testing.assert_array_equal(self.viewer.data.xfrc_applied[self.push.wrist], load)
        self.focused.return_value = False
        self.arm.tick()
        self.assertFalse(self.push.active)
