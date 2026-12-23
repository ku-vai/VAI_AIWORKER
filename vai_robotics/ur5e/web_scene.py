"""Send a fixed MuJoCo link tree once, then stream joint samples over Viser."""

import json
from pathlib import Path

import mujoco
import numpy as np
from mjviser.conversions import merge_geoms
from scipy.spatial.transform import Rotation
from viser import _messages, infra

from . import rg2_visual


CAMERA_TARGET = (-0.06, 0.20, 0.35)
CAMERAS = {
    "기본": (0.93, 1.12, 0.85),
    "정면": (-0.06, 1.60, 0.36),
    "위": (-0.06, 0.201, 1.80),
}


class _LatestPose(infra.Message):
    """Use one replaceable slot in Viser's replay buffer, including for late joiners."""

    def __init__(self, sample):
        # Only numeric samples (or null) enter the client callback. Labels and UI
        # text travel separately through the normal Viser GUI API.
        payload = json.dumps(sample, separators=(",", ":"), allow_nan=False)
        self.source = f"window.ur5eMotion.receive({payload})"

    def redundancy_key(self):
        return "ur5e-pose"

    def as_serializable_dict(self, binary_buffers=None):
        return _messages.RunJavascriptMessage(self.source).as_serializable_dict(binary_buffers)


def _build_robot(scene, model):
    """Put each mesh under its MuJoCo parent so WebGL composes the transforms."""
    paths = {0: "/ur5e"}
    joints = [None] * model.nq
    fingers = {}
    for i in range(1, model.nbody):
        body = model.body(i)
        path = f"{paths[model.body_parentid[i]]}/{body.name}"
        frame = scene.add_frame(path, show_axes=False, position=body.pos, wxyz=body.quat)
        if body.name == "rg2_visual_mount":
            mount = frame
        elif body.name.startswith(("rg2_left_", "rg2_right_")):
            fingers[body.name.removeprefix("rg2_")] = path

        # All six UR5e hinges pivot about the body origin. The joint's axis
        # is expressed in the rest frame, after the fixed body rotation.
        if model.body_jntnum[i]:
            joint = model.body_jntadr[i]
            path += "/hinge"
            scene.add_frame(path, show_axes=False)
            joints[model.jnt_qposadr[joint]] = [path, model.jnt_axis[joint].tolist()]
        paths[i] = path
        start = model.body_geomadr[i]
        visuals = [g for g in range(start, start + model.body_geomnum[i]) if model.geom_group[g] == 2]
        if visuals:
            scene.add_mesh_trimesh(path + "/visual", merge_geoms(model, visuals), cast_shadow=False)
    return mount, joints, fingers


class TeleopScene:
    def __init__(self, server, *, stale_seconds):
        from .sim import SCENE

        self._channel = server._websock_server
        self.bodies = server.scene.add_frame("/ur5e", show_axes=False, visible=False)
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.mount, joints, fingers = _build_robot(server.scene, model)
        self._mount_pose = rg2_visual.DEFAULT_VISUAL_MOUNT
        self._last_sample = None
        self._heartbeat = stale_seconds / 3
        server.scene.add_grid("/ur5e/floor", infinite_grid=True, fade_distance=50.,
                              shadow_opacity=0.2, plane_opacity=0.4)
        server.scene.set_up_direction("+z")
        server.scene.world_axes.visible = False
        server.initial_camera.position = CAMERAS["기본"]
        server.initial_camera.look_at = CAMERA_TARGET
        server.initial_camera.fov = np.deg2rad(39)

        # Viser 1.0.26 ships the Three.js viewer and exposes its mutable local poses.
        config = dict(joints=joints, fingers=fingers, staleMs=1000 * stale_seconds,
                      linkLength=rg2_visual.LINK_LENGTH_MM, linkOffset=rg2_visual.LINK_OFFSET_RAD,
                      padInset=rg2_visual.PAD_INSET_MM, openStop=rg2_visual.OPEN_STOP_RAD)
        script = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
        self._channel.queue_message(_messages.RunJavascriptMessage(
            script + f"\nstartTeleopScene({json.dumps(config, allow_nan=False)})"
        ))
        buttons = server.gui.add_button_group("카메라", tuple(CAMERAS))

        @buttons.on_click
        def set_view(event):
            if event.client is not None:
                event.client.camera.position = CAMERAS[event.target.value]
                event.client.camera.look_at = CAMERA_TARGET

    def update(self, pose, stamp, segment):
        if pose is None:
            if self._last_sample is not None:
                self._last_sample = None
                self.bodies.visible = False
                self._channel.queue_message(_LatestPose(None))
            return

        joints, width, mount = pose
        mount = rg2_visual.DEFAULT_VISUAL_MOUNT if mount is None else rg2_visual.normalize_visual_mount(mount)
        if mount != self._mount_pose:
            self.mount.position = np.asarray(mount[:3]) / 1000
            self.mount.wxyz = Rotation.from_euler("xyz", mount[3:], degrees=True).as_quat(scalar_first=True)
            self._mount_pose = mount

        width = rg2_visual.OPEN_WIDTH_MM if width is None else np.clip(width, 0., rg2_visual.OPEN_WIDTH_MM)
        angles = [round(float(q), 7) for q in joints]
        sample = [round(stamp * 1000, 2), segment, *angles, round(float(width), 3)]
        # At rest, only a heartbeat is needed for the browser's disconnect timeout.
        if self._last_sample is not None and sample[1:] == self._last_sample[1:]:
            if sample[0] - self._last_sample[0] < 1000 * self._heartbeat:
                return
        self._channel.queue_message(_LatestPose(sample))
        self._last_sample = sample
        self.bodies.visible = True
