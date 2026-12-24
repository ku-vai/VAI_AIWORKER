"""Draw the connected robot into a shared image, for a window that shows it next to other things."""

import time

import mujoco
import numpy as np

from .sim_teleop import SimBackend


_BACKGROUND = 24, 27, 31
_FLOOR = .17, .19, .22, 1.
_AXIS_COLORS = (.93, .33, .31, 1.), (.40, .73, .42, 1.), (.26, .65, .96, 1.)


class SceneView(SimBackend):
    """The viewer of RealViewer without a window of its own. It has no joint rings and no mouse push."""

    draw_hz = 20

    def __init__(self, image, *, hz):
        super().__init__(hz=hz, headless=True)
        self._image = image
        self._renderer = None
        self._drawn_at = float("-inf")

    def __enter__(self):
        super().__enter__()
        try:
            model = self.sim.model
            height, width, _ = self._image.shape
            model.vis.global_.offwidth, model.vis.global_.offheight = width, height
            model.vis.quality.offsamples = 8
            model.vis.rgba.haze[:3] = np.divide(_BACKGROUND, 255)
            floor = model.geom("floor")
            floor.matid[:] = -1
            floor.rgba[:] = _FLOOR
            for i in range(model.ntex):
                if model.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                    start = model.tex_adr[i]
                    size = model.tex_height[i] * model.tex_width[i] * model.tex_nchannel[i]
                    model.tex_data[start:start + size] = np.resize(_BACKGROUND, size)
            self._renderer = mujoco.Renderer(model, height, width)
            self._camera = mujoco.MjvCamera()
            self._camera.lookat[:] = -.2, 0, .3
        except BaseException:
            self.close()
            raise
        return self

    def tick(self, *, measured_tcp=None, target=None, dry_run=False, **state):
        super().tick(measured_tcp=measured_tcp, target=target, dry_run=dry_run, **state)
        now = time.monotonic()
        if now - self._drawn_at < 1 / self.draw_hz:
            return
        self._drawn_at = now
        self._draw((target or self.preview_pose()) if dry_run else measured_tcp)

    def _draw(self, tcp):
        self._camera.azimuth, self._camera.elevation, self._camera.distance = self._image.view
        self._renderer.update_scene(self._shadow if self._previewing else self.sim.data, self._camera)
        if tcp is not None:
            self._draw_axes(self._renderer.scene, *tcp)
        self._image.write(self._renderer.render())

    @staticmethod
    def _draw_axes(scene, xyz, rotation):
        for axis, color in zip(rotation.as_matrix().T, _AXIS_COLORS):
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.asarray(color, np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .004, np.asarray(xyz, float),
                                 np.asarray(xyz, float) + .08 * axis)
            scene.ngeom += 1

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        super().close()
