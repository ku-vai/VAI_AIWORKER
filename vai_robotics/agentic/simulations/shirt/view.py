"""Two simultaneous MuJoCo views of the same SG2 pose and deformed surface."""

from pathlib import Path

import cv2
import mujoco
import numpy as np

from vai_robotics.agentic.research.protocol import HEIGHT, WIDTH, VIEWS
from .simulation import numbers, RADIUS, ORIGIN


def knit_texture(model):
    """Knit, sleeve bands and stitching in pattern space. These follow the cloth."""
    tex = model.texture("jersey")
    w, h = int(tex.width[0]), int(tex.height[0])
    offset = int(tex.adr[0])
    pixels = model.tex_data[offset : offset + 3 * w * h].reshape(h, w, 3)
    v, u = np.mgrid[0:h, 0:w]
    x = np.abs(u / w - 0.5) * 21
    y = v / h * 17 - 0.5
    pixels[:] = [25, 121, 197]
    pixels[(x > 9.52) | ((y < 0.52) & (x < 2.25))] = [14, 58, 117]
    pixels[((x > 8.9) & (x < 9.19)) | ((x > 8.5) & (x < 8.64)) | ((y < 0.25) & (x < 2.25))] = [247, 242, 219]
    pixels[(y > 15.6)] = [21, 99, 175]
    pixels[((np.abs(y - 15.59) < 0.025) | (np.abs(y - 15.7) < 0.025)) & ((u % 8) < 5)] = [137, 208, 225]
    cv2.putText(
        pixels, "07", (w // 2 - 70, h // 3), cv2.FONT_HERSHEY_DUPLEX, 3.4, (244, 247, 234), 7, cv2.LINE_AA
    )
    noise = np.random.default_rng(10).normal(0, 5, (h, w)) + 4 * np.sin(u * 2.3) * np.sin(v * 1.8)
    pixels[:] = np.clip(pixels + noise[:, :, None], 0, 255)


class ShirtView:
    def __init__(self, robot, shirt):
        table = shirt.table
        source = Path(robot.env.full_xml_path).with_suffix(".robot.xml")
        xml = f"""<mujoco>
        <include file="{source}"/>
        <visual>
          <global offwidth="960" offheight="1080" fovy="40"/>
          <map znear=".01" zfar="8" shadowscale="1.4"/>
          <quality offsamples="4" shadowsize="4096"/>
          <headlight diffuse=".36 .36 .38" ambient=".24 .24 .26" specular=".19 .19 .19"/>
        </visual>
        <asset>
          <texture name="jersey" type="2d" builtin="flat" rgb1=".08 .47 .8" width="1024" height="1024"/>
          <material name="fabric" texture="jersey" specular=".04" shininess=".1"/>
          <material name="reverse" rgba=".07 .22 .41 1" specular=".04" shininess=".1"/>
          <material name="oak" rgba=".75 .57 .4 1" specular=".08"/>
          <material name="mat" rgba=".75 .77 .78 1" specular=".04"/>
          <material name="studio" rgba=".17 .19 .23 1" specular="0"/>
        </asset>
        <worldbody>
          <light pos="1 -.5 2.35" dir="-.45 .3 -1" type="directional" diffuse=".54 .52 .47" specular=".25 .22 .2"/>
          <light pos="-.4 1 2.1" dir=".8 -.8 -1" type="directional" diffuse=".22 .25 .31" castshadow="false"/>
          <geom type="plane" size="0 0 .05" material="studio"/>
          <geom type="box" pos=".443 0 {table-.032}" size=".302 .484 .027" material="oak"/>
          <geom type="box" pos=".443 0 {table-.0025}" size=".282 .412 .0025" material="mat"/>
          <geom type="box" pos=".205 -.42 .40" size=".025 .025 .41" material="black"/>
          <geom type="box" pos=".205 .42 .40" size=".025 .025 .41" material="black"/>
          <geom type="box" pos=".675 -.42 .40" size=".025 .025 .41" material="black"/>
          <geom type="box" pos=".675 .42 .40" size=".025 .025 .41" material="black"/>
          <flexcomp type="direct" dim="2" name="shirt" radius="{RADIUS}" mass=".1"
             point="{numbers(shirt.initial)}" element="{numbers(shirt.faces)}"
             texcoord="{numbers(shirt.uv)}" material="fabric">
             <contact contype="0" conaffinity="0" selfcollide="none"/>
          </flexcomp>
          <flexcomp type="direct" dim="2" name="underside" radius="{RADIUS}" mass=".1"
             point="{numbers(shirt.initial)}" element="{numbers(shirt.faces)}" material="reverse">
             <contact contype="0" conaffinity="0" selfcollide="none"/>
          </flexcomp>
        </worldbody>
        </mujoco>"""
        m = self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(m)
        self.shirt = shirt
        self.robot = robot
        m.material("black").rgba[:] = [0.17, 0.19, 0.225, 1.0]
        m.material("white").rgba[:] = [0.94, 0.94, 0.94, 1.0]
        knit_texture(m)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = 0
        self.options.flags[mujoco.mjtVisFlag.mjVIS_FLEXSKIN] = True
        self.renderer = mujoco.Renderer(m, height=1080, width=960)
        self.policy_renderer = None

    def _place(self, q, positions):
        self.robot._place(q)
        n = self.robot.env.model.nq
        self.data.qpos[:n] = self.robot.env.data.qpos
        # A second render surface follows the back of the same physics mesh.
        # Its offset follows local normals, including partially folded regions.
        tri = positions[self.shirt.faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal = np.zeros_like(positions)
        for column in self.shirt.faces.T:
            np.add.at(normal, column, normals)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        offset = positions - self.shirt.initial
        self.data.qpos[n:] = np.stack([offset, offset - .0008 * normal]).ravel()
        mujoco.mj_forward(self.model, self.data)

    def frame(self, q, positions):
        self._place(q, positions)
        cam = mujoco.MjvCamera()
        images = []
        for az, el, dist, lookat in ((148, -35, 1.59, [0.264, 0, 1.14]), (180, -71, 0.825, [0.413, 0, self.shirt.table])):
            cam.azimuth, cam.elevation, cam.distance = az, el, dist
            cam.lookat[:] = lookat
            self.renderer.update_scene(self.data, cam, self.options)
            images.append(self.renderer.render())
        return np.hstack(images)

    def capture_views(self, q, positions, views, depth_views=()):
        """Render only requested RGBs and aligned metric Z buffers at the same pose."""
        self._place(q, positions)
        if self.policy_renderer is None:
            self.policy_renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
        renderer = self.policy_renderer
        # All simulated cameras use the same virtual lens. SG2 observations are
        # in the control frame, legacy left/right views in the table frame.
        target = np.array([.4, 0, self.shirt.table + .02])
        poses = {
            "head": (target + [-.21, 0, .67], target, [0, 0, 1]),
            "left": (ORIGIN + [.155, .23, .705], target, [0, 0, 1]),
            "right": (ORIGIN + [.155, -.23, .705], target, [0, 0, 1]),
        }
        for hand in ("left", "right"):
            wrist = self.data.body(f"arm_{hand[0]}_link7")
            rot = wrist.xmat.reshape(3, 3)
            poses[f"wrist_{hand}"] = (wrist.xpos + rot @ [.135, 0, -.065],
                                      wrist.xpos + rot @ [0, 0, -.245], rot[:, 0])
            if hand == "left":
                poses["wrist"] = (wrist.xpos + rot @ [.085, 0, -.04],
                                  wrist.xpos + rot @ [0, 0, -.245], rot[:, 0])
        images, geometry, depth = {}, {}, {}
        for name in views:
            eye, look, vertical = poses[name]
            forward = (look-eye) / np.linalg.norm(look-eye)
            right = np.cross(forward, vertical)
            up = np.cross(right / np.linalg.norm(right), forward)
            renderer.update_scene(self.data, mujoco.MjvCamera(), self.options)
            for camera in renderer.scene.camera:
                camera.pos[:], camera.forward[:], camera.up[:] = eye, forward, up
                # Vertical 60° field of view. MuJoCo calculates width from the viewport.
                camera.frustum_top = camera.frustum_near * np.tan(np.pi / 6)
                camera.frustum_bottom = -camera.frustum_top
                camera.frustum_center = 0
            geometry[name] = dict(position_mm=(((eye-ORIGIN) if name in VIEWS else eye)*1000).round(3).tolist(),
                                  forward=forward.round(6).tolist(), up=up.round(6).tolist())
            bgr = renderer.render()[:, :, ::-1]
            images[name] = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
            if name in depth_views:
                renderer.enable_depth_rendering()
                try:
                    z = renderer.render()
                    # Mark clear pixels at the far clipping plane as missing.
                    z[z >= self.model.stat.extent * self.model.vis.map.zfar * .99999] = np.nan
                    depth[name] = z
                finally:
                    renderer.disable_depth_rendering()
        return images, geometry, depth

    def policy_views(self, q, positions):
        """Three virtual cameras in the SG2 base frame, separate from the gallery views."""
        images, geometry, _ = self.capture_views(q, positions, VIEWS)
        poses = {}
        for side, hand in (("l", "left"), ("r", "right")):
            link = self.data.body(f"arm_{side}_link7")
            matrix = link.xmat.reshape(3, 3)
            center = link.xpos - .223 * matrix[:, 2]
            poses[hand] = dict(tip_mm=((center-ORIGIN)*1000).round(2).tolist(),
                               rotation=matrix.round(5).tolist(), closure=round(float(q[17+len(poses)])/1.1, 4))
        return [images[name] for name in VIEWS], geometry, poses

    def close(self):
        if self.policy_renderer is not None:
            self.policy_renderer.close()
        self.renderer.close()

    def jpeg(self, q, positions):
        bgr = self.frame(q, positions)[:, :, ::-1]
        return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()
