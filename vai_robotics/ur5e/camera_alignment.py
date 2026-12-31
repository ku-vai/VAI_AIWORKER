"""Compare the front camera's position with the newest demonstration and say how to move it back.

The robot is the ruler. Its joint angles are known, so its outline in an image gives the position of the camera
relative to its base, whatever else is on the table. This program does not control the robot. Its button for the start
pose asks the recording window.
"""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .window_requests import WindowRequests


ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets" / "ur5e" / "real"
FRONT = "observation.images.front"
WIDTH, HEIGHT = 640, 480
FOCAL_PX = 599.2  # Of the D435i, fitted together with its position to 26 frames of 20 demonstrations.
SAME_POSE_DEG = 2.
TOLERANCE_MM, TOLERANCE_DEG = 5., .3
# Points on the table in the workspace, in metres from the robot's base.
WORKSPACE = np.array([[x, y, -.06] for x in (-.8, -.6, -.4) for y in (-.35, -.1, .15)])


@dataclass(frozen=True)
class CameraPose:
    """Position in the robot's base frame, and the angles that a tripod head has. Left, up and anticlockwise are positive."""

    position: tuple
    pan: float
    tilt: float
    roll: float = 0.

    @property
    def values(self):
        return np.array([*self.position, self.pan, self.tilt, self.roll])

    @classmethod
    def from_values(cls, values):
        return cls(tuple(map(float, values[:3])), *map(float, values[3:6]))

    @property
    def axes(self):
        """The image's right and up and the direction towards the viewer, as columns."""
        cos, sin = np.cos(self.tilt), np.sin(self.tilt)
        forward = np.array([cos * np.cos(self.pan), cos * np.sin(self.pan), sin])
        right = np.array([np.sin(self.pan), -np.cos(self.pan), 0.])
        up = np.cross(right, forward)
        c, s = np.cos(self.roll), np.sin(self.roll)
        return np.column_stack([c * right + s * up, c * up - s * right, -forward])

    def project(self, points):
        x, y, z = ((np.asarray(points) - self.position) @ self.axes).T
        return np.column_stack([WIDTH / 2 - FOCAL_PX * x / z, HEIGHT / 2 + FOCAL_PX * y / z])


# Where the camera was on 2026-12-28. The search for the position in a demonstration starts here.
USUAL_POSE = CameraPose((.212, -.545, .763), 2.584, -.681, -.010)


@dataclass(frozen=True)
class Correction:
    """How to move the camera, seen from behind it. Right, forward, up, clockwise are positive."""

    right_mm: float
    forward_mm: float
    up_mm: float
    pan_right_deg: float
    tilt_up_deg: float
    roll_clockwise_deg: float
    shift_px: float  # how far the workspace is from its place in the image

    @classmethod
    def between(cls, current, reference):
        x, y, up = 1000 * (np.array(reference.position) - current.position)
        cos, sin = np.cos(current.pan), np.sin(current.pan)
        turn = np.degrees(current.values[3:] - reference.values[3:])
        turn = (turn + 180) % 360 - 180
        shift = np.linalg.norm(current.project(WORKSPACE) - reference.project(WORKSPACE), axis=1).mean()
        return cls(*map(float, (x * sin - y * cos, x * cos + y * sin, up, turn[0], -turn[1], turn[2], shift)))

    @property
    def aligned(self):
        moves = self.right_mm, self.forward_mm, self.up_mm
        turns = self.pan_right_deg, self.tilt_up_deg, self.roll_clockwise_deg
        return max(map(abs, moves)) <= TOLERANCE_MM and max(map(abs, turns)) <= TOLERANCE_DEG


class CameraEstimator:
    """Fit the camera's position to the outline of the robot model. Use it only in the thread that made it."""

    MIN_AGREEMENT = .5  # share of the outline that must have an edge of the image right at it

    def __init__(self):
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco

        spec = mujoco.MjSpec.from_file(str(Path(__file__).parent / "assets" / "scene.xml"))
        spec.worldbody.add_camera(name="front_estimate")
        self._mujoco = mujoco
        self.model = model = spec.compile()
        self.data = mujoco.MjData(model)
        self._camera = model.camera("front_estimate").id
        model.cam_fovy[self._camera] = np.degrees(2 * np.arctan(HEIGHT / 2 / FOCAL_PX))
        meshes = [i for i in range(model.ngeom)
                  if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_group[i] != 3]
        # The opening of the gripper is unknown here, so its outline is left out.
        self._gripper = [i for i in meshes if model.body(int(model.geom_bodyid[i])).name.startswith("rg2")]
        self._arm = [i for i in meshes if i not in self._gripper]
        blue = model.material("urblue").id
        self._caps = [i for i in self._arm if model.geom_matid[i] == blue]
        self._geoms = mujoco.Renderer(model, HEIGHT, WIDTH)
        self._geoms.enable_segmentation_rendering()
        self._depth = mujoco.Renderer(model, HEIGHT, WIDTH)
        self._depth.enable_depth_rendering()

    def close(self):
        self._geoms.close()
        self._depth.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _place(self, pose, joints):
        self.model.cam_pos[self._camera] = pose.position
        self._mujoco.mju_mat2Quat(self.model.cam_quat[self._camera], pose.axes.ravel())
        self.data.qpos[:6] = joints
        self._mujoco.mj_forward(self.model, self.data)

    def _render_geoms(self, pose, joints):
        self._place(pose, joints)
        self._geoms.update_scene(self.data, camera=self._camera)
        return self._geoms.render()[:, :, 0]

    def outline(self, pose, joints):
        """Masks of the arm and its blue caps as the camera would see them."""
        geoms = self._render_geoms(pose, joints)
        return np.isin(geoms, self._arm), np.isin(geoms, self._caps)

    def _outline_points(self, pose, joints):
        """Points of the outline in 3D, and the directions in the image that cross it."""
        import cv2

        geoms = self._render_geoms(pose, joints)
        self._depth.update_scene(self.data, camera=self._camera)
        depth = self._depth.render()
        gripper = cv2.dilate(np.isin(geoms, self._gripper).astype(np.uint8), np.ones((9, 9))) > 0
        pixels, normals = [], []
        for ids in (self._caps, self._arm):
            mask = cv2.morphologyEx(np.isin(geoms, ids).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
            smooth = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2)
            slope = np.dstack([cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)])
            for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
                if len(contour) < 40:
                    continue
                u, v = contour[::5, 0].T
                length = np.linalg.norm(slope[v, u], axis=1)
                margin = 12  # The border of the image is not an outline of the robot.
                keep = ((u > margin) & (u < WIDTH - margin) & (v > margin) & (v < HEIGHT - margin)
                        & ~gripper[v, u] & (length > 1e-3))
                pixels.append(np.column_stack([u, v])[keep])
                normals.append(slope[v, u][keep] / length[keep, None])
        if not pixels or not sum(map(len, pixels)):
            return np.empty((0, 3)), np.empty((0, 2))
        u, v = np.concatenate(pixels).T
        z = depth[v, u]
        rays = np.column_stack([(u - WIDTH / 2) / FOCAL_PX * z, (HEIGHT / 2 - v) / FOCAL_PX * z, -z])
        return pose.position + rays @ pose.axes.T, np.concatenate(normals)

    @staticmethod
    def _nearest_edges(lab, pixels, normals, reach):
        """Search `reach` pixels to both sides of the outline for the strongest change of colour."""
        import cv2

        steps = np.arange(-reach, reach + 1, .5)
        at = (pixels[:, None] + steps[None, :, None] * normals[:, None]).astype(np.float32)
        colors = cv2.remap(lab, at[..., 0], at[..., 1], cv2.INTER_LINEAR)
        change = np.linalg.norm(colors[:, 4:] - colors[:, :-4], axis=2)
        steps = steps[2:-2]
        best = np.argmax(change * np.exp(-.5 * (steps / (.6 * reach)) ** 2), axis=1)
        rows, inner = np.arange(len(best)), np.clip(best, 1, len(steps) - 2)
        before, peak, after = change[rows, inner - 1], change[rows, inner], change[rows, inner + 1]
        bend = before - 2 * peak + after
        fraction = np.where(bend < -1e-6, .5 * (before - after) / np.where(bend < -1e-6, bend, -1.), 0.)
        return steps[inner] + .5 * np.clip(fraction, -1, 1), change[rows, best] > 14

    def _refine(self, lab, joints, pose, reaches):
        from scipy.optimize import least_squares

        for reach in reaches:
            points, normals = self._outline_points(pose, joints)
            if len(points) < 60:
                return pose
            pixels = pose.project(points)
            offsets, clear = self._nearest_edges(lab, pixels, normals, reach)
            if clear.sum() < 60:
                return pose
            points, normals = points[clear], normals[clear]
            edges = pixels[clear] + offsets[clear, None] * normals
            start = pose.values

            def distances(step):
                moved = CameraPose.from_values(start + step)
                return ((moved.project(points) - edges) * normals).sum(axis=1)

            fit = least_squares(distances, np.zeros(6), loss="soft_l1", f_scale=1.)
            pose = CameraPose.from_values(start + fit.x)
        return pose

    def _agreement(self, lab, joints, pose):
        """Share of the outline whose strongest edge within 15 pixels is right at it. Chance gives about 0.15."""
        points, normals = self._outline_points(pose, joints)
        if len(points) < 60:
            return 0.
        offsets, clear = self._nearest_edges(lab, pose.project(points), normals, 15)
        return np.count_nonzero(clear & (np.abs(offsets) < 2)) / len(points)

    def _search(self, image, joints, pose):
        """Turn the camera on the spot until the caps cover the blue parts of the image."""
        import cv2

        hsv = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_RGB2HSV)
        blue = cv2.inRange(hsv, (92, 62, 110), (108, 170, 255)) > 0
        best = pose, -1.
        for pan in np.radians(np.arange(-15, 16, 3)):
            for tilt in np.radians(np.arange(-12, 13, 3)):
                turned = replace(pose, pan=pose.pan + pan, tilt=pose.tilt + tilt)
                caps = self.outline(turned, joints)[1]
                overlap = np.count_nonzero(caps & blue) / max(np.count_nonzero(caps | blue), 1)
                if overlap > best[1]:
                    best = turned, overlap
        return best[0]

    def estimate(self, image, joints, guess, *, search=True):
        """Return the camera's pose, or None if the robot's outline is not found in the image."""
        import cv2

        lab = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.2)
        reaches = 25, 14, 8, 5, 5, 5
        pose = self._refine(lab, joints, guess, reaches)
        agreement = self._agreement(lab, joints, pose)
        if agreement < self.MIN_AGREEMENT and search:
            pose = self._refine(lab, joints, self._search(image, joints, guess), (40, *reaches))
            agreement = self._agreement(lab, joints, pose)
        return pose if agreement >= self.MIN_AGREEMENT else None


@dataclass(frozen=True)
class Demonstration:
    dataset: Path
    episode: int
    image: np.ndarray
    joints: np.ndarray

    @property
    def name(self):
        return f"{self.dataset.parent.name} · {self.episode}번"


def newest_dataset(root=DATASETS):
    found = list(Path(root).glob("*/*/meta/info.json"))
    if not found:
        raise ValueError(f"No demonstrations in {root}")
    return max(found, key=lambda path: path.stat().st_mtime).parents[1]


def read_start(dataset, episode=None):
    """Read the first front image and joint angles of an episode, by default the last one."""
    import av
    import pandas as pd

    dataset = Path(dataset)
    info = json.loads((dataset / "meta" / "info.json").read_text())
    if FRONT not in info["features"]:
        raise ValueError(f"{dataset} has no front camera")
    episodes = pd.concat([pd.read_parquet(path) for path in sorted((dataset / "meta" / "episodes").rglob("*.parquet"))])
    episode = int(episodes.episode_index.max()) if episode is None else episode
    rows = episodes[episodes.episode_index == episode]
    if rows.empty:
        raise ValueError(f"{dataset} has no episode {episode}")
    row = rows.iloc[0]
    data = pd.read_parquet(dataset / info["data_path"].format(chunk_index=int(row["data/chunk_index"]),
                                                              file_index=int(row["data/file_index"])))
    state = data[(data.episode_index == episode) & (data.frame_index == 0)].iloc[0]["observation.state"]
    video = dataset / info["video_path"].format(video_key=FRONT, chunk_index=int(row[f"videos/{FRONT}/chunk_index"]),
                                                file_index=int(row[f"videos/{FRONT}/file_index"]))
    start = float(row[f"videos/{FRONT}/from_timestamp"])
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        container.seek(int(start / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.time >= start - .005:
                break
        image = frame.to_ndarray(format="rgb24")
    if image.shape != (HEIGHT, WIDTH, 3):
        raise ValueError(f"Expected {WIDTH}x{HEIGHT} front images, got {image.shape[1]}x{image.shape[0]}")
    return Demonstration(dataset, episode, image, np.asarray(state[:6], dtype=float))


class SharedFrontImage:
    """Read the front image of an open recording window, since only one program can use the camera."""

    MAX_AGE_S = 1.

    def __init__(self, root="/dev/shm"):
        self._root, self._shared = Path(root), None
        self._find()

    def _find(self):
        """Choose the window with the newest image. One without a camera at the moment still counts."""
        from .shared_image import SharedImage

        images = []
        for path in self._root.glob("ur5e-images-*/front"):
            try:
                images.append(SharedImage(path, (HEIGHT, WIDTH, 3)))
            except (OSError, ValueError):
                continue
        self._shared = min(images, default=None,
                           key=lambda shared: float("inf") if shared.age is None else shared.age)

    @property
    def window_open(self):
        return self.camera_requests is not None and self.camera_requests.state() is not None

    def read(self):
        """Return a new image, or None if there is none yet."""
        if self._shared is None or self._shared.age is None or self._shared.age > self.MAX_AGE_S:
            self._find()
        return self._shared.read() if self._shared is not None else None

    @property
    def return_requests(self):
        """How to ask that recording window to return the arm, or None without a window."""
        return WindowRequests.for_return(self._shared.path.parent) if self._shared is not None else None

    @property
    def camera_requests(self):
        return WindowRequests.for_cameras(self._shared.path.parent) if self._shared is not None else None


def open_cameras(stack):
    """Open the cameras here and share their images, as a recording window does."""
    from .realsense import IMAGE_SHAPE, RealSenseCameras
    from .recording_camera import LocalRecordingCameras
    from .shared_image import shared_images

    images = stack.enter_context(shared_images({"front": IMAGE_SHAPE, "wrist": IMAGE_SHAPE}))
    stack.enter_context(LocalRecordingCameras(
        RealSenseCameras(), images=images, requests=WindowRequests.for_cameras(images["front"].path.parent)))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Show how to move the front camera back to where the demonstrations "
                                                 "were recorded. Reads the robot's joints.")
    parser.add_argument("--robot-ip", required=True)
    parser.add_argument("--dataset", type=Path, help="recording with meta/info.json, default the newest in datasets/ur5e/real")
    parser.add_argument("--episode", type=int, help="default the last one")
    parser.add_argument("--phone", action="store_true", help="also serve a page that shows the same on a phone. "
                                                             "Everyone in the robot's network can open it")
    parser.add_argument("--phone-port", type=int, default=8090)
    args = parser.parse_args(argv)
    try:
        demonstration = read_start(args.dataset or newest_dataset(), args.episode)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    from .camera_alignment_page import AlignmentPage
    from .phone_page import address_towards
    from .panel.camera_alignment import run

    with ExitStack() as stack:
        source = SharedFrontImage()
        if not source.window_open:
            open_cameras(stack)
        page = None
        if args.phone:
            page = stack.enter_context(AlignmentPage(demonstration, address_towards(args.robot_ip), args.phone_port))
            print(f"Phone: {page.url}", flush=True)
        return run(demonstration, source, args.robot_ip, page=page)


if __name__ == "__main__":
    sys.exit(main())
