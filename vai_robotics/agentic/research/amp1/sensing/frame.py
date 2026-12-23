"""One frozen RGB observation and its optical model. Pixel centres are integer (u, v)."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import cached_property, lru_cache

import cv2
import numpy as np

from ...interaction.kernel import InvalidCall

# Metric bounds for scene perception only. Never used for motion permission or target clipping.
WORKSPACES = {
    "arm": ((0.06, 0.78), (-0.59, 0.59), (0.35, 1.70)),
    "shirt": ((0.05, 0.83), (-0.55, 0.55), (-0.04, 0.55)),
    "tabletop": ((-0.32, 0.32), (-0.82, -0.18), (-0.02, 0.36)),
}


def pack(data, dtype):
    a = np.ascontiguousarray(data, dtype=dtype)
    return {"shape": list(a.shape), "array": base64.b64encode(a.tobytes()).decode()}


def encoded(rgb):
    ok, data = cv2.imencode(".png", rgb[:, :, ::-1])
    if not ok:
        raise InvalidCall("Cannot encode view.")
    return base64.b64encode(data).decode()


def pinhole(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)


def pose(eye, forward, up):
    z = np.asarray(forward, dtype=float)
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    x = x / np.linalg.norm(x)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    transform[:3, 3] = eye
    return transform


@dataclass
class Frame:
    jpeg: bytes
    K: np.ndarray
    T: np.ndarray
    depth: np.ndarray | None
    source: str
    stamp_ns: int | None = None
    joints: dict | None = None
    stereo_estimate: bool = False

    def __post_init__(self):
        self.K = np.asarray(self.K, dtype=float)
        self.T = np.asarray(self.T, dtype=float)
        if (
            self.K.shape != (3, 3)
            or self.T.shape != (4, 4)
            or not np.isfinite(self.K).all()
            or not np.isfinite(self.T).all()
            or self.K[0, 0] <= 0
            or self.K[1, 1] <= 0
            or not np.allclose(self.T[3], [0, 0, 0, 1])
            or not np.allclose(self.K[2], [0, 0, 1])
            or not np.allclose(self.T[:3, :3].T @ self.T[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(self.T[:3, :3]), 1, atol=1e-5)
        ):
            raise RuntimeError("유효하지 않은 카메라 보정값입니다.")
        if self.depth is not None:
            z = np.asarray(self.depth, np.float32)
            if z.ndim != 2 or z.shape != self.rgb.shape[:2]:
                raise RuntimeError("깊이와 RGB 영상이 정렬되지 않았습니다.")
            self.depth = np.where(np.isfinite(z) & (z > 0), z, np.float32(0))

    @cached_property
    def rgb(self):
        bgr = cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("RGB 영상을 읽을 수 없습니다.")
        return np.ascontiguousarray(bgr[:, :, ::-1])

    def calibration(self, frame):
        k, t = self.K, self.T
        h, w = self.rgb.shape[:2]
        return {
            "K": k.tolist(),
            "T_world_cam": t.tolist(),
            "frame": frame,
            "fx": k[0, 0],
            "fy": k[1, 1],
            "cx": k[0, 2],
            "cy": k[1, 2],
            "width": w,
            "height": h,
            "position_mm": (1000 * t[:3, 3]).tolist(),
            "forward": t[:3, 2].tolist(),
            "up": (-t[:3, 1]).tolist(),
        }

    def point(self, name, u, v):
        h, w = self.depth.shape
        if type(u) is not int or type(v) is not int or not (0 <= u < w and 0 <= v < h):
            raise InvalidCall("Use integer pixel coordinates within the selected image.")
        z = float(self.depth[v, u])
        if z <= 0:
            return {"view": name, "u": u, "v": v, "depth_mm": None, "xyz_mm": None}
        ray = np.linalg.solve(self.K, [u, v, 1])
        xyz = self.T[:3, :3] @ (ray * z) + self.T[:3, 3]
        return {
            "view": name,
            "u": u,
            "v": v,
            "depth_mm": round(z * 1000, 2),
            "xyz_mm": (xyz * 1000).round(2).tolist(),
        }

    def pick(self, name, u, v, search_px=16):
        """Use AMP's pixel search on this frozen capture, including its missing-depth errors."""
        if (type(search_px) is not int or search_px < 0
                or any(type(i) not in (int, float) or not np.isfinite(float(i)) for i in (u, v))):
            raise InvalidCall("Expected finite pixel coordinates and a nonnegative integer search_px.")
        return _pixel_client()(self, name, u, v, search_px)

    def cloud(self, stride, max_depth, bounds):
        z = self.depth[::stride, ::stride]
        row, col = np.nonzero((z >= 0.05) & (z <= max_depth))
        rays = np.stack([col * stride, row * stride, np.ones(len(row))], axis=1) @ np.linalg.inv(self.K).T
        xyz = ((rays * z[row, col, None]) @ self.T[:3, :3].T + self.T[:3, 3]).astype(np.float32)
        rgb = self.rgb[row * stride, col * stride]
        if bounds is not None:
            lo, hi = np.array(bounds).T
            ok = ((xyz >= lo) & (xyz <= hi)).all(axis=1)
            return xyz[ok], rgb[ok]
        return xyz, rgb


@lru_cache(maxsize=1)
def _pixel_client():
    """Connect the pinned SDK's retry logic to its server-side picker without HTTP or recapture."""
    from .scene import library

    # Load the pinned checkout lazily so RGB-only and non-AMP policies need no robot server.
    _, CameraModel, _, _ = library()
    from amp.harnesses._sdk_amp1_basic import robolab_harness as sdk
    from amp.link.obs import CameraFrame
    from amp.robot_server.observations import Observations

    class PixelClient(sdk.Episode):
        def __init__(self, frame, name):
            super().__init__(base_url="isolated://observation")
            h, w = frame.depth.shape
            model = CameraModel(name, w, h, frame.K, frame.T)
            # Both SG2 backends register depth to the RGB grid before constructing Frame.
            self.frame = CameraFrame(model, frame.jpeg, "jpeg", model, None, frame.depth)

        def _request(self, method, path, body=None, **kw):
            if method != "POST" or path != "api/pick":
                raise InvalidCall("Only pixel lookup is available on a frozen frame.")
            return Observations.pick(self.frame, body["cam"], body["u"], body["v"])

    def pick(frame, name, u, v, search_px):
        try:
            return PixelClient(frame, name).pick(name, u, v, search_px)
        except sdk.HarnessError as exc:
            raise InvalidCall(str(exc)) from None

    return pick


def fuse(frames, bounds, cams=None, stride=1, max_depth=None, crop=True):
    names = list(frames) if cams is None else [cams] if isinstance(cams, str) else cams
    if (
        not isinstance(names, list)
        or not names
        or len(names) > len(frames)
        or any(not isinstance(n, str) or n not in frames for n in names)
        or len(set(names)) != len(names)
        or type(stride) is not int
        or not 1 <= stride <= 128
        or type(crop) is not bool
        or (max_depth is not None and (type(max_depth) not in (int, float) or not 0.05 < max_depth <= 10))
    ):
        raise InvalidCall("Check camera names, stride, max_depth and crop.")
    chunks = [frames[k].cloud(stride, max_depth or 3.0, bounds if crop else None) for k in names]
    return (
        np.concatenate([x for x, _ in chunks]),
        np.concatenate([rgb for _, rgb in chunks]),
        {k: len(x) for k, (x, _) in zip(names, chunks, strict=True)},
    )
