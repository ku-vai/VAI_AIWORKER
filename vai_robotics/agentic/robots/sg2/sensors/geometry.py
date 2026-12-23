"""Validate the selected cameras and convert rectified ROS data to the SG2 control frame."""

from __future__ import annotations

import base64
import time
import zlib

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ....research.amp1.sensing.frame import Frame, pinhole


def transform(data):
    xyz, q = np.asarray(data["position"], float), np.asarray(data["quaternion"], float)
    if (
        xyz.shape != (3,)
        or q.shape != (4,)
        or not np.isfinite(xyz).all()
        or np.linalg.norm(xyz) > 5
        or not np.isclose(np.linalg.norm(q), 1, atol=1e-4)
    ):
        raise ValueError("유효하지 않은 카메라 TF입니다.")
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(q).as_matrix()
    t[:3, 3] = xyz
    return t


def projection(info, msg, shape):
    if (
        not msg["frame"]
        or info["frame"] != msg["frame"]
        or (info["height"], info["width"]) != shape
        or abs(info["stamp"] - msg["stamp"]) > 150_000_000
    ):
        raise ValueError("CameraInfo와 영상의 프레임, 시각 또는 크기가 다릅니다.")
    p = np.asarray(info["p"], float).reshape(3, 4)
    if (
        not np.isfinite(p).all()
        or min(p[0, 0], p[1, 1]) < 1
        or not np.allclose(p[2], [0, 0, 1, 0])
        or not 0 <= p[0, 2] < shape[1]
        or not 0 <= p[1, 2] < shape[0]
        or not np.isclose(p[0, 1], 0)
        or not np.isclose(p[1, 0], 0)
    ):
        raise ValueError("정류된 카메라의 투영 행렬이 필요합니다.")
    return p


def jpeg(msg):
    data = base64.b64decode(msg["data"], validate=True)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or max(image.shape) > 4096:
        raise ValueError("RGB 영상을 읽지 못했습니다.")
    return data, image


def metric(msg):
    if msg["encoding"] not in ("16UC1", "32FC1"):
        raise ValueError("색상으로 변환되지 않은 16UC1 또는 32FC1 깊이가 필요합니다.")
    h, w, stride = msg["height"], msg["width"], msg["step"]
    mm = msg["encoding"] == "16UC1"
    dtype = np.dtype((">" if msg["big"] else "<") + ("u2" if mm else "f4"))
    if not (
        1 <= w <= 4096
        and 1 <= h <= 4096
        and w * dtype.itemsize <= stride <= 32768
        and stride * h <= 24 * 1024 * 1024
    ):
        raise ValueError("깊이 해상도와 행 크기를 확인하세요.")
    decoder = zlib.decompressobj()
    pixels = decoder.decompress(base64.b64decode(msg["data"], validate=True), h * stride + 1)
    if not decoder.eof or len(pixels) != h * stride:
        raise ValueError("손상된 깊이 영상입니다.")
    z = np.ndarray((h, w), dtype, buffer=pixels, strides=(stride, dtype.itemsize)).astype(np.float32)
    if mm:
        z *= 0.001
    return np.where(np.isfinite(z) & (z >= 0.05) & (z <= 10), z, 0)


def register(z, k_depth, rgb_from_depth, k_rgb, shape):
    """Reproject a rectified depth view, retaining the nearest surface along each colour ray."""
    v, u = np.nonzero(z)
    ray = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(k_depth).T
    xyz = (ray * z[v, u, None]) @ rgb_from_depth[:3, :3].T + rgb_from_depth[:3, 3]
    xyz = xyz[xyz[:, 2] > 0.05]
    uv = np.rint((xyz @ k_rgb.T)[:, :2] / xyz[:, 2:]).astype(int)
    u, v = uv.T
    keep = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    target = np.full(shape, np.inf, np.float32)
    np.minimum.at(target, (v[keep], u[keep]), xyz[keep, 2])
    target[~np.isfinite(target)] = 0
    return target


def stereo(left, right, p, q):
    """Metric estimate from calibrated ZED rectified images. Reject inconsistent disparities."""
    if left.shape != right.shape or not np.allclose(p[:, :3], q[:, :3], atol=1e-3):
        raise ValueError("ZED 좌우 영상과 보정값이 일치하지 않습니다.")
    fb = p[0, 3] - q[0, 3]
    if not (0.02 <= fb / p[0, 0] <= 0.30 and np.isclose(q[1, 3], 0)):
        raise ValueError("ZED 좌우 카메라 간 거리를 확인할 수 없습니다.")
    h, w = left.shape[:2]
    count = min(256, ((w // 2) // 16) * 16, int(np.ceil(fb / 0.25 / 16)) * 16)
    if count < 16:
        raise ValueError("스테레오 영상 해상도가 너무 작습니다.")

    def disparity(a, b, n, reverse=False):
        offset = 1 - n if reverse else 0
        match = cv2.StereoSGBM_create(
            minDisparity=offset,
            numDisparities=n,
            blockSize=5,
            P1=200,
            P2=800,
            disp12MaxDiff=1,
            preFilterCap=31,
            uniquenessRatio=13,
            speckleWindowSize=80,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        result = match.compute(a, b).astype(np.float32) / 16
        # SGBM's invalid value depends on minDisparity, including in the reverse pass.
        result[result < offset] = 0
        return result

    a, b = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (left, right))
    d = disparity(a, b, count)
    rev = disparity(b, a, count, reverse=True)
    # SGBM skips an entire strip where the full disparity range cannot fit.
    # Match the overlapping parts of those borders with a narrower search.
    # Keep the original centre and apply the same bidirectional check below.
    edge = ((count + 31) // 32) * 16
    if edge < count:
        band = 2 * count
        d[:, :count] = disparity(a[:, :band], b[:, :band], edge)[:, :count]
        right_edge = slice(1 - count, None)
        rev[:, right_edge] = disparity(b[:, -band:], a[:, -band:], edge, reverse=True)[:, right_edge]
    row, col = np.indices((h, w))
    x = np.rint(col - d).astype(int)
    other = rev[row, np.clip(x, 0, w - 1)]
    ok = (
        (d >= fb / 3)
        & (d <= fb / 0.25)
        & (x >= 0)
        & (x < w)
        & (other < 0)
        & (other > -count)
        & (np.abs(d + other) <= 1)
    )
    return np.divide(fb, d, out=np.zeros_like(d), where=ok)


def decode(name, data, depth, world_from_base, now_ns=None):
    msg = data["rgb"]
    stamp = msg["stamp"]
    age = (time.time_ns() if now_ns is None else now_ns) - stamp
    if not -200_000_000 <= age <= 1_000_000_000:
        raise ValueError("오래된 카메라 프레임입니다. AI Worker 시계와 연결을 확인하세요.")
    raw, bgr = jpeg(msg)
    shape = bgr.shape[:2]
    p = projection(data["info"], msg, shape)
    k = p[:, :3]
    t = world_from_base @ transform(data["base_from_camera"])
    source = "ROS CameraInfo + TF"
    z = None
    estimated = False
    if depth:
        if "depth" in data:
            d = data["depth"]
            if abs(stamp - d["stamp"]) > 35_000_000:
                raise ValueError("RGB와 깊이 영상의 시각이 다릅니다.")
            z = metric(d)
            if "depth_info" in data:
                kd = projection(data["depth_info"], d, z.shape)[:, :3]
                z = register(z, kd, transform(data["camera_from_depth"]), k, shape)
                source = "ROS " + d["encoding"] + " · TF 재투영"
            elif d["frame"] == msg["frame"] and z.shape == shape:
                source = "ROS " + d["encoding"] + " · RGB 정렬"
            else:
                raise ValueError("RGB 좌표계에 정렬된 깊이가 필요합니다.")
        elif name == "head" and "right" in data:
            right = data["right"]
            if abs(stamp - right["stamp"]) > 1_000_000 or msg["frame"] == right["frame"]:
                raise ValueError("동일 시각의 서로 다른 ZED 좌우 영상이 필요합니다.")
            _, other = jpeg(right)
            q = projection(data["right_info"], right, other.shape[:2])
            z = stereo(bgr, other, p, q)
            estimated = True
            source = "ZED · 스테레오 추정 (SGBM · 가장자리 추가 매칭)"
        else:
            raise ValueError("보정된 깊이 영상을 수신하지 못했습니다.")
        if np.count_nonzero(z) < max(1, z.size * 0.005):
            raise ValueError("유효한 깊이가 0.5% 미만입니다. 카메라와 작업대 시야를 확인하세요.")
    if name.startswith("wrist_") and shape[1] > shape[0]:
        ok, buf = cv2.imencode(".jpg", cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE))
        if not ok:
            raise ValueError("손목 영상을 변환하지 못했습니다.")
        raw = buf.tobytes()
        k = pinhole(k[1, 1], k[0, 0], k[1, 2], shape[1] - 1 - k[0, 2])
        t = t @ np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        if z is not None:
            z = np.rot90(z)
    return Frame(raw, k, t, z, source, stamp, data.get("joints"), estimated)
