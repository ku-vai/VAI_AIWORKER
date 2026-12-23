"""Read-only ROS 2 helper, sent to the AI Worker container via SSH. No robot control clients."""

import base64
import json
import os
import select
import struct
import sys
import time
import zlib
from collections import defaultdict, deque

HEAD = "/zed/zed_node/left/image_rect_color/compressed"
NSEC = 1_000_000_000


def stamp(msg):
    return msg.header.stamp.sec * NSEC + msg.header.stamp.nanosec


def color_topic(name):
    if name == "head":
        return HEAD
    stem = "camera_" + name.split("_")[1]
    return f"/{stem}/{stem}/color/image_rect_raw/compressed"


def stream(node, sink, name):
    """Read the primary and wrist views directly when camera_outbound is unavailable."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage

    last = 0.0

    def write(msg):
        nonlocal last
        if time.monotonic() - last < 0.055 or not 100 < len(msg.data) < 4_000_000:
            return
        last = time.monotonic()
        sink.write(struct.pack("!Id", len(msg.data), stamp(msg) / NSEC) + bytes(msg.data))
        sink.flush()

    node.create_subscription(CompressedImage, color_topic(name), write, qos_profile_sensor_data)
    while rclpy.ok():
        if select.select([sys.stdin], [], [], 0)[0] and not os.read(0, 1):
            break
        rclpy.spin_once(node, timeout_sec=0.15)


def camera_info(msg):
    return {
        "width": msg.width,
        "height": msg.height,
        "frame": msg.header.frame_id,
        "stamp": stamp(msg),
        "k": list(msg.k),
        "p": list(msg.p),
        "r": list(msg.r),
        "d": list(msg.d),
    }


def transform(buffer, target, source, timestamp):
    from rclpy.time import Time

    t = buffer.lookup_transform(target, source, Time.from_msg(timestamp)).transform
    a, b = t.translation, t.rotation
    return {"position": [a.x, a.y, a.z], "quaternion": [b.x, b.y, b.z, b.w]}


def image(msg):
    payload = {"stamp": stamp(msg), "frame": msg.header.frame_id}
    data = bytes(msg.data)
    if hasattr(msg, "encoding"):
        payload.update(
            encoding=msg.encoding, width=msg.width, height=msg.height, step=msg.step, big=msg.is_bigendian
        )
        data = zlib.compress(data, 1)
    payload["data"] = base64.b64encode(data).decode()
    return payload


class Reader:
    def __init__(self, node, views, depth):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
        from tf2_ros import Buffer, TransformListener

        self.views, self.depth = views, depth
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, node, spin_thread=False)
        self.messages = defaultdict(lambda: deque(maxlen=8))
        self.errors = {}

        def add(name, key, topic, kind):
            node.create_subscription(
                kind, topic, lambda msg: self.messages[name, key].append(msg), qos_profile_sensor_data
            )

        if depth:
            # Used only to exclude arm geometry from the reconstructed scene.
            add("robot", "q", "/joint_states", JointState)
        for name in views:
            if name == "head":
                root = "/zed/zed_node"
                add(name, "rgb", color_topic(name), CompressedImage)
                add(name, "info", root + "/left/camera_info", CameraInfo)
                if depth:
                    add(name, "aligned", root + "/depth/depth_registered", Image)
                    add(name, "right", root + "/right/image_rect_color/compressed", CompressedImage)
                    add(name, "right_info", root + "/right/camera_info", CameraInfo)
            else:
                stem = "camera_" + name.split("_")[1]
                root = "/" + stem + "/" + stem
                add(name, "rgb", color_topic(name), CompressedImage)
                add(name, "info", root + "/color/camera_info", CameraInfo)
                if depth:
                    add(name, "aligned", root + "/aligned_depth_to_color/image_raw", Image)
                    add(name, "raw", root + "/depth/image_rect_raw", Image)
                    add(name, "depth_info", root + "/depth/camera_info", CameraInfo)

    def nearby(self, name, key, ts, tolerance=35_000_000):
        messages = self.messages[name, key]
        if messages:
            item = min(messages, key=lambda m: abs(stamp(m) - ts))
            if abs(stamp(item) - ts) <= tolerance:
                return item
        return None

    def view(self, name, rgb):
        ts = stamp(rgb)
        frame = rgb.header.frame_id
        info = self.nearby(name, "info", ts, 150_000_000)
        if info is None or not frame or info.header.frame_id != frame:
            raise ValueError("CameraInfo 누락 또는 RGB 프레임 불일치")
        result = {"rgb": rgb, "info": camera_info(info)}
        result["base_from_camera"] = transform(self.buffer, "base_link", frame, rgb.header.stamp)
        if not self.depth:
            return result
        joints = self.nearby("robot", "q", ts, 100_000_000)
        if joints is not None:
            result["joints"] = dict(zip(joints.name, map(float, joints.position)))
        aligned = self.nearby(name, "aligned", ts)
        raw = self.nearby(name, "raw", ts)
        metric = ("16UC1", "32FC1")
        if aligned is not None and aligned.encoding in metric and aligned.header.frame_id == frame:
            result["depth"] = aligned
            return result
        if name == "head":
            right = self.nearby(name, "right", ts, 1_000_000)
            right_info = self.nearby(name, "right_info", ts, 150_000_000)
            if right is None or right_info is None or right_info.header.frame_id != right.header.frame_id:
                raise ValueError("정렬 깊이 또는 동기화된 ZED 좌우 영상과 CameraInfo 필요")
            result.update(right=right, right_info=camera_info(right_info))
            return result
        if raw is None or raw.encoding not in metric:
            enc = getattr(raw, "encoding", getattr(aligned, "encoding", "없음"))
            if enc == "rgb8":
                raise ValueError(
                    "깊이 토픽에 색상 영상(rgb8)이 들어옵니다. 손목 RealSense의 colorizer.enable을 "
                    "false로 설정하면 일반 RGB를 유지하면서 수치 깊이(16UC1)를 받을 수 있습니다."
                )
            raise ValueError(f"수치 깊이 필요 (현재 {enc}). 깊이 토픽의 16UC1/32FC1 출력을 확인하세요.")
        model = self.nearby(name, "depth_info", ts, 150_000_000)
        if model is None or model.header.frame_id != raw.header.frame_id:
            raise ValueError("depth CameraInfo 누락 또는 프레임 불일치")
        result.update(
            depth=raw,
            depth_info=camera_info(model),
            camera_from_depth=transform(self.buffer, frame, raw.header.frame_id, raw.header.stamp),
        )
        return result

    def collect(self, after_ns=0):
        from tf2_ros import TransformException

        now = time.time_ns()
        gathered = {}
        for name in self.views:
            self.errors[name] = "RGB 수신 대기 시간 초과 · AI Worker bringup과 카메라를 확인하세요."
            for rgb in reversed(self.messages[name, "rgb"]):
                if stamp(rgb) < after_ns:
                    continue
                if not -100_000_000 < now - stamp(rgb) < 450_000_000:
                    self.errors[name] = "카메라 타임스탬프 지연"
                    continue
                try:
                    gathered[name] = self.view(name, rgb)
                    del self.errors[name]
                    break
                except TransformException as exc:
                    self.errors[name] = "base_link ↔ optical TF · " + str(exc)[:175]
                except ValueError as exc:
                    self.errors[name] = str(exc)
        times = [stamp(f["rgb"]) for f in gathered.values()]
        if len(times) > 1 and max(times) - min(times) > 100_000_000:
            self.errors["sync"] = "선택한 카메라 간 시각 차이가 100ms를 초과했습니다."
        else:
            self.errors.pop("sync", None)
        return gathered

    def snapshot(self, node, after_ns=0):
        import rclpy

        deadline = time.monotonic() + 4.5
        latest = 0
        frames = {}
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.04)
            if time.monotonic() - latest < 0.01:
                continue
            latest = time.monotonic()
            frames = self.collect(after_ns)
            if not self.errors:
                break
        # A partial result is only for diagnostics. The host checks the entire allowlist.
        for value in frames.values():
            for key in ("rgb", "right", "depth"):
                if key in value:
                    value[key] = image(value[key])
        return {"frames": frames, "errors": self.errors}


def serve(node, sink, reader):
    """Keep TF and topics warm, sending one new observation only on request."""
    import rclpy

    while rclpy.ok():
        if not select.select([sys.stdin], [], [], 0)[0]:
            rclpy.spin_once(node, timeout_sec=0.02)
            continue
        if os.read(0, 1) != b"R":
            break
        # Use robot time on both sides of the comparison. A buffered pre-motion
        # image must never satisfy the first observation after execution.
        payload = reader.snapshot(node, after_ns=time.time_ns())
        data = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        sink.write(struct.pack("!I", len(data)))
        sink.write(data)
        sink.flush()


def main():
    sink = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    import rclpy

    rclpy.init(args=[])
    node = rclpy.create_node(
        "agentic_sensor_" + str(os.getpid()), enable_rosout=False, start_parameter_services=False
    )
    try:
        if sys.argv[1] == "stream":
            stream(node, sink, sys.argv[2])
        elif sys.argv[1] == "session":
            serve(node, sink, Reader(node, sys.argv[2].split(","), sys.argv[3] == "depth"))
        else:
            reader = Reader(node, sys.argv[1].split(","), sys.argv[2] == "depth")
            sink.write(json.dumps(reader.snapshot(node), allow_nan=False).encode())
            sink.flush()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
