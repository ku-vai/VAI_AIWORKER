"""Compare the three SG2 camera streams against locally saved reference views.

Run on the operator PC: python tools/calib/camera_align.py --ssh ffw
On the robot's LAN:     python tools/calib/camera_align.py --host ROBOT_IP
"""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import zmq


# camera_outbound.py publishes one pickled dictionary per ZMQ message.
PORTS = {"head": 5570, "wrist_left": 5571, "wrist_right": 5572}
DEFAULT_REFS = Path(__file__).resolve().parents[2] / "outputs/camera_alignment"
PAGE = Path(__file__).with_suffix(".html")
FRESH_SECONDS = 2.0
PREVIEW_HZ = 6


class PacketReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("expected a plain SG2 camera packet")


def decode_image(data):
    if not isinstance(data, bytes) or not data:
        raise ValueError("empty camera image")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("unreadable camera image")
    return image


def decode_packet(data, camera):
    packet = PacketReader(io.BytesIO(data)).load()
    if not isinstance(packet, dict) or packet.get("cam", camera) != camera:
        raise ValueError(f"unexpected camera on the {camera} port")
    jpeg = packet.get("data")
    image = decode_image(jpeg)
    # The SG2 recorder uses the left half for legacy side-by-side packets.
    stereo = packet.get("stereo", True)
    if stereo:
        image = image[:, :image.shape[1] // 2]
    if stereo or not jpeg.startswith(b"\xff\xd8"):
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if not ok:
            raise ValueError("could not encode camera preview")
        jpeg = encoded.tobytes()
    return image, jpeg


def features(gray):
    keys, descriptors = cv2.ORB_create(nfeatures=1000, fastThreshold=12).detectAndCompute(gray, None)
    return np.float32([key.pt for key in keys]).reshape(-1, 2), descriptors


class Reference:
    def __init__(self, jpeg):
        gray = cv2.cvtColor(decode_image(jpeg), cv2.COLOR_BGR2GRAY)
        self.height, self.width = gray.shape
        self.points, self.descriptors = features(gray)
        self.version = hashlib.sha256(jpeg).hexdigest()[:16]
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 115)
        overlay = np.empty((*gray.shape, 4), dtype=np.uint8)
        overlay[:, :, :3] = (255, 80, 203)  # BGRA, fixed in reference coordinates
        # Keep a sharp center with a softer rim when all three views are scaled down.
        rim = cv2.dilate(edges, np.ones((3, 3), np.uint8)) // 3
        overlay[:, :, 3] = np.maximum(edges, rim)
        self.overlay = cv2.imencode(".png", overlay)[1].tobytes()

    def compare(self, image):
        h, w = image.shape[:2]
        if (h, w) != (self.height, self.width):
            return {"state": "size"}
        points, descriptors = features(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        weak = {"state": "weak"}
        if self.descriptors is None or descriptors is None or len(descriptors) < 2:
            return weak
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self.descriptors, descriptors, k=2)
        matches = [a for a, b in pairs if a.distance < 0.75 * b.distance]
        # A repeated texture can match many reference points to one live point.
        unique = {}
        for match in sorted(matches, key=lambda item: item.distance):
            unique.setdefault(match.trainIdx, match)
        if len(unique) < 12:
            return weak
        source = self.points[[m.queryIdx for m in unique.values()]]
        target = points[list(unique)]
        matrix, mask = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                   ransacReprojThreshold=2.5)
        if matrix is None or mask is None or not np.isfinite(matrix).all():
            return weak
        good = mask.ravel().astype(bool)
        if good.sum() < 12 or good.mean() < 0.55:
            return weak
        # A match confined to the wrist's own gripper cannot establish the view.
        for cluster in (source[good], target[good]):
            if cv2.contourArea(cv2.convexHull(cluster)) < 0.12 * w * h:
                return weak
        center = np.array([(w - 1) / 2, (h - 1) / 2])
        dx, dy = matrix[:, :2] @ center + matrix[:, 2] - center
        angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))  # clockwise in image space
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        tolerance = max(3.0, 0.01 * min(w, h))
        aligned = math.hypot(dx, dy) <= tolerance and abs(angle) <= 1.0 and abs(scale - 1) <= 0.02
        border = np.float32([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]])
        return {"state": "aligned" if aligned else "adjust", "dx": float(dx), "dy": float(dy),
                "angle": angle, "scale": scale, "inliers": int(good.sum()), "matches": len(unique),
                "box": cv2.transform(border, matrix)[0].tolist()}


@dataclass
class Frame:
    number: int
    received: float
    jpeg: bytes
    width: int
    height: int


class Camera:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.frames = deque(maxlen=PREVIEW_HZ * 3)
        self.reference = None
        self.result = {"state": "no_reference"}
        self.error = None
        self.ref_time = None
        if path.is_file():
            self.reference = Reference(path.read_bytes())
            self.ref_time = path.stat().st_mtime

    def update(self, data, received):
        image, jpeg = decode_packet(data, self.path.stem)
        with self.lock:
            seq = self.frames[-1].number + 1 if self.frames else 1
            h, w = image.shape[:2]
            self.result = self.reference.compare(image) if self.reference else {"state": "no_reference"}
            self.frames.append(Frame(seq, received, jpeg, w, h))
            self.error = None

    def snapshot(self, last):
        with self.lock:
            view = {"ref": self.reference.version if self.reference else None, "saved": self.ref_time}
            if self.error:
                return dict(view, state="invalid", detail=self.error)
            if not self.frames:
                return dict(view, state="waiting")
            frame = self.frames[-1]
            if time.monotonic() - frame.received > FRESH_SECONDS:
                return dict(view, state="stale")
            view.update(self.result, seq=frame.number, width=frame.width, height=frame.height)
            if last != str(frame.number):
                view["jpeg"] = base64.b64encode(frame.jpeg).decode("ascii")
            return view

    def save(self, number, previous):
        with self.lock:
            frame = next((f for f in reversed(self.frames) if f.number == number), None)
            if self.error or frame is None or time.monotonic() - frame.received > FRESH_SECONDS:
                raise ValueError("화면의 영상이 오래됐습니다. 새 영상이 들어오면 다시 저장하세요.")
            if previous != (self.reference.version if self.reference else None):
                raise ValueError("다른 창에서 기준을 변경했습니다. 갱신된 기준을 확인하세요.")
            reference = Reference(frame.jpeg)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(dir=self.path.parent)
            temp_path = Path(name)
            try:
                with os.fdopen(fd, "wb") as tmp:
                    tmp.write(frame.jpeg)
                temp_path.replace(self.path)
            finally:
                temp_path.unlink(missing_ok=True)
            self.reference = reference
            self.ref_time = self.path.stat().st_mtime
            self.result = reference.compare(decode_image(self.frames[-1].jpeg))


def receive(cameras, host, ports, stop):
    with zmq.Context() as ctx:
        poller = zmq.Poller()
        sockets = {}
        next_read = dict.fromkeys(cameras, 0.0)
        try:
            for name, port in ports.items():
                sock = ctx.socket(zmq.SUB)
                sockets[sock] = name
                sock.setsockopt(zmq.CONFLATE, 1)
                sock.setsockopt(zmq.MAXMSGSIZE, 16 * 1024 * 1024)
                sock.subscribe(b"")
                sock.connect(f"tcp://{host}:{port}")
                poller.register(sock, zmq.POLLIN)
            while not stop.is_set():
                for sock, _ in poller.poll(150):
                    data = sock.recv()
                    name = sockets[sock]
                    now = time.monotonic()
                    if now < next_read[name]:
                        continue
                    next_read[name] = now + 1 / PREVIEW_HZ
                    try:
                        cameras[name].update(data, now)
                    except (ValueError, TypeError, EOFError, pickle.UnpicklingError, cv2.error) as exc:
                        with cameras[name].lock:
                            cameras[name].error = str(exc)
        finally:
            for sock in sockets:
                sock.close(linger=0)


def handler_for(cameras):
    page = PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            if self.headers.get("Host", "").partition(":")[0].lower() not in ("localhost", "127.0.0.1"):
                self.send_error(403)
                return False
            return True

        def reply(self, data, mime="application/json", code=200):
            if mime == "application/json":
                data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                return self.reply(page, "text/html; charset=utf-8")
            if url.path == "/api/views":
                seen = parse_qs(url.query)
                return self.reply({name: cam.snapshot(seen.get(name, [None])[0])
                                   for name, cam in cameras.items()})
            if url.path.startswith("/edges/"):
                cam = cameras.get(url.path.removeprefix("/edges/"))
                if cam:
                    with cam.lock:
                        ref = cam.reference
                    if ref and url.query == ref.version:
                        return self.reply(ref.overlay, "image/png")
            self.reply({"error": "경로를 찾을 수 없습니다."}, code=404)

        def do_POST(self):
            path = urlsplit(self.path).path
            camera = cameras.get(path.removeprefix("/api/reference/")) if path.startswith("/api/reference/") else None
            if camera is None:
                return self.reply({"error": "카메라를 찾을 수 없습니다."}, code=404)
            if self.headers.get_content_type() != "application/json":
                return self.reply({"error": "JSON 요청이 필요합니다."}, code=415)
            if self.headers.get("Origin") not in (None, "http://" + self.headers.get("Host", "")):
                return self.reply({"error": "같은 화면에서 요청하세요."}, code=403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 512:
                    raise ValueError
                request = json.loads(self.rfile.read(size))
                number, previous = request["seq"], request["ref"]
                if type(number) is not int or not (previous is None or isinstance(previous, str)):
                    raise ValueError
            except (ValueError, TypeError, KeyError):
                return self.reply({"error": "영상 번호와 기준을 확인하세요."}, code=400)
            try:
                camera.save(number, previous)
            except ValueError as exc:
                return self.reply({"error": str(exc)}, code=409)
            except OSError as exc:
                return self.reply({"error": f"기준 파일 저장 실패 · {exc}"}, code=500)
            self.reply({"ok": True})

        def log_message(self, *args):
            pass  # the browser polls several times a second

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ssh", metavar="ALIAS", help="SSH alias for the robot, e.g. ffw")
    source.add_argument("--host", metavar="HOST", help="connect directly to the robot on its LAN")
    parser.add_argument("--refs", type=Path, default=DEFAULT_REFS, help="local directory for reference JPEGs")
    parser.add_argument("--port", type=int, default=8098, help="local browser port (default 8098)")
    args = parser.parse_args()
    cameras = {name: Camera(args.refs / f"{name}.jpg") for name in PORTS}
    host, ports = args.host, PORTS
    stop = threading.Event()
    tunnel = None
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(cameras)) as server:
        server.timeout = 0.3
        if args.ssh:
            ports = {name: port + 10000 for name, port in PORTS.items()}
            host = "127.0.0.1"
            command = ["ssh", "-NT", "-S", "none", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                       "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2"]
            for name, local_port in ports.items():
                command.extend(["-L", f"127.0.0.1:{local_port}:127.0.0.1:{PORTS[name]}"])
            tunnel = subprocess.Popen([*command, "--", args.ssh], stdin=subprocess.DEVNULL)
        reader = threading.Thread(target=receive, args=(cameras, host, ports, stop), daemon=True)
        reader.start()
        print(f"SG2 카메라 정렬  http://127.0.0.1:{server.server_port}   기준 폴더 {args.refs}", flush=True)
        try:
            while reader.is_alive() and (tunnel is None or tunnel.poll() is None):
                server.handle_request()
            sys.exit("영상 수신 연결이 종료되었습니다. SSH 또는 카메라 주소를 확인하세요.")
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            reader.join()
            if tunnel and tunnel.poll() is None:
                tunnel.terminate()
                tunnel.wait()


if __name__ == "__main__":
    main()
