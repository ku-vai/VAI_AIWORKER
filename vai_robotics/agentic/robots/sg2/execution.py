"""Execute preflighted SG2 waypoints. Never hold a command lease during inference."""
from __future__ import annotations

import math
import os
import pickletools
import threading
import time

import cv2
import numpy as np
import zmq

from vai_robotics.agentic.runtime.joints import STREAM_HZ
from vai_robotics.agentic.runtime.recording import FPS
from .manual import MANUAL_TOLERANCE, SHUTDOWN_POSE, bringup_target, is_folded
from .robot import JOINT_NAMES, make_joint_groups
from .shutdown.route import FoldRoute, UnfoldRoute
from package import robot_client
from package.vr_buttons import BRINGUP_POSE, RESET_REFERENCE_HOME_SPEED


class Simulation:
    publish_joints = None

    def __init__(self, robot, q, rec):
        self.robot, self.q, self.rec = robot, q, rec

    def open(self, check):
        self.jpeg = self.robot.render(self.q)
        self.rec.capture(self.jpeg)

    def close(self):
        pass

    def observe(self, check):
        return self.q.copy(), self.jpeg

    def execute(self, path, step_offset, check, progress):
        # Integrate the accepted SIM path more frequently than the video cadence.
        # Camera observations and the recorded joint samples keep their original times.
        substeps = math.ceil(STREAM_HZ / FPS)
        for step, target in path:
            start = self.q.copy()
            count = math.ceil(np.max(np.abs(target-start)) * FPS / math.radians(20)) * substeps
            progress(step_offset + step)
            self.rec.measure(start, step_offset + step)
            deadline = time.monotonic()
            for i in range(1, count+1):
                check()
                deadline += 1 / (FPS * substeps)
                q = target.copy() if i == count else start + (target-start) * i / count
                self.robot.check_safety_box(q, "SIM")
                self.q = q
                if self.publish_joints:
                    self.publish_joints(q)
                if i % substeps == 0:
                    self.jpeg = self.robot.render(q)
                time.sleep(max(0., deadline - time.monotonic()))
                if i % substeps == 0:
                    self.rec.capture(self.jpeg)
                    self.rec.measure(q, step_offset + step)


CAMERAS = {"head": 5570, "wrist_left": 5571, "wrist_right": 5572}
CONTROL_PERIOD_S = .01


def camera_jpeg(raw, camera):
    """Read only the flat primitive fields sent by camera_outbound, without unpickling."""
    fields, key = {}, None
    for op, arg, _ in pickletools.genops(raw):
        if op.name in ("PROTO", "FRAME", "EMPTY_DICT", "MARK", "MEMOIZE", "SETITEMS", "STOP"):
            continue
        if op.name not in ("SHORT_BINUNICODE", "BINUNICODE", "SHORT_BINBYTES", "BINBYTES",
                           "NEWFALSE", "NEWTRUE", "BINFLOAT"):
            raise ValueError("지원하지 않는 카메라 패킷")
        if key is None:
            key = arg
        else:
            fields[key], key = (op.name == "NEWTRUE" if op.name.startswith("NEW") else arg), None
    data = fields.get("data")
    if fields.get("cam") != camera or fields.get("stereo") is not False or type(data) is not bytes:
        raise ValueError("camera_outbound.py의 단안 JPEG 스트림이 필요합니다.")
    return data, fields["stamp"]


class Camera:
    """Receive one view. Only the primary camera writes to the video spool."""

    def __init__(self, ip, name, rec):
        self.ip = ip
        self.endpoint = f"tcp://{ip}:{CAMERAS[name]}"
        self.name, self.rec = name, rec
        self.upright = False
        self.error, self.latest, self.size = None, None, None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"sg2-{name}")

    def _packets(self):
        if os.environ.get("AGENTIC_SG2_ROS_VIDEO") == "1":
            from .sensors.transport import video
            yield from video(self.ip, self.name, self.done)
            return
        with zmq.Context.instance().socket(zmq.SUB) as sub:
            sub.setsockopt(zmq.LINGER, 0)
            sub.setsockopt(zmq.MAXMSGSIZE, 4 * 1024 * 1024)
            sub.setsockopt(zmq.CONFLATE, 1)
            sub.setsockopt(zmq.SUBSCRIBE, b"")
            sub.connect(self.endpoint)
            while not self.done.is_set():
                if sub.poll(50):
                    yield camera_jpeg(sub.recv(), self.name)

    def _run(self):
        try:
            last, stamp, shape = -1., -1., None
            for jpeg, ts in self._packets():
                now = time.monotonic()
                if now - last < .9 / FPS:
                    continue
                if not math.isfinite(ts) or ts <= stamp:
                    continue
                frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if frame is None or (shape and frame.shape != shape):
                    raise ValueError("카메라 영상을 확인하세요.")
                last, stamp, shape = now, ts, frame.shape
                # Match the SG2 wrist mounting used by policy_inference.orient_frame.
                if self.upright and frame.shape[1] > frame.shape[0]:
                    ok, encoded = cv2.imencode(".jpg", cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE))
                    if not ok:
                        raise ValueError("손목 카메라 영상을 변환하지 못했습니다.")
                    jpeg = encoded.tobytes()
                    self.size = (frame.shape[0], frame.shape[1])
                else:
                    self.size = (frame.shape[1], frame.shape[0])
                if self.rec is not None:
                    self.rec.capture(jpeg)
                self.latest = (now, jpeg)
        except Exception as exc:
            self.error = str(exc)

    def image(self):
        if self.error:
            raise RuntimeError(f"{self.name} · {self.error}")
        latest = self.latest
        if latest is None or time.monotonic() - latest[0] > .5:
            raise RuntimeError(f"{self.name} 영상 수신 지연. outbound.py --meta를 확인하세요.")
        return latest[1]

    def close(self):
        self.done.set()
        if self.thread.ident is not None:
            self.thread.join()


class SafetyBoxClient(robot_client.SG2JointCommandClient):
    """Check the final rate-limited pose and its feedback before publishing."""

    def __init__(self, robot, *, check_running=None, manual=None, fold=None, **transport):
        if manual is SHUTDOWN_POSE:
            if type(fold) is not FoldRoute:
                raise ValueError("Reset 전용 4단계 검사가 필요합니다.")
        elif fold is not None and (manual is not BRINGUP_POSE or type(fold) is not UnfoldRoute):
            raise ValueError("Reset 경로는 전용 수동 접기와 펼치기에만 사용할 수 있습니다.")
        if fold is not None and (fold.robot is not robot or len(fold.segments) != 4):
            raise ValueError("현재 SG2에서 검사한 4단계 경로가 필요합니다.")
        self.fold = fold
        self.robot = robot
        self.check_running = check_running
        self.command_port = transport.get("command_port", 5561)
        super().__init__(controlled_joint_names=tuple(manual) if manual else JOINT_NAMES[3:],
                         joint_speed=RESET_REFERENCE_HOME_SPEED if manual else math.radians(15), **transport)

    def prepare_connection(self):
        """Bind only for an accepted path. The first enabled step will reuse this socket."""
        if self.publisher is not None or self._closed:
            raise RuntimeError("SG2 명령 연결이 이미 열렸거나 종료되었습니다.")
        try:
            self.publisher = robot_client.SG2RobotCommandPublisher(
                enabled=True, port=self.command_port, track_subscriptions=True)
        except zmq.ZMQError as exc:
            if exc.errno == zmq.EADDRINUSE:
                raise RuntimeError(f"이 PC의 SG2 명령 포트 {self.command_port}를 다른 프로그램이 사용 중입니다.") from exc
            raise

    def motion_duration(self, distance, controlled, feedback):
        # The real bridge may enforce a slower lift or joint cap than requested.
        speed, _, _ = self._limits(feedback)
        return np.max(distance[controlled] / speed[controlled]) * 1.5

    def _send(self, mode, q, feedback, now):
        # The parent turns exceptions into FAULT and releases the lease via
        # _send("stop", ...). Never block that cleanup, even after an FK error.
        if mode != "stop":
            if self.fold is None:
                self.robot.check_safety_box(feedback["q"], "실측")
                self.robot.check_safety_box(q, "전송 명령")
            else:
                if mode == "arm" and isinstance(self.fold, UnfoldRoute) and not is_folded(feedback["q"]):
                    raise ValueError("Bringup · 제어권 요청 중 접기 자세가 변경됐습니다.")
                self.fold.verify(feedback["q"], q)
            if self.check_running is not None:
                self.check_running()
        return super()._send(mode, q, feedback, now)


def ready(client, check, *, releasing=None):
    deadline = time.monotonic() + 3
    while True:
        check()
        feedback = client.receiver.latest()
        if feedback["ready"]:
            owner = feedback["owner_session_id"]
            if owner is None:
                return feedback
            # The first status after close can still describe this trial's last
            # command lease. Wait read-only for release, never accept an owned pose.
            if not releasing or owner != releasing:
                raise RuntimeError("다른 제어기가 SG2를 사용 중입니다.")
            if time.monotonic() >= deadline:
                raise RuntimeError("직전 동작의 SG2 제어권 해제를 확인하지 못했습니다.")
        elif time.monotonic() >= deadline:
            raise RuntimeError("SG2 피드백 오류 · " + feedback["reason"])
        time.sleep(.01)


class RealRobot:
    publish_joints = None
    CONNECT_TIMEOUT = 3.

    def __init__(self, robot, ip, camera, rec, *, model_views=()):
        self.robot, self.ip, self.rec = robot, ip, rec
        self.camera = Camera(ip, camera, rec)
        self.wrists = {name: Camera(ip, name, None) for name in model_views if name != camera}
        for stream in (self.camera, *self.wrists.values()):
            stream.upright = stream.name in model_views and stream.name.startswith("wrist_")
        self.q = self.identity = self._releasing = None

    def open(self, check):
        for stream in (self.camera, *self.wrists.values()):
            stream.thread.start()
        self._wait_frames(check, 4)

    def _wait_frames(self, check, timeout):
        # One shared deadline, with no command lease. After a motion or show,
        # wait for each receiver to supply a new frame from this observation.
        start = time.monotonic()
        streams = (self.camera, *self.wrists.values())
        while True:
            check()
            pending = []
            for stream in streams:
                if stream.error:
                    stream.image()
                if not stream.latest or stream.latest[0] < start:
                    pending.append(stream.name)
            if not pending:
                for stream in streams:
                    stream.image()
                return
            if time.monotonic() - start >= timeout:
                raise RuntimeError(f"{', '.join(pending)} 영상 수신 지연. 카메라 연결과 outbound.py --meta를 확인하세요.")
            time.sleep(.01)

    def close(self):
        for stream in (self.camera, *self.wrists.values()):
            stream.close()

    def wrist_frame(self, name):
        return self.wrists[name].image()

    def image_sizes(self):
        return {c.name: c.size for c in (self.camera, *self.wrists.values())}

    def _identity(self, feedback):
        identity = feedback["stream_id"], feedback["bridge_id"]
        if self.identity and identity != self.identity:
            raise RuntimeError("SG2 연결이 변경되었습니다. 새 작업을 시작하세요.")
        self.identity = identity
        if self.publish_joints:
            self.publish_joints(feedback["q"])

    def observe(self, check):
        if self.wrists:
            self._wait_frames(check, .5)
        return self.read_pose(check), self.camera.image()

    def read_pose(self, check):
        """Read fresh, unowned feedback. A kinematic query does not request a new image."""
        self._check_cameras()
        client = robot_client.SG2RobotStateSubscriber(robot_ip=self.ip)
        try:
            feedback = ready(client, check, releasing=self._releasing)
            self._identity(feedback)
            self._releasing = None
            self.q = feedback["q"].copy()
            return self.q.copy()
        finally:
            client.close()

    def bringup(self, check, progress, *, unfold=False):
        """Never switch between a direct and a wide return after the operator's preview."""
        start, _ = self.observe(check)
        if unfold:
            route = UnfoldRoute(self.robot, start, check)
            path = [(i, segment.last.copy()) for i, segment in enumerate(route.segments)]
            labels = ("shutdown3", "shutdown2", "shutdown1", "Bringup")
            return self._manual_return(path, BRINGUP_POSE, "Bringup", check,
                                       lambda i: progress(f"{i+1}/4 · {labels[i]}"), fold=route)
        if is_folded(start):
            raise ValueError("양팔이 접혀 있습니다. 화면을 새로고침하고 Bringup에서 펼치기 경로를 확인하세요.")
        target = bringup_target(start)
        self.robot.check(start, target)
        check()
        if np.all(np.abs(target - start) < MANUAL_TOLERANCE):
            return False
        return self._manual_return([(0, target)], BRINGUP_POSE, "Bringup", check, progress)

    def reset_pose(self, check, progress):
        start, _ = self.observe(check)
        fold = FoldRoute(self.robot, start, check)
        if not fold.segments:
            return False
        path = [(i, segment.last.copy()) for i, segment in enumerate(fold.segments)]
        return self._manual_return(path, SHUTDOWN_POSE, "worker_shutdown", check,
                                   lambda i: progress(f"{i+1}/4 · shutdown{i+1}"), fold=fold)

    def _manual_return(self, path, pose, label, check, progress, *, fold=None):
        self._execute(path, 0, check, progress, manual=pose, fold=fold)
        # Confirm release and a fresh measured pose before reporting success.
        measured, _ = self.observe(check)
        if fold is not None:
            fold.finish(measured)
        if pose is BRINGUP_POSE:
            self.robot.check_safety_box(measured, "복귀 후 실측")
        controlled = np.array([name in pose for name in JOINT_NAMES])
        if not np.all(np.abs(path[-1][1] - measured)[controlled] < MANUAL_TOLERANCE[controlled]):
            raise RuntimeError(f"복귀 후 실측 자세가 {label} 허용 오차를 벗어났습니다.")
        return True

    def execute(self, path, step_offset, check, progress):
        self._execute(path, step_offset, check, progress, manual=None)

    def _check_cameras(self):
        self.camera.image()
        for stream in self.wrists.values():
            stream.image()

    def _connect(self, client, planned, drift_limit, check):
        """Wait without arming. A newly bound PUB otherwise drops the first arm requests."""
        def verify(feedback):
            self._identity(feedback)
            if np.any(np.abs(feedback["q"] - planned) > drift_limit):
                raise RuntimeError("계획 이후 시작 자세가 바뀌었습니다. 다시 지시하세요.")

        verify(ready(client, check))
        self._check_cameras()
        check()
        client.prepare_connection()
        deadline = time.monotonic() + self.CONNECT_TIMEOUT
        while True:
            check()
            self._check_cameras()
            if time.monotonic() > deadline:
                raise TimeoutError(f"SG2 명령 채널 연결 시간 초과 · 로봇의 inbound.py가 이 PC의 "
                                   f"{client.command_port} 포트를 구독하지 않았습니다. 제어권을 요청하지 않았습니다.")
            # Keep draining state, including owner changes, while SUB reconnects.
            connected = client.publisher.subscription_ready(self.ip)
            feedback = client.receiver.latest()
            if not feedback["ready"]:
                raise RuntimeError("SG2 피드백 오류 · " + feedback["reason"])
            if feedback["owner_session_id"] is not None:
                raise RuntimeError("다른 제어기가 SG2를 사용 중입니다.")
            verify(feedback)
            if connected:
                return feedback
            time.sleep(.01)

    def _execute(self, path, step_offset, check, progress, *, manual, fold=None):
        # Open a fresh receiver for each checked plan. No queued planning-time state.
        client = SafetyBoxClient(self.robot, robot_ip=self.ip, check_running=check, manual=manual, fold=fold)
        try:
            planned = self.q.copy()
            drift_limit = np.array([.001] + [.01] * 18)
            observed = self._connect(client, planned, drift_limit, check)
            # The measured start can differ slightly from the planned pose.
            controlled = np.array([name in manual for name in JOINT_NAMES]) if manual else slice(3, None)
            if manual:
                if fold is not None:
                    fold.recheck_start(observed["q"], check)
                    # A fresh preview may have updated the held lift/head in every checkpoint.
                    path = [(i, segment.last.copy()) for i, segment in enumerate(fold.segments)]
                else:
                    path = [(step, np.where(controlled, target, observed["q"])) for step, target in path]
                    self.robot.check(observed["q"], path[0][1])
            else:
                self.robot.check(observed["q"], path[0][1])
            tolerance = MANUAL_TOLERANCE if manual else np.array([.002] + [.02] * 16 + [.03] * 2)
            durations = getattr(path, "durations", None)
            segment_start = observed["q"]
            for index, (step, target) in enumerate(path):
                if fold is not None:
                    fold.begin(step, target)
                progress(step_offset + step)
                joints = make_joint_groups(target)
                distance = np.abs(target - self.q)
                duration = np.max(distance) / math.radians(10)
                if manual:
                    # Lift is in metres. Allow for the client's coordinated rate limiter.
                    duration = client.motion_duration(distance, controlled, observed)
                # AMP1 waypoints are timed. Track a slower requested segment on
                # the preflighted line. The device limiter and final ACK remain
                # authoritative and no extra timer runs after arrival.
                seconds = durations[index] if durations is not None else 0.
                deadline = time.monotonic() + 3 + max(seconds, duration)
                started = None
                final_seq = None
                while True:
                    tick = time.monotonic()
                    check()
                    self._check_cameras()
                    if tick > deadline:
                        raise TimeoutError("SG2 목표 도달 시간 초과")
                    arrived = True
                    if seconds:
                        fraction = 0. if started is None else min(1., (tick - started) / seconds)
                        arrived = fraction >= 1.
                        joints = make_joint_groups(target if arrived else segment_start + fraction * (target - segment_start))
                    check()
                    result = client.step(joints, enabled=True)
                    check()
                    if result["state"] == "FAULT":
                        if result["reason"] == "robot did not acknowledge arming":
                            bridge = result["feedback"]["bridge"]
                            raise RuntimeError(f"SG2 명령 채널 연결 후 0.5초 동안 제어권 승인을 받지 못했습니다. "
                                               f"브리지 상태 {bridge.get('state')} · {bridge.get('reason')}")
                        raise RuntimeError("SG2 · " + result["reason"])
                    self.q = result["feedback"]["q"].copy()
                    if self.publish_joints:
                        self.publish_joints(self.q)
                    self.rec.measure(self.q, step_offset + step)
                    if result["state"] == "ARMING":
                        if np.any(np.abs(self.q - planned) > drift_limit):
                            raise RuntimeError("제어권 획득 중 시작 자세가 바뀌었습니다.")
                    elif result["state"] == "ACTIVE":
                        if started is None:
                            started = tick
                        if arrived and final_seq is None and np.max(np.abs(result["q_command"][controlled] - target[controlled])) < 1e-7:
                            final_seq = client.sequence - 1
                        if (final_seq is not None and result["acknowledged_seq"] >= final_seq
                                and np.all(np.abs(target[controlled] - self.q[controlled]) < tolerance[controlled])):
                            break
                    remaining = CONTROL_PERIOD_S - (time.monotonic() - tick)
                    if remaining > 0:
                        time.sleep(remaining)
                segment_start = target
            # close() clears the client ID. Keep it only for the next observation.
            self._releasing = client.session_id
        finally:
            client.close()
