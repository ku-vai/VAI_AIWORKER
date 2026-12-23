"""Read-only inspection. No planner, operator lease, motor interface, media or trial is opened."""

from __future__ import annotations

import time

import cv2
import numpy as np

from ....robots.sg2 import sensors
from .scene import Scene


def rgb(ip, views, check):
    from ....robots.sg2.execution import Camera

    cameras = []
    data, errors = {}, {}
    try:
        for name in views:
            stream = Camera(ip, name, None)
            stream.upright = name.startswith("wrist_")
            cameras.append(stream)
            stream.thread.start()
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline and any(not c.latest and not c.error for c in cameras):
            check()
            time.sleep(0.04)
        for stream in cameras:
            try:
                data_bytes = stream.image()
                h, w = cv2.imdecode(np.frombuffer(data_bytes, np.uint8), cv2.IMREAD_COLOR).shape[:2]
                data[stream.name] = {"width": w, "height": h, "source": "RGB"}
            except RuntimeError as exc:
                errors[stream.name] = str(exc)
    finally:
        for stream in cameras:
            stream.close()
    return data, errors


def feedback(ip, check):
    """Report state link availability separately. This subscriber has no command socket."""
    from ....robots.sg2.execution import robot_client

    sub = robot_client.SG2RobotStateSubscriber(robot_ip=ip)
    try:
        deadline = time.monotonic() + 0.8
        while time.monotonic() < deadline:
            check()
            if sub.recv() is not None:
                return "occupied" if sub.last_feedback.get("owner_session_id") else "ready"
            time.sleep(0.025)
        return sub.reason
    finally:
        sub.close()


def probe(ip, views, preset, robot, check):
    result = {"condition": preset.condition, "cameras": {}, "errors": {}}
    try:
        if not preset.calibration:
            result["cameras"], result["errors"] = rgb(ip, views, check)
        else:
            frames, errors = sensors.measure(ip, views, preset.depth, robot.base_transform(), check)
            result["errors"] = errors
            for name, frame in frames.items():
                h, w = frame.rgb.shape[:2]
                entry = result["cameras"][name] = {
                    "source": frame.source,
                    "width": w,
                    "height": h,
                    "stamp_ns": frame.stamp_ns,
                    "calibration": True,
                }
                if frame.depth is not None:
                    entry["valid_depth_fraction"] = round(float(np.mean(frame.depth > 0)), 4)
            if preset.perception and not errors:
                scene = Scene("arm")
                q = robot.camera_joints(next(iter(frames.values())))

                def outside(xyz):
                    return robot.outside_arms(q, xyz, 0.028)

                scene.update(frames, outside if q is not None else None)
                result["arm_mask"] = q is not None
                result["objects"] = len(scene.state.perception.objects)
                result["table_z_m"] = round(float(scene.state.perception.table_z), 3)
                result["perception"] = True
    except RuntimeError as exc:
        result["errors"]["sensor"] = str(exc)
    result["ok"] = not result["errors"] and set(result["cameras"]) == set(views)
    result["feedback"] = feedback(ip, check)
    return result
