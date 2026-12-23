"""Sensor access is enforced here, outside the model's persistent Python process."""

from __future__ import annotations

import base64
import time

import numpy as np

from ...interaction.kernel import InvalidCall
from .frame import WORKSPACES, fuse, pack
from .scene import Scene

PERCEPTION = {
    "reperceive",
    "segment",
    "objects",
    "object_points",
    "object_at",
    "object_at_pixel",
    "define_object",
    "forget_object",
    "render",
}
SENSORS = PERCEPTION | {"rgb", "depth", "camera", "cameras", "point", "cloud", "pick"}


class Sensing:
    """RGB, camera transforms, depth and geometry always refer to the same capture, until refresh."""

    operations = SENSORS

    def __init__(self, world, preset):
        self.world = world
        self.session = world.s
        self.preset = preset
        self.scene_id = "tabletop" if world.tabletop else "arm"
        self.frame_name = "ur5e_world" if world.tabletop else "sg2_control"
        self.scene = None
        self.seq = 0
        self.frames = None
        self.stats = self.session.record["amp1"]
        self.stats.update(frame=self.frame_name, condition=preset.condition)
        if preset.perception:
            from ..native import REVISION

            self.stats["perception_revision"] = REVISION

    def invalidate(self):
        self.frames = None

    def snapshot(self):
        if self.frames is not None:
            return
        self.session.check()
        started = time.monotonic()
        frames = self.world.capture(self.preset.depth)
        captured = time.monotonic()
        if not frames or set(frames) != set(self.world.views):
            raise RuntimeError("선택한 모든 카메라에서 동기화한 관측을 받아야 합니다.")
        self.session.check()
        info = {}
        for name, f in frames.items():
            if self.preset.depth and (f.depth is None or not np.any(f.depth > 0)):
                raise RuntimeError(f"{name}에 사용할 수 있는 수치 깊이가 없습니다.")
            if not self.preset.depth and f.depth is not None:
                raise RuntimeError("RGB+C에 깊이 영상이 포함되어 관측을 거절했습니다.")
            info[name] = dict(source=f.source, stamp_ns=f.stamp_ns, **f.calibration(self.frame_name))
            if f.depth is not None:
                info[name]["valid_depth_fraction"] = round(float((f.depth > 0).mean()), 4)
        if self.preset.perception:
            if self.scene is None:
                self.scene = Scene(self.scene_id)
            self.scene.update(frames, getattr(self.world, "remove_robot", None))
            self.stats["perception_settings"] = self.scene.settings
        self.session.check()
        self.seq += 1
        self.frames = frames
        self.stats.setdefault("captures", []).append(
            {
                "seq": self.seq,
                "step": len(self.session.actions),
                "capture_s": round(captured-started, 6),
                "processing_s": round(time.monotonic()-captured, 6),
                "cameras": info,
                "objects": len(self.scene.state.perception.objects) if self.scene else None,
            }
        )

    def observe(self, *, refresh=True):
        if refresh:
            self.invalidate()
        self.snapshot()
        data = self.world.observe() if self.world.tabletop else self.world.observe(self.world.observation_q)
        data.update(
            capture=self.seq,
            calibration={name: self.calibration(f) for name, f in self.frames.items()},
        )
        if self.scene:
            if "objects" in data:
                data["object_names"] = data.pop("objects")
            data.update(self.scene.summary())
        elif self.preset.apple_harness == "amp1_basic_rgb_only":
            # Apple's RGB+C overlay drops depth but retains an empty scene.
            if "objects" in data:
                data["object_names"] = data.pop("objects")
            data.update(objects=[], perception_notes=[], perception_seq=self.seq)
        return data

    def calibration(self, frame):
        info = frame.calibration(self.frame_name)
        if frame.depth is not None:
            info.update(K_depth=info["K"], depth_width=info["width"], depth_height=info["height"])
        return info

    def camera(self, name):
        if not isinstance(name, str) or name not in self.world.views:
            raise InvalidCall("Unknown or disabled camera.")
        return self.frames[name]

    def request(self, op, args):
        if self.preset.apple_harness == "amp1_basic_rgb_only":
            if op in ("objects", "reperceive") and not args:
                self.snapshot()
                return {"objects": [], "perception_notes": [], "perception_seq": self.seq}
            if op in ("cloud", "object_points"):
                self.snapshot()
                xyz, rgb = pack(np.empty((0, 3)), "<f4"), pack(np.empty((0, 3)), "u1")
                return [xyz, rgb] if op == "object_points" else dict(xyz=xyz, rgb=rgb, per_cam={}, seq=self.seq)
        if op in PERCEPTION and not self.preset.perception:
            raise InvalidCall("This condition has no object perception tools.")
        if op not in ("rgb", "camera", "cameras") and not self.preset.depth:
            raise InvalidCall("Depth is not available in this condition.")
        if op == "reperceive" and not args and self.frames is not None and self.scene:
            # In the SDK this reprocesses the current scan. A new capture here
            # would detach the object IDs from the images just shown.
            self.session.check()
            self.scene.reperceive()
        self.snapshot()
        if op == "rgb" and len(args) == 1:
            return base64.b64encode(self.camera(args[0]).jpeg).decode()
        if op == "cameras" and not args:
            return {name: self.calibration(f) for name, f in self.frames.items()}
        if op == "camera" and len(args) == 1:
            return self.calibration(self.camera(args[0]))
        if op == "depth" and len(args) == 1:
            return pack(self.camera(args[0]).depth, "<f4")
        if op == "point" and len(args) == 3:
            return self.camera(args[0]).point(*args)
        if op == "pick" and len(args) == 4:
            return self.camera(args[0]).pick(*args)
        if op == "cloud" and len(args) == 4:
            xyz, rgb, counts = fuse(self.frames, WORKSPACES[self.scene_id], *args)
            if len(xyz) > 460000:
                raise InvalidCall("Use a larger cloud stride or fewer cameras.")
            return {"xyz": pack(xyz, "<f4"), "rgb": pack(rgb, "u1"), "per_cam": counts, "seq": self.seq}
        if self.scene:
            if op == "render" and len(args) == 2:
                from .render import render

                return render(self.scene, *args)
            if op == "object_at_pixel" and len(args) == 4:
                return self.scene.request(
                    "object_at", [self.camera(args[0]).pick(*args[:3])["point"], args[3]]
                )
            if op == "segment" and len(args) == 5:
                # Only the server's 5x5 pick applies to segment, without the client's retries.
                hit = self.camera(args[0]).pick(*args[:3], search_px=0)
                return self.scene.request(op, [hit["point"], *args[3:]])
            if op in PERCEPTION:
                return self.scene.request(op, args)
        raise InvalidCall("Unsupported operation or arguments.")
