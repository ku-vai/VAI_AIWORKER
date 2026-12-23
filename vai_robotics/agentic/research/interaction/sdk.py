"""Validate messages from the isolated notebook independently of its SDK."""

from __future__ import annotations

import base64
import binascii
import time

import cv2
import numpy as np

from ...runtime.study_io import store_image, stringify
from .kernel import InvalidCall


class Broker:
    def __init__(self, world):
        self.world, self.s = world, world.s
        self.files = {}
        self.sensing = None
        self.last_publish = 0.

    def start(self, turn, call, horizon=8):
        self.turn, self.call, self.remaining = turn, call, horizon
        self.attached = []

    def view(self, path):
        if not isinstance(path, str) or path not in self.files:
            raise InvalidCall("No image with that path was shown in this episode.")
        if len(self.attached) >= 6:
            raise InvalidCall("At most six images per result.")
        self.attached.append((path, *self.files[path]))
        return path

    def show(self, size, encoded, caption, camera):
        if (
            not isinstance(size, list)
            or len(size) != 2
            or any(type(n) is not int or not 1 <= n <= 1280 for n in size)
            or not isinstance(encoded, str)
            or not isinstance(caption, str)
            or len(caption) > 256
            or camera is not None
            and camera not in self.world.views
        ):
            raise InvalidCall("Expected an RGB image and an optional caption.")
        if len(self.attached) >= 6 or "image" not in self.s.record["inputs"]:
            raise InvalidCall("Image output unavailable or six images already attached.")
        try:
            pixels = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise InvalidCall("Malformed RGB image.") from exc
        w, h = size
        if len(pixels) != w * h * 3:
            raise InvalidCall("Unexpected image buffer size.")
        frame = np.frombuffer(pixels, np.uint8).reshape(h, w, 3)
        ok, data = cv2.imencode(".png", frame[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if not ok:
            raise InvalidCall("Cannot encode the image.")
        image, extension = self.encode(data, frame)
        name = store_image(self.s.folder, image, extension)
        path = f"images/{len(self.files) + 1:04}.png"
        self.files[path] = (name, caption, camera or "show")
        return self.view(path)

    def encode(self, data, frame):
        if len(data) <= 400_000:
            return data.tobytes(), "png"
        ok, data = cv2.imencode(".jpg", frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise InvalidCall("Cannot encode the image.")
        return data.tobytes(), "jpg"

    def dispatch(self, op, args):
        self.s.check()
        entry = {"name": "ep." + op}
        if op == "current_observation":
            entry.update(name="ep.observe", implicit=True)
        if op == "show":
            entry.update(name="show", caption=args[2] if len(args) == 4 and isinstance(args[2], str) else "")
        elif len(stringify(args)) < 8000:
            entry["arguments"] = args
        self.call.setdefault("events", []).append(entry)
        started = time.monotonic()
        try:
            value = self._handle(op, args)
        except InvalidCall as exc:
            entry["error"] = str(exc)
            if self.sensing and self.sensing.frames is not None:
                entry["capture"] = self.sensing.seq
                if op in ("pick", "object_at_pixel", "segment") and args and isinstance(args[0], str):
                    # Diagnostics stay in the experiment log, outside the policy's reply.
                    meta = self.sensing.stats["captures"][-1]["cameras"].get(args[0], {})
                    if "valid_depth_fraction" in meta:
                        entry["depth"] = {k: meta[k] for k in ("source", "valid_depth_fraction")}
            self._publish()
            raise
        except (RuntimeError, OSError, ValueError) as exc:
            # A device fault ends the trial. Preserve the event for review
            # without turning it into a recoverable reply to generated code.
            entry["error"] = str(exc)
            self.call.update(failed=True, interrupted=str(exc), summary=entry["name"])
            raise
        finally:
            entry["elapsed_s"] = round(time.monotonic() - started, 6)
        if op in (
            "preview",
            "execute",
            "budget",
            "status",
            "ik",
            "fk",
            "check",
            "gripper",
            "home",
            "hold",
            "point",
            "show",
            "view_image",
            "observe",
            "current_observation",
            "camera",
            "cameras",
            "pick",
            "objects",
            "object_at",
            "object_at_pixel",
            "segment",
            "define_object",
            "forget_object",
            "reperceive",
        ):
            entry["result"] = value
        elif op == "cloud":
            entry["result"] = {"per_cam": value["per_cam"]}
        elif op == "depth":
            entry["result"] = {"shape": value["shape"], "unit": "m"}
        elif op == "object_points":
            entry["result"] = {"points": value[0]["shape"][0]}
        if self.sensing and self.sensing.frames is not None:
            entry["capture"] = self.sensing.seq
        # Agent.reply publishes the full cell (including all individual pixel results).
        # Copying the growing event history on every pixel makes a grid scan quadratic.
        self._publish()
        return value

    def _publish(self):
        # Keep every event, coalescing only the intermediate browser snapshots.
        now = time.monotonic()
        if now - self.last_publish >= .1:
            self.last_publish = now
            self.s.publish(self.turn, phase="tools")

    def _handle(self, op, args):
        world = self.world
        if op == "observe" and not args:
            return self.sensing.observe() if self.sensing else world.observe()
        if self.sensing and op in self.sensing.operations:
            return self.sensing.request(op, args)
        if op == "rgb" and len(args) == 1 and isinstance(args[0], str) and args[0] in world.views:
            data = world.images(args)[args[0]]
            return base64.b64encode(data).decode()
        if op == "show" and len(args) == 4:
            return self.show(*args)
        if op == "view_image" and len(args) == 1:
            return self.view(args[0])
        if op in ("execute", "preview") and len(args) == 1:
            if op == "execute" and self.sensing:
                self.sensing.invalidate()
            result = world.act(args[0], op == "execute", self.turn, self.remaining)
            if op == "execute":
                self.remaining -= len(args[0])
            return result
        raise InvalidCall(f"Unsupported or disabled operation {op[:60]}.")
