"""In-kernel transport for Apple's SDK. No simulator, device or network access here."""

from __future__ import annotations

import weakref

import numpy as np
import robolab_harness as rh
from PIL import Image


def obj(value):
    data = dict(value)
    for key in ("centroid", "aabb", "verts", "faces"):
        if data.get(key) is not None:
            data[key] = np.asarray(data[key])
    return rh.Obj(**data)


def identifier(item):
    return item.id if isinstance(item, rh.Obj) else item


def connect(rpc, unpack, pixels):
    """Keep the SDK's robot binding, Pose7 helpers, EE handles and motion client."""

    def request(op, *args):
        try:
            return rpc(op, *args)
        except ValueError as exc:
            error = rh.EpisodeOver if str(exc) == "Episode over." else rh.HarnessError
            if str(exc) == "This condition has no object perception tools.":
                raise error(str(exc), 403, op) from None
            raise error(str(exc)) from None

    class Episode(rh.Episode):
        def __init__(self):
            super().__init__(base_url="isolated://episode")
            self.sources = {}
            self._target = None
            self._use_current_capture = False

        def _request(self, method, path, body=None, **kw):
            # This is an RPC operation name, never an arbitrary URL or a socket.
            if path == "api/agent/observation":
                return request("current_observation" if self._use_current_capture else "observe")
            if path == "api/agent/wait":
                return {"observation": request("observe")}
            if path == "_episode":
                return request("status")
            if path == "_episode/finish":
                return request("finish")
            if path in ("api/plan/preview", "api/plan/execute", "api/gripper", "api/home",
                        "api/hold", "api/stop", "api/agent/fk", "api/agent/ik", "api/agent/ik_batch",
                        "api/agent/check", "api/agent/check_batch", "api/agent/robot"):
                return request(path.rsplit("/", 1)[-1], body)
            raise rh.HarnessError(f"Unsupported operation {path}")

        def _last_obs(self):
            # A policy may have asked for RGB or objects before its first
            # observe(). Bind the SDK to that frame without replacing it.
            if self._obs is not None:
                return self._obs
            self._use_current_capture = True
            try:
                return self.observe()
            finally:
                self._use_current_capture = False

        def observe(self):
            obs = super().observe()
            if "table_z_m" in obs:
                box = obs["embodiment"]["workspace"]["box"]
                self._target = ((box[0]+box[1])/2, (box[2]+box[3])/2, obs["table_z_m"]+.05)
            return obs

        def budget(self):
            return request("budget")

        def rgb(self, cam):
            img = pixels(request("rgb", cam))
            key = id(img)
            self.sources[key] = cam
            weakref.finalize(img, self.sources.pop, key, None)
            return img

        def camera(self, name, depth=False, obs=None):
            data = obs["cameras"][name] if obs is not None else request("camera", name)
            if "K" not in data or (depth and "K_depth" not in data):
                raise rh.HarnessError("Camera calibration unavailable in this condition.")
            c = rh.Camera.from_obs(name, {"cameras": {name: data}}, depth)
            c.fx, c.fy, c.cx, c.cy = c.K[0,0], c.K[1,1], c.K[0,2], c.K[1,2]
            c.frame = data.get("frame")
            return c

        def cameras(self, obs=None, depth=False):
            cameras = obs["cameras"] if obs is not None else request("cameras")
            return {k: self.camera(k, depth, {"cameras": cameras}) for k, c in cameras.items()
                    if "K" in c and (not depth or "K_depth" in c)}

        def depth(self, cam):
            return unpack(request("depth", cam), "<f4")

        def point(self, camera, u, v):
            return request("point", camera, u, v)

        def pick(self, cam, u, v, search_px=16):
            return request("pick", cam, u, v, search_px)

        def cloud(self, cams=None, stride=1, max_depth=None, crop=True):
            data = request("cloud", cams, stride, max_depth, crop)
            counts = data["per_cam"]
            index = np.repeat(np.arange(len(counts), dtype=np.uint8), list(counts.values()))
            return rh.Cloud(unpack(data["xyz"], "<f4"), unpack(data["rgb"], "u1"), index,
                            list(counts), data["seq"])

        def objects(self, obs=None):
            data = obs if obs is not None and "perception_notes" in obs else request("objects")
            return rh.Objects([obj(item) for item in data["objects"]], data["perception_notes"],
                              data["perception_seq"])

        def segment(self, cam, u, v, radius_mm=11, color_tol=None):
            return obj(request("segment", cam, u, v, radius_mm, color_tol))

        def object_at(self, point, max_dist=0.03):
            return request("object_at", point, max_dist)

        def object_at_pixel(self, cam, u, v, max_dist=0.03):
            return request("object_at_pixel", cam, u, v, max_dist)

        def object_points(self, item):
            xyz, rgb = request("object_points", identifier(item))
            return unpack(xyz, "<f4"), unpack(rgb, "u1")

        def define_object(self, aabb=None, obb=None, points=None, label=None, kind=None, replace=()):
            if isinstance(replace, (str, rh.Obj)):
                replace = [replace]
            if isinstance(obb, rh.OBB):
                obb = obb.to_json()
            return obj(request("define_object", aabb, obb, points, label, kind, list(map(identifier, replace))))

        def forget_object(self, item):
            return request("forget_object", identifier(item))

        def reperceive(self):
            data = request("reperceive")
            # Keep _check_ee() and scene() on this capture. Clearing the cache
            # made a preview implicitly take a new observation and replace IDs.
            if self._obs is not None:
                self._obs = {**self._obs, **data}
            return self.objects(data)

        def annotate(self, cam, points=None, labels=None, objects=False, **kw):
            model = self.camera(cam)
            selected = None
            if objects:
                all_objs = self.objects()
                selected = all_objs if objects is True else [all_objs[identifier(o)] for o in objects]
            try:
                depth = self.depth(cam)
            except rh.HarnessError:
                depth = None
            return rh.annotate_image(self.rgb(cam), model, points=points, labels=labels, objects=selected,
                                     depth=depth, depth_cam=model if depth is not None else None, **kw)

        def scene(self, cloud_stride=1, cams=None, with_cloud=True, remove_robot=True):
            obs = self._last_obs()
            if "perception_notes" not in obs:
                raise rh.HarnessError("This condition has no object perception tools.", 403, "scene")
            sd = rh.SceneData(cameras=self.cameras(obs), depth_cameras=self.cameras(obs, depth=True))
            if with_cloud:
                cloud = self.cloud(cams=cams, stride=cloud_stride)
                sd.cloud_xyz, sd.cloud_rgb, sd.cloud_cam, sd.cloud_cams = (*cloud, cloud.cams)
            sd.objects = self.objects(obs)
            robot = obs.get("robot", {})
            sd.tcp_pose = robot.get("tcp_pose")
            sd.gripper = robot.get("gripper_measured")
            if robot:
                sd.end_effectors = {k: {"tcp_pose": v["tcp_pose"], "gripper": v["gripper_measured"]}
                                    for k,v in robot["end_effectors"].items()}
                sd.spheres = np.asarray(self.robot()["spheres"], float).reshape(-1, 4)
                if remove_robot and with_cloud and len(sd.spheres):
                    mask = rh.render.outside_spheres(sd.cloud_xyz, sd.spheres, inflate=.012)
                    sd.cloud_xyz, sd.cloud_rgb, sd.cloud_cam = (a[mask] for a in cloud)
            return sd

        def render(self, view="iso", *args, **kw):
            if isinstance(view, str) and not args and kw.keys() <= {"size"} and view in rh.geometry.STANDARD_VIEWS:
                obs = self._last_obs()
                if "table_z_m" in obs:
                    return Image.fromarray(pixels(request("render", view, kw.get("size", (960, 540)))))
            if isinstance(view, str) and self._target and view in rh.geometry.STANDARD_VIEWS:
                view = rh.View.standard(view, target=self._target)
            return super().render(view, *args, **kw)

        def views(self, names=("iso", "top", "front", "side"), target=None, **kw):
            if target is None and self._target is None:
                self._last_obs()
            return super().views(names, self._target if target is None else target, **kw)

        def _plan(self, waypoints, interp="minjerk", speed_scale=None, fill=True):
            # The SG2 host resolves unspecified openings using the very same
            # measured pose it validates. Reading gripper state needs no RGB-D
            # refresh or rounding of a partially closed hand to 0 or 1.
            plan = super()._plan(waypoints, interp, speed_scale, fill=False)
            for w in plan["waypoints"]:
                if w.get("gripper") is None:
                    w.pop("gripper", None)
            return plan

        def _plan_both(self, ee_waypoints, interp="minjerk", speed_scale=None):
            plans = {}
            for ee, waypoints in ee_waypoints.items():
                self._check_ee(ee)
                plans[ee] = self._plan(waypoints)["waypoints"]
            plan = {"ee_waypoints": plans, "interp": interp}
            if speed_scale is not None:
                plan["speed_scale"] = float(speed_scale)
            return plan

        def preview(self, waypoints, *args, **kwargs):
            if native_controls(waypoints):
                return request("preview", waypoints)
            return super().preview(waypoints, *args, **kwargs)

        def execute(self, plan, *args, **kwargs):
            self._obs = None
            if native_controls(plan):
                return request("execute", plan)
            return super().execute(plan, *args, **kwargs)

        def _after_execute(self, result, wait, timeout_s):
            self._obs = None
            return super()._after_execute(result, wait, timeout_s)

    def native_controls(items):
        # Task-specific adapters may expose a restricted device primitive in
        # the robot description. The host independently validates every item.
        return isinstance(items, list) and bool(items) and isinstance(items[0], dict) and (
            "pick" in items[0] or "kind" in items[0]
        )

    return Episode()
