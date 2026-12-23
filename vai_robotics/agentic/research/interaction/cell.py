"""Isolated policy-side SDK. Invoked only by kernel.Kernel inside a read-only namespace."""

import ast
import base64
import contextlib
import ctypes
import errno
import io
import json
import math
import os
from pathlib import Path
import resource
import sys
import traceback

import numpy as np
from PIL import Image, ImageDraw

AMP = os.path.isfile("/sdk/connection.py")


def lock_down():
    # Require the private filesystem created by the broker. Never run policy code on the host.
    if (__file__ != "/cell.py" or os.getcwd() != "/work" or not os.statvfs("/").f_flag & os.ST_RDONLY
            or (not AMP and not os.statvfs("/work").f_flag & os.ST_RDONLY)):
        raise RuntimeError("missing isolation")
    for flag, limit in (
        (resource.RLIMIT_AS, 1024**3),
        (resource.RLIMIT_CPU, 600),
        (resource.RLIMIT_NOFILE, 32),
        (resource.RLIMIT_FSIZE, 64 << 20 if AMP else 0),
        (resource.RLIMIT_CORE, 0),
    ):
        resource.setrlimit(flag, (limit, limit))
    sec = ctypes.CDLL("libseccomp.so.2")
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = sec.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("seccomp unavailable")
    for name in [
        "execve",
        "execveat",
        "fork",
        "vfork",
        "clone",
        "clone3",
        "socket",
        "socketpair",
        "connect",
        "bind",
        "ptrace",
        "process_vm_readv",
        "process_vm_writev",
        "mount",
        "umount2",
        "unshare",
        "setns",
        "keyctl",
        "add_key",
        "request_key",
        "bpf",
        "perf_event_open",
        "userfaultfd",
        "io_uring_setup",
        "memfd_create",
        "open_by_handle_at",
    ]:
        syscall = sec.seccomp_syscall_resolve_name(name.encode())
        if syscall >= 0 and sec.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, syscall, 0):
            raise RuntimeError("seccomp rejected a rule")
    if sec.seccomp_load(ctx):
        raise RuntimeError("seccomp failed")
    sec.seccomp_release(ctx)


def emit(**kw):
    stream.write(json.dumps(kw, allow_nan=False, default=python_value) + "\n")
    stream.flush()


def python_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def rpc(op, *args):
    emit(op=op, args=args)
    reply = json.loads(source.readline())
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply["value"]


def unpack(data, dtype):
    return np.frombuffer(base64.b64decode(data["array"]), dtype).reshape(data["shape"]).copy()


def pixels(data):
    return np.array(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"))


class Fields(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


class Camera(Fields):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name
        self.K = np.asarray(data["K"], float)
        self.T_world_cam = np.asarray(data["T_world_cam"], float)
        self.position = self.T_world_cam[:3, 3].copy()

    def project(self, points):
        t = self.T_world_cam
        camera = (np.asarray(points, float).reshape(-1, 3) - t[:3, 3]) @ t[:3, :3]
        uvz = camera @ self.K.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return uvz[:, :2] / uvz[:, 2:], uvz[:, 2]

    def unproject(self, u, v, depth):
        t = self.T_world_cam
        u, v, z = np.broadcast_arrays(u, v, depth)
        rays = np.stack((u, v, np.ones_like(z)), axis=-1) @ np.linalg.inv(self.K).T
        return (rays * z[..., None]) @ t[:3, :3].T + t[:3, 3]


class Obj(Fields):
    def __init__(self, data):
        super().__init__(data)
        self.aabb = np.asarray(data["aabb"], float)
        self.size = self.aabb[1] - self.aabb[0]
        self.centroid = np.asarray(data["centroid"], float)
        self.obb = Fields(data["obb"]) if data.get("obb") else None


def object_id(value):
    return value["id"] if isinstance(value, dict) else value


class Objects(list):
    def __init__(self, data):
        super().__init__(Obj(obj) for obj in data["objects"])
        self.notes = data["perception_notes"]
        self.seq = data["perception_seq"]

    def __getitem__(self, key):
        if isinstance(key, str):
            for obj in self:
                if obj.id == key:
                    return obj
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def ids(self):
        return [obj.id for obj in self]


class Cloud(tuple):
    def __new__(cls, data):
        counts = data["per_cam"]
        index = np.repeat(np.arange(len(counts), dtype=np.uint8), list(counts.values()))
        cloud = super().__new__(cls, (unpack(data["xyz"], "<f4"), unpack(data["rgb"], "u1"), index))
        cloud.xyz, cloud.rgb, cloud.cam_index = cloud
        cloud.cams = list(counts)
        cloud.seq = data["seq"]
        return cloud


class Episode:
    def observe(self):
        return rpc("observe")

    def rgb(self, camera):
        image = pixels(rpc("rgb", camera))
        self.sources[id(image)] = camera
        return image

    def camera(self, camera):
        return Camera(camera, rpc("camera", camera))

    def cameras(self):
        return {name: Camera(name, spec) for name, spec in rpc("cameras").items()}

    def depth(self, camera):
        return unpack(rpc("depth", camera), "<f4")

    def point(self, camera, u, v):
        return rpc("point", camera, u, v)

    def pick(self, cam, u, v, search_px=16):
        return rpc("pick", cam, u, v, search_px)

    def cloud(self, cams=None, stride=1, max_depth=None, crop=True):
        return Cloud(rpc("cloud", cams, stride, max_depth, crop))

    def objects(self):
        return Objects(rpc("objects"))

    def segment(self, cam, u, v, radius_mm=11, color_tol=None):
        return Obj(rpc("segment", cam, u, v, radius_mm, color_tol))

    def object_at(self, point, max_dist=0.03):
        return rpc("object_at", point, max_dist)

    def object_at_pixel(self, cam, u, v, max_dist=0.03):
        return rpc("object_at_pixel", cam, u, v, max_dist)

    def object_points(self, obj):
        xyz, rgb = rpc("object_points", object_id(obj))
        return unpack(xyz, "<f4"), unpack(rgb, "u1")

    def define_object(self, aabb=None, obb=None, points=None, label=None, kind=None, replace=()):
        if isinstance(replace, (str, dict)):
            replace = [replace]
        return Obj(rpc("define_object", aabb, obb, points, label, kind, [object_id(i) for i in replace]))

    def forget_object(self, obj):
        return rpc("forget_object", object_id(obj))

    def reperceive(self):
        return Objects(rpc("reperceive"))

    def render(self, view="iso", size=(960, 540)):
        return pixels(rpc("render", view, size))

    def annotate(self, cam, points=None, labels=None):
        model = self.camera(cam)
        image = Image.fromarray(self.rgb(cam))
        if points is not None:
            draw = ImageDraw.Draw(image)
            uv, z = model.project(points)
            for i, (u, v) in enumerate(uv):
                if z[i] > 0 and 0 <= u < image.width and 0 <= v < image.height:
                    draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill=(255, 60, 200), outline="white")
                    draw.text(
                        (u + 5, v - 8),
                        str(i if labels is None else labels[i]),
                        fill="white",
                        stroke_width=1,
                        stroke_fill="black",
                    )
        return image

    def preview(self, actions):
        return rpc("preview", actions)

    def execute(self, actions):
        return rpc("execute", actions)

    def __init__(self):
        self.sources = {}


def show(x, caption=None):
    if isinstance(x, (str, Path)):
        if not AMP:
            return rpc("view_image", str(x))
        file = Path(x).resolve()
        if not file.is_relative_to("/work") or not file.is_file():
            raise ValueError("Use an image in the episode workspace.")
        with Image.open(file) as source_image:
            img = source_image.convert("RGB")
    elif isinstance(x, Image.Image):
        img = x
    else:
        a = np.asarray(x)
        if a.ndim == 2 and a.dtype != np.uint8:
            a = np.nan_to_num(a).astype(float)
            a = np.clip((a - a.min()) / max(1e-9, np.ptp(a)) * 255, 0, 255).astype(np.uint8)
        img = Image.fromarray(a)
    original = img = img.convert("RGB")
    if max(img.size) > 1280:
        img = img.copy()
    img.thumbnail((1280, 1280))
    path = rpc(
        "show",
        list(img.size),
        base64.b64encode(img.tobytes()).decode(),
        str(caption or "")[:256],
        ep.sources.get(id(x)),
    )
    if AMP:
        output = Path(path).resolve()
        if not output.is_relative_to("/work/images"):
            raise ValueError("Invalid image path.")
        original.save(output)
    print(path)
    return None if AMP else path


def table_call(name, *args, **kwargs):
    value = rpc("table", name, list(args), kwargs)
    if name in (
        "get_obj_pos",
        "get_corner_positions",
        "get_side_positions",
        "get_robot_pos",
        "denormalize_xy",
    ):
        return np.asarray(value)
    return value


def subprogram(name, query, context="", **kwargs):
    code = rpc("subprogram", name, query, context)
    if can_define:
        prepare(code)
    local = dict(kwargs)
    exec(compile(code, "<" + name + ">", "exec"), space, local)  # noqa: S102 - isolated child only
    return local["new_shape_pts" if name == "transform_shape_pts" else "ret_val"]


def table_functions():
    from functools import partial

    api = {
        n: partial(table_call, n)
        for n in (
            "get_obj_names",
            "get_obj_pos",
            "get_color",
            "get_bbox",
            "get_corner_positions",
            "get_side_positions",
            "is_obj_visible",
            "get_robot_pos",
            "put_first_on_second",
            "denormalize_xy",
            "get_corner_name",
            "get_side_name",
            "say",
        )
    }
    api.update(
        {
            n: partial(subprogram, n)
            for n in ("parse_obj_name", "parse_position", "parse_question", "transform_shape_pts")
        }
    )
    if os.path.isdir("/geometry"):
        sys.path.insert(0, "/geometry")
    try:
        import shapely.affinity
        import shapely.geometry
    except ImportError:
        pass
    else:
        for module in (shapely.geometry, shapely.affinity):
            api.update({n: getattr(module, n) for n in module.__all__})
    return api


def prepare(code, depth=0):
    tree = ast.parse(code)
    if depth >= helper_depth:
        return
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    defined.update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    defined.update(n.arg for n in ast.walk(tree) if isinstance(n, ast.arg))
    defined.update(n.asname or n.name for n in ast.walk(tree) if isinstance(n, ast.alias))
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Name):
            continue
        name = n.func.id
        if name in space or name in defined or name.startswith("_") or hasattr(__import__("builtins"), name):
            continue
        helper = rpc("define", name, ast.get_source_segment(code, n) or name)
        if not helper:
            continue
        child = ast.parse(helper)
        if not any(isinstance(f, ast.FunctionDef) and f.name == name for f in child.body) or any(
            not isinstance(f, ast.FunctionDef) for f in child.body
        ):
            raise ValueError("A generated helper must define functions.")
        exec(compile(child, "<helper>", "exec"), space)  # noqa: S102 - isolated child only
        prepare(helper, depth + 1)


class Log(io.StringIO):
    def write(self, s):
        return super().write(s[: max(0, 20000 - self.tell())])


def main():
    global stream, source, space, ep, can_define, helper_depth
    lock_down()
    source, stream = sys.stdin, sys.stdout
    ep = Episode()
    space = {"__name__": "__policy__", "np": np, "Image": Image, "math": math, "ep": ep, "show": show}
    if AMP:
        sys.path.insert(0, "/sdk")
        import amp_child
        import connection

        Path("images").mkdir()
        Path("episode.json").write_text("{}")
        ep = connection.connect(rpc, unpack, pixels)
        space.update(ep=ep, rh=connection.rh)
        repl = amp_child.Repl(None, Path("/work"))
        repl.ns = space
    emit(op="ready")
    for number, line in enumerate(source, 1):
        cell = json.loads(line)
        if AMP:
            stdout, stderr, error = Log(), Log(), None
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    repl.exec_cell(cell["code"], number)
                except BaseException as exc:
                    # Skip this transport frame. Apple's own formatter removes
                    # its wrapper and retains the exact line in the model cell.
                    error = amp_child.format_exc(exc.with_traceback(exc.__traceback__.tb_next))
            emit(op="done", text=stdout.getvalue(), stderr=stderr.getvalue(),
                 error=amp_child.clip(error), failed=bool(error))
            continue
        can_define, helper_depth = cell["helpers"], cell["helper_depth"]
        failed = False
        output = Log()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                code = cell["code"]
                if cell["tabletop"] and "get_obj_names" not in space:
                    space.update(table_functions())
                if can_define:
                    prepare(code)
                exec(compile(code, "<policy>", "exec"), space)  # noqa: S102 - isolated child only
            except BaseException:  # noqa: BLE001 - a cell may raise SystemExit. Report it over RPC.
                failed = True
                traceback.print_exc(limit=6)
        emit(op="done", text=output.getvalue(), failed=failed)


if __name__ == "__main__":
    main()
