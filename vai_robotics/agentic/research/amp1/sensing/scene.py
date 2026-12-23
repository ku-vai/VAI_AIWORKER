"""Bind our cameras to the pinned AMP1 perception library. Geometry here never grants motion."""

from __future__ import annotations

import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from ... import checkouts
from ...interaction.kernel import InvalidCall
from .frame import WORKSPACES, fuse, pack


@lru_cache(maxsize=1)
def library():
    # Use the same perception code as the RoboLab runner without loading its simulator or controller.
    src = checkouts.checkout("ml-amp") / "src"
    sys.path.insert(0, str(src))
    try:
        from amp import perception

        if not Path(perception.__file__).resolve().is_relative_to(src.resolve()):
            raise RuntimeError("다른 amp 패키지가 이미 로드되었습니다. ml-amp 설치 경로를 확인하세요.")
        from amp.link.pointcloud import CameraModel
        from amp.perception import params, tools

        return perception, CameraModel, params, tools
    except ImportError as exc:
        raise RuntimeError(f"AMP1 인식 도구를 불러올 수 없습니다. {checkouts.SETUP} · {exc}") from exc
    finally:
        sys.path.remove(str(src))


def number(value, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise InvalidCall(f"Expected a number in [{low}, {high}].")
    return float(value)


class Scene:
    def __init__(self, scene):
        self.api, self.camera_model, params, self.tools = library()
        self.scene = scene
        self.bounds = WORKSPACES[scene]
        self.default_params = params.PerceptionParams()
        self.state = self.api.PerceptionState(params=self.default_params)
        self.settings = {}
        self.scan = None
        self.sequence = 0

    def update(self, frames, remove_robot=None):
        stride = 2 if self.scene == "arm" else 1
        xyz, colors, _ = fuse(frames, self.bounds, stride=stride)
        self.settings = {"bounds_m": self.bounds, "stride": stride, "arm_mask": remove_robot is not None}
        self.state.params = self.default_params
        if self.scene == "arm" and any(f.stereo_estimate for f in frames.values()):
            # The ZED-M pair has ~22 mm axial uncertainty at 1 m for a half-pixel disparity error.
            # Filter the scene input only. ep.depth and ep.cloud retain the measured pixels.
            from scipy.spatial import cKDTree

            overrides = {"table_margin": 0.022, "voxel": 0.007, "cluster_tol": 0.020, "min_voxels": 24}
            self.state.params = replace(self.default_params, **overrides)
            keep = cKDTree(xyz).query_ball_point(xyz, 0.015, return_length=True) >= 8
            xyz, colors = xyz[keep], colors[keep]
            self.settings.update(stereo=overrides, neighbors=8, radius_m=0.015)
        if remove_robot:
            keep = remove_robot(xyz)
            xyz, colors = xyz[keep], colors[keep]
        cams = tuple(
            self.camera_model(n, f.rgb.shape[1], f.rgb.shape[0], f.K, f.T) for n, f in frames.items()
        )
        self.scan = self.api.Scan(xyz, colors, cams)
        if self.scene == "arm":
            # Estimate the support from measured points. Do not assume a table at the base origin.
            from amp.perception.params import TableRegion

            plane = self.api.estimate_table_z(
                xyz,
                region=TableRegion(x=(0.15, 0.92), y_abs=0.58, z_window=(0.40, 1.24), z_clamp=(0.40, 1.24)),
            )
            if plane is None:
                raise RuntimeError(
                    "AMP1이 작업면을 추정할 수 없습니다. 헤드의 깊이와 작업대 시야를 확인하세요."
                )
            table_z = plane[0]
        else:
            table_z = 0.0
        self.table_z = table_z
        self.reperceive()
        self.sequence += 1

    def reperceive(self):
        """Refresh perception without changing the camera frame or its sequence."""
        self.api.perceive_pass(self.state, self.scan, table_z=self.table_z)

    def resolve(self, oid):
        if not isinstance(oid, str) or not oid or len(oid) > 96:
            raise InvalidCall("Expected an object id.")
        return self.state.resolve(oid)[0]

    def summary(self):
        p = self.state.perception
        return {
            "objects": [self.api.object_json(o) for o in p.objects.values()],
            "perception_notes": list(p.notes),
            "perception_seq": self.sequence,
            "table_z_m": p.table_z,
        }

    def locate(self, point, distance):
        xyz = np.asarray(point, np.float64)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise InvalidCall("Expected a finite [x,y,z] in metres.")
        scene = self.state.perception
        oid = self.api.object_at(scene, xyz, number(distance, 0, 1))
        d = None
        if oid and len(scene.objects[oid].points):
            d = float(np.min(np.linalg.norm(scene.objects[oid].points - xyz, axis=1)))
        return {"id": oid, "point": xyz.tolist(), "distance_m": d}

    def edit(self, args):
        aabb, obb, points, label, kind, replace = args
        if sum(v is not None for v in (aabb, obb, points)) != 1 or not isinstance(replace, list):
            raise InvalidCall("Provide exactly one of aabb, obb or points, and a list of ids to replace.")
        if not (kind is None or kind in ("object", "fixture")):
            raise InvalidCall("Use kind='object' or 'fixture'.")
        box = None
        if aabb is not None:
            box = self.tools.box_from_aabb(aabb)
        if obb is not None:
            box = self.tools.box_from_obb(obb)
        if box is not None:
            number(max(box["size"]), 0, 5)
            number(box["yaw_deg"], -36000, 36000)
        if points is not None and (
            not isinstance(points, list)
            or len(points) > 100000
            or np.max(np.abs(np.asarray(points, dtype=float)), initial=0) > 5
        ):
            raise InvalidCall("Check the number and scale of object points (metres).")
        if len(replace) > 128:
            raise InvalidCall("Too many ids to replace.")
        item = self.api.define_object(
            self.state,
            self.scan,
            box=box,
            points=points,
            label=label,
            kind=kind,
            replace=[self.resolve(i) for i in replace],
        )
        return self.api.object_json(item)

    def request(self, op, args):
        try:
            if op in ("objects", "reperceive") and not args:
                return self.summary()
            if op == "object_at" and len(args) == 2:
                return self.locate(*args)
            if op == "object_points" and len(args) == 1:
                a = self.api.points_of(self.state, self.resolve(args[0]))
                return [pack(a[:, :3], "<f4"), pack(np.clip(np.rint(a[:, 3:] * 255), 0, 255), "u1")]
            if op == "segment" and len(args) == 3:
                xyz, radius, tol = args
                item = self.api.segment(
                    self.state,
                    self.scan,
                    xyz,
                    radius=number(radius, 2, 50) / 1000,
                    color_tol=number(tol, 1e-8, 10) if tol is not None else None,
                )
                return self.api.object_json(item)
            if op == "define_object" and len(args) == 6:
                return self.edit(args)
            if op == "forget_object" and len(args) == 1:
                oid = self.resolve(args[0])
                self.api.forget_object(self.state, oid)
                return {"forgotten": oid}
            raise InvalidCall("Invalid perception request.")
        except (
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            OverflowError,
            self.api.PerceptionConflict,
        ) as exc:
            raise InvalidCall(str(exc)[:600]) from exc
