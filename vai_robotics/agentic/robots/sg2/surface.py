"""Fixed horizontal work surface for one real SG2. All settings use sg2_control mm."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .inspection import PoseGeometry

# Distal finger links only. The knuckles, housing and both arms keep the normal margin.
FINGERTIPS = frozenset(f"gripper_{side}_{tip}" for side in "lr" for tip in ("l2", "r2"))


@dataclass(frozen=True)
class TableHeight:
    top_mm: float
    clearance_mm: float
    base_z_mm: float
    fingertip_clearance_mm: float | None = None

    def __post_init__(self):
        if any(
            type(v) not in (int, float) or not math.isfinite(v)
            for v in (self.top_mm, self.clearance_mm, self.base_z_mm)
        ):
            raise ValueError("SG2 작업대 설정에 유한한 mm 값이 필요합니다.")
        if (
            self.top_mm <= self.base_z_mm
            or self.clearance_mm <= 0
            or not math.isfinite(self.limit_mm)
        ):
            raise ValueError("SG2 작업대 높이와 추가 여유를 확인하세요.")
        tip = self.fingertip_clearance_mm
        if tip is not None and (
            type(tip) not in (int, float) or tip < 0 or not math.isfinite(self.top_mm + tip)
        ):
            raise ValueError("SG2 손끝 추가 여유는 0 이상의 유한한 mm 값이어야 합니다.")

    @property
    def limit_mm(self):
        return self.top_mm + self.clearance_mm

    @property
    def fingertip_limit_mm(self):
        if self.fingertip_clearance_mm is None:
            return self.limit_mm
        return self.top_mm + self.fingertip_clearance_mm

    def describe(self):
        result = {
            "frame": "sg2_control",
            "top_mm": self.top_mm,
            "clearance_mm": self.clearance_mm,
            "limit_mm": self.limit_mm,
            "base_z_mm": self.base_z_mm,
        }
        if self.fingertip_clearance_mm is not None:
            result.update(
                fingertip_clearance_mm=self.fingertip_clearance_mm,
                fingertip_limit_mm=self.fingertip_limit_mm,
            )
        return result

    @classmethod
    def read(cls, path: Path, ip: str):
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
            if config["robot_ip"] != ip or config["frame"] != "sg2_control":
                raise ValueError("로봇 주소 또는 좌표계가 다릅니다.")
            return cls(
                config["top_mm"],
                config["clearance_mm"],
                config["base_z_mm"],
                config.get("fingertip_clearance_mm"),
            )
        except (KeyError, OSError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"SG2 작업대 설정을 확인하세요 · {path} · {exc}") from exc


class SurfaceCheck:
    """Check all links in Z without inferring an edge or a slope from contact points."""

    def __init__(self, model, table: TableHeight):
        self.table = table
        self.fk = PoseGeometry(model)
        base = model.body("base_link")
        if not (
            np.allclose(base.quat, [1, 0, 0, 0], atol=1e-10, rtol=0)
            and math.isclose(base.pos[2] * 1000, table.base_z_mm, abs_tol=1e-9)
        ):
            raise ValueError("SG2 작업대 기준 좌표가 현재 로봇 모형과 다릅니다.")

        self.parts = {}
        self.meshes = {}
        for i, body in enumerate(model.geom_bodyid):
            name = model.body(body).name
            if not name.startswith(("arm_l_link", "arm_r_link", "gripper_l_", "gripper_r_")):
                continue
            if not (model.geom_contype[i] or model.geom_conaffinity[i]):
                continue
            self.parts[i] = name
            if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[i]
                start = model.mesh_vertadr[mesh]
                vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
                if not len(vertices) or not np.isfinite(vertices).all():
                    raise ValueError(f"SG2 충돌 형상을 확인할 수 없습니다 · {name}")
                self.meshes[i] = vertices.astype(float)
            elif model.geom_type[i] != mujoco.mjtGeom.mjGEOM_BOX:
                raise ValueError(f"지원하지 않는 SG2 충돌 형상 · {name}")
        expected = {f"arm_{side}_link{j}" for side in "lr" for j in range(1, 8)}
        expected.update(
            f"gripper_{side}_{finger}" for side in "lr" for finger in ("l1", "l2", "r1", "r2")
        )
        if not expected.issubset(self.parts.values()):
            raise ValueError("SG2 양팔과 손가락의 충돌 형상이 필요합니다.")
        self.indices = np.array(list(self.parts))
        self.bounds = model.geom_aabb[self.indices]
        # Preview, Bringup and policy execution check the same hand geometry.
        self.limits = np.array(
            [
                table.fingertip_limit_mm if part in FINGERTIPS else table.limit_mm
                for part in self.parts.values()
            ],
            dtype=float,
        )
        self.limits.setflags(write=False)

    def check(self, q, source):
        self.fk.forward(q)
        data = self.fk.data
        # Local bounding boxes only discard shapes wholly above the limit.
        # For a rotated mesh the lowest vertex gives exact clearance to a horizontal plane.
        axes = data.geom_xmat[self.indices, 6:9]
        z = data.geom_xpos[self.indices, 2]
        bottom = z + (axes * self.bounds[:, :3] - np.abs(axes) * self.bounds[:, 3:]).sum(axis=1)
        if not np.isfinite(bottom).all():
            raise ValueError("SG2 형상 높이를 확인할 수 없습니다.")
        for n in np.flatnonzero(bottom * 1000 <= self.limits):
            i = self.indices[n]
            if i in self.meshes:
                bottom[n] = z[n] + np.min(self.meshes[i] @ axes[n])
        # The lowest point and the part closest to its own boundary may differ.
        n = np.argmin(bottom * 1000 - self.limits)
        limit = self.limits[n]
        low_mm = bottom[n] * 1000
        if not math.isfinite(low_mm) or low_mm <= limit:
            part = self.parts[self.indices[n]]
            raise ValueError(
                f"작업대 이격 부족 · {source} · {part} 하단 Z {low_mm:.2f} mm · "
                f"필요 높이 Z > {limit:.2f} mm "
                f"(상판 {self.table.top_mm:g} + 여유 {limit - self.table.top_mm:g} mm)"
            )
