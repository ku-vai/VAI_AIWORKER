"""Read-only SG2 pose measurements. No command publisher or controller lease."""

from __future__ import annotations

import time

import mujoco
import numpy as np

from .manual import (
    MANUAL_TOLERANCE,
    bringup_target,
    is_folded,
    shutdown_checkpoints,
    unfold_checkpoints,
)
from .robot import GRIPS, JOINT_NAMES

# isort: split
from package import safety_box
from package.fixed_quest_transport import SG2RobotStateReceiver
from utils import (
    SG2_WRIST_BODY_NAMES,
    SG2_WRIST_P_LOCAL,
    get_sg2_gripper_joint_names,
    get_sg2_gripper_qpos_from_driver_qpos,
)


def read_feedback(ip, timeout=1.0):
    """Use strict SG2 source timestamps, not the last pose the browser displayed."""
    deadline = time.monotonic() + timeout
    with SG2RobotStateReceiver(ip) as source:
        while True:
            result = source.latest()
            if result["ready"]:
                return result
            if time.monotonic() >= deadline:
                raise ValueError(f"실측 관절값을 확인하지 못했습니다. {result['reason']}")
            time.sleep(0.01)


class PoseGeometry:
    """Separate MuJoCo scratch space for observation, never the controller's mutable MjData."""

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.joints = [model.joint(n).id for n in JOINT_NAMES]
        self.mimics = {h: [model.joint(n).id for n in get_sg2_gripper_joint_names(h)] for h in GRIPS}
        self.meshes = {h: [] for h in GRIPS}
        for i, body in enumerate(model.geom_bodyid):
            if not model.geom_contype[i] or model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            for hand in GRIPS:
                if model.body(body).name.startswith(f"gripper_{hand[0]}_"):
                    mesh = model.geom_dataid[i]
                    a = model.mesh_vertadr[mesh]
                    vertices = model.mesh_vert[a : a + model.mesh_vertnum[mesh]]
                    self.meshes[hand].append((i, vertices))
        if any(len(parts) != 4 for parts in self.meshes.values()):
            raise ValueError("SG2 손가락 형상을 확인할 수 없습니다.")

    def wrist(self, hand):
        data = self.data
        body = self.model.body(SG2_WRIST_BODY_NAMES[hand]).id
        return data.xpos[body] + data.xmat[body].reshape(3, 3) @ SG2_WRIST_P_LOCAL[hand]

    def _hand(self, hand):
        data = self.data
        wrist = self.wrist(hand)
        limit, clipped = safety_box.clip_wrist_position(hand, wrist)
        tips = []
        for i, vertices in self.meshes[hand]:
            rotation = data.geom_xmat[i].reshape(3, 3)
            low = vertices[np.argmin(vertices @ rotation[2])]
            tips.append(data.geom_xpos[i] + rotation @ low)
        lowest = min(tips, key=lambda v: v[2])
        return {
            "wrist_mm": (wrist * 1000).tolist(),
            "low_mm": (lowest * 1000).tolist(),
            "violations": [
                {"axis": axis, "value_mm": float(v * 1000), "limit_mm": float(bound * 1000)}
                for axis, v, bound in zip("XYZ", wrist, limit, strict=True)
                if clipped and v != bound
            ],
        }

    def forward(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (len(JOINT_NAMES),) or not np.isfinite(q).all():
            raise ValueError("SG2 관절값이 올바르지 않습니다.")
        model, data = self.model, self.data
        data.qpos[model.jnt_qposadr[self.joints]] = q
        for hand, index in GRIPS.items():
            data.qpos[model.jnt_qposadr[self.mimics[hand]]] = get_sg2_gripper_qpos_from_driver_qpos(
                q[index]
            )
        mujoco.mj_forward(model, data)

    def describe(self, q):
        self.forward(q)
        return {"q": q.tolist(), **{h: self._hand(h) for h in GRIPS}}


def shutdown_preview(robot, feedback):
    """Show reference poses, not an approval or a dispatchable trajectory."""
    return _preview(robot, feedback, "reset")


def bringup_preview(robot, feedback):
    route = "unfold" if is_folded(feedback["q"]) else "bringup"
    return _preview(robot, feedback, route)


def _preview(robot, feedback, route):
    from .shutdown.clearance import CLEARANCE, NEAR_X, STEP, TOP_Z
    from .shutdown.route import FoldRoute, UnfoldRoute

    geometry = PoseGeometry(robot.env.model)
    current = feedback["q"]
    if route == "reset":
        steps = shutdown_checkpoints(current)
    elif route == "unfold":
        steps = unfold_checkpoints(current)
    else:
        steps = (("Bringup", bringup_target(current)),)
    segments = []
    error = ""
    top, margin = TOP_Z, CLEARANCE
    try:
        if route == "bringup":
            robot.check(current, steps[-1][1])
        else:
            guard = UnfoldRoute if route == "unfold" else FoldRoute
            path = guard(robot, current, lambda: None)
            top, margin = path.clearance.top_z, path.clearance.desk_margin
            segments = [segment.summary() for segment in path.segments]
    except ValueError as exc:
        error = str(exc)
    return {
        "route": route,
        "frame": "sg2_control",
        "joint_names": list(JOINT_NAMES),
        "current": geometry.describe(current),
        "steps": [{"name": name, **geometry.describe(q)} for name, q in steps],
        "at_target": bool(np.all(np.abs(steps[-1][1] - current) < MANUAL_TOLERANCE)),
        "controlled": bool(feedback["owner_session_id"]),
        "source_stamp_ns": str(feedback["state"]["source_stamp_ns"]),
        "fold": {
            "error": error,
            "segments": segments,
            "near_x_mm": NEAR_X * 1000,
            "top_z_mm": top * 1000,
            "desk_margin_mm": margin * 1000,
            "clearance_mm": CLEARANCE * 1000,
            "sample_deg": float(np.degrees(STEP)),
        },
    }
