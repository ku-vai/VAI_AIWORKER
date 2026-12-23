"""Table-zero setup on the real SG2, driven from one notebook (11/30; rerun whenever the camera mount, the table or
the robot placement changes). Notebook: VR_teleoperation/real_notebook/real_table_zero_setup.ipynb.

Stage 1  base: slow keyboard base jog (W/S/A/D/Q/E in the MuJoCo window, speed in the command window) while a
         camera window draws the sim reference contours (bracket-render lab scene, bringup pose) over the live
         head / wrist images. Done -> the base command port is released and the base stays where it is.
Stage 2  arms, left first: for each planned touch, "above" closes the gripper and brings the fingertip 3 cm over
         the target with a fixed finger tilt (90 = straight down, 35 = the generator's grasp tilt). W/S/A/D/R/F jog
         the fingertip (mm/s chosen in the command window). A contact is flagged when the measured fingertip stops
         following the command, and the descent stops there. "save" averages 0.5 s of measured joints. The guide
         window shows the sim table, the targets and the live robot.
Stage 3  check the records, fit the table plane and edge in the sim frame, then lift and return to the Initial
         (bringup) pose.

Frames: all targets and results are in the dataset generator's sim frame (table top z = 0, robot faces +y,
arm_base_link at (0, BASE_Y, ARM_HEIGHT)); kinematics = sim_robot SG2Arms (the generator's IK + posture prior),
so a touch pose is a pose the generator itself would produce. The package MuJoCo model only draws and supplies
the finger meshes for a second lowest-point estimate.

Safety: nothing moves until "Robot ON" in a command window; every robot command goes through the package's
SG2JointCommandClient / SG2BaseCommandClient (one lease, arming, bridge acknowledgments, bridge speed caps).
On top of that: joint speed cap, fingertip floor (target z - 25 mm), jog box (6 cm around the target), descent
capped at 2 mm/s within 10 mm of the target height, contact stop. SPACE = stop and Robot OFF.
"""

from __future__ import annotations

import io
import json
import math
import os
import pickle
import sys
import threading
import time
from pathlib import Path

import numpy as np

# The generator's kinematics (sim/sg2_newton, sim/sg2_reach of the Laundry repo); camera_align.py sits next to
# this file.
# TABLE_ZERO_SIM_CODE = a Laundry repo checkout (default: this file's repo, else ~/Desktop/jaehoon/table_zero/code).
_HERE = Path(__file__).resolve().parent
_REPO = Path(os.environ.get("TABLE_ZERO_SIM_CODE", "")) if os.environ.get("TABLE_ZERO_SIM_CODE") else (
    _HERE.parents[1] if (_HERE.parents[1] / "sim/sg2_newton").is_dir() else Path.home() / "Desktop/jaehoon/table_zero/code")
if not os.environ.get("SG2_ROS_INSTALL") and (Path.home() / "Desktop/jaehoon/sg2_ros/ffw_description").is_dir():
    os.environ["SG2_ROS_INSTALL"] = str(Path.home() / "Desktop/jaehoon/sg2_ros")  # lab PC; the Mac finds its deploy copy
if not (_REPO / "sim/sg2_newton/pad_grasp.py").is_file():
    raise ImportError("generator kinematics not found under %s (set TABLE_ZERO_SIM_CODE / SIM_CODE to a Laundry repo "
                      "checkout with sim/sg2_newton and sim/sg2_reach)" % _REPO)
for _p in (str(_REPO / "sim/sg2_newton"), str(_REPO / "sim/sg2_reach")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(_HERE) in sys.path:  # camera_align.py next to this file, ahead of any other copy
    sys.path.remove(str(_HERE))
sys.path.insert(0, str(_HERE))

import pad_grasp as PAD  # noqa: E402
from posture_prior import PRIOR_PATH  # noqa: E402
from sg2_ik import SHOULDER_X, sg2_grasp_rotation  # noqa: E402
from sg2_reach import rot_error  # noqa: E402
from sg2_robot import SG2Arms  # noqa: E402

# ---------------------------------------------------------------- setup (sim frame, metres)
ARM_HEIGHT = 0.5216          # arm_base_link above the table top (V4)
BASE_Y = -0.45               # arm_base_link y
TABLE_EDGE_Y = -0.31         # robot-side table edge (V1, render --lab-table)
TABLE = dict(x0=-0.90, x1=0.90, y0=TABLE_EDGE_Y, y1=0.44, thick=0.025)
POINTS = {  # name: (arm, (x, y)) - near = hem grasps, far = sleeve area, edge = robot-side edge
    "L_near": ("l", (-0.22, -0.19)), "L_far": ("l", (-0.25, 0.00)), "L_edge": ("l", (-0.30, TABLE_EDGE_Y)),
    "R_near": ("r", (0.22, -0.19)), "R_far": ("r", (0.25, 0.00)), "R_edge": ("r", (0.30, TABLE_EDGE_Y)),
}
# (point, finger tilt below horizontal [deg]); 90 cannot reach the far points (wrist joint 6 limit)
PLAN = [("L_near", 90), ("L_near", 35), ("L_far", 35), ("L_edge", 90),
        ("R_near", 90), ("R_near", 35), ("R_far", 35), ("R_edge", 90)]
ABOVE = 0.03                 # "above" leaves the fingertip this high over the target
SAFE = 0.08                  # travel height between targets
HIGH = 0.15                  # fallback travel height
FLOOR = -0.025               # never command the fingertip lower than target z + FLOOR
JOG_BOX = 0.06               # fingertip stays within this xy distance of the target
NEAR_ZONE = 0.010            # within this height over the target, descent is capped at NEAR_SPEED
NEAR_SPEED = 0.002
CONTACT_MM = 1.5             # contact = the command runs this far below the measured fingertip
HARD_LAG_MM = 4.0            # ... or this far, whatever the start of the descent was
LOW_Z = 0.05                 # a hand below this (fingertip) counts as "low and stretched out"
LOW_WARN_S, LOW_LIFT_S = 90.0, 120.0   # ID 34 overload lesson: warn, then lift on its own
JOINT_SPEED = math.radians(15)   # automatic joint moves
CART_SPEED = 0.02                # automatic straight-line moves
GRIP_CLOSED = 1.1
GRIP_SPEED = 0.6             # rad/s
BRINGUP_ARM = np.array([0.0, 0.0, 0.0, -1.5708, 0.0, 0.0, 0.0])
ARM_SPEEDS = {"1": 0.001, "2": 0.002, "5": 0.005, "10": 0.010, "20": 0.020}       # mm/s labels
BASE_SPEEDS = {"5": (0.005, 0.010), "10": (0.010, 0.020), "30": (0.030, 0.050), "90": (0.090, 0.180)}  # mm/s: (m/s, rad/s)

# 19-joint order of the robot protocol (package/worker/fixed_quest_protocol.JOINT_NAMES)
JOINT_NAMES = (["lift_joint", "head_joint1", "head_joint2"] + ["arm_l_joint%d" % i for i in range(1, 8)]
               + ["arm_r_joint%d" % i for i in range(1, 8)] + ["gripper_l_joint1", "gripper_r_joint1"])
ARM_IDX = {"l": np.arange(3, 10), "r": np.arange(10, 17)}
GRIP_IDX = {"l": 17, "r": 18}
SIDE_NAME = {"l": "left", "r": "right"}


def now():
    return time.monotonic()


# ---------------------------------------------------------------- kinematics (sim frame)
class Kin:
    """The generator's arm model: SG2Arms (URDF chain + PostureIK + posture prior), closed-pad fingertip."""

    def __init__(self):
        self.arms = SG2Arms(base_y=BASE_Y, height=ARM_HEIGHT, prior=PRIOR_PATH, start_idle=True)
        self.zlo = float(PAD.pad_span(PAD.CLOSED)[0])  # fingertip end of the closed pads, TCP frame z

    def fk(self, side, q7):
        return self.arms.iks[side].chain.fk(np.asarray(q7, float), self.arms.base)[0]

    @staticmethod
    def rotation(side, xy, tilt):
        """Fixed hand orientation for a touch: tilt below horizontal; 90 = fingers straight down, heading
        forward (pad faces parallel to the table edge); else heading from the shoulder toward the point."""
        heading = (0.0, 1.0) if tilt >= 89.9 else (xy[0] - SHOULDER_X[side], xy[1] - BASE_Y)
        return sg2_grasp_rotation(float(tilt), heading)

    def contact_local(self, R):
        """Contact point in the TCP frame: the lower fingertip corner of the closed pads (centre if level)."""
        sx = 0.0 if abs(R[2, 0]) < 1e-3 else -math.copysign(PAD.PAD_HALF_X, R[2, 0])
        return np.array([sx, 0.0, self.zlo])

    def lowest_corner(self, T):
        """World point of the lowest closed-pad fingertip corner for a TCP pose T."""
        c = [T[:3, :3] @ np.array([s * PAD.PAD_HALF_X, 0.0, self.zlo]) + T[:3, 3] for s in (-1.0, 1.0)]
        return min(c, key=lambda v: v[2])

    def tip(self, side, q7, c):
        T = self.fk(side, q7)
        return T[:3, :3] @ c + T[:3, 3]

    def solve(self, side, q7, R, p_tip, c, iters=30, ref=None):
        """IK for the fingertip point c (TCP frame) at p_tip with orientation R. With ref, the generator's
        PostureIK (posture prior / reference) picks the arm posture first; then damped least squares on the
        fingertip point itself, to 0.05 mm / 0.06 deg (PostureIK stops at 5 mm / 3 deg).
        Returns q, fingertip error [m], rotation error [deg]."""
        ch = self.arms.iks[side].chain
        q = np.asarray(q7, float).copy()
        if ref is not None:
            ik = self.arms.iks[side]
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = p_tip - R @ c
            ik.q_ref = np.clip(np.asarray(ref, float), ch.lower, ch.upper)
            ik._ref = None
            for _ in range(3):
                q, _ok, _, _ = ik.solve(self.arms.base, T, q)
        w = 0.3
        for _ in range(iters):
            tcp, frames = ch.fk(q, self.arms.base)
            p = tcp[:3, :3] @ c + tcp[:3, 3]
            ep, er = p_tip - p, rot_error(R, tcp[:3, :3])
            if np.linalg.norm(ep) < 5e-5 and np.linalg.norm(er) < 1e-3:
                break
            J = np.zeros((6, 7))
            for i, (o, a) in enumerate(frames):
                J[:3, i] = np.cross(a, p - o)
                J[3:, i] = w * a
            e = np.concatenate([ep, w * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            step = np.abs(dq).max()
            if step > 0.2:
                dq *= 0.2 / step
            q = np.clip(q + dq, ch.lower, ch.upper)
        Tq = ch.fk(q, self.arms.base)[0]
        err = float(np.linalg.norm(Tq[:3, :3] @ c + Tq[:3, 3] - p_tip))
        rot = math.degrees(math.acos(np.clip((np.trace(Tq[:3, :3].T @ R) - 1) / 2, -1, 1)))
        return q, err, rot

    def gripper_points(self, side, q7):
        """A few points on the hand for path checks: both closed-pad fingertip corners, the TCP and the
        wrist (gripper base, TCP_Z up the hand)."""
        T = self.fk(side, q7)
        pts = [T[:3, :3] @ np.array([s * PAD.PAD_HALF_X, 0.0, self.zlo]) + T[:3, 3] for s in (-1.0, 1.0)]
        pts += [T[:3, 3], T[:3, :3] @ np.array([0.0, 0.0, PAD.TCP_Z]) + T[:3, 3]]
        return np.array(pts)

    def path_low(self, side, q0, q1, n=40):
        """Lowest hand point [m] and the lowest y of a point below 5 cm along a straight joint move."""
        low, y_low = np.inf, np.inf
        for s in np.linspace(0.0, 1.0, n):
            p = self.gripper_points(side, q0 + s * (q1 - q0))
            low = min(low, p[:, 2].min())
            near = p[p[:, 2] < 0.05]
            if len(near):
                y_low = min(y_low, near[:, 1].min())
        return low, y_low


class Target:
    def __init__(self, kin, name, tilt):
        self.name, self.tilt = name, float(tilt)
        self.side, xy = POINTS[name]
        self.xy = np.array(xy, float)
        self.p = np.array([xy[0], xy[1], 0.0])
        self.R = kin.rotation(self.side, self.xy, self.tilt)
        self.edge = name.endswith("_edge")
        # surface points: the lowest fingertip corner; edge points: the finger's robot-side face at the
        # fingertip (TCP x = forward for the straight-down hand), so that face goes onto the edge line
        self.c = (np.array([-PAD.PAD_HALF_X, 0.0, kin.zlo]) if self.edge and self.tilt >= 89.9
                  else kin.contact_local(self.R))
        self.q = {}      # height -> joint pose, precomputed
        self.err = {}

    @property
    def label(self):
        return "%s@%d" % (self.name, round(self.tilt))

    def precompute(self, kin):
        """Joint poses with the fingertip SAFE / HIGH / ABOVE over the target: generator-style posture (prior
        reference) from a few seeds, the closest-to-bringup among the accurate ones."""
        seeds = [BRINGUP_ARM.copy()]
        _, q_ref = kin.arms.target(self.side, self.p + [0, 0, 0.05])
        seeds.append(np.asarray(q_ref, float))
        for h in (HIGH, SAFE, ABOVE):
            best = None
            for seed in seeds + ([self.q[HIGH]] if HIGH in self.q else []):
                q, e, r = kin.solve(self.side, seed, self.R, self.p + [0, 0, h], self.c, iters=60, ref=seed)
                key = (e > 0.001 or r > 0.5, e + 0.001 * r + 0.001 * np.abs(q - BRINGUP_ARM).sum())
                if best is None or key < best[0]:
                    best = (key, q, e, r)
            self.q[h], self.err[h] = best[1], (best[2], best[3])
        return self.err


# ---------------------------------------------------------------- motions (one arm, joint targets per tick)
class JointMove:
    def __init__(self, q0, q1, speed=JOINT_SPEED, what="joint move"):
        self.q0, self.q1 = np.asarray(q0, float), np.asarray(q1, float)
        self.T = max(float(np.abs(self.q1 - self.q0).max()) / speed * 1.875, 0.2)  # min-jerk peak 1.875x mean
        self.t, self.what = 0.0, what

    def step(self, dt, q_now, kin, side):
        self.t = min(self.t + dt, self.T)
        u = self.t / self.T
        s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
        return self.q0 + s * (self.q1 - self.q0), self.t >= self.T, None


class CartMove:
    """Straight fingertip line at constant speed with a fixed hand orientation (IK each tick)."""

    def __init__(self, p0, p1, R, c, speed=CART_SPEED, what="straight move"):
        self.p0, self.p1, self.R, self.c = np.asarray(p0, float), np.asarray(p1, float), R, c
        self.T = max(float(np.linalg.norm(self.p1 - self.p0)) / speed, 0.1)
        self.t, self.what = 0.0, what

    def step(self, dt, q_now, kin, side):
        self.t = min(self.t + dt, self.T)
        p = self.p0 + (self.t / self.T) * (self.p1 - self.p0)
        q, e, r = kin.solve(side, q_now, self.R, p, self.c, iters=20)
        if e > 0.002 or r > 1.0:
            return q_now, True, "IK cannot follow the %s (%.1f mm, %.1f deg)" % (self.what, 1000 * e, r)
        return q, self.t >= self.T, None


class GripMove:
    def __init__(self, g0, g1, what="gripper"):
        self.g0, self.g1, self.what = float(g0), float(g1), what
        self.T = max(abs(self.g1 - self.g0) / GRIP_SPEED, 0.1)
        self.t = 0.0

    def value(self, dt):
        self.t = min(self.t + dt, self.T)
        return self.g0 + (self.t / self.T) * (self.g1 - self.g0), self.t >= self.T


# ---------------------------------------------------------------- robot links
class SimLink:
    """Stand-in robot: the measured joints follow the command (first order, 60 deg/s cap) except that a
    fingertip cannot go below SIM_TABLE_Z (model frame), so contacts can be rehearsed."""

    def __init__(self, kin, q19, table_z=-0.009):
        self.kin, self.table_z = kin, table_z
        self.q_meas = np.asarray(q19, float).copy()
        self.q_cmd = self.q_meas.copy()
        self.on = False

    def measured(self):
        return self.q_meas.copy()

    def step(self, q19, enabled, dt):
        sync = bool(enabled) and not self.on
        self.on = bool(enabled)
        if not enabled:
            self.q_cmd = self.q_meas.copy()
            return dict(state="OFF", reason="sim: control disabled", q_command=self.q_cmd.copy(), synchronize=False)
        if sync:
            self.q_cmd = self.q_meas.copy()
            return dict(state="ARMING", reason="sim: synchronized", q_command=self.q_cmd.copy(), synchronize=True)
        step = np.clip(np.asarray(q19, float) - self.q_cmd, -math.radians(60) * dt, math.radians(60) * dt)
        self.q_cmd = self.q_cmd + step
        q_new = self.q_meas + (1 - math.exp(-dt / 0.05)) * (self.q_cmd - self.q_meas)
        for s in "lr":
            low = min(p[2] for p in self.kin.gripper_points(s, q_new[ARM_IDX[s]])[:2])
            if low < self.table_z:
                q_new[ARM_IDX[s]] = self.q_meas[ARM_IDX[s]]
        self.q_meas = q_new
        return dict(state="ACTIVE", reason="sim", q_command=self.q_cmd.copy(), synchronize=False)

    def close(self):
        pass


class RealLink:
    """SG2JointCommandClient for both arms and grippers (lift / head held at the synchronized pose)."""

    def __init__(self, robot_ip, state_port=5560, command_port=5561, joint_speed_deg=20.0):
        from package.robot_client import SG2JointCommandClient
        from package.worker.fixed_quest_protocol import JOINT_NAMES as PROTOCOL_NAMES
        from package.worker.fixed_quest_protocol import make_joint_groups

        if tuple(PROTOCOL_NAMES) != tuple(JOINT_NAMES):
            raise RuntimeError("robot joint order changed: %s" % (PROTOCOL_NAMES,))
        self._groups = make_joint_groups
        names = [n for n in JOINT_NAMES if n.startswith(("arm_", "gripper_"))]
        self.client = SG2JointCommandClient(robot_ip=robot_ip, state_port=state_port, command_port=command_port,
                                            controlled_joint_names=names, joint_speed=math.radians(joint_speed_deg))

    def measured(self):
        fb = self.client.receiver.latest()
        if isinstance(fb, dict) and fb.get("ready"):
            return np.asarray(fb["q"], float)
        return None

    def step(self, q19, enabled, dt):
        r = self.client.step(self._groups(np.asarray(q19, float)), enabled=enabled)
        return dict(state=r["state"], reason=r["reason"], synchronize=r.get("synchronize", False),
                    q_command=None if r.get("q_command") is None else np.asarray(r["q_command"], float))

    def close(self):
        self.client.close()


def wait_measured(link, timeout=3.0):
    t0 = now()
    while now() - t0 < timeout:
        q = link.measured()
        if q is not None:
            return q
        time.sleep(0.05)
    return None


# ---------------------------------------------------------------- package MuJoCo model (drawing, finger meshes)
class Scene:
    """The package's SG2 MuJoCo model; sim frame <-> MuJoCo world through arm_base_link (lift 0)."""

    def __init__(self, g):
        """g = the notebook globals after the VR_teleoperation bootstrap (merge_mjcfs, MuJoCoParser, ...)."""
        import mujoco

        self.mj, self.g = mujoco, g
        xml = g["merge_mjcfs"](included_mjcf_files=[str(g["FLOOR_XML_PATH"]), str(g["SG2_XML_PATH"])],
                               output_xml_path=str(g["SG2_SCENE_XML_PATH"]))
        self.env = g["MuJoCoParser"](rel_xml_path=xml, verbose=False)
        self.env.reset()
        self.names = [n for n in JOINT_NAMES if n in self.env.joint_names]
        q0 = np.zeros(len(JOINT_NAMES))
        self.set_q(q0)
        self.P = np.asarray(self.env.get_p("arm_base_link", "body"), float)
        m = self.env.model
        bodies = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(m.nbody)]
        self.finger_geoms = {s: [i for i in range(m.ngeom) if bodies[m.geom_bodyid[i]].startswith("gripper_%s_" % s)
                                 and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH] for s in "lr"}

    def set_q(self, q19):
        q19 = np.asarray(q19, float)
        self.env.forward(q=[q19[JOINT_NAMES.index(n)] for n in self.names], joint_names=self.names)
        for s, hand in (("l", "left"), ("r", "right")):
            self.g["set_sg2_gripper_qpos"](self.env, hand, float(q19[GRIP_IDX[s]]))

    def to_mj(self, p):
        p = np.asarray(p, float)
        return np.array([p[1] - BASE_Y + self.P[0], -p[0] + self.P[1], p[2] - ARM_HEIGHT + self.P[2]])

    def to_sim(self, p):
        p = np.asarray(p, float)
        return np.array([-(p[1] - self.P[1]), p[0] - self.P[0] + BASE_Y, p[2] - self.P[2] + ARM_HEIGHT])

    def check_frames(self, kin):
        """Max distance [mm] between the two models' wrist (arm link 7) origins over a few poses."""
        worst = 0.0
        rng = np.random.default_rng(0)
        for _ in range(6):
            q19 = np.zeros(len(JOINT_NAMES))
            for s in "lr":
                ch = kin.arms.iks[s].chain
                q19[ARM_IDX[s]] = np.clip(BRINGUP_ARM + rng.uniform(-0.4, 0.4, 7), ch.lower, ch.upper)
            self.set_q(q19)
            for s in "lr":
                frames = kin.arms.iks[s].chain.fk(q19[ARM_IDX[s]], kin.arms.base)[1]
                p_sim = frames[-1][0]
                p_mj = self.to_sim(self.env.get_p("arm_%s_link7" % s, "body"))
                worst = max(worst, 1000 * float(np.linalg.norm(p_sim - p_mj)))
        return worst

    def finger_low(self, side, q19):
        """Lowest finger-mesh vertex (sim frame) and the robot-side-most vertex within 5 mm of it."""
        self.set_q(q19)
        m, d = self.env.model, self.env.data
        pts = []
        for gi in self.finger_geoms[side]:
            mid = m.geom_dataid[gi]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            v = m.mesh_vert[a:a + n]
            pts.append(d.geom_xpos[gi] + v @ d.geom_xmat[gi].reshape(3, 3).T)
        if not pts:
            return None, None
        pts = np.array([self.to_sim(p) for p in np.concatenate(pts)])
        low = pts[np.argmin(pts[:, 2])]
        band = pts[pts[:, 2] < low[2] + 0.005]
        return low, band[np.argmin(band[:, 1])]

    def draw_table(self):
        t = TABLE
        c = self.to_mj([(t["x0"] + t["x1"]) / 2, (t["y0"] + t["y1"]) / 2, -t["thick"] / 2])
        self.env.plot_box(p=c, R=np.eye(3), xlen=t["y1"] - t["y0"], ylen=t["x1"] - t["x0"], zlen=t["thick"],
                          rgba=[0.80, 0.68, 0.50, 0.45])
        a, b = self.to_mj([t["x0"], t["y0"], 0.0005]), self.to_mj([t["x1"], t["y0"], 0.0005])
        self.env.plot_line_fr2to(p_fr=a, p_to=b, rgba=[1, 0.4, 0.1, 1])


# ---------------------------------------------------------------- cameras (stage 1)
CAMERAS = {"head": 5570, "wrist_left": 5571, "wrist_right": 5572}


class CameraFeed:
    """Latest frame per camera (background thread) + the sim reference edges; compose() makes one picture."""

    def __init__(self, host, ref_dir, compare_hz=1.0):
        import cv2

        import camera_align as CA

        self.cv2, self.CA, self.host = cv2, CA, host
        self.ref_dir = Path(ref_dir)
        self.lock = threading.Lock()
        self.frames = {k: None for k in CAMERAS}
        self.stamp = {k: 0.0 for k in CAMERAS}
        self.result = {k: {"state": "waiting"} for k in CAMERAS}
        self.refs, self.edges = {}, {}
        for k in CAMERAS:
            f = self.ref_dir / (k + ".jpg")
            if f.is_file():
                data = f.read_bytes()
                self.refs[k] = CA.Reference(data)
                gray = cv2.cvtColor(CA.decode_image(data), cv2.COLOR_BGR2GRAY)
                self.edges[k] = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 115)
        self.compare_hz = compare_hz
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        import zmq

        ctx = zmq.Context.instance()
        socks = {}
        poller = zmq.Poller()
        for k, port in CAMERAS.items():
            s = ctx.socket(zmq.SUB)
            s.setsockopt(zmq.CONFLATE, 1)
            s.setsockopt(zmq.MAXMSGSIZE, 16 * 1024 * 1024)
            s.subscribe(b"")
            s.connect("tcp://%s:%d" % (self.host, port))
            poller.register(s, zmq.POLLIN)
            socks[s] = k
        next_cmp = {k: 0.0 for k in CAMERAS}
        try:
            while not self.stop.is_set():
                for s, _ in poller.poll(200):
                    k = socks[s]
                    data = s.recv()
                    try:
                        img, _ = self.CA.decode_packet(data, k)
                    except Exception as exc:  # noqa: BLE001
                        with self.lock:
                            self.result[k] = {"state": "invalid: %s" % exc}
                        continue
                    with self.lock:
                        self.frames[k], self.stamp[k] = img, now()
                    if k in self.refs and now() >= next_cmp[k]:
                        next_cmp[k] = now() + 1.0 / self.compare_hz
                        try:
                            r = self.refs[k].compare(img)
                        except Exception as exc:  # noqa: BLE001
                            r = {"state": "compare failed: %s" % exc}
                        with self.lock:
                            self.result[k] = r
        finally:
            for s in socks:
                s.close(linger=0)

    def tile(self, k, width):
        cv2 = self.cv2
        with self.lock:
            img, t, res = self.frames[k], self.stamp[k], dict(self.result[k])
        if img is None:
            h = int(width * 0.75)
            out = np.full((h, width, 3), 40, np.uint8)
            cv2.putText(out, "%s: no image" % k, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            return out
        out = img.copy()
        e = self.edges.get(k)
        note = "no reference"
        if e is not None:
            if abs(e.shape[1] / e.shape[0] - out.shape[1] / out.shape[0]) < 0.02:
                e = cv2.resize(e, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
                e = cv2.dilate(e, np.ones((2, 2), np.uint8)) > 0
                out[e] = (0.25 * out[e] + 0.75 * np.array([255, 60, 220])).astype(np.uint8)  # BGR magenta
                st = res.get("state")
                note = ("%s  dx %+.0f dy %+.0f px  rot %+.1f deg  scale %.3f" % (st, res["dx"], res["dy"], res["angle"], res["scale"])
                        if "dx" in res else "match: %s" % st)
            else:
                note = "reference size %dx%d != live %dx%d" % (e.shape[1], e.shape[0], out.shape[1], out.shape[0])
        if now() - t > 2.0:
            note = "STALE  " + note
        out = cv2.resize(out, (width, int(out.shape[0] * width / out.shape[1])), interpolation=cv2.INTER_AREA)
        for dx, col in ((2, (0, 0, 0)), (0, (255, 255, 255))):
            cv2.putText(out, "%s  %s" % (k, note), (8 + dx, 22 + dx), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2 if dx else 1)
        return out

    def compose(self, width=900, only=None):
        cv2 = self.cv2
        if only is not None:
            return cv2.cvtColor(self.tile(only, width), cv2.COLOR_BGR2RGB)
        head = self.tile("head", width)
        wl, wr = self.tile("wrist_left", width // 2), self.tile("wrist_right", width // 2)
        h = max(wl.shape[0], wr.shape[0])
        row = np.zeros((h, width, 3), np.uint8)
        row[:wl.shape[0], :wl.shape[1]] = wl
        row[:wr.shape[0], width // 2:width // 2 + wr.shape[1]] = wr
        return cv2.cvtColor(np.vstack([head, row]), cv2.COLOR_BGR2RGB)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1.0)


class ImageWindow:
    """Plain PyQt5 window that shows an RGB array (keeps its aspect ratio when resized)."""

    def __init__(self, title, x=0.56, y=0.0, w=0.44, h=0.92):
        """x, y, w, h = fractions of the primary screen."""
        from PyQt5 import QtCore, QtGui, QtWidgets

        self.QtGui, self.QtCore = QtGui, QtCore
        self.label = QtWidgets.QLabel()
        self.label.setWindowTitle(title)
        self.label.setAlignment(QtCore.Qt.AlignCenter)
        self.label.setMinimumSize(320, 240)
        scr = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.label.setGeometry(scr.x() + int(x * scr.width()), scr.y() + int(y * scr.height()),
                               int(w * scr.width()), int(h * scr.height()))
        self.label.show()

    def show(self, rgb):
        rgb = np.ascontiguousarray(rgb)
        h, w = rgb.shape[:2]
        img = self.QtGui.QImage(rgb.data, w, h, 3 * w, self.QtGui.QImage.Format_RGB888).copy()
        pix = self.QtGui.QPixmap.fromImage(img).scaled(self.label.width(), self.label.height(),
                                                       self.QtCore.Qt.KeepAspectRatio,
                                                       self.QtCore.Qt.SmoothTransformation)
        self.label.setPixmap(pix)

    def visible(self):
        return self.label.isVisible()

    def close(self):
        self.label.close()


# ---------------------------------------------------------------- stage 2/3 controller
class TouchSession:
    """Arm jog, automatic moves, contact flag and recording for the planned touches."""

    def __init__(self, kin, scene, link, out_path, plan=PLAN, mode="sim"):
        self.kin, self.scene, self.link, self.mode = kin, scene, link, mode
        self.out_path = Path(out_path)
        self.targets = [Target(kin, n, t) for n, t in plan]
        self.i = 0
        self.records = self._load()
        self.q = None            # commanded 19-joint target (ours, before the client's pacing)
        self.q_sent = None       # what the client last sent (q_command)
        self.q_meas = None
        self.moves = []          # queued motions for self.move_side
        self.move_side = None
        self.grip_move = {}
        self.p_tip = None        # jog fingertip target (active target's contact point)
        self.contact = False
        self.lag_base = None
        self.descending = False
        self.msg = ""
        self.sampling = None
        self.speed = 0.002
        self.state = "OFF"
        self.reason = ""
        self.home_queue = []
        self.after_home_above = False
        self.low_since = {}

    # -- records
    def _load(self):
        recs = []
        if self.out_path.is_file():
            for line in self.out_path.read_text().splitlines():
                if line.strip():
                    recs.append(json.loads(line))
        return recs

    def done_labels(self):
        return {r["label"] for r in self.records}

    @property
    def target(self):
        return self.targets[self.i]

    def side_q(self, side, q19=None):
        q19 = self.q if q19 is None else q19
        return q19[ARM_IDX[side]]

    def precompute(self, log=print):
        for t in self.targets:
            err = t.precompute(self.kin)
            bad = {h: e for h, e in err.items() if e[0] > 0.001 or e[1] > 0.5}
            log("  %-10s heights SAFE/ABOVE ok%s" % (t.label, "" if not bad else
                "  !! IK error " + ", ".join("%.0f mm: %.1f mm %.1f deg" % (1000 * h, 1000 * e[0], e[1]) for h, e in bad.items())))

    # -- sync with the robot
    def sync(self, q19):
        self.q = np.asarray(q19, float).copy()
        self.moves, self.move_side, self.grip_move = [], None, {}
        self.p_tip = None
        self.contact, self.lag_base, self.descending = False, None, False

    def at_bringup(self, side, q19=None, tol=0.03):
        q19 = self.q_meas if q19 is None else q19
        return q19 is not None and float(np.abs(q19[ARM_IDX[side]] - BRINGUP_ARM).max()) < tol

    # -- automatic moves
    def _tip_now(self, side, q7):
        """Current fingertip (lowest closed-pad corner) and the TCP-frame point for it."""
        T = self.kin.fk(side, q7)
        c = self.kin.contact_local(T[:3, :3])
        return T[:3, :3] @ c + T[:3, 3], T[:3, :3], c

    def _lift(self, side, q7, z):
        p, R, c = self._tip_now(side, q7)
        if p[2] >= z - 0.005:
            return []
        return [CartMove(p, [p[0], p[1], z], R, c, what="lift")]

    def _travel(self, side, q_from, q_to, what):
        """Joint move q_from -> q_to if the hand stays 2 cm over the table on the way (and does not dip
        below 5 cm in front of the table edge); otherwise None."""
        low, y_low = self.kin.path_low(side, q_from, q_to)
        if low < 0.02 or y_low < TABLE_EDGE_Y + 0.005 and low < 0.05:
            return None
        return JointMove(q_from, q_to, what=what)

    def plan_above(self):
        """Queue: other arm home (if not there), close gripper, lift, travel, straight down to ABOVE."""
        t = self.target
        other = "r" if t.side == "l" else "l"
        if not self.at_bringup(other, self.q):
            return self.plan_home(other, then_above=True)
        q7 = self.side_q(t.side)
        seq = []
        for z_travel, q_travel in ((SAFE, t.q[SAFE]), (HIGH, t.q[HIGH])):
            lift = self._lift(t.side, q7, z_travel)
            q_start = q7
            if lift:
                # where the lift ends (solve it now, cheaply, to check the joint move from there)
                p, R, c = self._tip_now(t.side, q7)
                q_start, e, _ = self.kin.solve(t.side, q7, R, [p[0], p[1], z_travel], c, iters=60)
                if e > 0.003:
                    continue
            mv = self._travel(t.side, q_start, q_travel, "travel to %s" % t.label)
            if mv is None:
                continue
            seq = lift + [mv, CartMove(t.p + [0, 0, z_travel], t.p + [0, 0, ABOVE], t.R, t.c, what="descent to 3 cm")]
            break
        if not seq:
            self.msg = "no safe path to %s from here (lift the hand with R and try again)" % t.label
            return False
        g = self.q[GRIP_IDX[t.side]]
        if g < GRIP_CLOSED - 0.05:
            self.grip_move[t.side] = GripMove(g, GRIP_CLOSED, "close")
        self.moves, self.move_side = seq, t.side
        self.p_tip, self.contact, self.lag_base, self.descending = None, False, None, False
        self.msg = "moving to 3 cm above %s" % t.label
        return True

    def plan_home(self, side, then_above=False):
        q7 = self.side_q(side)
        for z in (SAFE, HIGH):
            lift = self._lift(side, q7, z)
            q_start = q7
            if lift:
                p, R, c = self._tip_now(side, q7)
                q_start, e, _ = self.kin.solve(side, q7, R, [p[0], p[1], z], c, iters=60)
                if e > 0.003:
                    continue
            mv = self._travel(side, q_start, BRINGUP_ARM, "%s arm to Initial pose" % SIDE_NAME[side])
            if mv is not None:
                self.moves, self.move_side = lift + [mv], side
                self.descending, self.lag_base, self.contact = False, None, False
                self.grip_move[side] = GripMove(self.q[GRIP_IDX[side]], 0.0, "open")
                self.after_home_above = then_above
                self.p_tip = None
                self.msg = "%s arm -> Initial pose%s" % (SIDE_NAME[side], " (then the next target)" if then_above else "")
                return True
        self.msg = "no safe path home for the %s arm (lift it with R first)" % SIDE_NAME[side]
        return False

    def plan_home_all(self):
        """Both arms to the Initial pose, the one at the table first."""
        sides = [x for x in (self.target.side, "r" if self.target.side == "l" else "l")
                 if not self.at_bringup(x, self.q, tol=0.01) or self.q[GRIP_IDX[x]] > 0.05]
        if not sides:
            self.msg = "both arms already at the Initial pose"
            return True
        self.home_queue = sides[1:]
        return self.plan_home(sides[0])

    def lift_now(self, dz=0.03):
        t = self.target
        q7 = self.side_q(t.side)
        p = self.kin.tip(t.side, q7, t.c)
        self.moves = [CartMove(p, p + [0, 0, dz], t.R, t.c, what="lift")]
        self.move_side, self.p_tip, self.contact = t.side, None, False
        self.descending, self.lag_base = False, None
        self.msg = "lifting %.0f mm" % (1000 * dz)

    def stop_motion(self):
        self.moves, self.grip_move, self.home_queue = [], {}, []
        self.after_home_above = False
        self.p_tip, self.descending, self.lag_base = None, False, None

    # -- per input tick
    def low_seconds(self, side):
        t0 = self.low_since.get(side)
        return 0.0 if t0 is None else now() - t0

    def _watch_low(self):
        """Time each hand spends low (fingertip under LOW_Z); after LOW_LIFT_S lift it 6 cm on its own."""
        if self.q_meas is None:
            return
        for side in "lr":
            low = min(p[2] for p in self.kin.gripper_points(side, self.side_q(side, self.q_meas))[:2]) < LOW_Z
            if not low:
                self.low_since.pop(side, None)
            elif side not in self.low_since:
                self.low_since[side] = now()
        t = self.target
        if (self.low_seconds(t.side) > LOW_LIFT_S and not self.moves and self.sampling is None):
            self.lift_now(0.06)
            self.low_since.pop(t.side, None)
            self.msg = "hand low for %.0f s: lifted 6 cm to rest the motors (ID 34 lesson)" % LOW_LIFT_S

    def tick(self, dt, keys):
        """keys: dict dir -> bool for 'fwd','back','left','right','up','down'. Updates self.q."""
        if self.q is None:
            return
        self._watch_low()
        for s, gm in list(self.grip_move.items()):
            self.q[GRIP_IDX[s]], fin = gm.value(dt)
            if fin:
                del self.grip_move[s]
        if self.moves:
            side = self.move_side
            if self.grip_move.get(side) is not None and self.grip_move[side].g1 > 0.5:
                return  # close the gripper before moving
            q7, fin, err = self.moves[0].step(dt, self.side_q(side), self.kin, side)
            if err:
                self.msg = err
                self.moves = []
                return
            self.q[ARM_IDX[side]] = q7
            if fin:
                self.moves.pop(0)
                if not self.moves:
                    self.msg = "arrived"
                    if self.after_home_above:
                        self.after_home_above = False
                        self.plan_above()
                    elif self.home_queue:
                        self.plan_home(self.home_queue.pop(0))
            return
        if self.sampling is not None:
            return
        self._jog(dt, keys)

    def _jog(self, dt, keys):
        t = self.target
        side = t.side
        if not self.at_bringup("r" if side == "l" else "l", self.q, tol=0.05):
            self.descending = False
            if any(keys.values()):
                self.msg = "the other arm is not at the Initial pose: use 'above' (it goes home first)"
            return
        q7 = self.side_q(side)
        tip_cmd = self.kin.tip(side, q7, t.c)
        if self.p_tip is None:
            self.p_tip = tip_cmd.copy()
        d = np.array([(keys.get("right", 0) - keys.get("left", 0)), (keys.get("fwd", 0) - keys.get("back", 0)),
                      (keys.get("up", 0) - keys.get("down", 0))], float)
        down = d[2] < 0
        if down and (not self.descending or self.lag_base is None):
            self.lag_base = self.lag()      # frozen at the start of each descent
            if self.contact:
                self.contact = False
        self.descending = down
        if not d.any():
            return
        v = self.speed
        if down and self.contact:
            d[2] = 0.0
        if down and tip_cmd[2] < t.p[2] + NEAR_ZONE:
            v_z = min(v, NEAR_SPEED)
        else:
            v_z = v
        p = self.p_tip + dt * np.array([v * d[0], v * d[1], v_z * d[2]])
        off = p[:2] - t.p[:2]
        if np.linalg.norm(off) > JOG_BOX:
            p[:2] = t.p[:2] + off * JOG_BOX / np.linalg.norm(off)
        p[2] = max(p[2], t.p[2] + FLOOR)
        q_new, e, r = self.kin.solve(side, q7, t.R, p, t.c, iters=20)
        if e > 0.0005 or r > 0.5:
            self.msg = "IK limit here (%.1f mm, %.1f deg): jog another way" % (1000 * e, r)
            return
        self.p_tip = p
        self.q[ARM_IDX[side]] = q_new

    def lag(self):
        """Command - measured fingertip height [mm] for the active target (None without data)."""
        if self.q_sent is None or self.q_meas is None:
            return None
        t = self.target
        return 1000 * float(self.kin.tip(t.side, self.side_q(t.side, self.q_sent), t.c)[2]
                            - self.kin.tip(t.side, self.side_q(t.side, self.q_meas), t.c)[2])

    def check_contact(self):
        """Flag a contact while descending: the sent command runs CONTACT_MM below the measured fingertip
        compared with the start of the descent. Then hold the command at the measured fingertip."""
        if self.contact or self.moves:
            return
        lag = self.lag()
        if lag is None:
            return
        rel = (self.descending and self.lag_base is not None and lag - self.lag_base < -CONTACT_MM)
        if rel or lag < -HARD_LAG_MM:  # the hard limit holds even without a tracked descent
            t = self.target
            self.contact = True
            q7m = self.side_q(t.side, self.q_meas)
            self.q[ARM_IDX[t.side]] = q7m
            self.p_tip = self.kin.tip(t.side, q7m, t.c)
            self.msg = "CONTACT: descent stopped at the measured fingertip -> save (or F again to press on)"

    # -- saving
    def start_save(self):
        if self.moves or self.grip_move:
            self.msg = "wait until the move ends"
            return
        self.sampling = {"t0": now(), "q": []}
        self.msg = "sampling 0.5 s - hold still"

    def sample(self):
        if self.sampling is None or self.q_meas is None:
            return None
        self.sampling["q"].append(self.q_meas.copy())
        if now() - self.sampling["t0"] < 0.5:
            return None
        Q = np.array(self.sampling["q"])
        self.sampling = None
        rec = self.make_record(Q)
        with self.out_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        self.records = self._load()
        n_ok = sum(1 for r in self.records if r["label"] == rec["label"])
        self.msg = "saved %s (%d samples, jitter %.4f rad, tip z %+.1f mm)%s" % (
            rec["label"], rec["samples"], rec["jitter_rad"], rec["tip_pad_sim"][2] * 1000,
            "" if n_ok == 1 else " - %d records for this label, the last counts" % n_ok)
        if self.i < len(self.targets) - 1:
            self.i += 1
        return rec

    def make_record(self, Q):
        t = self.target
        q = Q.mean(0)
        q7 = q[ARM_IDX[t.side]]
        T = self.kin.fk(t.side, q7)
        low, back = self.scene.finger_low(t.side, q) if self.scene is not None else (None, None)
        rec = {"label": t.label, "point": t.name, "tilt_deg": t.tilt, "side": t.side, "mode": self.mode,
               "time": time.strftime("%Y-%m-%d %H:%M:%S"), "samples": int(len(Q)),
               "jitter_rad": float(Q[:, ARM_IDX[t.side]].std(0).max()),
               "joints": {n: float(v) for n, v in zip(JOINT_NAMES, q)},
               "q_command": None if self.q_sent is None else {n: float(v) for n, v in zip(JOINT_NAMES, self.q_sent)},
               "target_sim": t.p.tolist(), "contact_flag": bool(self.contact), "lag_mm": self.lag(),
               "tcp_sim": T.tolist(), "tip_pad_sim": self.kin.lowest_corner(T).tolist(),
               "tip_contact_sim": (T[:3, :3] @ t.c + T[:3, 3]).tolist(),
               "finger_mesh_low_sim": None if low is None else low.tolist(),
               "finger_mesh_back_sim": None if back is None else back.tolist(),
               "pad_back_y_sim": float((T[:3, :3] @ np.array([-PAD.PAD_HALF_X, 0, self.kin.zlo]) + T[:3, 3])[1])}
        return rec

    # -- text
    def overlay(self):
        t = self.target
        lines = ["TABLE ZERO  stage 2  [%s]   robot %s %s" % (self.mode.upper(), self.state, self.reason[:60]),
                 "target %d/%d  %s  tilt %d  at x %+.0f y %+.0f mm (sim)   saved %d/%d" % (
                     self.i + 1, len(self.targets), t.name, t.tilt, 1000 * t.p[0], 1000 * t.p[1],
                     len(self.done_labels() & {x.label for x in self.targets}), len(self.targets))]
        if self.q_meas is not None:
            tip = self.kin.tip(t.side, self.side_q(t.side, self.q_meas), t.c)
            d = 1000 * (tip - t.p)
            lines.append("fingertip - target (measured)  dx %+.1f  dy %+.1f  dz %+.1f mm" % tuple(d))
            lag = self.lag()
            if lag is not None:
                lines.append("command - measured height %+.1f mm%s" % (lag, "   CONTACT" if self.contact else ""))
        lw = self.low_seconds(t.side)
        if lw > 0:
            lines.append("hand low for %.0f s%s" % (lw, "   (lifts itself at %.0f s - save soon)" % LOW_LIFT_S if lw > LOW_WARN_S else ""))
        lines.append("speed %.0f mm/s   W/S fwd/back  A/D left/right  R/F up/down  SPACE stop+OFF" % (1000 * self.speed))
        if self.msg:
            lines.append(self.msg)
        return "\n".join(lines)


# ---------------------------------------------------------------- stage 3 analysis
def analyze(records, plan=PLAN):
    """Table height / tilt / edge from the latest record per planned label. Returns (text lines, summary)."""
    last = {}
    for r in records:
        last[r["label"]] = r
    labels = ["%s@%d" % (n, t) for n, t in plan]
    missing = [lb for lb in labels if lb not in last]
    lines, S = [], {"missing": missing, "points": {}}
    lines.append("records: %d planned, %d saved%s" % (len(labels), len(labels) - len(missing),
                                                      "" if not missing else ", missing " + ", ".join(missing)))
    bad = []
    for lb in labels:
        if lb not in last:
            continue
        r = last[lb]
        z_pad = 1000 * r["tip_pad_sim"][2]
        z_mesh = None if r.get("finger_mesh_low_sim") is None else 1000 * r["finger_mesh_low_sim"][2]
        S["points"][lb] = {"x_mm": 1000 * r["tip_pad_sim"][0], "y_mm": 1000 * r["tip_pad_sim"][1], "z_pad_mm": z_pad,
                           "z_mesh_mm": z_mesh, "jitter_rad": r["jitter_rad"], "contact_flag": r["contact_flag"],
                           "samples": r["samples"]}
        flag = []
        if r["jitter_rad"] > 0.005:
            flag.append("moved while sampling")
        if r["samples"] < 5:
            flag.append("few samples")
        if abs(z_pad) > 30:
            flag.append("|z| > 30 mm: not on the table?")
        if flag:
            bad.append(lb)
        lines.append("  %-10s at x %+6.0f y %+6.0f mm  z pad %+6.1f mm  mesh %s  jitter %.4f  contact %s%s" % (
            lb, 1000 * r["tip_contact_sim"][0], 1000 * r["tip_contact_sim"][1], z_pad,
            "-" if z_mesh is None else "%+6.1f" % z_mesh, r["jitter_rad"], "yes" if r["contact_flag"] else "no",
            "  !! " + ", ".join(flag) if flag else ""))
    S["bad"] = bad
    surf = [(lb, last[lb]) for lb in labels if lb in last and lb.endswith("@35")]
    if len(surf) >= 3:
        A = np.array([[1.0, r["tip_pad_sim"][0], r["tip_pad_sim"][1]] for _, r in surf])
        z = np.array([1000 * r["tip_pad_sim"][2] for _, r in surf])
        coef, *_ = np.linalg.lstsq(A, z, rcond=None)
        res = z - A @ coef
        S["plane_35"] = {"z0_mm": float(coef[0]), "dz_dx_mm_per_m": float(coef[1]), "dz_dy_mm_per_m": float(coef[2]),
                         "rms_mm": float(np.sqrt(np.mean(res ** 2)))}
        lines.append("table plane (35 deg touches, pad model): z = %+.1f mm at the cloth centre, %+.1f mm per 30 cm to "
                     "the right, %+.1f mm per 30 cm forward, residual %.1f mm" % (
                         coef[0], 0.3 * coef[1], 0.3 * coef[2], S["plane_35"]["rms_mm"]))
        lines.append("  -> the real table top is %.1f mm %s than the model table (sim frame)" % (
            abs(coef[0]), "lower" if coef[0] < 0 else "higher"))
    for side in ("L", "R"):
        a, b = "%s_near@90" % side, "%s_near@35" % side
        if a in last and b in last:
            dz = 1000 * (last[a]["tip_pad_sim"][2] - last[b]["tip_pad_sim"][2])
            S["near_90_minus_35_%s_mm" % side] = dz
            lines.append("  %s near: 90 deg - 35 deg touch height %+.1f mm (finger geometry / wrist offsets)" % (side, dz))
        e = "%s_edge@90" % side
        if e in last:
            y_pad = 1000 * last[e]["pad_back_y_sim"]
            y_mesh = None if last[e].get("finger_mesh_back_sim") is None else 1000 * last[e]["finger_mesh_back_sim"][1]
            S["edge_%s" % side] = {"y_pad_back_mm": y_pad, "y_mesh_back_mm": y_mesh, "z_mm": 1000 * last[e]["tip_pad_sim"][2]}
            lines.append("  %s edge: finger back face y %+.0f mm (pad) / %s (mesh) vs sim edge %+.0f mm" % (
                side, y_pad, "-" if y_mesh is None else "%+.0f mm" % y_mesh, 1000 * TABLE_EDGE_Y))
    S["ok"] = not missing and not bad
    return lines, S


# ---------------------------------------------------------------- notebook stage loops
def _keys(env, glfw):
    rep = lambda k: bool(env.is_key_pressed_repeat(key=k))  # noqa: E731
    return {"fwd": rep(glfw.KEY_W), "back": rep(glfw.KEY_S), "left": rep(glfw.KEY_A), "right": rep(glfw.KEY_D),
            "up": rep(glfw.KEY_R), "down": rep(glfw.KEY_F)}


def _viewer(scene, title, lookat_sim, x=0.23, w=0.52, h=0.92, azimuth=0.0, distance=1.3, elevation=-42.0):
    scene.env.init_viewer(title=title, x_offset=x, y_offset=0.0, width=w, height=h, fontscale=150)
    scene.env.viewer.set_cam_info(azimuth, distance, elevation, list(scene.to_mj(lookat_sim)))
    try:
        scene.env.viewer.set_transparency(transparent=True)
    except Exception:  # noqa: BLE001
        pass


def _touch_camera(scene, target):
    """Behind and outside the working arm, looking down at the target (MuJoCo azimuth 0 = looking along the
    robot's forward direction; -40 puts the camera behind-left, +40 behind-right)."""
    scene.env.viewer.set_cam_info(-40.0 if target.side == "l" else 40.0, 1.35, -50.0, list(scene.to_mj(target.p)))


class StateReader:
    """Read-only joint feedback (port 5560) for display; None in sim."""

    def __init__(self, robot_ip, port=5560):
        from package.fixed_quest_transport import SG2RobotStateReceiver

        self.rx = SG2RobotStateReceiver(robot_ip, port).start()

    def q(self):
        fb = self.rx.latest()
        return np.asarray(fb["q"], float) if isinstance(fb, dict) and fb.get("ready") else None

    def close(self):
        self.rx.close()


def bringup_q19():
    q = np.zeros(len(JOINT_NAMES))
    q[ARM_IDX["l"]] = BRINGUP_ARM
    q[ARM_IDX["r"]] = BRINGUP_ARM
    q[1] = 0.69
    return q


def run_stage1(g, scene, robot_ip, ref_dir, sim=False, max_seconds=None):
    """Base jog with the camera overlay. Returns the open-loop base travel (x, y [m], yaw [rad])."""
    import glfw

    from package.base_control import SG2BaseInputGate, SG2BaseTeleop

    app = g["get_qt_app"]()
    widget = g["MultiRadioQtWidget"](
        title="Stage 1  base", x_offset=0.0, y_offset=0.0, window_width=0.22, window_height=0.20,
        label_texts=["Robot command", "Speed mm/s", "Done"],
        option_texts=[["OFF", "ON"], list(BASE_SPEEDS), ["no", "yes"]], initial_texts=["OFF", "5", "no"])
    feed = CameraFeed(robot_ip, ref_dir)
    win = ImageWindow("Stage 1 cameras  (magenta = sim reference)")
    reader = None if sim else StateReader(robot_ip)
    client = None
    if not sim:
        from package.robot_client import SG2BaseCommandClient

        client = SG2BaseCommandClient(robot_ip=robot_ip, state_port=5560, command_port=5561)
    _viewer(scene, "Table zero - stage 1 base (keys here)", (0.0, -0.1, 0.0), w=0.32, h=0.6, azimuth=-30.0,
            distance=2.0, elevation=-38)
    teleop, gate = SG2BaseTeleop(), SG2BaseInputGate()
    status = {"state": "OFF", "reason": "control disabled"}
    prev_on, t_in, t_cam, t_draw, t0 = False, 0.0, 0.0, 0.0, now()
    env = scene.env
    try:
        while env.is_viewer_alive() and widget.isVisible() and win.visible():
            app.processEvents()
            if max_seconds is not None and now() - t0 > max_seconds:
                break
            if env.is_key_pressed_once(key=glfw.KEY_SPACE):
                widget.set_button_option("Robot command", "OFF")
            on = widget.get_button_option(label_text="Robot command") == "ON"
            if widget.get_button_option(label_text="Done") == "yes":
                if on:
                    widget.set_button_option("Robot command", "OFF")
                    on = False
                else:
                    break
            if on != prev_on:
                teleop.stop()
                gate.waiting_for_release = True
                prev_on = on
            lin, ang = BASE_SPEEDS[widget.get_button_option(label_text="Speed mm/s")]
            teleop.max_lin, teleop.max_ang, teleop.scale = lin, ang, 1.0
            t = now()
            if t - t_in >= 1 / 30:
                dt, t_in = (t - t_in if t_in else 1 / 30), t
                active = sim or status["state"] == "ACTIVE"
                gate.read_keys(teleop, env, enabled=on, active=active)
                teleop.update(min(dt, 0.1))
                if client is not None:
                    status = client.step([float(v) for v in teleop.v_cmd], enabled=on)
                    if status["state"] != "ACTIVE":
                        teleop.stop()
                    if status["state"] == "FAULT":
                        widget.set_button_option("Robot command", "OFF")
                        print("[base] FAULT:", status["reason"])
                else:
                    status = {"state": "ACTIVE" if on else "OFF", "reason": "sim (nothing sent)"}
            if t - t_cam >= 1 / 6:
                t_cam = t
                win.show(feed.compose())
            if t - t_draw >= 1 / 15:
                t_draw = t
                q = (reader.q() if reader is not None else None)
                scene.set_q(bringup_q19() if q is None else q)
                scene.draw_table()
                arms = "-" if q is None else "%.3f rad" % max(np.abs(q[ARM_IDX[s]] - BRINGUP_ARM).max() for s in "lr")
                txt = ["STAGE 1 base [%s]  robot %s" % ("SIM" if sim else "REAL", status["state"]),
                       str(status.get("reason", ""))[:44],
                       "%s mm/s  W/S A/D Q/E  SPACE=OFF" % widget.get_button_option(label_text="Speed mm/s"),
                       "travel x %+.0f y %+.0f mm yaw %+.2f" % (1000 * teleop.pose[0], 1000 * teleop.pose[1],
                                                               math.degrees(teleop.pose[2])),
                       "arms - bringup: max %s" % arms,
                       "match live lines to magenta"]
                env.viewer_text_overlay("Stage1", "\n".join(txt), loc="top left")
                env.render()
    finally:
        teleop.stop()
        try:
            if client is not None:
                client.step([0.0, 0.0, 0.0], enabled=False)
                client.close()
        finally:
            feed.close()
            win.close()
            widget.close()
            env.close_viewer()
            if reader is not None:
                reader.close()
    print("stage 1 done: base command released (the base stays where it is). open-loop travel x %+.0f mm, y %+.0f mm, "
          "yaw %+.2f deg" % (1000 * teleop.pose[0], 1000 * teleop.pose[1], math.degrees(teleop.pose[2])))
    return teleop.pose.copy()


def _draw_touch(scene, session):
    env = scene.env
    scene.draw_table()
    done = session.done_labels()
    for k, t in enumerate(session.targets):
        col = [0.25, 0.85, 0.25, 0.9] if t.label in done else [0.55, 0.55, 0.55, 0.8]
        if k == session.i:
            col = [1.0, 0.85, 0.1, 1.0]
        env.plot_sphere(p=scene.to_mj(t.p + [0, 0, 0.002]), r=0.005, rgba=col, label=t.label if k == session.i else "")
    t = session.target
    env.plot_line_fr2to(p_fr=scene.to_mj(t.p), p_to=scene.to_mj(t.p + [0, 0, 0.06]), rgba=[1, 0.85, 0.1, 1])
    if session.q_meas is not None:
        env.plot_sphere(p=scene.to_mj(session.kin.tip(t.side, session.side_q(t.side, session.q_meas), t.c)),
                        r=0.004, rgba=[0.2, 0.5, 1.0, 1.0])
    if session.q is not None:
        env.plot_sphere(p=scene.to_mj(session.kin.tip(t.side, session.side_q(t.side), t.c)), r=0.003,
                        rgba=[1.0, 0.2, 0.2, 1.0])


def run_touch_loop(g, scene, session, link, stage=2, sim=False, max_seconds=None, script=None):
    """Stage 2 (touches) or 3 (finish: check + Initial pose). script = optional list of (time_s, action) or
    (time_s, {key: bool}) for a headless rehearsal."""
    import glfw

    app = g["get_qt_app"]()
    actions = (["idle", "above", "save", "lift", "next", "prev", "arm_home"] if stage == 2 else ["idle", "finish", "home"])
    widget = g["MultiRadioQtWidget"](
        title="Stage %d  %s" % (stage, "touches" if stage == 2 else "finish"), x_offset=0.0, y_offset=0.0,
        window_width=0.22, window_height=0.24,
        label_texts=["Robot", "Speed mm/s", "Action", "Done"],
        option_texts=[["OFF", "ON"], list(ARM_SPEEDS), actions, ["no", "yes"]],
        initial_texts=["OFF", "2", "idle", "no"])
    t = session.target
    _viewer(scene, "Table zero - stage %d (keys here)" % stage, t.p)
    _touch_camera(scene, t)
    cam_label = t.label
    env = scene.env
    q0 = wait_measured(link)
    if q0 is None:
        widget.close()
        env.close_viewer()
        raise RuntimeError("no joint feedback from the robot (bringup / outbound running?)")
    session.q_meas = q0
    session.sync(q0)
    prev_on, t_in, t_rb, t_draw, t0 = False, 0.0, 0.0, 0.0, now()
    checked = None
    sc = [] if callable(script) else list(script or [])
    sc_keys = {}
    try:
        while env.is_viewer_alive() and widget.isVisible():
            app.processEvents()
            el = now() - t0
            if max_seconds is not None and el > max_seconds:
                break
            todo = []
            if callable(script):
                a, k = script(el, session)
                sc_keys = k if k is not None else sc_keys
                todo = [a] if a else []
            while sc and sc[0][0] <= el:
                _, a = sc.pop(0)
                if isinstance(a, dict):
                    sc_keys = a
                else:
                    todo.append(a)
            for a in todo:
                if a.startswith("robot:"):
                    widget.set_button_option("Robot", a.split(":")[1])
                elif a.startswith("speed:"):
                    widget.set_button_option("Speed mm/s", a.split(":")[1])
                elif a == "done":
                    widget.set_button_option("Done", "yes")
                else:
                    widget.set_button_option("Action", a)
            if env.is_key_pressed_once(key=glfw.KEY_SPACE):
                widget.set_button_option("Robot", "OFF")
                session.stop_motion()
                session.msg = "SPACE: stopped, Robot OFF"
            on = widget.get_button_option(label_text="Robot") == "ON"
            if widget.get_button_option(label_text="Done") == "yes":
                if session.moves:
                    session.stop_motion()
                if on:
                    widget.set_button_option("Robot", "OFF")
                    on = False
                else:
                    break
            session.speed = ARM_SPEEDS[widget.get_button_option(label_text="Speed mm/s")]
            act = widget.get_button_option(label_text="Action")
            if act != "idle":
                widget.set_button_option("Action", "idle")
                active = on and session.state == "ACTIVE"
                if act in ("above", "lift", "arm_home", "home", "finish") and not active:
                    session.msg = "switch Robot ON (and wait for ACTIVE) first"
                elif act == "above":
                    session.plan_above()
                elif act == "save":
                    session.start_save()
                elif act == "lift":
                    session.lift_now()
                elif act in ("next", "prev"):
                    session.stop_motion()
                    session.i = int(np.clip(session.i + (1 if act == "next" else -1), 0, len(session.targets) - 1))
                    session.msg = "target -> %s (use 'above')" % session.target.label
                elif act == "arm_home":
                    session.plan_home(session.target.side)
                elif act == "finish":
                    lines, S = analyze(session.records, [(x.name, x.tilt) for x in session.targets])
                    print("\n".join(lines))
                    checked = S
                    if S["ok"]:
                        session.plan_home_all()
                        session.msg = "records OK -> Initial pose"
                    else:
                        session.msg = "records not complete (see the notebook output): fix in stage 2 or use 'home'"
                elif act == "home":
                    session.plan_home_all()
            t = now()
            if t - t_in >= 1 / 30:
                dt, t_in = (min(t - t_in, 0.1) if t_in else 1 / 30), t
                keys = sc_keys if script is not None else _keys(env, glfw)
                if on and session.state == "ACTIVE":
                    session.tick(dt, keys)
                else:
                    session.descending = False
                session.sample()
            if t - t_rb >= 1 / 100:
                dt, t_rb = (min(t - t_rb, 0.1) if t_rb else 0.01), t
                if not on:  # OFF: the robot holds its pose; our target follows the measured joints
                    qm = link.measured()
                    if qm is not None:
                        if session.moves or session.grip_move:
                            session.stop_motion()
                        session.q, session.p_tip = qm.copy(), None
                res = link.step(session.q, on, dt)
                if res.get("synchronize") and res.get("q_command") is not None:
                    session.sync(res["q_command"])
                if res.get("q_command") is not None:
                    session.q_sent = res["q_command"]
                if res["state"] == "FAULT" and on:
                    widget.set_button_option("Robot", "OFF")
                    session.stop_motion()
                    session.msg = "FAULT: " + res["reason"]
                    print("[robot] FAULT:", res["reason"])
                session.state, session.reason = res["state"], str(res.get("reason", ""))
                qm = link.measured()
                if qm is not None:
                    session.q_meas = qm
                session.check_contact()
            if t - t_draw >= 1 / 20:
                t_draw = t
                if session.target.label != cam_label:  # follow the target (the mouse can still turn the view)
                    cam_label = session.target.label
                    _touch_camera(scene, session.target)
                if session.q_meas is not None:
                    scene.set_q(session.q_meas)
                _draw_touch(scene, session)
                txt = session.overlay()
                if stage == 3:
                    txt = txt.replace("stage 2", "stage 3") + "\nfinish = check the records, then both arms to the Initial pose"
                env.viewer_text_overlay("Touch", txt, loc="top left")
                env.render()
    finally:
        try:
            link.step(session.q if session.q is not None else q0, False, 0.01)
        finally:
            widget.close()
            env.close_viewer()
    return checked
