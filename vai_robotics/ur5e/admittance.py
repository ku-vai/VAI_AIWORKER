"""Translational TCP admittance in base coordinates, with a measured-pose spring."""

from dataclasses import asdict, dataclass
from math import expm1, isfinite
from numbers import Real

import numpy as np

# Shared by the RTDE velocity controller and the MuJoCo preview.
MAX_SPEED = 0.06          # m/s, resultant TCP speed
MAX_ACCEL = 0.3           # m/s²
MAX_JOINT_SPEED = 0.75    # rad/s
MAX_SAMPLE_AGE = 0.06     # s, stop instead of integrating a delayed RTDE sample
MAX_LOAD = 20.0           # N, measured tool force
START_LOAD = 2.0          # N, maximum unloaded force at engagement
SMOOTH_BAND = 2.0         # N, per axis above the deadband


@dataclass(frozen=True)
class AdmittanceSettings:
    mass: float = 11.25
    damping: float = 30.0
    stiffness: float = 300.0
    deadband: float = 2.0

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict) or values.keys() != SETTING_RANGES.keys():
            raise ValueError("Expected mass, damping, stiffness and deadband.")
        for key, (low, high) in SETTING_RANGES.items():
            v = values[key]
            if isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or not low <= v <= high:
                raise ValueError(f"{key} must be between {low:g} and {high:g}.")
        return cls(**values)

    def as_dict(self):
        return asdict(self)


SETTING_RANGES = {"mass": (2., 30.), "damping": (5., 150.), "stiffness": (0., 600.), "deadband": (0.25, 5.)}


def limit_norm(vector, maximum):
    return vector * (maximum / max(maximum, np.linalg.norm(vector)))


class AdmittanceMotion:
    """Integrate velocity while measuring spring displacement at the actual TCP."""

    def __init__(self):
        self.velocity = np.zeros(3)

    def advance(self, force, displacement, settings, dt):
        if (np.shape(force) != (3,) or np.shape(displacement) != (3,)
                or not np.isfinite(force).all() or not np.isfinite(displacement).all()
                or not 0 <= dt <= MAX_SAMPLE_AGE):
            raise AdmittanceStopped("Invalid force, displacement or feedback interval.")
        if np.linalg.norm(force) > MAX_LOAD:
            raise AdmittanceStopped("Measured tool load exceeded the TCP Admittance limit.")
        # UR's smooth per-axis deadband has a quadratic transition into a linear response.
        above = np.maximum(np.abs(force) - settings.deadband, 0.)
        transition = np.minimum(above, SMOOTH_BAND)
        filtered = np.sign(force) * (transition**2 / (2 * SMOOTH_BAND) + above - transition)
        # Integrate the damping term exactly while the sampled force and pose are held.
        # This avoids a sign-flipping Euler update for low mass and a delayed frame.
        relaxation = -expm1(-settings.damping * dt / settings.mass)
        terminal_velocity = (filtered - settings.stiffness * displacement) / settings.damping
        change = relaxation * (terminal_velocity - self.velocity)
        if dt > 0:
            self.velocity = limit_norm(self.velocity + limit_norm(change, dt * MAX_ACCEL), MAX_SPEED)
        return self.velocity


class AdmittanceStopped(ValueError):
    """An active gesture cannot safely continue from its latest observation."""


def translation_joint_rates(jacobian, velocity):
    # This guard is independent of the robot controller's calibrated workspace limits.
    if np.linalg.svd(jacobian, compute_uv=False)[-1] < 0.025:
        raise AdmittanceStopped("TCP Admittance is near a singularity.")
    rates = np.linalg.solve(jacobian, np.r_[velocity, np.zeros(3)])
    if np.max(np.abs(rates)) > MAX_JOINT_SPEED:
        raise AdmittanceStopped("TCP Admittance would exceed the joint speed limit.")
    return rates


def flange_jacobian(q):
    """UR's nominal UR5e DH chain in base axes, used only for a singularity/rate guard.

    For zero angular velocity the linear velocity is equal at flange and offset TCP.
    """
    a = (0., -0.425, -0.3922, 0., 0., 0.)
    d = (0.1625, 0., 0., 0.1333, 0.0997, 0.0996)
    twists = (np.pi/2, 0., 0., np.pi/2, -np.pi/2, 0.)
    transform = np.eye(4)
    origins, axes = [], []
    for angle, length, offset, twist in zip(q, a, d, twists):
        origins.append(transform[:3, 3])
        axes.append(transform[:3, 2])
        c, s = np.cos(angle), np.sin(angle)
        ct, st = np.cos(twist), np.sin(twist)
        transform = transform @ np.array([
            [c, -s*ct, s*st, length*c], [s, c*ct, -c*st, length*s],
            [0., st, ct, offset], [0., 0., 0., 1.],
        ])
    linear = np.cross(axes, transform[:3, 3] - origins)
    return np.vstack((linear.T, np.asarray(axes).T))
