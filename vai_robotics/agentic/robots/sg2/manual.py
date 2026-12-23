"""Operator-only SG2 poses. No policy can select a manual pose."""

from __future__ import annotations

import math

import numpy as np

# .robot installs the vendored SG2 package path.
from .robot import JOINT_NAMES

# isort: split
from package.vr_buttons import BRINGUP_POSE, FOLD_STEPS

# The installed worker_shutdown step1..step4 specify only the arms and grippers.
# Do not append the VR controller's unfold/bringup sequence.
SHUTDOWN_POSE = FOLD_STEPS[-1][1]
MANUAL_TOLERANCE = np.array(
    [
        0.001 if name == "lift_joint" else math.radians(2 if name.startswith("head_") else 0.5)
        for name in JOINT_NAMES
    ]
)


def _target(q, values):
    return np.array([values.get(name, angle) for name, angle in zip(JOINT_NAMES, q, strict=True)])


def bringup_target(q):
    return _target(q, BRINGUP_POSE)


def shutdown_target(q):
    return _target(q, SHUTDOWN_POSE)


def is_folded(q):
    """Only the complete two-arm shutdown pose qualifies for the return path."""
    return bool(
        q.shape == MANUAL_TOLERANCE.shape
        and np.all(np.isfinite(q))
        and np.all(np.abs(shutdown_target(q) - q) < MANUAL_TOLERANCE)
    )


def shutdown_checkpoints(start):
    """Canonical YAML poses in order; never choose a shortcut from an arbitrary pose."""
    return tuple((name, _target(start, values)) for name, values in FOLD_STEPS)


def unfold_checkpoints(start):
    """Retrace the stow checkpoints with fixed lift and head, then return to Bringup."""
    return (*shutdown_checkpoints(start)[-2::-1], ("Bringup", bringup_target(start)))
