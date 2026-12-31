"""Compare models by their predictions on recorded demonstrations, without a robot.

A low error does not prove success on the robot. Use this to find broken models and to narrow down alpha:
our held-out demonstrations show what was learned, DROID's show what was kept.
"""

import gc

import numpy as np

from ..serve import load_policy
from ..ur5e.kinematics import FRANKA_RESPONSE, PANDA_HIGH, PANDA_LOW, RAD_PER_ACTION, _forward


def _fingertips(q, actions):
    """Return where the fingertips of the virtual Panda are after these commands."""
    pull, momentum = FRANKA_RESPONSE
    q, motion = np.asarray(q, float), 0.
    for velocity in actions[:, :7]:
        motion = pull * RAD_PER_ACTION * np.clip(velocity, -1, 1) + momentum * motion
        q = np.clip(q + motion, PANDA_LOW, PANDA_HIGH)
    return _forward(q)[0]


def compare_actions(q, predicted, demonstrated, horizon):
    """Return the distance between both fingertip positions, how far the demonstration moved, both in mm,
    and the share of steps with the same gripper decision."""
    ours, theirs = (_fingertips(q, actions[:horizon]) for actions in (predicted, demonstrated))
    same = (predicted[:horizon, 7] > .5) == (demonstrated[:horizon, 7] > .5)
    return 1000 * np.linalg.norm(ours - theirs), 1000 * np.linalg.norm(theirs - _forward(q)[0]), same.mean()


def evaluate(model, demonstrations, *, samples=100, horizon=8, seed=0):
    """Return one row of mean errors per dataset. Every model sees the same frames and noise."""
    if model.positions:
        raise ValueError(f"{model.name} uses joint positions, but the demonstrations were converted to velocities.")
    rows = []
    for data in demonstrations:
        policy = load_policy(seed, model)  # Start each dataset with the same noise.
        indices = data.indices(held_out=data.holdout > 0)
        chosen = np.random.default_rng(seed).choice(indices, min(samples, len(indices)), replace=False)
        results = []
        for index in chosen:
            frame = data.frames[int(index)]
            q = frame["joint_position"].numpy()
            request = {f"observation/{key}": frame[key].numpy() for key in (
                "exterior_image_1_left", "wrist_image_left", "joint_position")}
            request["observation/gripper_position"] = frame["gripper_position"].numpy().reshape(1)
            predicted = policy.infer(request | {"prompt": frame["task"]})["actions"]
            results.append(compare_actions(q, predicted, frame["actions"].numpy(), horizon))
        error, travel, gripper = np.mean(results, axis=0)
        rows.append(dict(model=model.name, data=data.path.name, frames=len(results), error_mm=round(error, 1),
                         demonstrated_travel_mm=round(travel, 1), same_gripper=round(gripper, 3)))
        del policy
        gc.collect()
    return rows
